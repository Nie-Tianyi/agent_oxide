//! Borrow provider-neutral messages while writing the Chat Completions protocol.
//! Validate the entire conversation before HTTP dispatch, including previous turns.
//! Remote downloads, pixel dimensions and file sizes remain server-side checks.

use super::{DeepSeekError, DeepSeekRequest};
use crate::{ContentBlock, ImageDetail, ImageSource, Message, MessageContent, Role, ToolCall};
use serde::{Serialize, Serializer, ser::SerializeSeq};

/// Maximum encoded JSON request size, including all tools and history.
const REQUEST_BYTES: usize = 48 * 1024 * 1024;
/// Maximum decoded size of one inline image.
const INLINE_BYTES: usize = 32 * 1024 * 1024;
/// Maximum number of image blocks across the request.
const IMAGE_COUNT: usize = 600;
/// Remote URL length in Unicode scalar values.
const URL_CHARS: usize = 8192;

/// Check inline length without allocating decoded bytes. Constructors and replay
/// enforce standard padded base64. The request cap also bounds the inline total
/// below the lowest aggregate image limit (64 MiB).
fn validate_inline(url: &str) -> Result<(), DeepSeekError> {
    let (_, payload) = url
        .split_once(',')
        .ok_or(DeepSeekError::InvalidRequest("missing data URL payload"))?;
    let padding = payload.len() - payload.trim_end_matches('=').len();
    let bytes = payload.len() / 4 * 3 - padding;
    if bytes > INLINE_BYTES {
        return Err(DeepSeekError::InvalidRequest(
            "inline image exceeds 32 MiB. Use file_id",
        ));
    }
    Ok(())
}

/// Reject deterministic input failures without sending them through retry logic.
fn validate(messages: &[Message]) -> Result<(), DeepSeekError> {
    let mut images = 0;
    for message in messages {
        let Some(blocks) = message.content.as_blocks() else {
            continue;
        };
        if blocks.is_empty() {
            return Err(DeepSeekError::InvalidRequest("empty message block array"));
        }
        if message.role == Role::Assistant {
            return Err(DeepSeekError::InvalidRequest(
                "assistant messages require plain text",
            ));
        }
        for block in blocks {
            let ContentBlock::Image(image) = block else {
                continue;
            };
            images += 1;
            if images > IMAGE_COUNT {
                return Err(DeepSeekError::InvalidRequest(
                    "more than 600 images in one request",
                ));
            }
            match image.source() {
                ImageSource::Url(url) if url.chars().count() > URL_CHARS => {
                    return Err(DeepSeekError::InvalidRequest(
                        "image URL exceeds 8192 characters",
                    ));
                }
                ImageSource::DataUrl(url) | ImageSource::FileData { data_url: url, .. } => {
                    validate_inline(url)?
                }
                ImageSource::Url(_) | ImageSource::FileId(_) => {}
            }
        }
    }
    Ok(())
}

/// Serialize once into a bounded buffer so repeated large images cannot cause
/// unbounded allocation. The HTTP client sends exactly these bytes.
pub(super) fn encode(request: &DeepSeekRequest) -> Result<Vec<u8>, DeepSeekError> {
    validate(&request.messages)?;
    let mut body = BoundedBody(Vec::new());
    serde_json::to_writer(&mut body, request).map_err(|error| {
        if error.is_io() {
            DeepSeekError::InvalidRequest("request exceeds 48 MiB. Use image URLs or file_id")
        } else {
            DeepSeekError::InvalidRequest("request serialization failed")
        }
    })?;
    Ok(body.0)
}

/// Memory-only JSON sink. Its sole I/O failure is the request size limit.
struct BoundedBody(Vec<u8>);
impl std::io::Write for BoundedBody {
    /// Reject the whole chunk before extending beyond the budget.
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() > REQUEST_BYTES - self.0.len() {
            return Err(std::io::Error::other("request too large"));
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    /// All writes go directly into memory.
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Serialize the existing text representation directly, adapting only block messages.
pub(super) fn serialize_messages<S: Serializer>(
    messages: &[Message],
    serializer: S,
) -> Result<S::Ok, S::Error> {
    let mut seq = serializer.serialize_seq(Some(messages.len()))?;
    for msg in messages {
        match &msg.content {
            MessageContent::Text(_) => seq.serialize_element(msg)?,
            MessageContent::Blocks(blocks) => seq.serialize_element(&BlockMessage {
                role: msg.role,
                content: blocks.iter().map(WireBlock::from).collect(),
                reasoning_content: msg.reasoning_content.as_deref(),
                tool_calls: msg.tool_calls.as_deref(),
                tool_call_id: msg.tool_call_id.as_deref(),
                name: msg.name.as_deref(),
            })?,
        }
    }
    seq.end()
}

/// Borrow all original metadata so tool observations retain their call identity.
#[derive(Serialize)]
struct BlockMessage<'a> {
    /// Author of this turn.
    role: Role,
    /// Wire blocks in source order.
    content: Vec<WireBlock<'a>>,
    /// Optional reasoning metadata.
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<&'a str>,
    /// Calls attached to the message.
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<&'a [ToolCall]>,
    /// Original tool invocation.
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<&'a str>,
    /// Participant or tool name.
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<&'a str>,
}

/// Chat Completions input forms. File references and inline files are exclusive.
#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WireBlock<'a> {
    /// Literal text.
    Text {
        /// Text at this position.
        text: &'a str,
    },
    /// Remote or inline image.
    ImageUrl {
        /// URL with optional detail.
        image_url: UrlInput<'a>,
    },
    /// Existing upload.
    #[serde(rename = "file")]
    FileId {
        /// Provider handle.
        file_id: &'a str,
    },
    /// Inline file.
    #[serde(rename = "file")]
    FileData {
        /// Validated data URL.
        file_data: &'a str,
        /// Optional display name.
        #[serde(skip_serializing_if = "Option::is_none")]
        filename: Option<&'a str>,
    },
}

/// Nested fields for an image_url block.
#[derive(Serialize)]
struct UrlInput<'a> {
    /// Address or base64 data URL.
    url: &'a str,
    /// Omit unspecified preferences.
    #[serde(skip_serializing_if = "Option::is_none")]
    detail: Option<ImageDetail>,
}

impl<'a> From<&'a ContentBlock> for WireBlock<'a> {
    /// Adapt the borrowed source without duplicating inline data.
    fn from(block: &'a ContentBlock) -> Self {
        match block {
            ContentBlock::Text(text) => Self::Text { text },
            ContentBlock::Image(image) => match image.source() {
                ImageSource::Url(url) | ImageSource::DataUrl(url) => Self::ImageUrl {
                    image_url: UrlInput {
                        url,
                        detail: image.detail(),
                    },
                },
                ImageSource::FileId(file_id) => Self::FileId { file_id },
                ImageSource::FileData { data_url, filename } => Self::FileData {
                    file_data: data_url,
                    filename: filename.as_deref(),
                },
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ContentBlock, Image, ImageDetail};
    use serde_json::json;

    /// Propagate construction and serialization failures with their sources.
    type TestResult = Result<(), Box<dyn std::error::Error>>;

    /// Check optional detail spelling, file exclusivity and tool identity on the wire.
    #[test]
    fn ordered_blocks_preserve_tool_identity_and_optional_fields() -> TestResult {
        let data = "data:image/gif;base64,R0lGODlh";
        for (detail, label) in [
            (ImageDetail::Low, "low"),
            (ImageDetail::High, "high"),
            (ImageDetail::Auto, "auto"),
            (ImageDetail::Original, "original"),
        ] {
            let content = MessageContent::blocks(vec![
                ContentBlock::text("first"),
                ContentBlock::image(Image::from_bytes(b"GIF89a")?.with_detail(detail)?),
                ContentBlock::text("second"),
                ContentBlock::image(Image::from_file_id("file-api-1")?),
                ContentBlock::image(Image::from_file_data(data, Some("chart.gif".into()))?),
                ContentBlock::image(Image::from_url("https://example.org/a")?),
            ])?;
            let message = Message::tool_result_with_content("call", content)?;
            let request = DeepSeekRequest::new("deepseek-flash", vec![message]);
            let sent: serde_json::Value = serde_json::from_slice(&encode(&request)?)?;
            assert_eq!(
                sent["messages"][0],
                json!({"role":"tool","tool_call_id":"call","content":[
                    {"type":"text","text":"first"},
                    {"type":"image_url","image_url":{"url":data,"detail":label}},
                    {"type":"text","text":"second"},
                    {"type":"file","file_id":"file-api-1"},
                    {"type":"file","file_data":data,"filename":"chart.gif"},
                    {"type":"image_url","image_url":{"url":"https://example.org/a"}}
                ]})
            );
        }
        Ok(())
    }

    /// Include both seeded and fresh images when checking request limits.
    #[test]
    fn full_history_rejects_excess_images_and_invalid_roles() -> TestResult {
        let prefix = "https://example.org/";
        let url = format!("{prefix}{}", "a".repeat(URL_CHARS - prefix.len()));
        let block = ContentBlock::image(Image::from_url(&url)?);
        let seed = Message::with_content(
            Role::System,
            MessageContent::blocks(vec![block.clone(); IMAGE_COUNT])?,
        )?;
        let mut request = DeepSeekRequest::new("deepseek-flash", vec![seed]);
        assert!(encode(&request).is_ok());
        request
            .messages
            .push(Message::user(MessageContent::blocks(vec![block])?));
        assert!(matches!(
            encode(&request),
            Err(DeepSeekError::InvalidRequest(_))
        ));
        request.messages.remove(0);
        request.messages[0].role = Role::Assistant;
        assert!(encode(&request).is_err());
        request.messages[0].role = Role::User;
        request.messages[0].content = MessageContent::blocks(vec![ContentBlock::image(
            Image::from_url(format!("{url}b"))?,
        )])?;
        assert!(encode(&request).is_err());
        Ok(())
    }

    /// Use a shared inline image so crossing the wire budget needs one input allocation.
    #[test]
    fn encoded_request_rejects_excess_bytes_before_dispatch() -> TestResult {
        let mut bytes = vec![0; 1024 * 1024];
        bytes[..6].copy_from_slice(b"GIF89a");
        let block = ContentBlock::image(Image::from_bytes(&bytes)?);
        let content = MessageContent::blocks(vec![block; 36])?;
        let request = DeepSeekRequest::new("deepseek-flash", vec![Message::user(content)]);
        assert!(
            matches!(encode(&request),Err(DeepSeekError::InvalidRequest(reason)) if reason.contains("48 MiB"))
        );
        Ok(())
    }
}
