//! Provider-independent image inputs. Construction never fetches URLs or opens files.
//! Only explicit serialization exposes the source, including signed URLs and inline bytes.

use base64::{Engine, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize};
use std::{fmt, sync::Arc};

/// Invalid content, with a static diagnostic that never includes input data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct ContentError(pub(crate) &'static str);

/// Requested image processing quality. Omission leaves the provider default intact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ImageDetail {
    /// Reduce resolution.
    Low,
    /// Prefer high resolution.
    High,
    /// Keep original detail.
    Original,
    /// Let the service decide.
    Auto,
}

/// Image location or inline payload, shared across history snapshots.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageSource {
    /// HTTP(S) location fetched by the provider.
    Url(String),
    /// Base64 image data URL.
    DataUrl(String),
    /// Existing provider file handle.
    FileId(String),
    /// Inline file attachment.
    FileData {
        /// Base64 image data URL.
        data_url: String,
        /// Optional name, independent of actual image format.
        filename: Option<String>,
    },
}

impl fmt::Debug for ImageSource {
    /// Keep credentials, filenames and payloads out of derived diagnostics.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ImageSource([redacted])")
    }
}

/// Validated input. Cloning only increments a reference count for the payload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "StoredImage")]
pub struct Image {
    /// Immutable payload shared by requests and records.
    source: Arc<ImageSource>,
    /// Optional processing preference.
    detail: Option<ImageDetail>,
}

/// Revalidate untrusted session data through the same constructors used by callers.
#[derive(Deserialize)]
struct StoredImage {
    /// Deserialized attachment before validation.
    source: ImageSource,
    /// Preference to check against the source.
    detail: Option<ImageDetail>,
}

impl TryFrom<StoredImage> for Image {
    type Error = ContentError;
    /// Reject invalid sources and unsupported file detail preferences during replay.
    fn try_from(stored: StoredImage) -> Result<Self, Self::Error> {
        let image = Self::new(stored.source)?;
        match stored.detail {
            Some(detail) => image.with_detail(detail),
            None => Ok(image),
        }
    }
}

/// Detect the format by signature. Full pixel decoding remains with the provider.
fn mime(bytes: &[u8]) -> Result<&'static str, ContentError> {
    match bytes {
        [0xff, 0xd8, 0xff, ..] => Ok("image/jpeg"),
        _ if bytes.starts_with(b"\x89PNG\r\n\x1a\n") => Ok("image/png"),
        _ if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") => Ok("image/gif"),
        _ if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") => Ok("image/webp"),
        _ => Err(ContentError("expected JPEG, PNG, GIF or WebP image bytes")),
    }
}

/// Validate base64 and the actual format, normalizing any mismatched MIME label.
fn normalize(url: &mut String) -> Result<(), ContentError> {
    let (header, payload) = url
        .split_once(',')
        .filter(|(h, _)| h.starts_with("data:") && h.ends_with(";base64"))
        .ok_or(ContentError("expected a base64 data URL"))?;
    let bytes = STANDARD
        .decode(payload)
        .map_err(|_| ContentError("invalid image base64"))?;
    let canonical = format!("data:{};base64", mime(&bytes)?);
    if header != canonical {
        url.replace_range(..header.len(), &canonical);
    }
    Ok(())
}

impl Image {
    /// Validate the supplied source without performing I/O.
    pub fn new(mut source: ImageSource) -> Result<Self, ContentError> {
        match &mut source {
            ImageSource::Url(url) => {
                if url.chars().any(char::is_whitespace)
                    || !reqwest::Url::parse(url)
                        .is_ok_and(|u| matches!(u.scheme(), "http" | "https") && u.has_host())
                {
                    return Err(ContentError("expected an HTTP(S) image URL"));
                }
            }
            ImageSource::FileId(id) if id.trim().is_empty() => {
                return Err(ContentError("empty image file ID"));
            }
            ImageSource::DataUrl(url) | ImageSource::FileData { data_url: url, .. } => {
                normalize(url)?
            }
            ImageSource::FileId(_) => {}
        }
        Ok(Self {
            source: Arc::new(source),
            detail: None,
        })
    }

    /// Encode recognized bytes directly, avoiding a second decode.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ContentError> {
        let mut url = format!("data:{};base64,", mime(bytes)?);
        STANDARD.encode_string(bytes, &mut url);
        Ok(Self {
            source: Arc::new(ImageSource::DataUrl(url)),
            detail: None,
        })
    }
    /// Construct a remote image or reject malformed addresses.
    pub fn from_url(url: impl Into<String>) -> Result<Self, ContentError> {
        Self::new(ImageSource::Url(url.into()))
    }
    /// Validate and normalize an inline image.
    pub fn from_data_url(url: impl Into<String>) -> Result<Self, ContentError> {
        Self::new(ImageSource::DataUrl(url.into()))
    }
    /// Reference an existing nonempty provider file ID.
    pub fn from_file_id(id: impl Into<String>) -> Result<Self, ContentError> {
        Self::new(ImageSource::FileId(id.into()))
    }
    /// Validate an inline file attachment and retain its optional display name.
    pub fn from_file_data(
        data_url: impl Into<String>,
        filename: Option<String>,
    ) -> Result<Self, ContentError> {
        Self::new(ImageSource::FileData {
            data_url: data_url.into(),
            filename,
        })
    }
    /// Set the processing preference on URL inputs. Files do not carry detail.
    pub fn with_detail(mut self, detail: ImageDetail) -> Result<Self, ContentError> {
        if !matches!(self.source(), ImageSource::Url(_) | ImageSource::DataUrl(_)) {
            return Err(ContentError("image detail requires a URL or data URL"));
        }
        self.detail = Some(detail);
        Ok(self)
    }
    /// Borrow the full source for provider serialization.
    pub fn source(&self) -> &ImageSource {
        &self.source
    }
    /// Return the optional processing preference.
    pub fn detail(&self) -> Option<ImageDetail> {
        self.detail
    }
    /// Count stored payload bytes excluding JSON framing.
    pub fn byte_len(&self) -> usize {
        match self.source() {
            ImageSource::Url(value) | ImageSource::FileId(value) | ImageSource::DataUrl(value) => {
                value.len()
            }
            ImageSource::FileData { data_url, filename } => {
                data_url.len() + filename.as_ref().map_or(0, String::len)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ContentBlock, Message, MessageContent, Role};

    /// File signatures alone drive format detection. Pixel decoding belongs to the service.
    #[test]
    fn signatures_override_labels_and_invalid_sources_are_rejected() -> Result<(), ContentError> {
        for (bytes, format) in [
            (&b"GIF87a"[..], "gif"),
            (b"\x89PNG\r\n\x1a\n", "png"),
            (b"\xff\xd8\xff", "jpeg"),
            (b"RIFF0000WEBP", "webp"),
        ] {
            let image = Image::from_bytes(bytes)?;
            let mislabeled =
                Image::from_data_url(format!("data:wrong;base64,{}", STANDARD.encode(bytes)))?;
            assert_eq!(image, mislabeled);
            assert!(
                matches!(image.source(),ImageSource::DataUrl(url) if url.starts_with(&format!("data:image/{format};base64,")))
            );
        }
        assert!(Image::from_bytes(b"fake.png").is_err());
        assert!(Image::from_data_url("data:image/png;base64,?").is_err());
        assert!(Image::from_url("file:///private.png").is_err());
        assert!(Image::from_file_id(" ").is_err());
        assert!(
            Image::from_file_id("one")?
                .with_detail(ImageDetail::Low)
                .is_err()
        );
        assert!(MessageContent::blocks(vec![]).is_err());
        Ok(())
    }

    /// Preview and Debug must hide both inline data and signed URLs.
    #[test]
    fn session_content_round_trips_without_exposing_sources_in_previews()
    -> Result<(), Box<dyn std::error::Error>> {
        let content = MessageContent::blocks(vec![
            ContentBlock::text("check"),
            ContentBlock::image(Image::from_url("https://example.org/?token=secret")?),
            ContentBlock::image(Image::from_bytes(b"GIF89a")?),
        ])?;
        assert_eq!(content.text_preview(), "check[Image][Image]");
        assert!(Message::with_content(Role::Assistant, content.clone()).is_err());
        let message = Message::with_content(Role::User, content)?;
        let debug = format!("{message:?}");
        assert!(!debug.contains("secret") && !debug.contains("R0lGODlh"));
        let restored: Message = serde_json::from_slice(&serde_json::to_vec(&message)?)?;
        assert_eq!(message, restored);
        Ok(())
    }
}
