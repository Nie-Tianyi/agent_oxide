# Image input

Use a model that accepts images, such as `deepseek-flash`. The model name is
never changed automatically. The [local file example](../examples/deepseek_vision.rs)
uses Chat Completions. Both streaming and non-streaming calls return text.

## Choose a source

| Input | Constructor | DeepSeek block |
| --- | --- | --- |
| JPEG, PNG, GIF or WebP bytes | `Image::from_bytes(&bytes)?` | `image_url` |
| Base64 data URL | `Image::from_data_url(data_url)?` | `image_url` |
| HTTP(S) address | `Image::from_url(url)?` | `image_url` |
| Existing upload | `Image::from_file_id(id)?` | `file` with `file_id` |
| Inline file | `Image::from_file_data(data_url, Some("plot.png".into()))?` | `file` with `file_data` |

Use `.with_detail(ImageDetail::Low)?` on URL or data URL images. Other choices
are `High`, `Original` and `Auto`. File blocks reject detail. Invalid base64 or
unrecognized file signatures return `ContentError` before dispatch. DeepSeek
checks pixel data, dimensions, remote downloads and uploaded files. Upload
files separately and supply the resulting ID.

## Send several images

```rust
use agent_oxide::{ContentBlock, DeepSeekRequest, Image, Message, MessageContent, Role};

fn comparison(first: &[u8], file_id: &str) -> Result<DeepSeekRequest, agent_oxide::ContentError> {
    let content = MessageContent::blocks(vec![
        ContentBlock::text("Before"),
        ContentBlock::image(Image::from_bytes(first)?),
        ContentBlock::text("After"),
        ContentBlock::image(Image::from_file_id(file_id)?),
        ContentBlock::text("List the changes."),
    ])?;
    let message = Message::with_content(Role::User, content)?;
    Ok(DeepSeekRequest::new("deepseek-flash", vec![message]))
}
```

Pass this request to `DeepSeekClient::complete` or `start_stream`. System
messages can also contain images. Construct tool observations with
`Message::tool_result_with_content(call_id, content)?` and keep the original
tool group intact. The executable tool interface still returns text.
Assistant messages must remain plain text.

## History and limits

Session records include inline data, signed URLs and file IDs. Protect stored
sessions accordingly. Reopening a session restores the reference, so expired
links or deleted uploads may need replacement. Each turn resends the active
history. Summary compaction substitutes `[Image]` in the transcript, and the
summary replaces those old images in the active context.

DeepSeek checks the complete request against 600 images, 8192 characters per
remote URL, 32 MiB per decoded inline image and 48 MiB of encoded JSON.
If a local limit fails, remove or replace the offending history entry before
resubmitting. For requests with images, non-success HTTP responses retain
the status code but omit the server body because it may echo private sources.

JSONL independently limits each recorded batch to 16 MiB
including framing. Base64 adds roughly one third to the original size.
Use a remote URL or file ID for large inputs. A failed recording ends the
managed worker. Reopen the confirmed session before continuing.
See [DeepSeek image limits](https://api-docs.deepseek.com/zh-cn/guides/vision/).

## Custom providers

Translate blocks in the provider's request serializer. Return
`ProviderError::InvalidRequest` for unsupported inputs. Use `text_preview()`
for UI display only, since it replaces each image with a placeholder.
