//! Decode DeepSeek SSE frames across arbitrary HTTP chunk boundaries.
//!
//! Keep partial UTF-8 in the stream until a complete event is available.
//! The first transport or decoding error ends the stream after one error item.

use crate::provider::StreamChunk;

use super::error::DeepSeekError;

/// Server-Sent Events (SSE) response stream from DeepSeek.
pub struct DeepSeekStream {
    /// HTTP body owned until the caller drops the stream.
    pub(crate) response: reqwest::Response,
    /// Unconsumed bytes, possibly including several events in one HTTP chunk.
    pub(crate) buffer: Vec<u8>,
    /// Prevents further body reads after EOF, a terminal error or `[DONE]`.
    pub(crate) finished: bool,
}

/// Return the byte offset after the first blank line. CRLF is one line
/// ending, so the adjacent bytes between two endings can never be CR then LF.
fn find_event_end(bytes: &[u8]) -> Option<usize> {
    let boundary = bytes
        .windows(2)
        .position(|pair| matches!(pair, b"\n\n" | b"\n\r" | b"\r\r"))?;
    let end = boundary + 2;
    // A CR already completes the blank line. Consume its optional LF when
    // available. An LF arriving in the next chunk is an ignored empty line.
    if bytes[end - 1] == b'\r' && bytes.get(end) == Some(&b'\n') {
        Some(end + 1)
    } else {
        Some(end)
    }
}

/// Strip frame terminators without trimming any whitespace in data fields.
fn trim_trailing_newlines(bytes: &[u8]) -> &[u8] {
    let end = bytes
        .iter()
        .rposition(|&b| b != b'\r' && b != b'\n')
        .map_or(0, |p| p + 1);
    &bytes[..end]
}

/// Join data fields with one newline each. Comments, empty lines and fields
/// other than `data` do not contribute to the JSON payload.
fn extract_sse_data(event_text: &str) -> String {
    let mut data = String::new();
    for line in event_text.split(['\r', '\n']) {
        let (field, value) = line.split_once(':').unwrap_or((line, ""));
        if field == "data" {
            data.push_str(value.strip_prefix(' ').unwrap_or(value));
            data.push('\n');
        }
    }
    // Remove only the final field separator, preserving empty data fields.
    data.pop();
    data
}

/// Maximum bytes in a single wire event, including its line endings.
pub(super) const MAX_SSE_EVENT_SIZE: usize = 16 * 1024 * 1024;

impl DeepSeekStream {
    /// Read one complete frame or the final unterminated frame at a clean EOF.
    /// A cancelled read retains the partial frame. Oversized frames and HTTP
    /// failures are passed to the caller without logging payloads.
    async fn read_event(&mut self) -> Result<Option<String>, DeepSeekError> {
        let mut scan_from = 0;
        loop {
            // Limit the first frame independently of any later frames that
            // happened to share the same transport chunk.
            let end = find_event_end(&self.buffer[scan_from..]).map(|offset| scan_from + offset);
            if end.unwrap_or(self.buffer.len()) > MAX_SSE_EVENT_SIZE {
                return Err(DeepSeekError::Parse(format!(
                    "SSE buffer overflow: exceeded {MAX_SSE_EVENT_SIZE} bytes"
                )));
            }
            if let Some(end) = end {
                let event = String::from_utf8_lossy(trim_trailing_newlines(&self.buffer[..end]))
                    .into_owned();
                self.buffer.drain(..end);
                return Ok(Some(event));
            }

            // Retain one byte of overlap for delimiters split across chunks.
            // Rechecking the full prefix on each read would be quadratic.
            scan_from = self.buffer.len().saturating_sub(1);
            match self.response.chunk().await? {
                Some(bytes) => self.buffer.extend_from_slice(&bytes),
                None if self.buffer.is_empty() => return Ok(None),
                None => {
                    let remaining = std::mem::take(&mut self.buffer);
                    return Ok(Some(
                        String::from_utf8_lossy(trim_trailing_newlines(&remaining)).into_owned(),
                    ));
                }
            }
        }
    }

    /// Return the next parsed chunk. Dropping the read future keeps buffered
    /// bytes available for another call. EOF and `[DONE]` return `None`.
    ///
    /// # Errors
    /// A transport failure, oversized event or invalid JSON yields one error.
    /// Subsequent calls return `None`.
    pub async fn next(&mut self) -> Option<Result<StreamChunk, DeepSeekError>> {
        if self.finished {
            return None;
        }

        loop {
            let event_text = match self.read_event().await {
                Ok(Some(text)) => text,
                Ok(None) => {
                    self.finished = true;
                    return None;
                }
                Err(error) => {
                    self.finished = true;
                    return Some(Err(error));
                }
            };

            let data = extract_sse_data(&event_text);
            if data.is_empty() {
                continue;
            }

            if data.trim() == "[DONE]" {
                self.finished = true;
                return None;
            }

            match serde_json::from_str::<StreamChunk>(&data) {
                Ok(chunk) => return Some(Ok(chunk)),
                Err(e) => {
                    tracing::warn!(
                        line = e.line(),
                        column = e.column(),
                        data_bytes = data.len(),
                        "failed to parse SSE stream chunk",
                    );
                    self.finished = true;
                    return Some(Err(DeepSeekError::Parse(e.to_string())));
                }
            }
        }
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_find_event_end() {
        let buf = b"data: {\"x\":1}\n\ndata: {\"y\":2}\n\n";
        let end = find_event_end(buf).unwrap();
        assert_eq!(&buf[..end], b"data: {\"x\":1}\n\n");
    }

    #[test]
    fn test_find_event_end_no_match() {
        assert!(find_event_end(b"").is_none());
        assert!(find_event_end(b"data: partial").is_none());
        assert!(find_event_end(b"data: almost\n").is_none());
    }

    /// A single CRLF ends a line. A second one ends the event.
    #[test]
    fn crlf_events_stop_at_the_first_blank_line() {
        let event = b"data: 1\r\n\r\n";
        assert_eq!(find_event_end(b"data: 1\r\n"), None);
        assert_eq!(
            find_event_end(b"data: 1\r\n\r\ndata: 2\r\n\r\n"),
            Some(event.len())
        );
    }

    /// Keep the newline between data fields and remove at most one space.
    #[test]
    fn data_fields_accept_optional_spacing_and_preserve_line_breaks() {
        assert_eq!(
            extract_sse_data(":ping\r\ndata:first\r\nid: 3\r\ndata:  second\r\ndata:\r\ndata:last"),
            "first\n second\n\nlast"
        );
    }

    #[test]
    fn test_extract_sse_data_single_line() {
        assert_eq!(extract_sse_data("data: {\"x\":1}"), "{\"x\":1}");
    }

    #[test]
    fn test_extract_sse_data_skips_non_data_lines() {
        let event = ":comment\n:another comment\ndata: {\"x\":1}\n";
        assert_eq!(extract_sse_data(event), "{\"x\":1}");
    }

    #[test]
    fn test_trim_trailing_newlines() {
        assert_eq!(trim_trailing_newlines(b"hello\n\n"), b"hello");
        assert_eq!(trim_trailing_newlines(b"hello"), b"hello");
        assert_eq!(trim_trailing_newlines(b"\n\n"), b"");
        assert_eq!(trim_trailing_newlines(b""), b"");
    }

    #[test]
    fn test_stream_chunk_deserialization() {
        let raw = r#"{
            "id": "c",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "deepseek-v4-pro",
            "choices": [{
                "index": 0,
                "delta": {
                    "content": "Hello!",
                    "reasoning_content": null
                },
                "finish_reason": null
            }],
            "usage": null
        }"#;
        let chunk: StreamChunk = serde_json::from_str(raw).unwrap();
        assert_eq!(chunk.choices[0].delta.content.as_deref(), Some("Hello!"));
    }
}
