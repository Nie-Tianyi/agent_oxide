//! Send completion requests and transfer successful streaming bodies to
//! the SSE decoder. HTTP status failures are returned before any decoding.

use futures_util::stream::BoxStream;
use reqwest::Client as HttpClient;

use crate::provider::{
    CompletionRequest, CompletionResponse, LLMClient, ProviderError, StreamChunk,
};

use super::error::DeepSeekError;
use super::request::DeepSeekRequest;
use super::response::DeepSeekResponse;
use super::stream::DeepSeekStream;

/// Fallback endpoint when no base URL override is configured.
const DEFAULT_BASE_URL: &str = "https://api.deepseek.com";

/// DeepSeek API client — implements [`LLMClient`].
#[derive(Clone)]
pub struct DeepSeekClient {
    /// Bearer credential used only in the Authorization header.
    api_key: String,
    /// Server prefix preceding the chat completions route.
    base_url: String,
    /// Connection pool shared by cloned clients.
    http: HttpClient,
}

impl DeepSeekClient {
    /// Resolve `DEEPSEEK_BASE_URL`, then `BASE_URL`, then the default endpoint.
    ///
    /// # Panics
    /// Panics if reqwest cannot initialize its default HTTP client.
    pub fn new(api_key: impl Into<String>) -> Self {
        let base_url = std::env::var("DEEPSEEK_BASE_URL")
            .or_else(|_| std::env::var("BASE_URL"))
            .unwrap_or_else(|_| DEFAULT_BASE_URL.to_owned());
        Self {
            api_key: api_key.into(),
            base_url,
            http: HttpClient::new(),
        }
    }

    /// Override the server prefix for subsequent requests, without a trailing slash.
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    /// Authenticate and send either request mode. Dropping this future cancels
    /// the local wait. Transport failures retain the original reqwest error.
    /// A non-success status takes precedence over a broken error body because
    /// the engine uses the status to decide whether it can retry.
    async fn send_request(
        &self,
        request: &DeepSeekRequest,
    ) -> Result<reqwest::Response, DeepSeekError> {
        let endpoint = format!("{}/v1/chat/completions", self.base_url);
        let response = self
            .http
            .post(endpoint)
            .bearer_auth(&self.api_key)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(super::vision::encode(request)?)
            .send()
            .await?;
        let status = response.status();
        if status.is_success() {
            return Ok(response);
        }

        // A provider may echo signed URLs or file contents in a rejection. Preserve
        // the status for retry classification without exposing those bytes to hooks.
        if request.messages.iter().any(|message| {
            message.content.as_blocks().is_some_and(|blocks| {
                blocks
                    .iter()
                    .any(|block| matches!(block, crate::ContentBlock::Image(_)))
            })
        }) {
            return Err(DeepSeekError::Api {
                status: status.as_u16(),
                body: "image request failed (response body redacted)".into(),
            });
        }
        // Keep the API error contract without logging response text or URLs.
        let body = match response.text().await {
            Ok(body) => body,
            Err(error) => {
                tracing::warn!(status = status.as_u16(), "DeepSeek error body unavailable");
                format!(
                    "could not read DeepSeek error body: {}",
                    error.without_url()
                )
            }
        };
        Err(DeepSeekError::Api {
            status: status.as_u16(),
            body,
        })
    }

    /// Send a non-streaming request and decode one JSON completion.
    ///
    /// # Errors
    /// Rejects streaming requests before sending. Reports transport failures,
    /// non-success status codes and invalid response JSON separately.
    pub async fn complete(
        &self,
        request: DeepSeekRequest,
    ) -> Result<DeepSeekResponse, DeepSeekError> {
        if request.stream {
            return Err(DeepSeekError::StreamNotSupported);
        }

        // Read the entire body first so a broken transfer retains its
        // transport error and cannot be mistaken for malformed JSON.
        let body = self.send_request(&request).await?.bytes().await?;
        serde_json::from_slice(&body).map_err(|error| DeepSeekError::Parse(error.to_string()))
    }

    /// Enable streaming and transfer the response body to the SSE decoder.
    ///
    /// # Errors
    /// Transport and status failures are returned here. Later read and parse
    /// errors are yielded by [`DeepSeekStream::next`].
    pub async fn start_stream(
        &self,
        mut request: DeepSeekRequest,
    ) -> Result<DeepSeekStream, DeepSeekError> {
        request.stream = true;
        Ok(DeepSeekStream {
            response: self.send_request(&request).await?,
            buffer: Vec::new(),
            finished: false,
        })
    }
}

#[crate::async_trait]
impl LLMClient for DeepSeekClient {
    /// Convert the provider-neutral request and return the decoded choices.
    async fn generate(
        &self,
        request: CompletionRequest,
    ) -> Result<CompletionResponse, ProviderError> {
        let response = self.complete(request.into()).await?;
        Ok(response.into())
    }

    /// Transfer decoder ownership between polls and preserve terminal failures.
    async fn stream(
        &self,
        request: CompletionRequest,
    ) -> Result<BoxStream<'static, Result<StreamChunk, ProviderError>>, ProviderError> {
        let decoder = self.start_stream(request.into()).await?;
        let stream = futures_util::stream::try_unfold(decoder, |mut decoder| async move {
            match decoder.next().await {
                Some(Ok(chunk)) => Ok(Some((chunk, decoder))),
                Some(Err(error)) => Err(ProviderError::from(error)),
                None => Ok(None),
            }
        });

        Ok(Box::pin(stream))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::{FinishReason, Message, Role};
    use futures_util::StreamExt;
    use std::time::Duration;
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpListener;

    /// Propagate fixture and client failures with their original sources.
    type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

    /// Bound both sides of the exchange if the request never arrives.
    const TIMEOUT: Duration = Duration::from_secs(10);

    /// One local exchange per test case, with no background tasks or external credentials.
    struct Endpoint {
        /// Ephemeral IPv4 loopback port owned by this fixture.
        listener: TcpListener,
        /// Real provider client with system proxies disabled for the fixture.
        client: DeepSeekClient,
    }

    impl Endpoint {
        /// Return bind or HTTP setup failures before the test starts either side.
        async fn bind() -> TestResult<Self> {
            let listener = TcpListener::bind(("127.0.0.1", 0)).await?;
            let mut client = DeepSeekClient::new("fixture-key")
                .with_base_url(format!("http://{}", listener.local_addr()?));
            client.http = HttpClient::builder().no_proxy().timeout(TIMEOUT).build()?;
            Ok(Self { listener, client })
        }

        /// Read the client's fixed-length JSON request and return it for assertions.
        /// Each slice is an HTTP chunk. Omit the final empty slice to simulate
        /// a broken transport, distinct from a clean EOF without a DONE marker.
        async fn reply(&self, status: u16, chunks: &[&[u8]]) -> TestResult<serde_json::Value> {
            let (socket, _) = tokio::time::timeout(TIMEOUT, self.listener.accept()).await??;
            let mut reader = BufReader::new(socket);
            let mut line = String::new();
            reader.read_line(&mut line).await?;
            assert_eq!(line, "POST /v1/chat/completions HTTP/1.1\r\n");

            // Read all headers before waiting for the exact request body.
            let mut length = None;
            let mut authorized = false;
            loop {
                line.clear();
                if reader.read_line(&mut line).await? == 0 {
                    return Err("request ended in headers".into());
                }
                if line == "\r\n" {
                    break;
                }
                let (name, value) = line.split_once(':').ok_or("malformed request header")?;
                if name.eq_ignore_ascii_case("content-length") {
                    length = Some(value.trim().parse::<usize>()?);
                } else if name.eq_ignore_ascii_case("authorization") {
                    authorized = value.trim() == "Bearer fixture-key";
                }
            }
            assert!(authorized, "expected fixture bearer authentication");
            let mut body = vec![0; length.ok_or("missing request length")?];
            reader.read_exact(&mut body).await?;

            // HTTP framing makes byte boundaries deterministic even if TCP coalesces writes.
            let mut socket = reader.into_inner();
            let headers = format!(
                "HTTP/1.1 {status} Test\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
            );
            socket.write_all(headers.as_bytes()).await?;
            for chunk in chunks {
                socket
                    .write_all(format!("{:x}\r\n", chunk.len()).as_bytes())
                    .await?;
                socket.write_all(chunk).await?;
                socket.write_all(b"\r\n").await?;
            }
            socket.shutdown().await?;
            Ok(serde_json::from_slice(&body)?)
        }
    }

    /// The streaming API must enable streaming even for a default request.
    fn request() -> CompletionRequest {
        CompletionRequest::new("fixture", vec![Message::new(Role::User, "hello")])
    }

    /// Inspect actual POST bodies from both transport modes without remote access.
    #[tokio::test]
    async fn image_blocks_reach_both_chat_transports() -> TestResult {
        use crate::{ContentBlock, Image, MessageContent};
        let content = MessageContent::blocks(vec![
            ContentBlock::text("describe"),
            ContentBlock::image(Image::from_bytes(b"GIF89a")?),
        ])?;
        let request = CompletionRequest::new(
            "deepseek-flash",
            vec![Message::with_content(Role::User, content)?],
        );
        let endpoint = Endpoint::bind().await?;
        let response=br#"{"id":"one","object":"chat.completion","created":1,"model":"deepseek-flash","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}"#;
        let chunks: &[&[u8]] = &[response, b""];
        let (reply, sent) = tokio::join!(
            endpoint.client.generate(request.clone()),
            endpoint.reply(200, chunks)
        );
        reply?;
        let sent = sent?;
        assert_eq!(
            sent["messages"][0]["content"],
            serde_json::json!([
                {"type":"text","text":"describe"},{"type":"image_url","image_url":{"url":"data:image/gif;base64,R0lGODlh"}}
            ])
        );
        let (stream, stream_request) = tokio::join!(
            endpoint.client.stream(request),
            endpoint.reply(200, &[b"data: [DONE]\n\n", b""])
        );
        assert!(stream?.next().await.is_none());
        let stream_request = stream_request?;
        assert_eq!(stream_request["stream"], true);
        assert_eq!(stream_request["messages"], sent["messages"]);
        Ok(())
    }

    /// Exercise request serialization, response decoding and provider conversion.
    #[tokio::test]
    async fn completion_round_trip_preserves_answer_and_usage() -> TestResult {
        let endpoint = Endpoint::bind().await?;
        let response = br#"{
            "id":"one","object":"chat.completion","created":1,"model":"fixture",
            "choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}
        }"#;
        let chunks: &[&[u8]] = &[response, b""];
        let (answer, sent) = tokio::join!(
            endpoint.client.generate(request()),
            endpoint.reply(200, chunks)
        );
        let sent = sent?;
        assert_eq!(sent["model"], "fixture");
        assert_eq!(sent["messages"][0]["content"], "hello");
        assert_eq!(sent["stream"], false);
        let answer = answer?;
        let choice = answer.choices.first().ok_or("missing completion choice")?;
        assert_eq!(choice.message.content.as_deref(), Some("hi"));
        assert_eq!(choice.finish_reason, Some(FinishReason::Stop));
        assert_eq!(answer.usage.map(|usage| usage.total_tokens), Some(3));
        Ok(())
    }

    /// Some upstream errors echo input. Neither Debug nor Display may reveal that data.
    #[tokio::test]
    async fn image_rejection_keeps_status_and_hides_echoed_source() -> TestResult {
        let endpoint = Endpoint::bind().await?;
        let image = crate::Image::from_url("https://example.org/private")?;
        let content = crate::MessageContent::blocks(vec![crate::ContentBlock::image(image)])?;
        let request = CompletionRequest::new(
            "deepseek-flash",
            vec![Message::with_content(Role::User, content)?],
        );
        let (result, sent) = tokio::join!(
            endpoint.client.generate(request),
            endpoint.reply(400, &[b"private", b""])
        );
        sent?;
        let error = result.err().ok_or("missing API error")?;
        assert!(matches!(error, ProviderError::Api { status: 400, .. }));
        assert!(!format!("{error:?} {error}").contains("private"));
        Ok(())
    }

    /// Preserve status and error body so the engine can classify retryable failures.
    #[tokio::test]
    async fn both_modes_preserve_api_errors_before_decoding() -> TestResult {
        for status in [401, 429, 500] {
            let endpoint = Endpoint::bind().await?;
            let chunks: &[&[u8]] = &[b"fixture failure", b""];
            let (answer, sent) = tokio::join!(
                endpoint.client.generate(request()),
                endpoint.reply(status, chunks)
            );
            assert_eq!(sent?["stream"], false);
            assert!(
                matches!(answer, Err(ProviderError::Api { status: code, body }) if code == status && body == "fixture failure")
            );
            let (stream, sent) = tokio::join!(
                endpoint.client.stream(request()),
                endpoint.reply(status, chunks)
            );
            assert_eq!(sent?["stream"], true);
            assert!(
                matches!(stream, Err(ProviderError::Api { status: code, body }) if code == status && body == "fixture failure")
            );
        }
        Ok(())
    }

    /// A broken 401 body must not become a retryable transport failure.
    #[tokio::test]
    async fn unreadable_error_body_retains_the_rejection_status() -> TestResult {
        let endpoint = Endpoint::bind().await?;
        // No final empty HTTP chunk, so the body read fails after the headers.
        let (answer, sent) = tokio::join!(
            endpoint.client.generate(request()),
            endpoint.reply(401, &[b"partial"])
        );
        sent?;
        assert!(matches!(
            answer,
            Err(ProviderError::Api { status: 401, body })
                if body.contains("could not read DeepSeek error body") && !body.contains("partial")
        ));
        Ok(())
    }

    /// A non-streaming call cannot accept a streaming request or malformed JSON.
    #[tokio::test]
    async fn invalid_completion_requests_and_responses_are_distinct() -> TestResult {
        let endpoint = Endpoint::bind().await?;
        let invalid = endpoint.client.generate(request().with_stream(true)).await;
        assert!(matches!(invalid, Err(ProviderError::StreamingNotSupported)));
        let (answer, sent) = tokio::join!(
            endpoint.client.generate(request()),
            endpoint.reply(200, &[b"{", b""])
        );
        sent?;
        assert!(matches!(answer, Err(ProviderError::Parse(_))));
        Ok(())
    }

    /// The same truncated wire body is a transport error after a successful status.
    #[tokio::test]
    async fn truncated_completion_retains_the_transport_error() -> TestResult {
        let endpoint = Endpoint::bind().await?;
        let (answer, sent) = tokio::join!(
            endpoint.client.generate(request()),
            endpoint.reply(200, &[b"{"])
        );
        sent?;
        assert!(
            matches!(answer, Err(ProviderError::Http(source)) if source.is::<reqwest::Error>())
        );
        Ok(())
    }

    /// Split a UTF-8 character and a frame delimiter, then deliver a usage
    /// event, DONE and an invalid extra event in one HTTP chunk.
    #[tokio::test]
    async fn stream_reassembles_frames_and_stops_at_done() -> TestResult {
        let endpoint = Endpoint::bind().await?;
        // Keep all three events in the same HTTP chunk to catch over-reading.
        let tail = concat!(
            "\r\n",
            r#"data:{"id":"two","object":"chunk","created":1,"model":"fixture","choices":[],"#,
            r#""usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}"#,
            "\n\ndata:[DONE]\n\ndata:invalid\n\n"
        );
        let chunks: &[&[u8]] = &[
            b":ping\r\n\r\ndata:{\"id\":\"one\",\"object\":\"chunk\",\"created\":1,\r\n",
            b"data: \"model\":\"fixture\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\xe4",
            b"\xbd\xa0\"}}]}\r\n",
            tail.as_bytes(),
            b"",
        ];
        let (stream, sent) = tokio::join!(
            endpoint.client.stream(request()),
            endpoint.reply(200, chunks)
        );
        assert_eq!(sent?["stream"], true);
        let mut stream = stream?;
        let first = stream.next().await.ok_or("missing content")??;
        let choice = first.choices.first().ok_or("missing choice")?;
        assert_eq!(choice.delta.content.as_deref(), Some("你"));
        let last = stream.next().await.ok_or("missing trailing usage")??;
        assert_eq!(last.usage.map(|usage| usage.total_tokens), Some(3));
        assert!(stream.next().await.is_none());
        Ok(())
    }

    /// A malformed event ends the decoder even when another event follows.
    #[tokio::test]
    async fn malformed_event_reports_one_terminal_parse_error() -> TestResult {
        let endpoint = Endpoint::bind().await?;
        let (stream, sent) = tokio::join!(
            endpoint.client.stream(request()),
            endpoint.reply(200, &[b"data: bad\n\ndata: bad\n\n", b""])
        );
        sent?;
        let mut stream = stream?;
        assert!(matches!(
            stream.next().await,
            Some(Err(ProviderError::Parse(_)))
        ));
        assert!(stream.next().await.is_none());
        Ok(())
    }

    /// Clean EOF flushes one final unterminated event and remains terminal.
    #[tokio::test]
    async fn clean_eof_flushes_a_final_event_once() -> TestResult {
        let endpoint = Endpoint::bind().await?;
        let chunks: &[&[u8]] = &[
            br#"data:{"id":"last","object":"chunk","created":1,"model":"fixture","choices":[]}"#,
            b"",
        ];
        let (stream, sent) = tokio::join!(
            endpoint.client.start_stream(request().into()),
            endpoint.reply(200, chunks)
        );
        sent?;
        let mut stream = stream?;
        assert_eq!(
            stream.next().await.ok_or("missing final event")??.id,
            "last"
        );
        assert!(stream.next().await.is_none());
        assert!(stream.next().await.is_none());
        Ok(())
    }

    /// Seed the receive buffer to avoid a large network transfer. The first
    /// valid frame must be delivered before the oversized second frame fails.
    #[tokio::test]
    async fn oversized_frame_does_not_hide_a_valid_predecessor() -> TestResult {
        let endpoint = Endpoint::bind().await?;
        let (stream, sent) = tokio::join!(
            endpoint.client.start_stream(request().into()),
            endpoint.reply(200, &[b""])
        );
        sent?;
        let mut stream = stream?;
        let first = concat!(
            r#"data: {"id":"first","object":"chunk","created":1,"model":"fixture","choices":[]}"#,
            "\n\n"
        )
        .as_bytes();
        stream.buffer.extend_from_slice(first);
        stream.buffer.resize(
            first.len() + super::super::stream::MAX_SSE_EVENT_SIZE + 1,
            b'x',
        );
        assert_eq!(
            stream.next().await.ok_or("missing first event")??.id,
            "first"
        );
        assert!(matches!(
            stream.next().await,
            Some(Err(DeepSeekError::Parse(message))) if message.contains("overflow")
        ));
        assert!(stream.next().await.is_none());
        Ok(())
    }

    /// Missing HTTP chunk terminator must not be treated as a clean SSE EOF.
    #[tokio::test]
    async fn truncated_http_body_preserves_the_transport_source() -> TestResult {
        let endpoint = Endpoint::bind().await?;
        let (stream, sent) = tokio::join!(
            endpoint.client.stream(request()),
            endpoint.reply(200, &[b"data: incomplete"])
        );
        sent?;
        let mut stream = stream?;
        assert!(
            matches!(stream.next().await, Some(Err(ProviderError::Http(source))) if source.is::<reqwest::Error>())
        );
        assert!(stream.next().await.is_none());
        Ok(())
    }
}
