use thiserror::Error;

/// Provider-agnostic error type for LLM API interactions.
///
/// Errors preserve their source chain: `AgentError::Provider` →
/// `ProviderError::Http` → the underlying transport error (e.g.
/// `reqwest::Error`), so callers can trace back to the root cause
/// with [`std::error::Error::source`].
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ProviderError {
    /// Locally rejected input. Retrying the same request cannot succeed.
    #[error("invalid request: {0}")]
    InvalidRequest(&'static str),
    /// A configured limit cannot be represented or is zero.
    #[error("invalid execution limit: {0}")]
    InvalidLimit(&'static str),
    /// No response or open stream within one attempt's budget.
    #[error("model request exceeded {0:?}")]
    RequestTimeout(std::time::Duration),
    /// A logical dispatch exhausted its budget across attempts and backoff.
    #[error("model step exceeded {0:?}")]
    StepTimeout(std::time::Duration),
    /// Network / transport error (connection, TLS, timeout, …).
    #[error("provider HTTP error: {0}")]
    Http(#[source] Box<dyn std::error::Error + Send + Sync>),
    /// API returned a non-2xx status.
    #[error("provider API error (status {status}): {body}")]
    Api {
        /// HTTP status code.
        status: u16,
        /// Response body that may contain sensitive data.
        body: String,
    },
    /// Failed to parse the response.
    #[error("provider parse error: {0}")]
    Parse(String),
    /// The provider terminated generation due to resource exhaustion.
    #[error("insufficient system resources")]
    InsufficientSystemResource,
    /// A standalone request was attempted without a configured client.
    #[error("no model client configured")]
    ClientUnavailable,
    /// Streaming is not supported by this provider.
    #[error("provider does not support streaming")]
    StreamingNotSupported,
}

impl ProviderError {
    /// Construct an [`Http`](Self::Http) error from a plain message
    /// (synthesized errors and tests — prefer boxing the original error
    /// when one is available, to keep the source chain).
    pub fn http_message(msg: impl Into<String>) -> Self {
        #[derive(Debug)]
        struct MessageError(String);

        impl std::fmt::Display for MessageError {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(&self.0)
            }
        }

        impl std::error::Error for MessageError {}

        Self::Http(Box::new(MessageError(msg.into())))
    }
}
