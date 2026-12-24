//! DeepSeek-specific request types — wraps [`CompletionRequest`]
//! with provider-specific fields (thinking, reasoning_effort, etc.).

use serde::Serialize;

use crate::provider::{CompletionRequest, Message, ReasoningEffort, ToolChoice, ToolDef};

/// DeepSeek-specific completion request.
///
/// Wraps [`CompletionRequest`] with additional DeepSeek-only fields
/// (`thinking`, `reasoning_effort`, `response_format`, etc.).
#[derive(Clone, Debug, Serialize)]
pub struct DeepSeekRequest {
    /// Ordered conversation including paired tool calls and results.
    #[serde(serialize_with = "super::vision::serialize_messages")]
    pub messages: Vec<Message>,
    /// Provider model identifier.
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional switch for explicit thinking mode.
    pub thinking: Option<Thinking>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Requested reasoning effort. None lets the provider choose.
    pub reasoning_effort: Option<ReasoningEffort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional upper bound on generated tokens.
    pub max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Requested response encoding.
    pub response_format: Option<ResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Sequences that end generation.
    pub stop: Option<Vec<String>>,
    #[serde(default)]
    /// Request incremental frames. Defaults to false for standalone requests.
    pub stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Provider stream options such as usage reporting.
    pub stream_options: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Sampling temperature. None uses the provider default.
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional cumulative probability threshold for nucleus sampling.
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Available function schemas. None omits the tool catalog.
    pub tools: Option<Vec<ToolDef>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional constraint on whether or which tool to call.
    pub tool_choice: Option<ToolChoice>,
    #[serde(default)]
    /// Request token log probabilities. Disabled by default.
    pub logprobs: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Alternative tokens per position when log probabilities are enabled.
    pub top_logprobs: Option<u32>,
}

impl DeepSeekRequest {
    /// Create a non-streaming request with all optional fields unset.
    pub fn new(model: impl Into<String>, messages: Vec<Message>) -> Self {
        Self {
            messages,
            model: model.into(),
            thinking: None,
            reasoning_effort: None,
            max_tokens: None,
            response_format: None,
            stop: None,
            stream: false,
            stream_options: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            logprobs: false,
            top_logprobs: None,
        }
    }
}

impl From<CompletionRequest> for DeepSeekRequest {
    fn from(req: CompletionRequest) -> Self {
        Self {
            messages: req.messages,
            model: req.model,
            max_tokens: req.max_tokens,
            temperature: req.temperature,
            top_p: req.top_p,
            stop: req.stop,
            stream: req.stream,
            tools: req.tools,
            tool_choice: req.tool_choice,
            thinking: None,
            reasoning_effort: req.reasoning_effort,
            response_format: None,
            stream_options: None,
            logprobs: false,
            top_logprobs: None,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
/// Thinking control serialized as a typed object.
pub struct Thinking {
    #[serde(rename = "type")]
    /// Mode sent under the wire key `type`.
    pub kind: ThinkingMode,
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
/// Reasoning modes supported by DeepSeek.
pub enum ThinkingMode {
    /// Request thinking before the final response.
    Enabled,
    /// Request a direct response.
    Disabled,
}

#[derive(Clone, Debug, Serialize)]
/// Requested shape of the assistant response.
pub struct ResponseFormat {
    #[serde(rename = "type")]
    /// Format sent under the wire key `type`.
    pub kind: ResponseFormatType,
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
/// Wire formats available for the assistant body.
pub enum ResponseFormatType {
    /// Ordinary assistant text.
    Text,
    /// A JSON object whose fields still require validation.
    JsonObject,
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::Role;

    #[test]
    fn test_request_serialization() {
        let req = DeepSeekRequest::new("deepseek-v4-pro", vec![Message::new(Role::User, "Hi")]);
        let json = serde_json::to_string(&req).unwrap();
        assert!(json.contains(r#""model":"deepseek-v4-pro""#));
        assert!(json.contains(r#""stream":false"#));
    }

    #[test]
    fn test_from_completion_request() {
        let cr = CompletionRequest::new("m", vec![])
            .with_stream(true)
            .with_max_tokens(100);
        let ds: DeepSeekRequest = cr.into();
        assert!(ds.stream);
        assert_eq!(ds.max_tokens, Some(100));
    }
}
