use serde::{Deserialize, Serialize};

use super::message::Message;
use super::tool_def::{ToolChoice, ToolDef};

/// Provider-agnostic completion request.
///
/// Contains the common fields across LLM providers. Provider-specific
/// crates (like `deepseek`) wrap or extend this with additional fields.
#[derive(Clone, Debug)]
pub struct CompletionRequest {
    /// Ordered conversation including paired tool calls and results.
    pub messages: Vec<Message>,
    /// Provider model identifier.
    pub model: String,
    /// Optional upper bound on generated tokens.
    pub max_tokens: Option<u32>,
    /// Sampling temperature. None uses the provider default.
    pub temperature: Option<f32>,
    /// Optional cumulative probability threshold for nucleus sampling.
    pub top_p: Option<f32>,
    /// Sequences that end generation.
    pub stop: Option<Vec<String>>,
    /// Request incremental frames. Defaults to false for standalone requests.
    pub stream: bool,
    /// Available function schemas. None omits the tool catalog.
    pub tools: Option<Vec<ToolDef>>,
    /// Optional constraint on whether or which tool to call.
    pub tool_choice: Option<ToolChoice>,
    /// Requested reasoning effort. None lets the provider choose.
    pub reasoning_effort: Option<ReasoningEffort>,
}

impl CompletionRequest {
    /// Create a non-streaming request with all optional fields unset.
    pub fn new(model: impl Into<String>, messages: Vec<Message>) -> Self {
        Self {
            messages,
            model: model.into(),
            max_tokens: None,
            temperature: None,
            top_p: None,
            stop: None,
            stream: false,
            tools: None,
            tool_choice: None,
            reasoning_effort: None,
        }
    }

    /// Replace the tool catalog in the supplied order.
    pub fn with_tools(mut self, tools: Vec<ToolDef>) -> Self {
        self.tools = Some(tools);
        self
    }

    /// Choose streaming or a single complete response.
    pub fn with_stream(mut self, stream: bool) -> Self {
        self.stream = stream;
        self
    }

    /// Set the output limit in tokens.
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Override the provider's default reasoning budget.
    pub fn with_reasoning_effort(mut self, effort: ReasoningEffort) -> Self {
        self.reasoning_effort = Some(effort);
        self
    }
}

/// Reasoning effort level for models that support it.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ReasoningEffort {
    /// Prefer the smallest reasoning budget.
    Low,
    /// Request a moderate reasoning budget.
    Medium,
    /// Request more reasoning than the medium setting.
    High,
    /// Request effort above high where supported.
    ExtraHigh,
    /// Request the highest available effort. This is the engine default.
    Max,
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::message::Role;

    #[test]
    fn test_completion_request_new() {
        let req = CompletionRequest::new("test-model", vec![Message::new(Role::User, "Hi")]);
        assert_eq!(req.model, "test-model");
        assert_eq!(req.messages.len(), 1);
        assert!(!req.stream);
    }

    #[test]
    fn test_builder_methods() {
        let req = CompletionRequest::new("m", vec![])
            .with_stream(true)
            .with_max_tokens(100);
        assert!(req.stream);
        assert_eq!(req.max_tokens, Some(100));
    }
}
