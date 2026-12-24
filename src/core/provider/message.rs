use super::{ContentError, MessageContent};
use serde::{Deserialize, Serialize};

/// A single message in a conversation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    /// The role of the message author.
    pub role: Role,
    /// The text or ordered blocks of the message.
    pub content: MessageContent,
    /// Chain-of-thought / reasoning content (provider-specific).
    /// Only meaningful for `Assistant` role messages from models that
    /// support thinking/reasoning (e.g. DeepSeek R1, Claude Opus).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Present when role is `Assistant` and the model wants to call tools.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Present when role is `Tool` — the id of the tool call this message responds to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Optional name: tool name (role `Tool`) or participant name (role `User`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl Message {
    /// Build a message from structured input. Assistant output must remain text.
    pub fn with_content(role: Role, content: MessageContent) -> Result<Self, ContentError> {
        if let Some(blocks) = content.as_blocks() {
            if blocks.is_empty() {
                return Err(ContentError("empty message block array"));
            }
            if role == Role::Assistant {
                return Err(ContentError("assistant messages require plain text"));
            }
        }
        Ok(Self {
            content,
            ..Self::new(role, "")
        })
    }
    /// Associate a structured observation with the originating tool call.
    pub fn tool_result_with_content(
        id: impl Into<String>,
        content: MessageContent,
    ) -> Result<Self, ContentError> {
        let mut message = Self::with_content(Role::Tool, content)?;
        message.tool_call_id = Some(id.into());
        Ok(message)
    }
    /// Promote queued user content without losing its block order.
    pub(crate) fn user(content: MessageContent) -> Self {
        Self {
            content,
            ..Self::new(Role::User, "")
        }
    }

    /// Create a text message without tool calls, tool identity or reasoning.
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: MessageContent::Text(content.into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    /// Construct an assistant turn requesting tools in the supplied order.
    pub fn assistant_with_tools(content: impl Into<String>, tool_calls: Vec<ToolCall>) -> Self {
        Self {
            role: Role::Assistant,
            content: MessageContent::Text(content.into()),
            reasoning_content: None,
            tool_calls: Some(tool_calls),
            tool_call_id: None,
            name: None,
        }
    }

    /// Associate a tool observation with the original call ID.
    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: MessageContent::Text(content.into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: Some(tool_call_id.into()),
            name: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
/// Author of a message in the model conversation.
pub enum Role {
    /// System prompt / instructions.
    System,
    /// End-user message.
    User,
    /// Model-generated response.
    Assistant,
    /// Result of a tool execution.
    Tool,
}

impl Role {
    /// Human-readable label for this role.
    pub const fn label(self) -> &'static str {
        match self {
            Role::System => "System",
            Role::User => "User",
            Role::Assistant => "Assistant",
            Role::Tool => "Tool",
        }
    }
}

/// A tool call emitted by the model in a streaming or non-streaming response.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Tool-call index within the choice.
    #[serde(default)]
    pub index: u32,
    /// Unique identifier for this tool call.
    #[serde(default)]
    pub id: String,
    /// The kind of tool call (currently only `function`).
    #[serde(rename = "type", default)]
    pub kind: ToolCallKind,
    /// The function name and arguments.
    pub function: ToolCallFunction,
}

/// The kind of tool call — currently only `Function` is supported.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ToolCallKind {
    /// A function-call tool invocation.
    #[default]
    Function,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
/// Function identity and serialized input supplied by the model.
pub struct ToolCallFunction {
    #[serde(default)]
    /// Registered tool name.
    pub name: String,
    #[serde(default)]
    /// JSON argument text. Validate it before executing the tool.
    pub arguments: String,
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_message_new() {
        let msg = Message::new(Role::User, "Hello");
        assert_eq!(msg.content, "Hello");
        assert!(matches!(msg.role, Role::User));
    }

    #[test]
    fn test_role_serialization() {
        assert_eq!(serde_json::to_string(&Role::System).unwrap(), r#""system""#);
    }

    #[test]
    fn test_assistant_with_tools() {
        let tc = ToolCall {
            index: 0,
            id: "call_1".into(),
            kind: ToolCallKind::Function,
            function: ToolCallFunction {
                name: "echo".into(),
                arguments: r#"{"text":"hi"}"#.into(),
            },
        };
        let msg = Message::assistant_with_tools("", vec![tc]);
        assert_eq!(msg.role, Role::Assistant);
        assert_eq!(msg.tool_calls.unwrap().len(), 1);
    }

    #[test]
    fn test_tool_result() {
        let msg = Message::tool_result("call_1", "output");
        assert_eq!(msg.role, Role::Tool);
        assert_eq!(msg.tool_call_id.as_deref(), Some("call_1"));
    }
}
