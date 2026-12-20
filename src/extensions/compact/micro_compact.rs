//! Replace old tool results without changing the original calls.
//! The optional application formatter only sees calls selected for replacement.

use std::collections::{HashMap, HashSet};

use crate::engine::AgentHook;
use crate::memory::{ContextOperation, ContextPatch};
use crate::provider::{Message, Role};

/// Generic placeholder when no formatter is registered or it returns `None`.
pub const COMPACTED_TOOL_OUTPUT_PLACEHOLDER: &str = "[Old tool result content cleared]";

/// Prefix shared by all contextual compaction placeholders — also used to
/// detect already-compacted tool outputs.
pub const COMPACTED_TOOL_OUTPUT_PREFIX: &str = "[Cleared: ";

/// Describe a tool call from its name and raw JSON arguments. Return `None`
/// for a generic placeholder. Only include details safe to send to the model.
pub type PlaceholderFormatter = fn(&str, &str) -> Option<String>;

/// Default number of recent tool outputs to preserve during compaction.
pub const DEFAULT_KEEP_RECENT_TOOL_OUTPUTS: usize = 15;

/// Lightweight tool-output compaction hook.
///
/// Preserve the most recent eligible results across all tools. Older results
/// receive a generic placeholder unless [`Self::with_formatter`] supplies a description.
pub struct MicroCompactHook {
    /// How many of the most recent tool outputs to preserve.
    pub keep_recent: usize,
    /// Which tool names are eligible for output compaction.
    pub compact_eligible_tools: HashSet<String>,
    /// Optional application-specific description of the original call.
    formatter: Option<PlaceholderFormatter>,
}

impl MicroCompactHook {
    /// Select eligible tool names and how many recent results to keep intact.
    pub fn new(keep_recent: usize, compact_eligible_tools: HashSet<String>) -> Self {
        Self {
            keep_recent,
            compact_eligible_tools,
            formatter: None,
        }
    }

    /// Provide a short description for each cleared result. The hook adds
    /// the surrounding placeholder and handles missing descriptions.
    ///
    /// ```
    /// use agent_oxide::compact::MicroCompactHook;
    /// let hook = MicroCompactHook::new(5, ["lookup".to_owned()].into())
    ///     .with_formatter(|name, _| Some(name.to_owned()));
    /// ```
    pub fn with_formatter(mut self, formatter: PlaceholderFormatter) -> Self {
        self.formatter = Some(formatter);
        self
    }
}

#[crate::async_trait]
impl AgentHook for MicroCompactHook {
    async fn before_llm_call(
        &self,
        _session_id: &str,
        mem: &crate::Memory,
        _ctx: &mut crate::HookContext<'_>,
    ) -> Result<Option<ContextPatch>, crate::AgentError> {
        let ops = self
            .compact_replacements(mem.messages())
            .into_iter()
            .map(|(i, body)| ContextOperation::Replace(mem.references()[i], body.into()))
            .collect::<Vec<_>>();
        if ops.is_empty() {
            return Ok(None);
        }
        Ok(Some(mem.patch("micro_compact", ops)?))
    }
}

impl MicroCompactHook {
    /// Resolve IDs within each assistant group. Providers may reuse the same
    /// call ID in another step. Keep only borrowed candidates until the recent
    /// suffix has been excluded, then build small replacement bodies.
    fn compact_replacements(&self, messages: &[Message]) -> Vec<(usize, Message)> {
        let mut calls = HashMap::new();
        let mut eligible = Vec::new();
        for (index, message) in messages.iter().enumerate() {
            if message.role != Role::Tool {
                calls.clear();
                for call in message.tool_calls.iter().flatten() {
                    calls.insert(call.id.as_str(), &call.function);
                }
                continue;
            }
            if !is_compacted(message)
                && let Some(id) = message.tool_call_id.as_deref()
                && let Some(function) = calls.get(id)
                && self.compact_eligible_tools.contains(&function.name)
            {
                eligible.push((index, id, *function));
            }
        }
        eligible.truncate(eligible.len().saturating_sub(self.keep_recent));
        eligible
            .into_iter()
            .map(|(index, id, function)| {
                let text = self.placeholder(&function.name, &function.arguments);
                let mut body = Message::tool_result(id, text);
                body.name = messages[index].name.clone();
                (index, body)
            })
            .collect()
    }

    /// Wrap the application's description in the marker recognized by `is_compacted`.
    fn placeholder(&self, name: &str, arguments: &str) -> String {
        match self
            .formatter
            .and_then(|describe| describe(name, arguments))
        {
            Some(description) => format!(
                "{COMPACTED_TOOL_OUTPUT_PREFIX}{description} — re-fetch with the tool if needed]"
            ),
            None => COMPACTED_TOOL_OUTPUT_PLACEHOLDER.to_owned(),
        }
    }
}

/// Whether a Tool message has already been compacted (either by a
/// contextual placeholder or the legacy fallback).
fn is_compacted(msg: &Message) -> bool {
    msg.content == COMPACTED_TOOL_OUTPUT_PLACEHOLDER
        || msg.content.starts_with(COMPACTED_TOOL_OUTPUT_PREFIX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::{ToolCall, ToolCallFunction, ToolCallKind};

    /// Apply the proposed replacements to a detached test history.
    fn compact_messages(messages: &mut [Message], keep: usize, tools: &HashSet<String>) -> usize {
        let replacements =
            MicroCompactHook::new(keep, tools.clone()).compact_replacements(messages);
        let count = replacements.len();
        for (i, m) in replacements {
            messages[i] = m;
        }
        count
    }

    fn assistant_with_tool_call(id: &str, tool_name: &str) -> Message {
        assistant_with_tool_call_args(id, tool_name, "{}")
    }

    fn assistant_with_tool_call_args(id: &str, tool_name: &str, arguments: &str) -> Message {
        Message::assistant_with_tools(
            "",
            vec![ToolCall {
                index: 0,
                id: id.to_string(),
                kind: ToolCallKind::Function,
                function: ToolCallFunction {
                    name: tool_name.to_string(),
                    arguments: arguments.to_string(),
                },
            }],
        )
    }

    fn tool_msg(id: &str, content: &str) -> Message {
        Message::tool_result(id, content)
    }

    fn compactable_set(names: &[&str]) -> HashSet<String> {
        names.iter().map(|s| s.to_string()).collect()
    }

    // ── compact_messages tests ─────────────────────────────────────────────

    #[test]
    fn test_compact_tool_output_noop_when_no_tools() {
        let mut messages = vec![
            Message::new(Role::User, "hello"),
            Message::new(Role::Assistant, "hi there"),
        ];
        let compacted = compact_messages(&mut messages, 5, &compactable_set(&["read"]));
        assert_eq!(compacted, 0);
    }

    #[test]
    fn test_compact_tool_output_preserves_recent() {
        let mut messages = vec![
            Message::new(Role::System, "system prompt"),
            assistant_with_tool_call("call_1", "read"),
            tool_msg("call_1", "file contents one"),
            Message::new(Role::Assistant, "processed file one"),
            assistant_with_tool_call("call_2", "read"),
            tool_msg("call_2", "file contents two"),
            Message::new(Role::Assistant, "processed file two"),
            assistant_with_tool_call("call_3", "read"),
            tool_msg("call_3", "file contents three"),
            Message::new(Role::Assistant, "processed file three"),
        ];
        let compacted = compact_messages(&mut messages, 2, &compactable_set(&["read"]));
        assert_eq!(compacted, 1);
        assert_eq!(messages[2].content, COMPACTED_TOOL_OUTPUT_PLACEHOLDER);
        assert_eq!(messages[5].content, "file contents two");
        assert_eq!(messages[8].content, "file contents three");
    }

    #[test]
    fn test_compact_tool_output_keep_zero_compacts_all() {
        let mut messages = vec![
            assistant_with_tool_call("call_1", "shell"),
            tool_msg("call_1", "command output 1"),
            assistant_with_tool_call("call_2", "shell"),
            tool_msg("call_2", "command output 2"),
        ];
        let compacted = compact_messages(&mut messages, 0, &compactable_set(&["shell"]));
        assert_eq!(compacted, 2);
    }

    /// Call IDs are scoped to a single assistant response.
    #[test]
    fn repeated_call_id_uses_each_groups_own_tool_policy() {
        let messages = [
            assistant_with_tool_call("same", "read"),
            tool_msg("same", "large"),
            assistant_with_tool_call("same", "calculator"),
            tool_msg("same", "42"),
        ];
        let edits =
            MicroCompactHook::new(0, compactable_set(&["read"])).compact_replacements(&messages);
        assert_eq!(edits.len(), 1);
        assert_eq!(edits[0].0, 1);
    }

    #[test]
    fn test_compact_tool_output_respects_filter() {
        let mut messages = vec![
            assistant_with_tool_call("call_1", "read"),
            tool_msg("call_1", "read output"),
            assistant_with_tool_call("call_2", "calculator"),
            tool_msg("call_2", "42"),
        ];
        let compacted = compact_messages(&mut messages, 0, &compactable_set(&["read"]));
        assert_eq!(compacted, 1);
        assert_eq!(messages[3].content, "42");
    }

    #[test]
    fn test_compact_tool_output_skips_already_compacted() {
        let mut messages = vec![
            assistant_with_tool_call("call_1", "read"),
            tool_msg("call_1", "read output 1"),
            assistant_with_tool_call("call_2", "read"),
            tool_msg("call_2", "read output 2"),
            assistant_with_tool_call("call_3", "read"),
            tool_msg("call_3", "read output 3"),
        ];
        let c1 = compact_messages(&mut messages, 1, &compactable_set(&["read"]));
        assert_eq!(c1, 2);
        let c2 = compact_messages(&mut messages, 2, &compactable_set(&["read"]));
        assert_eq!(c2, 0);
    }

    #[test]
    fn test_compact_tool_output_empty_compactable_set() {
        let mut messages = vec![
            assistant_with_tool_call("call_1", "read"),
            tool_msg("call_1", "output"),
        ];
        let compacted = compact_messages(&mut messages, 0, &HashSet::new());
        assert_eq!(compacted, 0);
    }

    /// Exercise both formatter outcomes and verify a second pass skips both markers.
    #[test]
    fn formatter_describes_known_calls_and_falls_back_for_missing_details() {
        let hook = MicroCompactHook::new(0, compactable_set(&["lookup"]))
            .with_formatter(|name, args| (args == "[42]").then(|| format!("{name} #42")));
        let mut messages = [
            assistant_with_tool_call_args("a", "lookup", "[42]"),
            tool_msg("a", "first result"),
            assistant_with_tool_call("b", "lookup"),
            tool_msg("b", "second result"),
        ];
        for (index, body) in hook.compact_replacements(&messages) {
            messages[index] = body;
        }
        assert_eq!(
            messages[1].content,
            "[Cleared: lookup #42 — re-fetch with the tool if needed]"
        );
        assert_eq!(messages[3].content, COMPACTED_TOOL_OUTPUT_PLACEHOLDER);
        assert!(hook.compact_replacements(&messages).is_empty());
    }
}
