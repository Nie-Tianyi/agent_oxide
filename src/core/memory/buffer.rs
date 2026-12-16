//! # Memory — Conversation History
//!
//! Stores the agent's conversation history as a plain message buffer.
//! Compaction and other policy concerns live in downstream crates (see
//! the `hooks` crate for built-in compaction strategies).

use std::sync::{Arc, RwLock};

use crate::provider::{Message, Usage};

// ── Memory ────────────────────────────────────────────────────────────────────

#[derive(Clone, Debug, Default)]
pub struct Memory {
    pub messages: Vec<Message>,
    /// Token usage from the most recent LLM response.
    /// `None` until the first LLM call completes.
    pub last_usage: Option<Usage>,
    /// Per-call token usage history, appended alongside `last_usage`.
    /// Used for trace persistence and cumulative metrics.
    pub usage_history: Vec<Usage>,
}

pub type SharedMemory = Arc<RwLock<Memory>>;

/// Queue for user hints injected during an active agent run.
///
/// Hints are drained into the conversation at the start of each
/// ReAct loop iteration to avoid breaking the API message-ordering
/// constraint: an assistant message with `tool_calls` must be
/// immediately followed by tool-result messages for every
/// `tool_call_id`.  No other role message may appear between them.
pub type PendingHints = Arc<std::sync::Mutex<Vec<Message>>>;

// ── Builder ───────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Default)]
pub struct MemoryBuilder {
    messages: Vec<Message>,
}

impl MemoryBuilder {
    /// Create a new empty [`MemoryBuilder`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-populate the builder with existing messages.
    pub fn with_messages(mut self, messages: Vec<Message>) -> Self {
        self.messages = messages;
        self
    }

    pub fn build(self) -> Memory {
        self.messages.into()
    }
}

// ── Construction ──────────────────────────────────────────────────────────────

impl Memory {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_capacity(cap: usize) -> Self {
        Vec::with_capacity(cap).into()
    }
    pub fn builder() -> MemoryBuilder {
        MemoryBuilder::new()
    }

    /// Sum recorded usage for the conversation.  The most recent response
    /// is already in `usage_history` when the engine records it.  Fall back
    /// to `last_usage` only for memory populated without a history.
    pub(crate) fn cumulative_usage(&self) -> Usage {
        if self.usage_history.is_empty() {
            return self.last_usage.clone().unwrap_or_default();
        }
        self.usage_history
            .iter()
            .fold(Usage::default(), |mut sum, u| {
                sum.prompt_tokens += u.prompt_tokens;
                sum.completion_tokens += u.completion_tokens;
                sum.total_tokens += u.total_tokens;
                sum
            })
    }
}

impl From<Vec<Message>> for Memory {
    fn from(messages: Vec<Message>) -> Self {
        Self {
            messages,
            ..Self::default()
        }
    }
}

// ── Core Methods ──────────────────────────────────────────────────────────────

impl Memory {
    pub fn push(&mut self, message: Message) {
        tracing::trace!(
            role = ?message.role,
            content_len = message.content.len(),
            message_count = self.messages.len() + 1,
            "message pushed to memory",
        );
        self.messages.push(message);
    }

    /// Apply a confirmed response's accounting once during execution or replay.
    /// An unknown usage clears the last sample without inventing a history entry.
    pub(crate) fn accept_usage(&mut self, usage: Option<Usage>) {
        self.usage_history.extend(usage.iter().cloned());
        self.last_usage = usage;
    }

    /// Append a validated, fully paired provider group under one caller-held guard.
    pub(crate) fn append_tool_group(&mut self, assistant: Message, results: Vec<Message>) {
        self.push(assistant);
        self.messages.extend(results);
    }

    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    pub fn to_context_vec(&self) -> Vec<Message> {
        self.messages.clone()
    }

    pub fn len(&self) -> usize {
        self.messages.len()
    }

    pub fn is_empty(&self) -> bool {
        self.messages.is_empty()
    }
}

// ── Context Length ────────────────────────────────────────────────────────────

impl Memory {
    pub fn total_chars(&self) -> usize {
        self.messages
            .iter()
            .map(|m| m.content.len() + m.reasoning_content.as_ref().map_or(0, |r| r.len()))
            .sum()
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::Role;

    fn user_msg(content: &str) -> Message {
        Message::new(Role::User, content)
    }

    fn assistant_msg(content: &str) -> Message {
        Message::new(Role::Assistant, content)
    }

    #[test]
    fn constructors_preserve_messages_and_reset_usage() {
        let msgs = vec![user_msg("a"), assistant_msg("b")];
        for (case, mem, count) in [
            ("new", Memory::new(), 0),
            ("default", Memory::default(), 0),
            ("capacity", Memory::with_capacity(5), 0),
            ("empty builder", MemoryBuilder::new().build(), 0),
            ("from", Memory::from(msgs.clone()), 2),
            (
                "builder",
                Memory::builder().with_messages(msgs.clone()).build(),
                2,
            ),
        ] {
            assert_eq!(mem.messages(), &msgs[..count], "{case}");
            assert!(
                mem.last_usage.is_none() && mem.usage_history.is_empty(),
                "{case}"
            );
        }
    }

    #[test]
    fn test_push_appends_message() {
        let mut mem = Memory::new();
        mem.push(user_msg("hello"));
        assert_eq!(mem.len(), 1);
    }

    #[test]
    fn test_total_chars_sums_content() {
        let mut mem = Memory::new();
        mem.push(user_msg("abc"));
        mem.push(assistant_msg("defg"));
        assert_eq!(mem.total_chars(), 7);
    }

    #[test]
    fn test_shared_memory_write_read() {
        let mem: SharedMemory = Arc::new(RwLock::new(Memory::new()));
        {
            let mut w = mem.write().expect("memory lock poisoned");
            w.push(user_msg("hello"));
        }
        {
            let r = mem.read().expect("memory lock poisoned");
            assert_eq!(r.len(), 1);
        }
    }

    #[test]
    fn test_len_and_is_empty() {
        let mut mem = Memory::new();
        assert!(mem.is_empty());
        assert_eq!(mem.len(), 0);
        mem.push(user_msg("a"));
        assert!(!mem.is_empty());
        assert_eq!(mem.len(), 1);
    }

    #[test]
    fn test_set_last_usage() {
        let mut mem = Memory::new();
        let usage = Usage {
            prompt_tokens: 100,
            completion_tokens: 50,
            total_tokens: 150,
        };
        mem.last_usage = Some(usage);
        assert_eq!(mem.last_usage.as_ref().unwrap().prompt_tokens, 100);
        assert_eq!(mem.last_usage.as_ref().unwrap().completion_tokens, 50);
        assert_eq!(mem.last_usage.as_ref().unwrap().total_tokens, 150);
    }

    #[test]
    fn usage_totals_prefer_history() {
        let mut mem = Memory::new();
        let totals = |m: &Memory| {
            let u = m.cumulative_usage();
            (u.prompt_tokens, u.completion_tokens, u.total_tokens)
        };
        assert_eq!(totals(&mem), (0, 0, 0));
        let u = Usage {
            prompt_tokens: 1,
            completion_tokens: 2,
            total_tokens: 3,
        };
        mem.last_usage = Some(u.clone());
        assert_eq!(totals(&mem), (1, 2, 3));
        mem.usage_history.push(u.clone());
        assert_eq!(totals(&mem), (1, 2, 3));
        mem.usage_history.push(u);
        assert_eq!(totals(&mem), (2, 4, 6));
    }
}
