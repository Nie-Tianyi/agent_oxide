//! # Memory — Conversation History
//!
//! Holds the active message revisions and usage. A single engine publishes
//! confirmed state. Readers inspect live data or take independent copies without retaining
//! lock guards. The session store owns earlier revisions.

use super::patch::MessageRef;
use crate::events::{MessageId, SessionId};
use crate::provider::{Message, Usage};

// ── Memory ────────────────────────────────────────────────────────────────────

/// An owned working context. Editing a detached copy cannot mutate a running agent.
#[derive(Clone, Debug)]
pub struct Memory {
    /// Active provider bodies in request order.
    pub(super) messages: Vec<Message>,
    /// One revision reference for each active body.
    pub(super) references: Vec<MessageRef>,
    /// Identity of this working context.
    pub(super) context_id: SessionId,
    /// Increases once per accepted append, group or patch.
    pub(super) version: u64,
    /// Token usage from the most recent LLM response.
    /// `None` until the first LLM call completes.
    pub last_usage: Option<Usage>,
    /// Bounded totals for accepted messages. Read the trajectory for individual samples.
    pub usage_totals: crate::events::TokenTotals,
}

impl Default for Memory {
    fn default() -> Self {
        Self {
            messages: Vec::new(),
            references: Vec::new(),
            context_id: SessionId::fresh(),
            version: 0,
            last_usage: None,
            usage_totals: Default::default(),
        }
    }
}

// ── Builder ───────────────────────────────────────────────────────────────────

/// Assemble a detached conversation from initial provider messages.
#[derive(Debug, Clone, Default)]
pub struct MemoryBuilder {
    /// Initial messages in provider order.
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

    /// Assign fresh identities to the initial conversation.
    pub fn build(self) -> Memory {
        self.messages.into()
    }
}

// ── Construction ──────────────────────────────────────────────────────────────

impl Memory {
    /// Create an empty detached conversation.
    pub fn new() -> Self {
        Self::default()
    }
    /// Reserve space for `cap` messages, subject to the allocation limits of `Vec`.
    pub fn with_capacity(cap: usize) -> Self {
        Vec::with_capacity(cap).into()
    }
    /// Start assembling a detached conversation.
    pub fn builder() -> MemoryBuilder {
        MemoryBuilder::new()
    }
}

impl From<Vec<Message>> for Memory {
    fn from(messages: Vec<Message>) -> Self {
        Self {
            references: messages
                .iter()
                .map(|_| MessageRef::original(MessageId::fresh()))
                .collect(),
            messages,
            ..Self::default()
        }
    }
}

// ── Core Methods ──────────────────────────────────────────────────────────────

impl Memory {
    /// Append one message locally. Use an agent patch to edit a live session.
    pub fn push(&mut self, message: Message) {
        tracing::trace!(
            role = ?message.role,
            content_len = message.content.byte_len(),
            message_count = self.messages.len() + 1,
            "message pushed to memory",
        );
        self.push_with_id(MessageId::fresh(), message);
    }

    /// Bind the initial context without manufacturing new IDs during recovery.
    pub(crate) fn seed(id: SessionId, initial: &[crate::events::RecordedMessage]) -> Self {
        Self {
            context_id: id,
            messages: initial.iter().map(|m| (*m.body).clone()).collect(),
            references: initial.iter().map(|m| MessageRef::original(m.id)).collect(),
            ..Self::default()
        }
    }
    /// Use the identity from the confirmed input or response.
    pub(crate) fn push_with_id(&mut self, id: MessageId, message: Message) {
        self.references.push(MessageRef::original(id));
        self.messages.push(message);
        self.version += 1;
    }

    /// Apply a confirmed response's accounting once during execution or replay.
    /// An unknown usage clears the last sample without inventing a history entry.
    pub(crate) fn accept_usage(&mut self, usage: Option<Usage>) {
        self.usage_totals.record(usage.as_ref());
        self.last_usage = usage;
    }

    /// Append a validated, fully paired provider group under one caller-held guard.
    pub(crate) fn append_tool_group(
        &mut self,
        assistant: (MessageId, Message),
        results: Vec<(MessageId, Message)>,
    ) {
        self.push_with_id(assistant.0, assistant.1);
        for (id, result) in results {
            self.references.push(MessageRef::original(id));
            self.messages.push(result);
        }
    }

    /// Borrow the messages in conversation order.
    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// Transfer a detached working copy into the provider request without cloning bodies.
    pub(in crate::core) fn into_messages(self) -> Vec<Message> {
        self.messages
    }

    /// Clone the ordered messages for an owned provider request.
    pub fn to_context_vec(&self) -> Vec<Message> {
        self.messages.clone()
    }

    /// Number of messages, including system and tool messages.
    pub fn len(&self) -> usize {
        self.messages.len()
    }

    /// Whether the conversation contains no messages.
    pub fn is_empty(&self) -> bool {
        self.messages.is_empty()
    }
}

// ── Context Length ────────────────────────────────────────────────────────────

impl Memory {
    /// Legacy byte count. Use [Self::text_bytes] for explicit units.
    pub fn total_chars(&self) -> usize {
        self.text_bytes()
    }

    /// UTF-8 bytes in content and reasoning, excluding tool arguments,
    /// metadata and transport framing. This is not a token estimate.
    pub fn text_bytes(&self) -> usize {
        self.messages
            .iter()
            .map(|m| m.content.byte_len() + m.reasoning_content.as_ref().map_or(0, |r| r.len()))
            .sum()
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SharedMemory;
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
                mem.last_usage.is_none() && mem.usage_totals == Default::default(),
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
        assert_eq!(Memory::from(vec![user_msg("字")]).text_bytes(), 3);
    }

    #[test]
    fn test_shared_memory_write_read() {
        let mem: SharedMemory = crate::SharedMemory::default();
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
    fn cumulative_usage_keeps_known_samples_and_counts_unknowns() {
        let mut memory = Memory::new();
        for _ in 0..2 {
            memory.accept_usage(Some(Usage {
                prompt_tokens: 1,
                completion_tokens: 2,
                total_tokens: 3,
            }));
        }
        memory.accept_usage(None);
        assert!(memory.last_usage.is_none());
        assert_eq!(
            memory.usage_totals,
            crate::events::TokenTotals {
                prompt: 2,
                completion: 4,
                total: 6,
                missing: 1
            }
        );
    }
}
