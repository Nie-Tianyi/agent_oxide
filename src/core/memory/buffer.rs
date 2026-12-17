//! # Memory — Conversation History
//!
//! Holds the active message revisions and usage. A single engine publishes
//! confirmed state. Readers clone an immutable snapshot without retaining
//! lock guards. The session store owns earlier revisions.

use super::patch::MessageRef;
use crate::events::{MessageId, SessionId};
use std::sync::{
    Arc, OnceLock, RwLock, RwLockWriteGuard,
    atomic::{AtomicBool, Ordering},
};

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

/// Stable publication slot shared by the agent and attached session readers.
type SnapshotSlot = Arc<RwLock<Arc<Memory>>>;

/// Read-only handle. Snapshots can outlive a callback without holding a lock.
/// Only one engine may ever claim a handle, including via cloned builders.
#[derive(Clone, Debug, Default)]
pub struct SharedMemory {
    /// Copy on write when an observer retains a previous snapshot.
    inner: SnapshotSlot,
    /// A replacement session follows the original agent slot on every later switch.
    attached: Arc<OnceLock<SnapshotSlot>>,
    /// Prevent attaching a clone to another engine as writable initial state.
    claimed: Arc<AtomicBool>,
}
impl From<Memory> for SharedMemory {
    fn from(memory: Memory) -> Self {
        Self {
            inner: Arc::new(RwLock::new(Arc::new(memory))),
            claimed: Arc::default(),
            attached: Arc::default(),
        }
    }
}
impl SharedMemory {
    /// Take a consistent immutable snapshot. Reports a poisoned writer.
    pub fn read(&self) -> Result<Arc<Memory>, super::ContextError> {
        self.attached
            .get()
            .unwrap_or(&self.inner)
            .read()
            .map(|m| m.clone())
            .map_err(|_| super::ContextError::Invalid("poisoned context"))
    }
    /// Connect an incoming session's prebuilt readers directly to the agent's
    /// permanent slot. The caller holds that slot for writing during handoff.
    pub(crate) fn follow(&self, agent: &Self) -> Result<(), super::ContextError> {
        self.attached
            .set(agent.inner.clone())
            .map_err(|_| super::ContextError::Invalid("session already attached"))
    }

    /// Reserve the sole writer during construction.
    pub(crate) fn claim(&self) -> Result<(), super::ContextError> {
        self.claimed
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| ())
            .map_err(|_| super::ContextError::Invalid("context already owned"))
    }
    /// Swap a fully validated state without copying the departing snapshot.
    pub(in crate::core) fn publish(&self, candidate: Memory) -> Result<(), super::ContextError> {
        *self
            .inner
            .write()
            .map_err(|_| super::ContextError::Invalid("poisoned context"))? = Arc::new(candidate);
        Ok(())
    }
    /// Acquire the engine's internal publication guard. Never await while held.
    pub(crate) fn write(&self) -> Result<Publication<'_>, super::ContextError> {
        self.inner
            .write()
            .map(Publication)
            .map_err(|_| super::ContextError::Invalid("poisoned context"))
    }
}

/// Exclusive internal publication guard.
pub(crate) struct Publication<'a>(RwLockWriteGuard<'a, Arc<Memory>>);
impl std::ops::Deref for Publication<'_> {
    type Target = Memory;
    fn deref(&self) -> &Memory {
        &self.0
    }
}
impl std::ops::DerefMut for Publication<'_> {
    fn deref_mut(&mut self) -> &mut Memory {
        Arc::make_mut(&mut self.0)
    }
}

/// Queue for user hints injected during an active agent run.
///
/// Hints are drained into the conversation at the start of each
/// ReAct loop iteration to avoid breaking the API message-ordering
/// constraint: an assistant message with `tool_calls` must be
/// immediately followed by tool-result messages for every
/// `tool_call_id`.  No other role message may appear between them.
#[derive(Clone, Debug, Default)]
pub struct PendingHints(Arc<std::sync::Mutex<HintQueue>>);

/// Only the engine may bind or switch a queue.
#[derive(Debug, Default)]
struct HintQueue {
    /// Destination of the next drain.
    owner: Option<SessionId>,
    /// Ordered plain user text, never unpaired tool results.
    messages: Vec<Message>,
}

impl PendingHints {
    /// Surface poisoning without exposing a mutable queue.
    fn lock(&self) -> Result<std::sync::MutexGuard<'_, HintQueue>, super::ContextError> {
        self.0
            .lock()
            .map_err(|_| super::ContextError::Invalid("hint queue poisoned"))
    }

    /// Queue a user hint only if its originating session is still current.
    pub fn push(
        &self,
        session: &SessionId,
        text: impl Into<String>,
    ) -> Result<(), super::ContextError> {
        let mut queue = self.lock()?;
        if queue.owner.as_ref() != Some(session) {
            return Err(super::ContextError::Stale);
        }
        queue.messages.push(Message::new(crate::Role::User, text));
        Ok(())
    }

    /// Inspect a copy of queued hints without holding a lock.
    pub fn snapshot(&self) -> Result<Vec<Message>, super::ContextError> {
        Ok(self.lock()?.messages.clone())
    }

    /// Bind once, or discard hints belonging to the departing context.
    pub(crate) fn bind(
        &self,
        previous: Option<&SessionId>,
        next: SessionId,
        prepare: impl FnOnce() -> Result<(), super::ContextError>,
    ) -> Result<(), super::ContextError> {
        let mut queue = self.lock()?;
        if queue.owner.as_ref() != previous {
            return Err(super::ContextError::Stale);
        }
        // Only a successful reservation may change ownership or discard hints.
        // The callback performs a nonblocking claim or a one-time slot binding.
        prepare()?;
        queue.owner = Some(next);
        queue.messages.clear();
        Ok(())
    }

    /// Take pending input at a safe boundary after all tool results.
    pub(crate) fn drain(&self, owner: &SessionId) -> Result<Vec<Message>, super::ContextError> {
        let mut queue = self.lock()?;
        if queue.owner.as_ref() != Some(owner) {
            return Err(super::ContextError::Stale);
        }
        Ok(std::mem::take(&mut queue.messages))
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
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_capacity(cap: usize) -> Self {
        Vec::with_capacity(cap).into()
    }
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
    pub fn push(&mut self, message: Message) {
        tracing::trace!(
            role = ?message.role,
            content_len = message.content.len(),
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
