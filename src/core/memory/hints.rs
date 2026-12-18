//! Buffer user hints until the next step can safely accept them.
use crate::{
    events::SessionId,
    provider::{Message, Role},
};
use std::{collections::VecDeque, sync::Arc};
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
    messages: VecDeque<Message>,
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
        queue.messages.push_back(Message::new(Role::User, text));
        Ok(())
    }

    /// Inspect a copy of queued hints without holding a lock.
    pub fn snapshot(&self) -> Result<Vec<Message>, super::ContextError> {
        Ok(self.lock()?.messages.iter().cloned().collect())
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

    /// Promote the oldest unconsumed prompt to a new turn after the last step.
    /// Later prompts remain queued for that turn in submission order.
    pub(in crate::core) fn next_prompt(
        &self,
        owner: &SessionId,
    ) -> Result<Option<String>, super::ContextError> {
        let mut queue = self.lock()?;
        if queue.owner.as_ref() != Some(owner) {
            return Err(super::ContextError::Stale);
        }
        Ok(queue.messages.pop_front().map(|message| message.content))
    }

    /// Take pending input at a safe boundary after all tool results.
    pub(crate) fn drain(&self, owner: &SessionId) -> Result<Vec<Message>, super::ContextError> {
        let mut queue = self.lock()?;
        if queue.owner.as_ref() != Some(owner) {
            return Err(super::ContextError::Stale);
        }
        Ok(std::mem::take(&mut queue.messages).into())
    }
}
