//! Buffer user hints until the next step can safely accept them.
use crate::{
    events::SessionId,
    provider::{Message, MessageContent},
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

/// Admission follows a prompt through both queues. Dropping or consuming
/// the prompt releases capacity even if the worker exits unexpectedly.
#[derive(Debug)]
pub(in crate::core) struct QueuedPrompt {
    /// Content awaiting promotion to a user message.
    pub(in crate::core) content: MessageContent,
    /// Held until the prompt leaves the queue. Unlimited agents skip allocation.
    _permit: Option<tokio::sync::OwnedSemaphorePermit>,
}

/// Only the engine may bind or switch a queue.
#[derive(Debug, Default)]
struct HintQueue {
    /// Destination of the next drain.
    owner: Option<SessionId>,
    /// Ordered user content, never unpaired tool results.
    messages: VecDeque<QueuedPrompt>,
    /// Shared with managed submissions before they reach the worker.
    capacity: Option<Arc<tokio::sync::Semaphore>>,
}

impl PendingHints {
    /// Surface poisoning without exposing a mutable queue.
    fn lock(&self) -> Result<std::sync::MutexGuard<'_, HintQueue>, super::ContextError> {
        self.0
            .lock()
            .map_err(|_| super::ContextError::Invalid("hint queue poisoned"))
    }

    /// Queue text or ordered blocks only if the originating session is still current.
    pub fn push(
        &self,
        session: &SessionId,
        content: impl Into<MessageContent>,
    ) -> Result<(), super::ContextError> {
        let prompt = self.reserve(content.into())?;
        self.enqueue(session, prompt)
    }

    /// Reserve before accepting input, without ever waiting behind other prompts.
    pub(in crate::core) fn reserve(
        &self,
        content: MessageContent,
    ) -> Result<QueuedPrompt, super::ContextError> {
        let capacity = self.lock()?.capacity.clone();
        let permit = capacity
            .map(|slots| slots.try_acquire_owned())
            .transpose()
            .map_err(|_| super::ContextError::PromptQueueFull)?;
        Ok(QueuedPrompt {
            content,
            _permit: permit,
        })
    }

    /// Transfer a reserved prompt without a second admission check.
    pub(in crate::core) fn enqueue(
        &self,
        session: &SessionId,
        prompt: QueuedPrompt,
    ) -> Result<(), super::ContextError> {
        let mut queue = self.lock()?;
        if queue.owner.as_ref() != Some(session) {
            return Err(super::ContextError::Stale);
        }
        queue.messages.push_back(prompt);
        Ok(())
    }

    /// Inspect a copy of queued hints without holding a lock.
    pub fn snapshot(&self) -> Result<Vec<Message>, super::ContextError> {
        Ok(self
            .lock()?
            .messages
            .iter()
            .map(|prompt| Message::user(prompt.content.clone()))
            .collect())
    }

    /// Bind once, or discard hints belonging to the departing context.
    pub(crate) fn bind(
        &self,
        previous: Option<&SessionId>,
        next: SessionId,
        initial_capacity: Option<std::num::NonZeroUsize>,
        prepare: impl FnOnce() -> Result<(), super::ContextError>,
    ) -> Result<(), super::ContextError> {
        let mut queue = self.lock()?;
        if queue.owner.as_ref() != previous {
            return Err(super::ContextError::Stale);
        }
        // Only a successful reservation may change ownership or discard hints.
        // The callback performs a nonblocking claim or a one-time slot binding.
        prepare()?;
        if previous.is_none() {
            // The builder has checked Tokio's maximum semaphore size.
            queue.capacity =
                initial_capacity.map(|limit| Arc::new(tokio::sync::Semaphore::new(limit.get())));
        }
        queue.owner = Some(next);
        queue.messages.clear();
        Ok(())
    }

    /// Promote the oldest unconsumed prompt to a new turn after the last step.
    /// Later prompts remain queued for that turn in submission order.
    pub(in crate::core) fn next_prompt(
        &self,
        owner: &SessionId,
    ) -> Result<Option<MessageContent>, super::ContextError> {
        let mut queue = self.lock()?;
        if queue.owner.as_ref() != Some(owner) {
            return Err(super::ContextError::Stale);
        }
        Ok(queue.messages.pop_front().map(|prompt| prompt.content))
    }

    /// Take pending input at a safe boundary after all tool results.
    pub(crate) fn drain(&self, owner: &SessionId) -> Result<Vec<Message>, super::ContextError> {
        let mut queue = self.lock()?;
        if queue.owner.as_ref() != Some(owner) {
            return Err(super::ContextError::Stale);
        }
        let pending = std::mem::take(&mut queue.messages);
        drop(queue);
        Ok(pending
            .into_iter()
            .map(|prompt| Message::user(prompt.content))
            .collect())
    }
}
