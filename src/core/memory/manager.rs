//! Confirm live changes before publication. The caller owns the run or an idle borrow.
//! Replay operates on detached Memory values and never emits events.
use super::{ContextPatch, PendingHints, SharedMemory};
use crate::engine::AgentError;
use crate::events::{EventDelivery, EventKind, MessageId, RecordedMessage, RunId, SessionId};
use crate::persistence::Session;
use crate::provider::{FinishReason, Message, Usage};

/// Borrow the active bindings without duplicating the recorder.
pub(in crate::core) struct MemoryManager<'a> {
    /// Stable slot shared by readers.
    pub(in crate::core) memory: &'a SharedMemory,
    /// Current session identity.
    pub(in crate::core) id: &'a SessionId,
    /// Confirmation and observation endpoints.
    pub(in crate::core) delivery: &'a EventDelivery,
    /// Queue belonging to this agent.
    pub(in crate::core) hints: &'a PendingHints,
}

impl MemoryManager<'_> {
    /// Publish restored messages before starting the engine.
    pub(in crate::core) fn attach(session: &mut Session) -> Result<SharedMemory, AgentError> {
        let view = session.shared_memory();
        view.publish(std::mem::take(&mut session.memory))?;
        Ok(view)
    }

    /// Append initial prompts under one write lock so readers see the full group.
    pub(in crate::core) fn seed_prompts(&self, prompts: Vec<Message>) -> Result<(), AgentError> {
        let mut memory = self.memory.acquire()?;
        for prompt in prompts {
            memory.push(prompt);
        }
        Ok(())
    }

    /// Rebind readers and hints under the same lock that installs incoming memory.
    pub(in crate::core) fn switch_session(&self, next: &mut Session) -> Result<(), AgentError> {
        let reader = next.shared_memory();
        let id = next.id();
        self.memory.replace_session(&mut next.memory, || {
            self.hints
                .bind(Some(self.id), id, None, || reader.follow(self.memory))
        })?;
        Ok(())
    }

    /// Copy committed messages once per step before retrying the request.
    pub(in crate::core) fn request_messages(&self) -> Result<Vec<Message>, AgentError> {
        Ok(self.memory.with_read(super::Memory::to_context_vec)?)
    }

    /// Confirm the response and usage. Keep tool requests pending until all results arrive.
    pub(in crate::core) async fn accept_completion(
        &self,
        run_id: RunId,
        step: usize,
        msg: &Message,
        reason: FinishReason,
        usage: Option<Usage>,
        elapsed: std::time::Duration,
    ) -> Result<Option<MessageId>, AgentError> {
        let pending = reason == FinishReason::ToolCalls;
        let confirmed = if self.delivery.enabled() {
            let recorded = RecordedMessage::new(msg.clone());
            let id = recorded.id;
            let event = self
                .delivery
                .confirm(
                    self.id,
                    run_id,
                    EventKind::LlmCompleted {
                        elapsed,
                        step,
                        reason,
                        usage: usage.clone(),
                        message: recorded,
                    },
                )
                .await?;
            Some((id, event))
        } else {
            None
        };
        {
            let mut memory = self.memory.acquire()?;
            memory.accept_usage(usage);
            if !pending {
                if let Some((id, _)) = &confirmed {
                    memory.push_with_id(*id, msg.clone())
                } else {
                    memory.push(msg.clone())
                }
            }
        }
        let request_id = confirmed.map(|(id, event)| {
            self.delivery.observe(&event);
            id
        });
        Ok(request_id)
    }

    /// Publish one complete exchange in request order after its marker.
    pub(in crate::core) async fn commit_tool_group(
        &self,
        run_id: RunId,
        request: Option<MessageId>,
        assistant: &Message,
        messages: Vec<(MessageId, Message)>,
    ) -> Result<(), AgentError> {
        let confirmed = if let Some(request) = request {
            Some(
                self.delivery
                    .confirm(self.id, run_id, EventKind::ToolGroupCommitted(request))
                    .await?,
            )
        } else {
            None
        };
        self.memory.acquire()?.append_tool_group(
            (request.unwrap_or_else(MessageId::fresh), assistant.clone()),
            messages,
        );
        if let Some(event) = confirmed {
            self.delivery.observe(&event)
        }
        Ok(())
    }
    /// Record one input before making it visible to the next provider request.
    pub(in crate::core) async fn append_input(
        &self,
        run_id: RunId,
        message: Message,
        hint: bool,
    ) -> Result<(), AgentError> {
        let confirmed = if self.delivery.enabled() {
            Some(
                self.delivery
                    .confirm(
                        self.id,
                        run_id,
                        EventKind::Input {
                            hint,
                            message: RecordedMessage::new(message.clone()),
                        },
                    )
                    .await?,
            )
        } else {
            None
        };
        if let Some(crate::events::EngineEvent {
            kind: EventKind::Input {
                message: recorded, ..
            },
            ..
        }) = &confirmed
        {
            self.memory.acquire()?.push_with_id(recorded.id, message);
        } else {
            self.memory.acquire()?.push(message);
        }
        if let Some(event) = confirmed {
            self.delivery.observe(&event)
        }
        Ok(())
    }

    /// Move hints out of the queue before awaiting a commit. Return whether the request needs rebuilding.
    pub(in crate::core) async fn drain_pending_hints(
        &self,
        run_id: RunId,
    ) -> Result<bool, AgentError> {
        let pending = self.hints.drain(self.id)?;
        let changed = !pending.is_empty();
        for message in pending {
            self.append_input(run_id, message, true).await?;
        }
        Ok(changed)
    }

    /// Validate before I/O and publish under the same exclusive run ownership.
    pub(in crate::core) async fn apply_patch(
        &self,
        run: RunId,
        patch: crate::memory::ContextPatch,
    ) -> Result<(), AgentError> {
        let (patch, candidate) = self
            .memory
            .with_read(|memory| memory.prepare_edit(patch))??;
        let confirmed = if self.delivery.enabled() {
            Some(
                self.delivery
                    .confirm(
                        self.id,
                        run,
                        EventKind::ContextEdited(std::sync::Arc::new(patch)),
                    )
                    .await?,
            )
        } else {
            None
        };
        self.memory.publish(candidate)?;
        if let Some(event) = confirmed {
            self.delivery.observe(&event);
        }
        Ok(())
    }
}

/// Exclusive application edits obtained through Agent::memory_mut at an idle boundary.
/// Dropping an edit during recorder I/O requires reopening the persistent session.
pub struct MemoryEditor<'a> {
    /// Runtime bindings borrowed for the duration of the exclusive agent borrow.
    pub(in crate::core) manager: MemoryManager<'a>,
    /// Sessions reject overlapping edits and abandoned runs.
    pub(in crate::core) session: Option<&'a Session>,
}
impl MemoryEditor<'_> {
    /// Clear the active context without deleting history or changing the UUID.
    /// Usage remains cumulative. The next run can re-seed dynamic system messages.
    pub async fn clear(&mut self) -> Result<(), AgentError> {
        let clear = self.manager.memory.with_read(|memory| {
            (!memory.is_empty())
                .then(|| memory.patch("clear", vec![super::ContextOperation::Clear]))
        })?;
        if let Some(patch) = clear.transpose()? {
            self.apply_patch(patch).await?;
        }
        self.manager.hints.drain(self.manager.id)?;
        Ok(())
    }

    /// Apply an idle application edit such as a skill, clear or user action.
    /// A stale snapshot or failed commit leaves the active context intact.
    pub async fn apply_patch(&mut self, patch: ContextPatch) -> Result<(), AgentError> {
        if let Some(session) = self.session {
            session.enter()?;
        }
        let outcome = self.manager.apply_patch(RunId::fresh(), patch).await;
        if let Some(session) = self.session
            && !matches!(outcome, Err(AgentError::Record(_)))
        {
            session.leave();
        }
        outcome
    }
}
