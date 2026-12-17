//! Manage session handoff and idle edits. Confirm changes before publishing
//! them to readers and keep the replacement active if the old writer fails to close.

use super::{Agent, AgentError};
use crate::events::{EventKind, RunId};
use crate::provider::LLMClient;

impl<C: LLMClient> Agent<C> {
    /// Replace an idle agent's session after its caller drains external activity.
    /// Shared UI handles continue to refer to the live context. Pending hints
    /// belong to the old session and are discarded at the handoff.
    ///
    /// # Errors
    /// Validation errors leave the old session intact. If closing the previous
    /// writer fails, the replacement is already installed and the error is returned.
    pub async fn switch_session(
        &mut self,
        mut next: crate::persistence::Session,
    ) -> Result<(), AgentError> {
        if self.ctx.session.is_none() {
            return Err(crate::persistence::StoreError::Invalid("no session attached").into());
        }
        {
            let mut memory = self.lock_memory()?;
            self.ctx
                .pending_hints
                .bind(Some(self.session_id()), next.id(), || {
                    next.shared_memory().follow(&self.ctx.memory)
                })?;
            *memory = std::mem::take(&mut next.memory);
        }
        self.ctx.session_id = next.id();
        self.ctx.delivery.recorders = vec![next.recorder()];
        if let Some(previous) = self.ctx.session.replace(next) {
            previous.close().await?
        }
        Ok(())
    }

    /// Change the attached session title without affecting its identity.
    ///
    /// # Errors
    /// A session must be attached and its writer must confirm the change.
    pub async fn rename_session(&self, title: impl Into<String>) -> Result<(), AgentError> {
        let session = self
            .ctx
            .session
            .as_ref()
            .ok_or(crate::persistence::StoreError::Invalid(
                "no session attached",
            ))?;
        session.rename(title).await?;
        Ok(())
    }

    /// Confirm earlier writes without duplicating active messages.
    pub async fn flush(&self) -> Result<(), AgentError> {
        if let Some(session) = &self.ctx.session {
            session.flush().await?
        }
        Ok(())
    }

    /// Drain the session queue, release exclusive append rights and report close errors.
    pub async fn close(mut self) -> Result<(), AgentError> {
        if let Some(session) = self.ctx.session.take() {
            self.ctx.delivery.recorders.clear();
            session.close().await?;
        }
        Ok(())
    }

    /// Clear the active context without deleting history or changing the UUID.
    /// Usage remains cumulative. The next run can re-seed dynamic system messages.
    pub async fn clear_context(&mut self) -> Result<(), AgentError> {
        let snapshot = self.memory().read()?;
        if !snapshot.is_empty() {
            let patch = snapshot.patch("clear", vec![crate::memory::ContextOperation::Clear])?;
            self.apply_patch(patch).await?;
        }
        self.ctx.pending_hints.drain(self.session_id())?;
        Ok(())
    }

    /// Apply an idle application edit such as a skill, clear or user action.
    /// A stale snapshot or failed commit leaves the active context intact.
    pub async fn apply_patch(
        &mut self,
        patch: crate::memory::ContextPatch,
    ) -> Result<(), AgentError> {
        if let Some(session) = &self.ctx.session {
            session.enter()?;
        }
        let outcome = self.commit_patch(RunId::fresh(), patch).await;
        if let Some(session) = &self.ctx.session
            && !matches!(outcome, Err(AgentError::Record(_)))
        {
            session.leave();
        }
        outcome
    }

    /// Validate before I/O and publish under the same exclusive run ownership.
    pub(super) async fn commit_patch(
        &self,
        run: RunId,
        patch: crate::memory::ContextPatch,
    ) -> Result<(), AgentError> {
        let (patch, candidate) = self.memory().read()?.prepare_edit(patch)?;
        let confirmed = if self.ctx.delivery.enabled() {
            Some(
                self.ctx
                    .delivery
                    .confirm(
                        self.session_id(),
                        run,
                        EventKind::ContextEdited(std::sync::Arc::new(patch)),
                    )
                    .await?,
            )
        } else {
            None
        };
        self.memory().publish(candidate)?;
        if let Some(event) = confirmed {
            self.ctx.delivery.observe(&event);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::client;
    use super::*;
    use crate::engine::EngineContext;
    use crate::provider::Message;
    use std::sync::Arc;

    /// A queue owned by another agent must fail before claiming fresh memory.
    #[test]
    fn failed_hint_binding_leaves_memory_available_for_retry() -> Result<(), AgentError> {
        let occupied = crate::PendingHints::default();
        let build = |memory, hints| {
            EngineContext::builder(client(), memory, Default::default(), "model")
                .pending_hints(hints)
                .build()
        };
        let _owner = build(crate::SharedMemory::default(), occupied.clone())?;
        let memory = crate::SharedMemory::default();
        assert!(matches!(
            build(memory.clone(), occupied),
            Err(AgentError::Context(crate::memory::ContextError::Stale))
        ));
        let _retry = build(memory.clone(), crate::PendingHints::default())?;
        assert!(build(memory, crate::PendingHints::default()).is_err());
        Ok(())
    }

    /// Retained snapshots stay fixed while both sets of readers follow later runs.
    #[tokio::test]
    async fn switching_sessions_preserves_readers_and_isolates_history()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::{PendingHints, in_ram::InRAMStore, persistence::Session};
        let store = Arc::new(InRAMStore::new());
        let original = Session::create(store.clone()).await?;
        let original_id = original.id();
        let original_reader = original.shared_memory();
        let hints = PendingHints::default();
        let context = EngineContext::from_session(client(), original, Default::default(), "model")
            .pending_hints(hints.clone())
            .build()?;
        let mut agent = Agent::new(context);
        agent.run("first").await?;
        let before = original_reader.read()?;
        hints.push(&original_id, "old hint")?;

        let next = Session::create_with_messages(
            store.clone(),
            vec![Message::new(crate::Role::System, "second")],
        )
        .await?;
        let next_reader = next.shared_memory();
        let next_id = next.id();
        agent.switch_session(next).await?;
        assert_eq!(agent.session_id(), &next_id);
        assert_eq!(next_reader.read()?.messages()[0].content, "second");
        assert!(hints.snapshot()?.is_empty());
        assert!(matches!(
            hints.push(&original_id, "late"),
            Err(crate::memory::ContextError::Stale)
        ));
        hints.push(&next_id, "current")?;
        agent.run("second input").await?;
        assert!(Arc::ptr_eq(&original_reader.read()?, &next_reader.read()?));
        assert!(
            next_reader
                .read()?
                .messages()
                .iter()
                .any(|body| body.content == "current")
        );
        assert_eq!(before.context_id(), &original_id);

        // Reopening immediately also verifies that the previous writer drained.
        let restored = Session::open(store.clone(), original_id).await?;
        assert_eq!(restored.memory().messages(), before.messages());
        agent.switch_session(restored).await?;
        assert!(Arc::ptr_eq(&next_reader.read()?, &agent.memory().read()?));
        assert_eq!(next_reader.read()?.messages(), before.messages());
        agent.close().await?;
        Ok(())
    }

    /// Clear removes messages and queued hints while preserving usage and title.
    #[tokio::test]
    async fn clear_and_rename_survive_reopen_without_resetting_usage()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::{
            in_ram::InRAMStore,
            persistence::{Session, SessionStore},
        };
        let store = Arc::new(InRAMStore::new());
        let session = Session::create(store.clone()).await?;
        let id = session.id();
        let hints = crate::PendingHints::default();
        let mut agent = Agent::new(
            EngineContext::from_session(client(), session, Default::default(), "model")
                .pending_hints(hints.clone())
                .build()?,
        );
        agent.run("question").await?;
        let usage = agent.memory().read()?.usage_totals;
        assert_eq!(usage.missing, 1);
        hints.push(&id, "pending")?;
        agent.rename_session("saved").await?;
        agent.clear_context().await?;
        assert!(hints.snapshot()?.is_empty());
        assert!(agent.memory().read()?.is_empty());
        agent.close().await?;
        assert_eq!(
            store.metadata(id.clone()).await?.title.as_deref(),
            Some("saved")
        );
        let restored = Session::open(store, id).await?;
        assert!(restored.memory().is_empty());
        assert_eq!(restored.memory().usage_totals, usage);
        restored.close().await?;
        Ok(())
    }

    /// Renaming requires a session and must respect its durable projection.
    #[tokio::test]
    async fn rename_requires_session_and_masks_private_title()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::{
            in_ram::InRAMStore,
            persistence::{BodyPolicy, Session, SessionStore, StoreError},
        };
        let detached = Agent::builder(client(), "model").build()?;
        assert!(matches!(
            detached.rename_session("unused").await,
            Err(AgentError::Session(StoreError::Invalid(_)))
        ));
        let store = Arc::new(InRAMStore::new());
        let session =
            Session::create_with_policy(store.clone(), Vec::new(), BodyPolicy::Mask).await?;
        let id = session.id();
        let agent = Agent::builder(client(), "model").session(session).build()?;
        agent.rename_session("private").await?;
        agent.close().await?;
        assert_eq!(
            store.metadata(id).await?.title.as_deref(),
            Some("[redacted]")
        );
        Ok(())
    }
}
