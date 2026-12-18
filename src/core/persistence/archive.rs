//! Project session records for storage. A masked log is an evaluation artifact, not a resumable session.
use super::{RecordBatch, SessionRecord};
use crate::{Message, events::EventKind};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Provenance of the first frame, available through store metadata.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum HistoryOrigin {
    /// Ordinary session with unmodified bodies.
    #[default]
    Native,
    /// Archive with body placeholders. Do not send its context to a model.
    Masked,
}
impl HistoryOrigin {
    /// Read the initial metadata without copying any message bodies.
    pub(crate) fn from_creation(batch: &RecordBatch) -> Self {
        match batch.records().first() {
            Some(SessionRecord::Seeded(origin, _)) => origin.clone(),
            _ => Self::Native,
        }
    }
}

/// Select the durable projection once when creating the session.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum BodyPolicy {
    /// Store exact messages for continued conversation.
    #[default]
    Full,
    /// Replace bodies, reasoning, tool arguments and titles. Identifiers,
    /// tool names, model labels and other metadata remain visible.
    Mask,
}

/// Preserve routing and pairing identifiers without copying large payloads.
fn mask(body: &mut Arc<Message>) {
    let mut projected = Message::new(body.role, "[redacted]");
    projected.tool_call_id = body.tool_call_id.clone();
    projected.tool_calls = body.tool_calls.clone();
    for call in projected.tool_calls.iter_mut().flatten() {
        call.function.arguments = "{}".into();
    }
    *body = Arc::new(projected);
}

impl BodyPolicy {
    /// Transform only the storage copy, before building the immutable retry batch.
    pub(super) fn project(self, mut records: Vec<SessionRecord>) -> Vec<SessionRecord> {
        if self == Self::Full {
            return records;
        }
        for record in &mut records {
            match record {
                SessionRecord::Seeded(_, initial) | SessionRecord::SessionCreated(initial) => {
                    for message in Arc::make_mut(initial) {
                        mask(&mut message.body);
                    }
                }
                SessionRecord::Renamed(title) => *title = "[redacted]".into(),
                SessionRecord::Execution(event) => match &mut event.kind {
                    EventKind::Input { message, .. }
                    | EventKind::LlmCompleted { message, .. }
                    | EventKind::ToolResult { message, .. } => mask(&mut message.body),
                    EventKind::ContextEdited(patch) => Arc::make_mut(patch).map_bodies(mask),
                    _ => {}
                },
            }
        }
        records
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Agent, DeepSeekClient, Role,
        jsonl::JsonlStore,
        memory::ContextOperation,
        persistence::{Session, SessionStore, StoreError, load_trajectory},
        provider::ToolCall,
    };
    use std::fs;

    /// Inspect the bytes on disk, including the initial seed, inserted and
    /// revised context, tool arguments, tool result and administrative title.
    #[tokio::test]
    async fn masking_precedes_storage_and_prevents_accidental_resume()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = tempfile::tempdir()?;
        let store = Arc::new(JsonlStore::new(root.path()));
        let session = Session::create_with_policy(
            store.clone(),
            vec![Message::new(Role::System, "private seed")],
            BodyPolicy::Mask,
        )
        .await?;
        let id = session.id();
        session.rename("private title").await?;
        let mut agent = Agent::builder(DeepSeekClient::new("unused"), "offline")
            .session(session)
            .build()?;
        let snapshot = agent.memory().read()?;
        let mut message = Message::new(Role::Assistant, "private revision");
        message.reasoning_content = Some("private reasoning".into());
        agent
            .apply_patch(snapshot.patch(
                "test",
                vec![
                    ContextOperation::Replace(snapshot.references()[0], Arc::new(message)),
                    ContextOperation::insert(1, Message::new(Role::User, "private input")),
                ],
            )?)
            .await?;
        // Seed a complete model call and result without executing an external operation.
        let call: ToolCall = serde_json::from_value(
            serde_json::json!({"id":"call","function":{"name":"echo","arguments":"private argument"}}),
        )?;
        let snapshot = agent.memory().read()?;
        agent
            .apply_patch(snapshot.patch(
                "tools",
                vec![
                    ContextOperation::insert(2, Message::assistant_with_tools("", vec![call])),
                    ContextOperation::insert(3, Message::tool_result("call", "private output")),
                ],
            )?)
            .await?;
        assert_eq!(
            agent.memory().read()?.messages()[3].content,
            "private output"
        );
        agent.close().await?;
        let file = fs::read_to_string(root.path().join(format!("{}.jsonl", id.as_str())))?;
        assert!(!file.contains("private"));
        assert_eq!(
            store.metadata(id.clone()).await?.origin,
            HistoryOrigin::Masked
        );
        let history = load_trajectory(store.as_ref(), id.clone()).await?;
        assert_eq!(history.events().count(), 2);
        assert!(history.restore_memory().is_err());
        assert!(matches!(
            Session::open(store, id).await,
            Err(StoreError::Invalid(_))
        ));
        Ok(())
    }
}
