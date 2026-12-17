//! Snapshot migration and durable body projection. Migration never writes to
//! the input. A masked log is an evaluation artifact, not a resumable session.
use super::{RecordBatch, Session, SessionRecord, SessionStore, StoreError};
use crate::{
    Message,
    events::{EventKind, SessionId},
};
use serde::{Deserialize, Serialize};
use std::{
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
};

/// Provenance of the first frame, available through store metadata.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum HistoryOrigin {
    /// Ordinary session with unmodified bodies.
    #[default]
    Native,
    /// Archive with body placeholders. Do not send its context to a model.
    Masked,
    /// Only the final ordered snapshot survived. No synthetic runs are created.
    LegacyJson {
        /// File name without host-specific parent directories.
        source: String,
        /// Original save time retained verbatim.
        saved_at: String,
        /// Lowercase SHA-256 over the original bytes.
        sha256: String,
        /// Always false for a v1 import.
        history_complete: bool,
    },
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
                    | EventKind::ToolResult { message, .. }
                    | EventKind::UserToolRequested(message) => mask(&mut message.body),
                    EventKind::ContextEdited(patch) => Arc::make_mut(patch).map_bodies(mask),
                    _ => {}
                },
            }
        }
        records
    }
}

/// Exact former ConversationFile envelope. Markdown exports are lossy.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    /// Only version one was released.
    version: u32,
    /// Original timestamp.
    saved_at: String,
    /// Previously active messages, possibly already compacted.
    messages: Vec<Message>,
}

/// Limit reads even when a file grows after opening.
const MAX_SNAPSHOT_BYTES: u64 = 16 * 1024 * 1024;

/// Read and fingerprint the same bytes on the blocking pool.
fn read_snapshot(path: PathBuf) -> Result<(SessionId, HistoryOrigin, Vec<Message>), StoreError> {
    use aws_lc_rs::digest::{SHA256, digest};
    let source = path
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| name.ends_with(".json"))
        .ok_or(StoreError::Invalid("expected a legacy .json file"))?
        .to_owned();
    let io_error = |source| StoreError::Io {
        operation: "read legacy JSON",
        path: path.clone(),
        source,
    };
    let metadata = std::fs::symlink_metadata(&path).map_err(io_error)?;
    if !metadata.is_file() {
        return Err(StoreError::Invalid("expected a regular snapshot file"));
    }
    let mut bytes = Vec::new();
    std::fs::File::open(&path)
        .map_err(io_error)?
        .take(MAX_SNAPSHOT_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(io_error)?;
    if bytes.len() as u64 > MAX_SNAPSHOT_BYTES {
        return Err(StoreError::Invalid("legacy snapshot exceeds 16 MiB"));
    }
    let snapshot: Snapshot = serde_json::from_slice(&bytes)
        .map_err(|_| StoreError::Invalid("invalid legacy JSON snapshot"))?;
    if snapshot.version != 1 {
        return Err(StoreError::Invalid("unsupported legacy JSON version"));
    }
    let fingerprint = digest(&SHA256, &bytes);
    // A deterministic UUIDv8 lets atomic create-new detect concurrent imports
    // across processes without a separate catalog or race-prone preflight scan.
    let mut identity = [0u8; 16];
    identity.copy_from_slice(&fingerprint.as_ref()[..16]);
    identity[6] = (identity[6] & 15) | 0x80;
    identity[8] = (identity[8] & 63) | 0x80;
    let id = uuid::Uuid::from_bytes(identity)
        .to_string()
        .parse()
        .map_err(|_| StoreError::Invalid("invalid import identity"))?;
    let sha256 =
        fingerprint
            .as_ref()
            .iter()
            .fold(String::with_capacity(64), |mut encoded, byte| {
                // Emit two lowercase digits per byte, including leading zeroes.
                const HEX: &[u8; 16] = b"0123456789abcdef";
                encoded.push(HEX[usize::from(byte >> 4)] as char);
                encoded.push(HEX[usize::from(byte & 15)] as char);
                encoded
            });
    let origin = HistoryOrigin::LegacyJson {
        source,
        saved_at: snapshot.saved_at,
        sha256,
        history_complete: false,
    };
    Ok((id, origin, snapshot.messages))
}

/// Import one v1 JSON snapshot into a new session. Returns the active writer.
/// Close it or pass it to an agent. Cancellation after creation may leave a
/// complete session discoverable under the same content-derived UUID.
///
/// # Errors
/// Invalid input, broken tool pairs and unsupported versions fail before
/// creation. Identical input returns [StoreError::Exists] with the original
/// ID. An active writer may instead report [StoreError::Busy].
pub async fn import_legacy_json<S: SessionStore>(
    store: Arc<S>,
    path: impl AsRef<Path>,
) -> Result<Session, StoreError> {
    let path = path.as_ref().to_owned();
    let (id, origin, messages) = tokio::task::spawn_blocking(move || read_snapshot(path))
        .await
        .map_err(|error| StoreError::Transient(Box::new(error)))??;
    Session::seeded(store, id, messages, origin).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Agent, DeepSeekClient, Role, jsonl::JsonlStore, memory::ContextOperation,
        persistence::load_trajectory, provider::ToolCall,
    };
    use std::fs;

    /// Original v1 envelope includes an assistant/tool pair and non-ASCII text.
    const LEGACY: &str = r#"{"version":1,"saved_at":"2026-01-02T00:00:00Z","messages":[
        {"role":"user","content":"读取文件"},
        {"role":"assistant","content":"","tool_calls":[{"id":"first","type":"function","function":{"name":"read","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"first","content":"original"}
    ]}"#;

    /// Creation is atomic even when two imports race from different names.
    #[tokio::test]
    async fn identical_snapshots_share_one_import_and_preserve_source()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = tempfile::tempdir()?;
        let source = root.path().join("first.json");
        let copy = root.path().join("copy.json");
        fs::write(&source, LEGACY)?;
        fs::write(&copy, LEGACY)?;
        let directory = root.path().join("sessions");
        let store = Arc::new(JsonlStore::new(&directory));
        let results = tokio::join!(
            import_legacy_json(store.clone(), &source),
            import_legacy_json(store.clone(), &copy)
        );
        let (session, duplicate) = match results {
            (Ok(session), Err(error)) | (Err(error), Ok(session)) => (session, error),
            _ => return Err("expected one successful import".into()),
        };
        let id = session.id();
        assert!(matches!(duplicate,StoreError::Exists(ref present) if present==&id));
        let expected = session.memory().to_context_vec();
        assert_eq!(expected.len(), 3);
        session.close().await?;
        let cold = Arc::new(JsonlStore::new(directory.clone()));
        let metadata = cold.metadata(id.clone()).await?;
        let HistoryOrigin::LegacyJson {
            source: name,
            saved_at,
            sha256,
            history_complete,
        } = metadata.origin
        else {
            return Err("missing provenance".into());
        };
        assert!(!history_complete);
        assert_eq!(saved_at, "2026-01-02T00:00:00Z");
        assert!(matches!(name.as_str(), "first.json" | "copy.json"));
        assert_eq!(
            sha256,
            "70bdc5b54134336bb83c339936bc1abf6fad459bf3a4aedbf5330b368af19e4f"
        );
        assert_eq!(
            load_trajectory(cold.as_ref(), id.clone())
                .await?
                .events()
                .count(),
            0
        );
        for _ in 0..2 {
            let restored = Session::open(cold.clone(), id.clone()).await?;
            assert_eq!(restored.memory().messages(), expected);
            restored.close().await?;
        }
        assert_eq!(fs::read_to_string(source)?, LEGACY);
        assert_eq!(fs::read_to_string(copy)?, LEGACY);
        assert_eq!(fs::read_dir(directory)?.count(), 1);
        Ok(())
    }

    /// Unknown schemas, malformed data, orphaned tool results and Markdown
    /// must all fail before a writer is acquired.
    #[tokio::test]
    async fn rejected_snapshots_leave_no_destination() -> Result<(), Box<dyn std::error::Error>> {
        let root = tempfile::tempdir()?;
        let directory = root.path().join("sessions");
        let store = Arc::new(JsonlStore::new(&directory));
        for (file, body) in [
            ("old.md", LEGACY.to_string()),
            ("old.json", "{".into()),
            ("old.json", LEGACY.replace("version\":1", "version\":2")),
            (
                "old.json",
                LEGACY.replace("tool_call_id\":\"first", "tool_call_id\":\"other"),
            ),
        ] {
            let path = root.path().join(file);
            fs::write(&path, &body)?;
            assert!(matches!(
                import_legacy_json(store.clone(), &path).await,
                Err(StoreError::Invalid(_))
            ));
            assert_eq!(fs::read_to_string(path)?, body);
        }
        assert!(!directory.exists());
        Ok(())
    }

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
        let call: ToolCall = serde_json::from_value(
            serde_json::json!({"id":"call","function":{"name":"echo","arguments":"private argument"}}),
        )?;
        let (sender, _receiver) = tokio::sync::mpsc::unbounded_channel();
        agent
            .run_user_tool(call, async { Ok("private output".into()) }, &sender)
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
        assert_eq!(history.events().count(), 7);
        assert!(history.restore_memory().is_err());
        assert!(matches!(
            Session::open(store, id).await,
            Err(StoreError::Invalid(_))
        ));
        Ok(())
    }
}
