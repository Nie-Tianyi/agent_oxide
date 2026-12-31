//! One read-only backend per process. Directory discovery resolves metadata
//! separately so an active JSONL lease cannot hide unrelated sessions.
use agent_oxide::{
    events::SessionId,
    persistence::{
        SessionMetadata, SessionQuery, SessionStore, StoreError, Trajectory, jsonl::JsonlStore,
        load_trajectory, sqlite::SqliteStore,
    },
};
use axum::{
    Json,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde_json::{Value, json};
use std::{num::NonZeroUsize, path::PathBuf};

/// Immutable selection shared by Axum handlers.
#[derive(Clone)]
pub(super) enum Source {
    /// Directory or single-file access restricted to the selected UUID.
    Jsonl(JsonlStore, Option<SessionId>),
    /// One existing Agent Oxide database.
    Sqlite(SqliteStore),
}

/// Responses contain fixed diagnostics, never an OS path or a message body.
#[derive(Debug, thiserror::Error)]
pub(super) enum ViewerError {
    /// Backend explanation retained for the local caller.
    #[error(transparent)]
    Store(#[from] StoreError),
    /// The request did not contain a UUID.
    #[error("invalid identifier")]
    InvalidId,
    /// Hidden sessions, removed files and absent runs share the same outcome.
    #[error("session or run not found")]
    Missing,
    /// Projection or blocking worker failed.
    #[error("snapshot worker stopped")]
    Worker,
}

impl IntoResponse for ViewerError {
    /// Preserve actionable distinctions for clients without exposing internals.
    fn into_response(self) -> Response {
        let (status, body) = match self {
            Self::Store(error) => diagnostic(&error),
            Self::InvalidId => (
                StatusCode::BAD_REQUEST,
                error_body("标识符无效", "Invalid identifier."),
            ),
            Self::Missing => (
                StatusCode::NOT_FOUND,
                error_body("找不到会话或运行记录", "Session or run not found."),
            ),
            Self::Worker => (
                StatusCode::INTERNAL_SERVER_ERROR,
                error_body("无法生成会话快照", "Could not build the session snapshot."),
            ),
        };
        (status, Json(body)).into_response()
    }
}

/// Preserve the original Chinese field and include its English translation
/// so a language change does not require retrying a failed read.
fn error_body(chinese: &str, english: &str) -> Value {
    json!({"error": chinese, "error_en": english})
}

/// Explain safe recovery actions. Never stringify arbitrary driver errors.
fn diagnostic(error: &StoreError) -> (StatusCode, Value) {
    match error {
        StoreError::Busy(_) | StoreError::Transient(_) => (
            StatusCode::CONFLICT,
            error_body(
                "占用中，请在写入结束后刷新",
                "Session busy. Refresh after writing finishes.",
            ),
        ),
        StoreError::Missing(_) => (
            StatusCode::NOT_FOUND,
            error_body(
                "会话已移除，请刷新列表",
                "Session removed. Refresh the list.",
            ),
        ),
        StoreError::Corrupt(_, seq) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            error_body(
                &format!("记录 #{seq} 损坏或顺序异常"),
                &format!("Record #{seq} is corrupt or out of order."),
            ),
        ),
        StoreError::IncompleteTail(_, offset) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            error_body(
                &format!("文件尾行不完整，起始字节 {offset}"),
                &format!("Incomplete final line starting at byte {offset}."),
            ),
        ),
        StoreError::UnsupportedVersion(_, _, version) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            error_body(
                &format!("暂不支持记录版本 {version}"),
                &format!("Unsupported record version {version}."),
            ),
        ),
        StoreError::TooLarge { .. } => (
            StatusCode::UNPROCESSABLE_ENTITY,
            error_body("记录超过大小限制", "Record exceeds the size limit."),
        ),
        StoreError::Invalid(_) => (
            StatusCode::BAD_REQUEST,
            error_body(
                "会话或分页位置无效，请刷新",
                "Invalid session or page position. Refresh the list.",
            ),
        ),
        _ => (
            StatusCode::INTERNAL_SERVER_ERROR,
            error_body(
                "读取失败，请检查文件格式和访问权限",
                "Read failed. Check the file format and permissions.",
            ),
        ),
    }
}

/// Keep the cursor and IDs as strings even if the underlying backend changes.
fn summary(metadata: SessionMetadata) -> Value {
    json!({"id":metadata.id.as_str(), "title":metadata.title, "origin":metadata.origin})
}

impl Source {
    /// Directory construction is lazy so the default path need not exist yet.
    pub(super) fn directory(root: impl Into<PathBuf>) -> Self {
        Self::Jsonl(JsonlStore::open_read_only(root), None)
    }

    /// Validate explicit input before binding a port. An arbitrary SQLite
    /// filename is allowed, but the application and schema IDs must match.
    pub(super) async fn open(path: PathBuf) -> Result<Self, Box<dyn std::error::Error>> {
        let metadata = std::fs::symlink_metadata(&path)?;
        if metadata.is_dir() {
            return Ok(Self::directory(path));
        }
        if !metadata.is_file() {
            return Err("expected a regular session file or directory".into());
        }
        if path.extension().is_some_and(|ext| ext == "jsonl") {
            let stem = path
                .file_stem()
                .and_then(|name| name.to_str())
                .ok_or("expected <uuid>.jsonl")?;
            let id: SessionId = stem.parse()?;
            if stem != id.as_str() {
                return Err("expected a canonical lowercase <uuid>.jsonl filename".into());
            }
            let root = path.parent().ok_or("missing session directory")?;
            return Ok(Self::Jsonl(JsonlStore::open_read_only(root), Some(id)));
        }
        Ok(Self::Sqlite(SqliteStore::open_read_only(path).await?))
    }

    /// Return a bounded page. Only a selected history loads full message bodies.
    pub(super) async fn page(&self, after: Option<SessionId>) -> Result<Value, ViewerError> {
        let query = SessionQuery {
            after,
            limit: NonZeroUsize::new(40).unwrap_or(NonZeroUsize::MIN),
        };
        let (format, sessions, next) = match self {
            Self::Sqlite(store) => {
                let page = store.list_sessions(query).await?;
                (
                    "SQLite",
                    page.sessions.into_iter().map(summary).collect::<Vec<_>>(),
                    page.next,
                )
            }
            Self::Jsonl(store, single) => {
                let (ids, next) = if let Some(id) = single {
                    if query.after.is_some() {
                        return Err(ViewerError::InvalidId);
                    }
                    (vec![id.clone()], None)
                } else {
                    store.list_session_ids(query).await?
                };
                let mut sessions = Vec::with_capacity(ids.len());
                for id in ids {
                    sessions.push(match store.metadata(id.clone()).await {
                        Ok(metadata) => summary(metadata),
                        Err(error) => {
                            // Share both safe messages with the full-session endpoint.
                            let (_, mut item) = diagnostic(&error);
                            item["id"] = json!(id.as_str());
                            item
                        }
                    });
                }
                ("JSONL", sessions, next)
            }
        };
        Ok(json!({"format":format,"sessions":sessions,"next":next.as_ref().map(SessionId::as_str)}))
    }

    /// Enforce the single-file restriction again for direct API requests.
    pub(super) async fn load(&self, id: SessionId) -> Result<Trajectory, ViewerError> {
        match self {
            Self::Jsonl(_, Some(only)) if *only != id => Err(ViewerError::Missing),
            Self::Jsonl(store, _) => Ok(load_trajectory(store, id).await?),
            Self::Sqlite(store) => Ok(load_trajectory(store, id).await?),
        }
    }
}
