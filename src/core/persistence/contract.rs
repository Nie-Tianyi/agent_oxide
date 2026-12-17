//! Backend-neutral session protocol. Readers use immutable batch windows.
//! A writer owns one session until close or drop. Backends must atomically
//! publish complete batches and check identity before optimistic sequence checks.

use crate::events::{
    BatchId, CommitReceipt, EngineEvent, RecordedMessage, SequenceNumber, SessionId,
};
use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
};

/// Logical record version. Physical codecs belong to their respective stores.
pub const SCHEMA_VERSION: u32 = 1;

/// A storage failure. Only transient and uncertain writes permit an exact retry.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    /// No such session.
    #[error("session {0:?} not found")]
    Missing(SessionId),
    /// Creation cannot replace an existing log.
    #[error("session {0:?} already exists")]
    Exists(SessionId),
    /// Exclusive access is held elsewhere.
    #[error("session {0:?} is busy")]
    Busy(SessionId),
    /// Attempted to append a different batch under an existing key.
    #[error("conflicting batch {0}")]
    BatchConflict(BatchId),
    /// Tail changed since the caller prepared the batch.
    #[error("expected sequence {expected}, found {actual}")]
    Conflict {
        /// Submitted predecessor.
        expected: u64,
        /// Committed predecessor.
        actual: u64,
    },
    /// Invalid input, writer identity, range or cursor.
    #[error("invalid session operation: {0}")]
    Invalid(&'static str),
    /// A complete batch exceeded the configured frame budget.
    #[error("batch exceeds {limit} bytes for {session:?}")]
    TooLarge {
        /// Target session.
        session: SessionId,
        /// Maximum encoded frame size including the line terminator.
        limit: usize,
    },
    /// An incomplete final frame requires exclusive recovery.
    #[error("incomplete tail in {0:?} at byte {1}")]
    IncompleteTail(SessionId, u64),
    /// The on-disk schema is newer or unsupported.
    #[error("unsupported schema {2} in {0:?} at sequence {1}")]
    UnsupportedVersion(SessionId, u64, u32),
    /// Filesystem operation and path, without any serialized message bodies.
    #[error("{operation} failed for {path:?}: {source}")]
    Io {
        /// Operation being attempted.
        operation: &'static str,
        /// Affected path.
        path: std::path::PathBuf,
        /// Operating system error.
        #[source]
        source: std::io::Error,
    },
    /// Database operation failed before confirmation.
    #[error("{operation} failed for {path:?} (session {session:?}): {source}")]
    Database {
        /// Failed worker operation.
        operation: &'static str,
        /// Database file.
        path: std::path::PathBuf,
        /// Target when operating on one session.
        session: Option<SessionId>,
        /// Driver or encoding failure.
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// A gap or impossible transition prevented replay.
    #[error("invalid history in {0:?} at sequence {1}")]
    Corrupt(SessionId, u64),
    /// All results arrived, but publishing the group requires exclusive recovery.
    #[error("open the session to confirm its complete tool group")]
    RepairRequired,
    /// A tool group is missing results and cannot be safely continued.
    #[error("unresolved tool calls: {0:?}")]
    Pending(Vec<super::PendingCall>),
    /// Underlying writer explicitly rejected a transient operation.
    #[error("temporary storage failure")]
    Transient(#[source] Box<dyn std::error::Error + Send + Sync>),
    /// Confirmation was lost. Reuse the original batch and sequence.
    #[error("uncertain storage outcome")]
    Uncertain(#[source] Box<dyn std::error::Error + Send + Sync>),
    /// Writer stopped or the session requires reopening.
    #[error("session writer unavailable, reopen the session")]
    Closed,
}

/// Durable logical facts. Management operations have no synthetic run ID.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SessionRecord {
    /// Initial ordered context, created atomically with the session.
    SessionCreated(Arc<[RecordedMessage]>),
    /// Non-native creation with provenance in the same atomic batch.
    Seeded(super::HistoryOrigin, Arc<[RecordedMessage]>),
    /// Update only the display title.
    Renamed(String),
    /// A fact emitted by the engine.
    Execution(EngineEvent),
}

/// Validated, immutable request retained across acknowledgement retries.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecordBatch {
    /// Target namespace.
    session_id: SessionId,
    /// Idempotency key and inclusive sequence range.
    receipt: CommitReceipt,
    /// Complete nonempty payload.
    records: Arc<[SessionRecord]>,
}
impl RecordBatch {
    /// Validate a batch against its predecessor. Zero denotes an empty log.
    ///
    /// # Errors
    /// Reject empty, overflowing, cross-session or misplaced creation records.
    pub fn new(
        session_id: SessionId,
        batch_id: BatchId,
        expected_last_sequence: u64,
        records: Vec<SessionRecord>,
    ) -> Result<Self, StoreError> {
        let invalid = StoreError::Invalid("invalid batch or sequence range");
        if records.is_empty() || records.iter().enumerate().any(|(index, record)| {
            matches!(record, SessionRecord::SessionCreated(_) | SessionRecord::Seeded(..))
                != (index == 0 && expected_last_sequence == 0)
                || matches!(record, SessionRecord::Execution(event) if event.session_id != session_id)
        }) || (expected_last_sequence == 0 && records.len() != 1)
        {
            return Err(invalid);
        }
        if matches!(
            records[0],
            SessionRecord::Seeded(
                super::HistoryOrigin::Native
                    | super::HistoryOrigin::LegacyJson {
                        history_complete: true,
                        ..
                    },
                _
            )
        ) {
            return Err(invalid);
        }
        if let SessionRecord::SessionCreated(messages) | SessionRecord::Seeded(_, messages) =
            &records[0]
        {
            validate_initial(messages)?;
        }
        // Both endpoints must be nonzero and representable.
        let position = |offset| {
            expected_last_sequence
                .checked_add(offset)
                .and_then(NonZeroU64::new)
                .map(SequenceNumber)
                .ok_or(StoreError::Invalid("sequence overflow"))
        };
        let receipt = CommitReceipt {
            batch_id,
            first: position(1)?,
            last: position(records.len() as u64)?,
        };
        Ok(Self {
            session_id,
            receipt,
            records: records.into(),
        })
    }
    /// Session bound to the writer.
    pub fn session_id(&self) -> &SessionId {
        &self.session_id
    }
    /// Expected predecessor, zero only at creation.
    pub fn expected_last_sequence(&self) -> u64 {
        self.receipt.first.0.get() - 1
    }
    /// Return this receipt only after the full batch becomes visible.
    pub fn receipt(&self) -> CommitReceipt {
        self.receipt
    }
    /// Borrow all facts in order.
    pub fn records(&self) -> &[SessionRecord] {
        &self.records
    }
    /// Current logical encoding.
    pub fn schema_version(&self) -> u32 {
        SCHEMA_VERSION
    }
}

/// Reject preloaded contexts that could submit an orphan result or an
/// incomplete assistant request. Adjacent groups may reuse provider call IDs.
fn validate_initial(messages: &[RecordedMessage]) -> Result<(), StoreError> {
    let mut ids = std::collections::HashSet::new();
    if messages.iter().any(|msg| !ids.insert(msg.id)) {
        return Err(StoreError::Invalid("duplicate initial identity"));
    }
    crate::memory::validate_pairs(messages.iter().map(|msg| msg.body.as_ref()))
        .map_err(|_| StoreError::Invalid("invalid initial message identities or tool pairing"))
}

/// Creation and resumption both require exclusive append rights.
#[derive(Clone, Debug)]
pub enum OpenWriterRequest {
    /// The unique first batch, including the initial context.
    CreateNew(RecordBatch),
    /// Acquire an existing log without modifying it.
    Resume(SessionId),
}

/// Read-only identity and current committed tail.
#[derive(Clone, Debug)]
pub struct SessionMetadata {
    /// Stable across title changes.
    pub id: SessionId,
    /// Optional application-assigned label.
    pub title: Option<String>,
    /// Import provenance and body fidelity, fixed at creation.
    pub origin: super::HistoryOrigin,
    /// Inclusive tail of the last complete batch.
    pub last_sequence: SequenceNumber,
}
/// Creation-order pagination over session metadata.
pub struct SessionQuery {
    /// Resume after this existing ID or start at the first session.
    pub after: Option<SessionId>,
    /// Maximum number of entries.
    pub limit: NonZeroUsize,
}
/// Bounded discovery result.
pub struct SessionPage {
    /// Entries in creation order.
    pub sessions: Vec<SessionMetadata>,
    /// Last returned ID if more sessions exist.
    pub next: Option<SessionId>,
}
/// Stable replay interval. Both endpoints must lie between batches.
#[derive(Clone, Debug)]
pub struct ReadWindow {
    /// Log being read.
    pub session_id: SessionId,
    /// Last delivered position or zero for the beginning.
    pub after_exclusive: u64,
    /// Tail captured before the first read.
    pub through_inclusive: SequenceNumber,
    /// Upper bound on complete batches per page.
    pub max_batches: NonZeroUsize,
}
/// Ordered complete batches. Advance the cursor to the final receipt's last sequence.
pub struct RecordPage {
    /// Clones share immutable record payloads.
    pub batches: Vec<RecordBatch>,
}

/// Shared discovery and read interface. Implementations never invoke tools or models.
pub trait SessionStore: Send + Sync + 'static {
    /// Backend-specific exclusive lease.
    type Writer: SessionWriter;
    /// Atomically create or acquire. Reject missing, duplicate or busy sessions.
    fn open_writer(
        &self,
        request: OpenWriterRequest,
    ) -> impl Future<Output = Result<Self::Writer, StoreError>> + Send;
    /// Return a consistent title and tail or a missing-session error.
    fn metadata(
        &self,
        session_id: SessionId,
    ) -> impl Future<Output = Result<SessionMetadata, StoreError>> + Send;
    /// Read a bounded page or reject an unknown cursor.
    fn list_sessions(
        &self,
        query: SessionQuery,
    ) -> impl Future<Output = Result<SessionPage, StoreError>> + Send;
    /// Read complete batches or reject invalid boundaries and gaps.
    fn read_page(
        &self,
        window: ReadWindow,
    ) -> impl Future<Output = Result<RecordPage, StoreError>> + Send;
}
/// Exclusive lease owned by a single serial writer task.
pub trait SessionWriter: Send + 'static {
    /// Return the original receipt on an exact retry. Never renumber stale batches.
    fn append_batch(
        &mut self,
        batch: &RecordBatch,
    ) -> impl Future<Output = Result<CommitReceipt, StoreError>> + Send;
    /// Synchronize and release the lease, propagating backend errors.
    fn close(self) -> impl Future<Output = Result<(), StoreError>> + Send;
}
