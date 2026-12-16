//! Process-local logs. The catalog owns sessions, each log owns its batch index.
//! Short synchronous critical sections contain no awaits or filesystem calls.
//! Dropping the last store and writer discards all history.

use crate::{
    events::{BatchId, CommitReceipt, SessionId},
    persistence::*,
};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, MutexGuard, Weak},
};

/// Isolated namespace. Clone to share committed history.
#[derive(Clone, Default)]
pub struct InRamStore(Arc<Mutex<Catalog>>);

/// Creation order plus direct ID lookup.
#[derive(Default)]
struct Catalog {
    /// Stable pagination order.
    order: Vec<SessionId>,
    /// Log and position in the discovery list.
    logs: HashMap<SessionId, (usize, Arc<Mutex<Log>>)>,
}

/// One log with indexed idempotency keys and a weak exclusive lease.
struct Log {
    /// Latest metadata, updated under the batch lock.
    metadata: SessionMetadata,
    /// Ascending contiguous batches.
    batches: Vec<RecordBatch>,
    /// Original batch position by idempotency key.
    index: HashMap<BatchId, usize>,
    /// A live strong reference indicates a busy writer.
    owner: Weak<()>,
}

/// Exclusive writer. Dropping the ownership token also releases an abandoned lease.
pub struct InRamWriter {
    /// Shared session log.
    log: Arc<Mutex<Log>>,
    /// Unique acquisition token.
    owner: Arc<()>,
}

/// Fail closed when a previous panic may have left indexes inconsistent.
fn lock<T>(state: &Mutex<T>) -> Result<MutexGuard<'_, T>, StoreError> {
    state
        .lock()
        .map_err(|_| StoreError::Invalid("poisoned in-memory log"))
}

impl InRamStore {
    /// Start an empty namespace with no worker or disk resources.
    pub fn new() -> Self {
        Self::default()
    }
    /// Resolve an existing log without retaining the catalog lock.
    fn find(&self, id: SessionId) -> Result<Arc<Mutex<Log>>, StoreError> {
        lock(&self.0)?
            .logs
            .get(&id)
            .map(|entry| entry.1.clone())
            .ok_or(StoreError::Missing(id))
    }
}
impl SessionStore for InRamStore {
    type Writer = InRamWriter;
    async fn open_writer(&self, request: OpenWriterRequest) -> Result<Self::Writer, StoreError> {
        // A token is published under the same lock as the ownership check.
        let owner = Arc::new(());
        let log = match request {
            OpenWriterRequest::CreateNew(first) => {
                if first.expected_last_sequence() != 0 {
                    return Err(StoreError::Invalid("missing creation record"));
                }
                let id = first.session_id().clone();
                let mut catalog = lock(&self.0)?;
                if catalog.logs.contains_key(&id) {
                    return Err(StoreError::Exists(id));
                }
                let log = Arc::new(Mutex::new(Log {
                    metadata: SessionMetadata {
                        id: id.clone(),
                        title: None,
                        last_sequence: first.receipt().last,
                    },
                    index: HashMap::from([(first.receipt().batch_id, 0)]),
                    batches: vec![first],
                    owner: Arc::downgrade(&owner),
                }));
                let position = catalog.order.len();
                catalog.order.push(id.clone());
                catalog.logs.insert(id, (position, log.clone()));
                log
            }
            OpenWriterRequest::Resume(id) => {
                let log = self.find(id.clone())?;
                {
                    let mut state = lock(&log)?;
                    if state.owner.upgrade().is_some() {
                        return Err(StoreError::Busy(id));
                    }
                    state.owner = Arc::downgrade(&owner);
                }
                log
            }
        };
        Ok(InRamWriter { log, owner })
    }
    async fn metadata(&self, id: SessionId) -> Result<SessionMetadata, StoreError> {
        let log = self.find(id)?;
        Ok(lock(&log)?.metadata.clone())
    }
    async fn list_sessions(&self, query: SessionQuery) -> Result<SessionPage, StoreError> {
        let catalog = lock(&self.0)?;
        let start = match query.after {
            None => 0,
            Some(id) => {
                catalog
                    .logs
                    .get(&id)
                    .ok_or(StoreError::Invalid("unknown session cursor"))?
                    .0
                    + 1
            }
        };
        let end = start
            .saturating_add(query.limit.get())
            .min(catalog.order.len());
        let mut sessions = Vec::with_capacity(end - start);
        for id in &catalog.order[start..end] {
            sessions.push(lock(&catalog.logs[id].1)?.metadata.clone());
        }
        let next = (end < catalog.order.len()).then(|| catalog.order[end - 1].clone());
        Ok(SessionPage { sessions, next })
    }
    async fn read_page(&self, window: ReadWindow) -> Result<RecordPage, StoreError> {
        let log = self.find(window.session_id)?;
        let state = lock(&log)?;
        // Binary search avoids rescanning history on each page.
        let boundary = |sequence: u64| {
            if sequence == 0 {
                return Ok(0);
            }
            state
                .batches
                .binary_search_by_key(&sequence, |batch| batch.receipt().last.0.get())
                .map(|position| position + 1)
                .map_err(|_| StoreError::Invalid("cursor splits a batch or exceeds tail"))
        };
        let start = boundary(window.after_exclusive)?;
        let end = boundary(window.through_inclusive.0.get())?
            .min(start.saturating_add(window.max_batches.get()));
        let page = state
            .batches
            .get(start..end)
            .ok_or(StoreError::Invalid("reversed read window"))?;
        Ok(RecordPage {
            batches: page.to_vec(),
        })
    }
}
impl SessionWriter for InRamWriter {
    async fn append_batch(&mut self, batch: &RecordBatch) -> Result<CommitReceipt, StoreError> {
        let mut state = lock(&self.log)?;
        if !state.owner.ptr_eq(&Arc::downgrade(&self.owner))
            || &state.metadata.id != batch.session_id()
        {
            return Err(StoreError::Invalid("wrong writer"));
        }
        let receipt = batch.receipt();
        // Exact retries succeed even after later appends have advanced the tail.
        if let Some(position) = state.index.get(&receipt.batch_id) {
            return if state.batches[*position] == *batch {
                Ok(receipt)
            } else {
                Err(StoreError::BatchConflict(receipt.batch_id))
            };
        }
        let actual = state.metadata.last_sequence.0.get();
        if actual != batch.expected_last_sequence() {
            return Err(StoreError::Conflict {
                expected: batch.expected_last_sequence(),
                actual,
            });
        }
        for record in batch.records() {
            if let SessionRecord::Renamed(title) = record {
                state.metadata.title = Some(title.clone())
            }
        }
        let position = state.batches.len();
        state.batches.push(batch.clone());
        state.index.insert(receipt.batch_id, position);
        state.metadata.last_sequence = receipt.last;
        Ok(receipt)
    }
    async fn close(self) -> Result<(), StoreError> {
        drop(self);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::*;
    use std::num::NonZeroUsize;

    /// Create the same initial frame that Session::create uses.
    fn creation(id: &SessionId) -> RecordBatch {
        RecordBatch::new(
            id.clone(),
            BatchId::fresh(),
            0,
            vec![SessionRecord::SessionCreated(Arc::from([]))],
        )
        .unwrap()
    }

    /// This suite accepts any store so the JSONL backend can reuse the protocol checks.
    async fn writer_contract<S: SessionStore>(store: &S) {
        // The creating request atomically claims ownership and position one.
        let id = SessionId::fresh();
        let first = creation(&id);
        let mut writer = store
            .open_writer(OpenWriterRequest::CreateNew(first.clone()))
            .await
            .unwrap();
        assert!(matches!(
            store
                .open_writer(OpenWriterRequest::CreateNew(first.clone()))
                .await,
            Err(StoreError::Exists(_))
        ));
        assert!(matches!(
            store
                .open_writer(OpenWriterRequest::Resume(id.clone()))
                .await,
            Err(StoreError::Busy(_))
        ));
        assert_eq!(writer.append_batch(&first).await.unwrap(), first.receipt());
        assert!(
            writer
                .append_batch(&creation(&SessionId::fresh()))
                .await
                .is_err()
        );
        // A two-record batch cannot be split by a reader cursor.
        let key = BatchId::fresh();
        let rename = |title: &str| SessionRecord::Renamed(title.into());
        let batch =
            RecordBatch::new(id.clone(), key, 1, vec![rename("first"), rename("second")]).unwrap();
        let receipt = writer.append_batch(&batch).await.unwrap();
        assert_eq!((receipt.first.0.get(), receipt.last.0.get()), (2, 3));
        let metadata = store.metadata(id.clone()).await.unwrap();
        assert_eq!(metadata.title.as_deref(), Some("second"));
        let mut window = ReadWindow {
            session_id: id.clone(),
            after_exclusive: 0,
            through_inclusive: metadata.last_sequence,
            max_batches: NonZeroUsize::MIN,
        };
        let page = store.read_page(window.clone()).await.unwrap();
        assert_eq!(page.batches, [first]);
        let later =
            RecordBatch::new(id.clone(), BatchId::fresh(), 3, vec![rename("later")]).unwrap();
        writer.append_batch(&later).await.unwrap();
        window.after_exclusive = 2;
        assert!(store.read_page(window.clone()).await.is_err());
        window.after_exclusive = 1;
        assert_eq!(
            store.read_page(window.clone()).await.unwrap().batches,
            std::slice::from_ref(&batch)
        );
        window.after_exclusive = 3;
        assert!(store.read_page(window).await.unwrap().batches.is_empty());
        // Retry after later writes and after reacquisition returns the original range.
        writer.close().await.unwrap();
        let mut resumed = store
            .open_writer(OpenWriterRequest::Resume(id.clone()))
            .await
            .unwrap();
        assert_eq!(resumed.append_batch(&batch).await.unwrap(), receipt);
        let changed = RecordBatch::new(id.clone(), key, 1, vec![rename("changed")]).unwrap();
        assert!(matches!(
            resumed.append_batch(&changed).await,
            Err(StoreError::BatchConflict(_))
        ));
        let stale =
            RecordBatch::new(id.clone(), BatchId::fresh(), 1, vec![rename("stale")]).unwrap();
        assert!(matches!(
            resumed.append_batch(&stale).await,
            Err(StoreError::Conflict {
                expected: 1,
                actual: 4
            })
        ));
        assert_eq!(
            store.metadata(id).await.unwrap().title.as_deref(),
            Some("later")
        );
        resumed.close().await.unwrap();
    }

    /// Verify exclusive ownership, consistent reads and idempotent writes.
    #[tokio::test]
    async fn in_ram_writer_meets_shared_contract() {
        writer_contract(&InRamStore::new()).await;
    }

    /// No invalid batch can reach a backend.
    #[test]
    fn empty_overflow_and_foreign_events_are_rejected() {
        let id = SessionId::fresh();
        assert!(RecordBatch::new(id.clone(), BatchId::fresh(), 1, vec![]).is_err());
        assert!(
            RecordBatch::new(
                id.clone(),
                BatchId::fresh(),
                u64::MAX,
                vec![SessionRecord::Renamed("overflow".into())]
            )
            .is_err()
        );
        let event = EngineEvent {
            session_id: SessionId::fresh(),
            run_id: RunId::fresh(),
            kind: EventKind::RunStarted,
        };
        assert!(
            RecordBatch::new(
                id,
                BatchId::fresh(),
                1,
                vec![SessionRecord::Execution(event)]
            )
            .is_err()
        );
    }

    /// Pagination must reach the same tail after crossing the replay page size.
    #[tokio::test]
    async fn replay_crosses_multiple_pages_without_gaps() {
        let store = Arc::new(InRamStore::new());
        let session = Session::create(store.clone()).await.unwrap();
        let id = session.id();
        for index in 0..260 {
            session.rename(index.to_string()).await.unwrap();
        }
        session.close().await.unwrap();
        let history = load_trajectory(store.as_ref(), id.clone()).await.unwrap();
        assert_eq!(history.through.0.get(), 261);
        assert_eq!(history.batches.len(), 261);
        assert!(history.restore_memory().unwrap().is_empty());
        assert_eq!(
            store.metadata(id).await.unwrap().title.as_deref(),
            Some("259")
        );
    }

    /// Invalid preloaded history must not make a session visible.
    #[tokio::test]
    async fn orphan_tool_result_fails_before_creation() {
        let store = Arc::new(InRamStore::new());
        let result = Session::create_with_messages(
            store.clone(),
            vec![crate::Message::tool_result("missing", "output")],
        )
        .await;
        assert!(matches!(result, Err(StoreError::Invalid(_))));
        assert!(
            store
                .list_sessions(SessionQuery {
                    after: None,
                    limit: NonZeroUsize::MIN
                })
                .await
                .unwrap()
                .sessions
                .is_empty()
        );
    }

    /// A stalled session does not hold the namespace hostage or change another title.
    #[tokio::test]
    async fn independent_sessions_share_discovery_but_not_history() {
        let store = Arc::new(InRamStore::new());
        let first = Session::create(store.clone()).await.unwrap();
        let second = Session::create(store.clone()).await.unwrap();
        first.rename("one").await.unwrap();
        first.flush().await.unwrap();
        let page = store
            .list_sessions(SessionQuery {
                after: None,
                limit: NonZeroUsize::MIN,
            })
            .await
            .unwrap();
        assert_eq!(page.sessions[0].id, first.id());
        assert_eq!(page.sessions[0].last_sequence.0.get(), 2);
        let next = store
            .list_sessions(SessionQuery {
                after: page.next,
                limit: NonZeroUsize::MIN,
            })
            .await
            .unwrap();
        assert_eq!(next.sessions[0].id, second.id());
        assert!(next.sessions[0].title.is_none());
        assert!(next.next.is_none());
        assert!(matches!(
            Session::open(Arc::new(InRamStore::new()), first.id()).await,
            Err(StoreError::Missing(_))
        ));
        first.close().await.unwrap();
        second.close().await.unwrap();
    }
}
