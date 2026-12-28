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

/// In-memory session store. Clone to share history within this process.
/// A new instance starts empty. No session data is written to disk.
#[derive(Clone, Default)]
pub struct InRAMStore(Arc<Mutex<SessionCatalog>>);

/// Creation order plus direct ID lookup.
#[derive(Default)]
struct SessionCatalog {
    /// Stable pagination order.
    order: Vec<SessionId>,
    /// Log and position in the discovery list.
    logs: HashMap<SessionId, (usize, Arc<Mutex<SessionLog>>)>,
}

/// One log with indexed idempotency keys and a weak exclusive lease.
struct SessionLog {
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
pub struct InRAMWriter {
    /// Shared session log.
    session_log: Arc<Mutex<SessionLog>>,
    /// Unique acquisition token.
    owner: Arc<()>,
}

/// Fail closed when a previous panic may have left indexes inconsistent.
fn lock<T>(state: &Mutex<T>) -> Result<MutexGuard<'_, T>, StoreError> {
    state
        .lock()
        .map_err(|_| StoreError::Invalid("poisoned in-memory log"))
}

impl InRAMStore {
    /// Start an empty namespace with no worker or disk resources.
    pub fn new() -> Self {
        Self::default()
    }
    /// Resolve an existing log without retaining the catalog lock.
    fn find_session_log(&self, id: SessionId) -> Result<Arc<Mutex<SessionLog>>, StoreError> {
        lock(&self.0)?
            .logs
            .get(&id)
            .map(|entry| entry.1.clone())
            .ok_or(StoreError::Missing(id))
    }
}
#[crate::async_trait]
impl SessionStore for InRAMStore {
    type Writer = InRAMWriter;
    async fn open_writer(&self, request: OpenWriterRequest) -> Result<Self::Writer, StoreError> {
        // A token is published under the same lock as the ownership check.
        let owner = Arc::new(());
        let session_log = match request {
            OpenWriterRequest::CreateNew(first) => {
                if first.expected_last_sequence() != 0 {
                    return Err(StoreError::Invalid("missing creation record"));
                }
                let id = first.session_id().clone();
                let mut catalog = lock(&self.0)?;
                if catalog.logs.contains_key(&id) {
                    return Err(StoreError::Exists(id));
                }
                let session_log = Arc::new(Mutex::new(SessionLog {
                    metadata: SessionMetadata {
                        id: id.clone(),
                        origin: HistoryOrigin::from_creation(&first),
                        title: None,
                        last_sequence: first.receipt().last,
                    },
                    index: HashMap::from([(first.receipt().batch_id, 0)]),
                    batches: vec![first],
                    owner: Arc::downgrade(&owner),
                }));
                let position = catalog.order.len();
                catalog.order.push(id.clone());
                catalog.logs.insert(id, (position, session_log.clone()));
                session_log
            }
            OpenWriterRequest::Resume(id) => {
                let session_log = self.find_session_log(id.clone())?;
                {
                    let mut state = lock(&session_log)?;
                    if state.owner.upgrade().is_some() {
                        return Err(StoreError::Busy(id));
                    }
                    state.owner = Arc::downgrade(&owner);
                }
                session_log
            }
        };
        Ok(InRAMWriter { session_log, owner })
    }
    async fn metadata(&self, id: SessionId) -> Result<SessionMetadata, StoreError> {
        let session_log = self.find_session_log(id)?;
        Ok(lock(&session_log)?.metadata.clone())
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
        let session_log = self.find_session_log(window.session_id)?;
        let state = lock(&session_log)?;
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
#[crate::async_trait]
impl SessionWriter for InRAMWriter {
    async fn append_batch(&mut self, batch: &RecordBatch) -> Result<CommitReceipt, StoreError> {
        let mut state = lock(&self.session_log)?;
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

    /// Verify exclusive ownership, consistent reads and idempotent writes.
    #[tokio::test]
    async fn in_ram_writer_meets_shared_contract() {
        crate::persistence::tests::writer_contract(&InRAMStore::new()).await;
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
        let store = Arc::new(InRAMStore::new());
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
        let store = Arc::new(InRAMStore::new());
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
        let store = Arc::new(InRAMStore::new());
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
            Session::open(Arc::new(InRAMStore::new()), first.id()).await,
            Err(StoreError::Missing(_))
        ));
        first.close().await.unwrap();
        second.close().await.unwrap();
    }
}
