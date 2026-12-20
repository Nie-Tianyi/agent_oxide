//! One Tokio task serializes commits for an explicitly opened session. The
//! application retains the store for independent reads. Closing consumes the
//! session and joins its writer. Dropping a receipt never cancels queued work.

use super::*;
use crate::{Memory, Message, events::*};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, Ordering},
};
use tokio::{
    sync::{mpsc, oneshot},
    task::JoinHandle,
};

/// A session append or flush request with its own confirmation channel.
struct SessionWriteRequest {
    /// Stable retry identity.
    id: BatchId,
    /// Empty only for a confirmation barrier.
    records: Vec<SessionRecord>,
    /// Reports the confirmed batch or a backend failure.
    reply: oneshot::Sender<Result<Option<CommitReceipt>, StoreError>>,
}

/// Shared handle to a bounded writer queue.
struct SessionWriteQueue {
    /// Requests are processed in channel order.
    sender: mpsc::Sender<SessionWriteRequest>,
    /// Last known committed position, including administration records.
    tail: Arc<AtomicU64>,
}

impl SessionWriteQueue {
    /// Submit one batch or barrier. Cancellation after enqueue cannot revoke it.
    async fn submit(
        &self,
        id: BatchId,
        records: Vec<SessionRecord>,
    ) -> Result<Option<CommitReceipt>, StoreError> {
        let (reply, confirmation) = oneshot::channel();
        self.sender
            .send(SessionWriteRequest { id, records, reply })
            .await
            .map_err(|_| StoreError::Closed)?;
        confirmation.await.map_err(|_| StoreError::Closed)?
    }
}
impl EventRecorder for SessionWriteQueue {
    fn commit(
        &self,
        batch: EventBatch,
    ) -> futures_util::future::BoxFuture<'_, Result<CommitReceipt, RecordError>> {
        Box::pin(async move {
            let records = batch
                .events()
                .iter()
                .cloned()
                .map(SessionRecord::Execution)
                .collect();
            self.submit(batch.id, records)
                .await
                .and_then(|receipt| receipt.ok_or(StoreError::Closed))
                .map_err(|source| RecordError {
                    batch_id: batch.id,
                    last_confirmed: std::num::NonZeroU64::new(self.tail.load(Ordering::Acquire))
                        .map(SequenceNumber),
                    source: Box::new(source),
                })
        })
    }
}

/// Preserve the exact request across one retry, including after acknowledgement loss.
async fn append<W: SessionWriter>(
    writer: &mut W,
    batch: &RecordBatch,
) -> Result<CommitReceipt, StoreError> {
    let receipt = match writer.append_batch(batch).await {
        Err(StoreError::Transient(_) | StoreError::Uncertain(_)) => {
            writer.append_batch(batch).await?
        }
        result => result?,
    };
    if receipt != batch.receipt() {
        return Err(StoreError::Corrupt(
            batch.session_id().clone(),
            batch.expected_last_sequence() + 1,
        ));
    }
    Ok(receipt)
}

/// Own the backend until all accepted submissions finish or a failure blocks the queue.
async fn drive_session_writer<W: SessionWriter>(
    mut writer: W,
    id: SessionId,
    tail: Arc<AtomicU64>,
    mut requests: mpsc::Receiver<SessionWriteRequest>,
    policy: BodyPolicy,
) -> Result<(), StoreError> {
    let mut failed = false;
    while let Some(request) = requests.recv().await {
        let result = if request.records.is_empty() {
            Ok(None)
        } else {
            let batch = RecordBatch::new(
                id.clone(),
                request.id,
                tail.load(Ordering::Acquire),
                policy.project(request.records),
            );
            match batch {
                Ok(batch) => append(&mut writer, &batch).await.map(Some),
                Err(error) => Err(error),
            }
        };
        if let Ok(Some(receipt)) = &result {
            tail.store(receipt.last.0.get(), Ordering::Release)
        }
        failed = result.is_err();
        if request.reply.send(result).is_err() {
            tracing::debug!(batch=%request.id,"commit waiter disconnected");
        }
        if failed {
            break;
        }
    }
    // Wake queued waiters before final backend synchronization.
    drop(requests);
    writer.close().await?;
    if failed {
        Err(StoreError::Closed)
    } else {
        Ok(())
    }
}

/// Exclusive session with a restored context and a single asynchronous writer.
///
/// ```
/// use agent_oxide::{in_ram::InRAMStore, persistence::{Session,StoreError}};
/// use std::sync::Arc;
/// # #[tokio::main(flavor="current_thread")]
/// # async fn main() -> Result<(),StoreError> {
/// let store=Arc::new(InRAMStore::new());
/// let session=Session::create(store.clone()).await?;
/// let id=session.id();
/// assert!(matches!(Session::open(store.clone(),id.clone()).await,Err(StoreError::Busy(_))));
/// session.close().await?;
/// Session::open(store,id).await?.close().await?;
/// # Ok(())
/// # }
/// ```
pub struct Session {
    /// Stable identity independent of the display title.
    id: SessionId,
    /// Restored exactly once and transferred into the builder.
    pub(crate) memory: Memory,
    /// Reserved read-only handle populated when the engine takes ownership.
    view: crate::SharedMemory,
    /// Only the engine may clone this recorder.
    write_queue: Arc<SessionWriteQueue>,
    /// Completion of final backend synchronization.
    task: JoinHandle<Result<(), StoreError>>,
    /// Reject concurrent runs and reuse after an abandoned or failed commit.
    running: AtomicBool,
}
impl Session {
    /// Create an empty context in the current Tokio runtime.
    pub async fn create<S: SessionStore>(store: Arc<S>) -> Result<Self, StoreError> {
        Self::create_with_messages(store, Vec::new()).await
    }
    /// Persist preloaded context once, including any initial system prompt.
    /// Creation errors leave no visible empty log.
    pub async fn create_with_messages<S: SessionStore>(
        store: Arc<S>,
        messages: Vec<Message>,
    ) -> Result<Self, StoreError> {
        Self::create_with_policy(store, messages, BodyPolicy::Full).await
    }

    /// Select the durable body policy before the first record. Masked archives
    /// retain metrics but cannot resume. The live agent sees unmodified bodies.
    ///
    /// # Errors
    /// Propagates validation, acquisition and confirmation failures.
    pub async fn create_with_policy<S: SessionStore>(
        store: Arc<S>,
        messages: Vec<Message>,
        policy: BodyPolicy,
    ) -> Result<Self, StoreError> {
        let id = SessionId::fresh();
        // Reject missing executors before making a new session discoverable.
        tokio::runtime::Handle::try_current()
            .map_err(|_| StoreError::Invalid("Tokio runtime required"))?;
        let initial: Arc<[_]> = messages.into_iter().map(RecordedMessage::new).collect();
        let memory = Memory::seed(id.clone(), &initial);
        let creation = match policy {
            BodyPolicy::Full => SessionRecord::SessionCreated(initial),
            BodyPolicy::Mask => SessionRecord::Seeded(HistoryOrigin::Masked, initial),
        };
        let first = RecordBatch::new(
            id.clone(),
            BatchId::fresh(),
            0,
            policy.project(vec![creation]),
        )?;
        let writer = match store
            .open_writer(OpenWriterRequest::CreateNew(first.clone()))
            .await
        {
            Ok(writer) => writer,
            Err(StoreError::Uncertain(source)) => {
                // Reacquire before verifying the original creation key and content.
                let writer = store
                    .open_writer(OpenWriterRequest::Resume(id.clone()))
                    .await
                    .map_err(|_| StoreError::Uncertain(source))?;
                let history = load_trajectory(store.as_ref(), id.clone()).await?;
                if history.batches.as_slice() != [first.clone()] {
                    return Err(StoreError::BatchConflict(first.receipt().batch_id));
                }
                writer
            }
            Err(error) => return Err(error),
        };
        Self::start(id, writer, memory, first.receipt().last, policy)
    }
    /// Acquire the writer before fixing the replay tail. Repair a complete group
    /// exactly once. Unknown tool outcomes block continuation without reexecution.
    pub async fn open<S: SessionStore>(store: Arc<S>, id: SessionId) -> Result<Self, StoreError> {
        tokio::runtime::Handle::try_current()
            .map_err(|_| StoreError::Invalid("Tokio runtime required"))?;
        let mut writer = store
            .open_writer(OpenWriterRequest::Resume(id.clone()))
            .await?;
        let history = load_trajectory(store.as_ref(), id.clone()).await?;
        if history
            .batches
            .first()
            .is_some_and(|batch| HistoryOrigin::from_creation(batch) == HistoryOrigin::Masked)
        {
            writer.close().await?;
            return Err(StoreError::Invalid("masked archives cannot be resumed"));
        }
        let mut restored = history.replay()?;
        let mut tail = history.through;
        if let Some(tool_group) = restored.tool_group {
            let missing = tool_group.missing();
            if !missing.is_empty() {
                return Err(StoreError::Pending(missing));
            }
            let marker = EngineEvent {
                session_id: id.clone(),
                run_id: tool_group.run,
                kind: EventKind::ToolGroupCommitted(tool_group.assistant.id),
            };
            let repair = RecordBatch::new(
                id.clone(),
                marker.batch_id(),
                tail.0.get(),
                vec![SessionRecord::Execution(marker)],
            )?;
            tail = append(&mut writer, &repair).await?.last;
            tool_group
                .apply(&mut restored.memory)
                .ok_or_else(|| StoreError::Corrupt(id.clone(), tail.0.get()))?;
        }
        Self::start(id, writer, restored.memory, tail, BodyPolicy::Full)
    }
    /// Move the concrete writer into a bounded serial task without exposing its type.
    fn start<W: SessionWriter>(
        id: SessionId,
        writer: W,
        memory: Memory,
        sequence: SequenceNumber,
        policy: BodyPolicy,
    ) -> Result<Self, StoreError> {
        let runtime = tokio::runtime::Handle::try_current()
            .map_err(|_| StoreError::Invalid("Tokio runtime required"))?;
        let view = crate::SharedMemory::default();
        view.claim()
            .map_err(|_| StoreError::Invalid("failed to reserve context"))?;
        let (sender, requests) = mpsc::channel(32);
        let tail = Arc::new(AtomicU64::new(sequence.0.get()));
        let task = runtime.spawn(drive_session_writer(
            writer,
            id.clone(),
            tail.clone(),
            requests,
            policy,
        ));
        Ok(Self {
            id,
            memory,
            view,
            write_queue: Arc::new(SessionWriteQueue { sender, tail }),
            task,
            running: AtomicBool::new(false),
        })
    }
    /// Return a cheap owned identity for future reopening.
    pub fn id(&self) -> SessionId {
        self.id.clone()
    }
    /// Inspect restored state before attaching the session to an agent.
    pub fn memory(&self) -> &Memory {
        &self.memory
    }
    /// Obtain a read handle for hooks assembled before engine construction.
    /// Empty until attached. Use [Self::memory] for the restored messages.
    /// Once attached, this handle follows the agent across future session
    /// switches. Previously returned owned copies keep their original contents.
    pub fn shared_memory(&self) -> crate::SharedMemory {
        self.view.clone()
    }

    /// Update metadata through the same ordered writer.
    pub async fn rename(&self, title: impl Into<String>) -> Result<(), StoreError> {
        self.write_queue
            .submit(BatchId::fresh(), vec![SessionRecord::Renamed(title.into())])
            .await?;
        Ok(())
    }
    /// Wait for all earlier submissions without appending another record.
    pub async fn flush(&self) -> Result<(), StoreError> {
        self.write_queue
            .submit(BatchId::fresh(), Vec::new())
            .await?;
        Ok(())
    }
    /// Drop the final sender and wait for every queued operation and writer close.
    pub async fn close(self) -> Result<(), StoreError> {
        drop(self.write_queue);
        self.task.await.map_err(|_| StoreError::Closed)?
    }
    /// Install the queue through the dynamic event boundary.
    pub(crate) fn recorder(&self) -> Arc<dyn EventRecorder> {
        self.write_queue.clone()
    }
    /// Reserve one top-level run. A dropped future requires explicit reopening.
    pub(crate) fn enter(&self) -> Result<(), StoreError> {
        if self.running.swap(true, Ordering::AcqRel) {
            return Err(StoreError::Busy(self.id()));
        }
        Ok(())
    }
    /// Release the reservation after a confirmed terminal event.
    pub(crate) fn leave(&self) {
        self.running.store(false, Ordering::Release)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::in_ram::{InRAMStore, InRAMWriter};

    /// Wrap a real log with a single acknowledgement failure.
    struct LostAck {
        /// Original exclusive writer.
        inner: InRAMWriter,
        /// Count attempts to confirm that exactly one retry occurs.
        attempts: usize,
    }
    impl SessionWriter for LostAck {
        async fn append_batch(&mut self, batch: &RecordBatch) -> Result<CommitReceipt, StoreError> {
            self.attempts += 1;
            let receipt = self.inner.append_batch(batch).await?;
            if self.attempts == 1 {
                return Err(StoreError::Uncertain("lost acknowledgement".into()));
            }
            Ok(receipt)
        }
        async fn close(self) -> Result<(), StoreError> {
            self.inner.close().await
        }
    }

    /// A retry must reuse identity, expected predecessor and complete contents.
    #[tokio::test]
    async fn retry_after_lost_ack_returns_original_sequence_range() {
        let store = InRAMStore::new();
        let id = SessionId::fresh();
        let first = RecordBatch::new(
            id.clone(),
            BatchId::fresh(),
            0,
            vec![SessionRecord::SessionCreated(Arc::from([]))],
        )
        .unwrap();
        let inner = store
            .open_writer(OpenWriterRequest::CreateNew(first))
            .await
            .unwrap();
        let mut writer = LostAck { inner, attempts: 0 };
        let rename = RecordBatch::new(
            id.clone(),
            BatchId::fresh(),
            1,
            vec![SessionRecord::Renamed("title".into())],
        )
        .unwrap();
        assert_eq!(
            append(&mut writer, &rename).await.unwrap(),
            rename.receipt()
        );
        assert_eq!(writer.attempts, 2);
        assert_eq!(store.metadata(id).await.unwrap().last_sequence.0.get(), 2);
        writer.close().await.unwrap();
    }

    /// Inject a permanent sequence conflict and an independent close failure.
    struct FailingWriter;
    impl SessionWriter for FailingWriter {
        async fn append_batch(&mut self, batch: &RecordBatch) -> Result<CommitReceipt, StoreError> {
            Err(StoreError::Conflict {
                expected: batch.expected_last_sequence(),
                actual: 7,
            })
        }
        async fn close(self) -> Result<(), StoreError> {
            Err(StoreError::Invalid("close failed"))
        }
    }

    /// The old writer fails at shutdown, after the replacement is already live.
    #[tokio::test]
    async fn previous_close_failure_keeps_replacement_writable()
    -> Result<(), Box<dyn std::error::Error>> {
        let memory = Memory::new();
        let previous = Session::start(
            memory.context_id().clone(),
            FailingWriter,
            memory,
            SequenceNumber(std::num::NonZeroU64::MIN),
            BodyPolicy::Full,
        )?;
        // No model requests are made during the handoff.
        let mut agent = crate::Agent::builder(crate::DeepSeekClient::new("unused"), "model")
            .session(previous)
            .build()?;
        let store = Arc::new(InRAMStore::new());
        let next = Session::create(store.clone()).await?;
        let id = next.id();
        let reader = next.shared_memory();
        assert!(matches!(
            agent.switch_session(next).await,
            Err(crate::AgentError::Session(StoreError::Invalid(
                "close failed"
            )))
        ));
        assert_eq!(agent.session_id(), &id);
        assert_eq!(reader.read()?.context_id(), &id);
        agent.rename_session("replacement").await?;
        agent.close().await?;
        assert_eq!(
            store.metadata(id).await?.title.as_deref(),
            Some("replacement")
        );
        Ok(())
    }

    /// A rejected batch stops the queue, preserves the cause and still closes the writer.
    #[tokio::test]
    async fn failed_writer_stops_accepting_new_batches_and_reports_close_error() {
        let session = Session::start(
            SessionId::fresh(),
            FailingWriter,
            Memory::new(),
            SequenceNumber(std::num::NonZeroU64::MIN),
            BodyPolicy::Full,
        )
        .unwrap();
        assert!(matches!(
            session.rename("bad").await,
            Err(StoreError::Conflict {
                expected: 1,
                actual: 7
            })
        ));
        assert!(matches!(session.flush().await, Err(StoreError::Closed)));
        assert!(matches!(
            session.close().await,
            Err(StoreError::Invalid("close failed"))
        ));
    }
}
