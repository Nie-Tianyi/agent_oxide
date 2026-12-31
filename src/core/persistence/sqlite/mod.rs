//! SQLite session storage. One bounded queue feeds a dedicated thread per open
//! database. Clone the store to share that thread. Dropping a caller cannot
//! cancel queued work. The thread exits after the last sender and queued job.
//!
//! Use a local file with a single canonical name and preserve its adjacent
//! `.locks` directory while in use. Closing a writer waits for queued appends
//! and releases its session lock. Dropping the writer leaves the lock with
//! any outstanding appends until the last one finishes.
//!
//! ```no_run
//! use agent_oxide::persistence::{Session, sqlite::SqliteStore};
//! use std::sync::Arc;
//! # async fn example() -> Result<(), Box<dyn std::error::Error>> {
//! let store = Arc::new(SqliteStore::open("sessions.db").await?);
//! let session = Session::create(store.clone()).await?;
//! let id = session.id();
//! session.close().await?;
//! let restored = Session::open(store, id).await?;
//! restored.close().await?;
//! # Ok(()) }
//! ```

mod database;
#[cfg(test)]
pub(crate) mod tests;

use crate::{events::*, persistence::*};
use database::{Database, DbResult, SessionLease};
use std::{path::Path, sync::Arc};
use tokio::sync::{mpsc, oneshot};

/// Synchronous database access never escapes the worker.
type DatabaseJob = Box<dyn FnOnce(&mut Database) + Send>;

/// Shared queue for one file connection.
#[derive(Clone)]
pub struct SqliteStore {
    /// Dropping the last sender lets the worker drain and exit.
    job_sender: mpsc::Sender<DatabaseJob>,
    /// Reject leases before any attempt to create adjacent lock files.
    read_only: bool,
}

impl SqliteStore {
    /// Open or initialize a file and wait for schema validation.
    ///
    /// # Errors
    /// Reports worker startup, filesystem, schema and locking failures.
    pub async fn open(path: impl AsRef<Path>) -> Result<Self, StoreError> {
        Self::start(path.as_ref(), false).await
    }

    /// Inspect an existing Agent Oxide database using SQLite's read-only mode.
    /// This validates the schema without initialization or journal changes.
    /// SQLite may need access to adjacent WAL and shared-memory files. All
    /// writer requests fail without acquiring a session lease.
    ///
    /// # Errors
    /// Reports missing files, worker startup, schema and SQLite access failures.
    pub async fn open_read_only(path: impl AsRef<Path>) -> Result<Self, StoreError> {
        Self::start(path.as_ref(), true).await
    }

    /// Start one worker for either access mode. Dropping the awaiting caller
    /// closes the queue and lets the worker release its connection.
    async fn start(path: &Path, read_only: bool) -> Result<Self, StoreError> {
        let path = path.to_owned();
        let target = path.clone();
        // Bound outstanding closures independently of session recorder queues.
        let (job_sender, mut job_receiver) = mpsc::channel::<DatabaseJob>(32);
        let (ready, started) = oneshot::channel();
        std::thread::Builder::new()
            .name("oxide-sqlite".into())
            .spawn(move || {
                let mut database = match Database::open(&target, read_only) {
                    Ok(database) => database,
                    Err(error) => {
                        let _ = ready.send(Err(error.context("open", &target, None)));
                        return;
                    }
                };
                if ready.send(Ok(())).is_err() {
                    return;
                }
                while let Some(job) = job_receiver.blocking_recv() {
                    job(&mut database);
                    if database.retired {
                        break;
                    }
                }
            })
            .map_err(|source| StoreError::Io {
                operation: "start SQLite worker",
                path,
                source,
            })?;
        started.await.map_err(|_| StoreError::Closed)??;
        Ok(Self {
            job_sender,
            read_only,
        })
    }

    /// Transfer owned arguments and return the result without blocking Tokio.
    async fn call<T: Send + 'static>(
        &self,
        operation: &'static str,
        id: Option<SessionId>,
        work: impl FnOnce(&mut Database) -> DbResult<T> + Send + 'static,
    ) -> Result<T, StoreError> {
        let (reply, result) = oneshot::channel();
        self.job_sender
            .send(Box::new(move |db| {
                let outcome = work(db).map_err(|error| error.context(operation, &db.path, id));
                // Cancellation discards only the response, including any unused lease.
                let _ = reply.send(outcome);
            }))
            .await
            .map_err(|_| StoreError::Closed)?;
        result.await.map_err(|_| StoreError::Closed)?
    }
}

/// Exclusive per-session writer. Other sessions can commit between batches.
pub struct SqliteWriter {
    /// Connection owner.
    store: SqliteStore,
    /// Reject cross-session submissions.
    id: SessionId,
    /// Queued writes retain the lock even if their waiter disappears.
    lease: Arc<SessionLease>,
}

#[crate::async_trait]
impl SessionStore for SqliteStore {
    type Writer = SqliteWriter;
    async fn open_writer(&self, request: OpenWriterRequest) -> Result<Self::Writer, StoreError> {
        if self.read_only {
            return Err(StoreError::Invalid("read-only SQLite store"));
        }
        let id = match &request {
            OpenWriterRequest::CreateNew(first) => first.session_id(),
            OpenWriterRequest::Resume(id) => id,
        }
        .clone();
        let lease = self
            .call("open writer", Some(id.clone()), move |db| {
                db.acquire(request)
            })
            .await?;
        Ok(SqliteWriter {
            store: self.clone(),
            id,
            lease: Arc::new(lease),
        })
    }
    async fn metadata(&self, id: SessionId) -> Result<SessionMetadata, StoreError> {
        self.call("read metadata", Some(id.clone()), move |db| {
            db.metadata(&id)
        })
        .await
    }
    async fn list_sessions(&self, query: SessionQuery) -> Result<SessionPage, StoreError> {
        self.call("list sessions", None, move |db| db.list(query))
            .await
    }
    async fn read_page(&self, window: ReadWindow) -> Result<RecordPage, StoreError> {
        self.call("read page", Some(window.session_id.clone()), move |db| {
            db.page(window)
        })
        .await
    }
}

#[crate::async_trait]
impl SessionWriter for SqliteWriter {
    async fn append_batch(&mut self, batch: &RecordBatch) -> Result<CommitReceipt, StoreError> {
        if batch.session_id() != &self.id {
            return Err(StoreError::Invalid("wrong session"));
        }
        let batch = batch.clone();
        let lease = self.lease.clone();
        self.store
            .call("append batch", Some(self.id.clone()), move |db| {
                let _lease = lease;
                db.append(&batch, false)
            })
            .await
    }
    /// Queue release after every accepted append, including cancelled waiters.
    /// Return any unlock failure before acknowledging close to the caller.
    async fn close(self) -> Result<(), StoreError> {
        self.store
            .call("release writer", Some(self.id), move |_| {
                // FIFO execution leaves this job as the sole owner. If that
                // invariant changes, keep the lock with the remaining owners.
                let mut lease = Arc::try_unwrap(self.lease)
                    .map_err(|_| StoreError::Invalid("SQLite lease still shared at close"))?;
                lease.release()?;
                Ok(())
            })
            .await
    }
}
