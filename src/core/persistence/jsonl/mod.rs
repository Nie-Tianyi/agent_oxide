//! One append-only JSONL file per session. All blocking filesystem operations
//! run on Tokio's blocking pool. An exclusive OS lock protects a live writer.
//! Readers sharing this store see its confirmed prefix. Independent handles
//! take a nonblocking shared lock or return Busy. Indexes never persist.

mod codec;
mod index;

use crate::{events::*, persistence::*};
use fs2::FileExt;
use index::FrameIndex;
use std::{
    collections::HashMap,
    fs::{self, File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, MutexGuard, Weak},
    time::SystemTime,
};

/// Absolute encoded frame limit, including the newline. Oversized input is never truncated.
pub const MAX_FRAME: usize = 16 * 1024 * 1024;

/// Convert a filesystem failure without exposing the record payload.
fn io_error<'a>(
    operation: &'static str,
    path: &'a Path,
) -> impl FnOnce(io::Error) -> StoreError + 'a {
    move |source| StoreError::Io {
        operation,
        path: path.to_owned(),
        source,
    }
}

/// Own a shared or exclusive lock until the operation using it finishes.
/// A fork can leave another descriptor referring to the same Linux flock,
/// so closing our descriptor alone need not release the lock immediately.
struct LockedFile {
    /// Taken at release so delayed blocking tasks cannot use an unlocked file.
    file: Option<File>,
}

impl LockedFile {
    /// Reject work that was queued before close but started after it.
    fn active(&mut self) -> Result<&mut File, StoreError> {
        self.file.as_mut().ok_or(StoreError::Closed)
    }

    /// Explicitly unlock once, then close our descriptor even if unlocking fails.
    fn release(&mut self) -> io::Result<()> {
        if let Some(file) = self.file.take() {
            FileExt::unlock(&file)?;
        }
        Ok(())
    }

    /// Preserve the primary failure, especially an unconfirmed append, if
    /// releasing the lock also fails. Otherwise surface the unlock error.
    fn finish<T>(&mut self, path: &Path, result: Result<T, StoreError>) -> Result<T, StoreError> {
        if let Err(error) = self.release() {
            if result.is_ok() {
                return Err(io_error("unlock", path)(error));
            }
            tracing::warn!(?path, %error, "failed to unlock after JSONL operation failed");
        }
        result
    }
}

impl Drop for LockedFile {
    /// Cover abandoned writers, cancelled operations and early scan failures.
    fn drop(&mut self) {
        if let Err(error) = self.release() {
            tracing::warn!(%error, "failed to unlock dropped JSONL file");
        }
    }
}

/// Claim the descriptor without waiting. Contention leaves the owner untouched.
fn acquire(
    file: File,
    path: &Path,
    id: &SessionId,
    exclusive: bool,
) -> Result<LockedFile, StoreError> {
    let result = if exclusive {
        FileExt::try_lock_exclusive(&file)
    } else {
        FileExt::try_lock_shared(&file)
    };
    result.map_err(|error| {
        if error.kind() == io::ErrorKind::WouldBlock
            || error.raw_os_error() == fs2::lock_contended_error().raw_os_error()
        {
            StoreError::Busy(id.clone())
        } else {
            io_error("lock", path)(error)
        }
    })?;
    Ok(LockedFile { file: Some(file) })
}

/// Create private data files with no overwrite window.
fn open_new(path: &Path) -> Result<File, StoreError> {
    let mut options = OpenOptions::new();
    options.create_new(true).read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path).map_err(io_error("create", path))
}

/// Synchronize directory entries on Unix. Windows supports file sync through
/// std but offers no portable directory flush guarantee.
fn sync_parent(path: &Path) -> Result<(), StoreError> {
    #[cfg(unix)]
    if let Some(parent) = path.parent() {
        File::open(parent)
            .and_then(|file| file.sync_all())
            .map_err(io_error("sync directory", parent))?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

/// Sync newly created directory entries from the nearest existing ancestor down.
fn ensure_directory(directory: &Path) -> Result<(), StoreError> {
    #[cfg(unix)]
    {
        let absolute =
            std::path::absolute(directory).map_err(io_error("resolve directory", directory))?;
        let missing: Vec<_> = absolute
            .ancestors()
            .take_while(|path| !path.is_dir())
            .collect();
        for path in missing.into_iter().rev() {
            match fs::create_dir(path) {
                Ok(()) => {}
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists && path.is_dir() => {}
                Err(error) => return Err(io_error("create directory", path)(error)),
            }
            sync_parent(path)?;
        }
    }
    #[cfg(not(unix))]
    fs::create_dir_all(directory).map_err(io_error("create directory", directory))?;
    Ok(())
}

/// A diagnostic read validates bytes but cannot confirm their durability.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Access {
    /// Shared lock, no write permission or recovery work.
    Inspect,
    /// Shared lock, sync any newly discovered prefix before replay.
    Confirm,
    /// Exclusive lock, including permission to recover an incomplete tail.
    Write,
}

/// Open an existing regular session file without creating any paths.
fn existing(path: &Path, id: &SessionId, access: Access) -> Result<LockedFile, StoreError> {
    let map = |error: io::Error| {
        if error.kind() == io::ErrorKind::NotFound {
            StoreError::Missing(id.clone())
        } else {
            io_error("open", path)(error)
        }
    };
    if !fs::symlink_metadata(path).map_err(map)?.is_file() {
        return Err(StoreError::Invalid("expected regular session file"));
    }
    // FlushFileBuffers requires write access on Windows, including recovery reads.
    let file = OpenOptions::new()
        .read(true)
        .write(access == Access::Write || (cfg!(windows) && access == Access::Confirm))
        .open(path)
        .map_err(map)?;
    acquire(file, path, id, access == Access::Write)
}

/// Publish a fully synchronized creation frame without replacing another creator.
/// The temporary name is ignored by discovery, even after a process crash.
fn create(path: &Path, first: &RecordBatch, limit: usize) -> Result<LockedFile, StoreError> {
    if first.expected_last_sequence() != 0 {
        return Err(StoreError::Invalid("missing JSONL creation record"));
    }
    let line = codec::encode(first, limit)?;
    let parent = path
        .parent()
        .ok_or(StoreError::Invalid("missing session root"))?;
    ensure_directory(parent)?;
    let temporary = path.with_extension(format!("{}.tmp", uuid::Uuid::new_v4()));
    let file = open_new(&temporary)?;
    let result = (|| {
        let mut lease = acquire(file, &temporary, first.session_id(), true)?;
        let file = lease.active()?;
        file.write_all(&line)
            .and_then(|()| file.flush())
            .and_then(|()| file.sync_all())
            .map_err(io_error("write creation frame", &temporary))?;
        fs::hard_link(&temporary, path).map_err(|error| {
            if error.kind() == io::ErrorKind::AlreadyExists {
                StoreError::Exists(first.session_id().clone())
            } else {
                io_error("publish session", path)(error)
            }
        })?;
        Ok::<_, StoreError>(lease)
    })();
    if let Err(error) = fs::remove_file(&temporary) {
        tracing::warn!(?temporary,%error,"could not release staging name");
    }
    let lease = result?;
    sync_parent(path).map_err(|error| StoreError::Uncertain(Box::new(error)))?;
    Ok(lease)
}

/// Keep synchronous guards and file operations entirely inside a blocking task.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, StoreError> + Send + 'static,
) -> Result<T, StoreError> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|_| StoreError::Closed)?
}

/// A panic in a critical section invalidates its volatile view.
fn lock<T>(mutex: &Mutex<T>) -> Result<MutexGuard<'_, T>, StoreError> {
    mutex.lock().map_err(|_| StoreError::Closed)
}

/// Per-session coordination shared by clones of this store.
#[derive(Default)]
struct JsonlSessionState {
    /// Weak access allows readers to borrow the writer's locked file.
    writer: Weak<Mutex<LockedFile>>,
    /// Offsets up to the last confirmed frame.
    index: FrameIndex,
    /// Idle readers reuse offsets for an unchanged file across pages.
    stamp: Option<(u64, SystemTime)>,
    /// Unacknowledged write, blocking any different request.
    pending: Option<RecordBatch>,
    /// Fault injection only at the actual disk boundary.
    #[cfg(test)]
    fault: Option<Fault>,
}

/// Directory-backed storage. Construction does no I/O.
///
/// ```
/// use agent_oxide::persistence::{Session, jsonl::JsonlStore};
/// use std::sync::Arc;
/// # #[tokio::main(flavor="current_thread")]
/// # async fn main()->Result<(),Box<dyn std::error::Error>>{
/// let root=tempfile::tempdir()?;
/// let store=Arc::new(JsonlStore::new(root.path()));
/// let session=Session::create(store.clone()).await?;
/// let id=session.id();
/// session.close().await?;
/// Session::open(store,id).await?.close().await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct JsonlStore {
    /// Caller-selected session directory.
    root: PathBuf,
    /// Cloned handles share the same writer coordination map.
    sessions: Arc<Mutex<HashMap<SessionId, Arc<Mutex<JsonlSessionState>>>>>,
    /// Admission limit for new frames.
    limit: usize,
    /// Independent reads either confirm durability or only inspect the file.
    read_access: Access,
}
impl JsonlStore {
    /// Use the directory directly, without adding another prefix.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            sessions: Arc::default(),
            limit: MAX_FRAME,
            read_access: Access::Confirm,
        }
    }
    /// Inspect an existing session directory without write permission.
    ///
    /// Construction performs no I/O. Reads take shared locks and validate complete
    /// frames without syncing, repairing or guaranteeing crash durability. A live
    /// writer returns [StoreError::Busy]. All writer requests fail before any I/O.
    /// Use [Self::new] for normal recording and durable replay.
    pub fn open_read_only(root: impl Into<PathBuf>) -> Self {
        Self {
            read_access: Access::Inspect,
            ..Self::new(root)
        }
    }
    /// Select a smaller per-write limit without making previously valid history unreadable.
    pub fn with_max_batch_bytes(mut self, limit: std::num::NonZeroUsize) -> Self {
        self.limit = limit.get().min(MAX_FRAME);
        self
    }
    /// Only validated UUIDs can select a file.
    fn path(&self, id: &SessionId) -> PathBuf {
        self.root.join(format!("{}.jsonl", id.as_str()))
    }
    /// Release the catalog lock before accessing any session.
    fn session_state(&self, id: &SessionId) -> Result<Arc<Mutex<JsonlSessionState>>, StoreError> {
        Ok(lock(&self.sessions)?.entry(id.clone()).or_default().clone())
    }
    /// Use a live confirmed boundary or coordinate a cold read with other processes.
    fn read<T>(
        &self,
        id: &SessionId,
        inspect: impl FnOnce(&FrameIndex, &mut File, &Path) -> Result<T, StoreError>,
    ) -> Result<T, StoreError> {
        let path = self.path(id);
        let session_state = self.session_state(id)?;
        let mut state = lock(&session_state)?;
        if let Some(writer) = state.writer.upgrade() {
            // A live reader borrows the writer's lock and must leave it held.
            return inspect(&state.index, lock(&writer)?.active()?, &path);
        }
        let mut lease = existing(&path, id, self.read_access)?;
        let file = lease.active()?;
        let metadata = file.metadata().map_err(io_error("stat", &path))?;
        let stamp = metadata
            .modified()
            .ok()
            .map(|modified| (metadata.len(), modified));
        if stamp.is_none() || state.stamp != stamp {
            state.index = FrameIndex::scan(file, &path, id, self.read_access)?;
            state.stamp = stamp;
        }
        let result = inspect(&state.index, file, &path);
        lease.finish(&path, result)
    }
    /// Snapshot metadata at the same confirmation boundary as page reads.
    fn info(&self, id: &SessionId) -> Result<SessionMetadata, StoreError> {
        self.read(id, |index, _, _| index.metadata(id))
    }
}
impl Default for JsonlStore {
    fn default() -> Self {
        Self::new(".agent/sessions")
    }
}

#[crate::async_trait]
impl SessionStore for JsonlStore {
    type Writer = JsonlWriter;
    async fn open_writer(&self, request: OpenWriterRequest) -> Result<JsonlWriter, StoreError> {
        if self.read_access == Access::Inspect {
            return Err(StoreError::Invalid("read-only JSONL store"));
        }
        let store = self.clone();
        blocking(move || {
            let id = match &request {
                OpenWriterRequest::CreateNew(batch) => batch.session_id().clone(),
                OpenWriterRequest::Resume(id) => id.clone(),
            };
            let path = store.path(&id);
            let session_state = store.session_state(&id)?;
            let mut state = lock(&session_state)?;
            if state.writer.upgrade().is_some() {
                return Err(match request {
                    OpenWriterRequest::CreateNew(_) => StoreError::Exists(id),
                    OpenWriterRequest::Resume(_) => StoreError::Busy(id),
                });
            }
            let mut file = match request {
                OpenWriterRequest::CreateNew(first) => create(&path, &first, store.limit)?,
                OpenWriterRequest::Resume(_) => existing(&path, &id, Access::Write)?,
            };
            state.stamp = None;
            state.index = FrameIndex::scan(file.active()?, &path, &id, Access::Write)?;
            state.pending = None;
            let file = Arc::new(Mutex::new(file));
            state.writer = Arc::downgrade(&file);
            drop(state);
            Ok(JsonlWriter {
                id,
                path,
                session_state,
                file,
                limit: store.limit,
            })
        })
        .await
    }
    async fn metadata(&self, id: SessionId) -> Result<SessionMetadata, StoreError> {
        let store = self.clone();
        blocking(move || store.info(&id)).await
    }
    async fn read_page(&self, window: ReadWindow) -> Result<RecordPage, StoreError> {
        let store = self.clone();
        blocking(move || {
            store.read(&window.session_id, |index, file, path| {
                index.page(file, path, &window)
            })
        })
        .await
    }
    async fn list_sessions(&self, query: SessionQuery) -> Result<SessionPage, StoreError> {
        let (ids, next) = self.list_session_ids(query).await?;
        let store = self.clone();
        blocking(move || {
            let sessions = ids
                .iter()
                .map(|id| store.info(id))
                .collect::<Result<_, _>>()?;
            Ok(SessionPage { sessions, next })
        })
        .await
    }
}

impl JsonlStore {
    /// List canonical filenames in creation order without opening session data.
    /// The optional last ID resumes the next page. Inspect individual entries
    /// with [SessionStore::metadata] to isolate busy or damaged files.
    ///
    /// # Errors
    /// Reports directory I/O failures or a cursor absent from this directory.
    pub async fn list_session_ids(
        &self,
        query: SessionQuery,
    ) -> Result<(Vec<SessionId>, Option<SessionId>), StoreError> {
        let store = self.clone();
        blocking(move || {
            let mut files = Vec::new();
            let entries = match fs::read_dir(&store.root) {
                Ok(entries) => Some(entries),
                Err(error) if error.kind() == io::ErrorKind::NotFound => None,
                Err(error) => return Err(io_error("list", &store.root)(error)),
            };
            for entry in entries.into_iter().flatten() {
                let entry = entry.map_err(io_error("list entry", &store.root))?;
                let path = entry.path();
                if path.extension().and_then(|ext| ext.to_str()) != Some("jsonl") {
                    continue;
                }
                let Some(id) = path
                    .file_stem()
                    .and_then(|name| name.to_str())
                    .and_then(|name| name.parse::<SessionId>().ok())
                else {
                    continue;
                };
                if store.path(&id) != path {
                    continue;
                }
                let metadata = entry.metadata().map_err(io_error("stat", &path))?;
                if metadata.is_file() {
                    files.push((metadata.created().ok(), id))
                }
            }
            files.sort_by(|left, right| {
                left.0
                    .cmp(&right.0)
                    .then_with(|| left.1.as_str().cmp(right.1.as_str()))
            });
            let start = match query.after {
                None => 0,
                Some(id) => {
                    files
                        .iter()
                        .position(|entry| entry.1 == id)
                        .ok_or(StoreError::Invalid("unknown session cursor"))?
                        + 1
                }
            };
            let end = start.saturating_add(query.limit.get()).min(files.len());
            let ids = files[start..end]
                .iter()
                .map(|entry| entry.1.clone())
                .collect();
            let next = (end < files.len()).then(|| files[end - 1].1.clone());
            Ok((ids, next))
        })
        .await
    }
}

/// Exclusive append handle. Closing synchronizes the file and releases its
/// lock. Dropping without close releases it after the last in-flight operation.
pub struct JsonlWriter {
    /// Bound session.
    id: SessionId,
    /// Path for diagnostics.
    path: PathBuf,
    /// Shared confirmed prefix.
    session_state: Arc<Mutex<JsonlSessionState>>,
    /// Locked file reused for every operation.
    file: Arc<Mutex<LockedFile>>,
    /// Maximum encoded bytes.
    limit: usize,
}

#[cfg(test)]
enum Fault {
    Partial,
    LostAck,
}

#[crate::async_trait]
impl SessionWriter for JsonlWriter {
    async fn append_batch(&mut self, batch: &RecordBatch) -> Result<CommitReceipt, StoreError> {
        if batch.session_id() != &self.id {
            return Err(StoreError::Invalid("wrong JSONL writer"));
        }
        let (session_state, file, path, limit, batch) = (
            self.session_state.clone(),
            self.file.clone(),
            self.path.clone(),
            self.limit,
            batch.clone(),
        );
        blocking(move || {
            let mut state = lock(&session_state)?;
            let mut lease = lock(&file)?;
            let file = lease.active()?;
            if let Some(receipt) = state.index.duplicate(file, &path, &batch)? {
                return Ok(receipt);
            }
            let actual = state.index.tail();
            if batch.expected_last_sequence() != actual {
                return Err(StoreError::Conflict {
                    expected: batch.expected_last_sequence(),
                    actual,
                });
            }
            let line = codec::encode(&batch, limit)?;
            let offset = state.index.end;
            file.seek(SeekFrom::Start(offset))
                .map_err(io_error("seek append", &path))?;
            if let Some(pending) = &state.pending {
                if pending != &batch {
                    return Err(StoreError::Uncertain("previous batch unresolved".into()));
                }
                // The original write may already be complete. Never append another copy.
                let mut stored = Vec::new();
                Read::by_ref(file)
                    .take(line.len() as u64 + 1)
                    .read_to_end(&mut stored)
                    .map_err(io_error("verify pending frame", &path))?;
                if stored != line {
                    return Err(StoreError::Uncertain(
                        "incomplete write requires exclusive reopen".into(),
                    ));
                }
            } else {
                if file.metadata().map_err(io_error("stat", &path))?.len() != offset {
                    return Err(StoreError::Corrupt(
                        batch.session_id().clone(),
                        actual.saturating_add(1),
                    ));
                }
                state.pending = Some(batch.clone());
                #[cfg(test)]
                if matches!(
                    state.fault.take_if(|fault| matches!(fault, Fault::Partial)),
                    Some(Fault::Partial)
                ) {
                    file.write_all(&line[..line.len() / 2])
                        .map_err(io_error("partial frame", &path))?;
                    return Err(StoreError::Uncertain(
                        io::Error::other("injected short write").into(),
                    ));
                }
                file.write_all(&line)
                    .and_then(|()| file.flush())
                    .map_err(|source| StoreError::Uncertain(Box::new(source)))?;
            }
            file.sync_all()
                .map_err(|source| StoreError::Uncertain(Box::new(source)))?;
            #[cfg(test)]
            if matches!(state.fault.take(), Some(Fault::LostAck)) {
                return Err(StoreError::Uncertain("lost acknowledgement".into()));
            }
            state.index.push(&batch, line.len());
            state.pending = None;
            Ok(batch.receipt())
        })
        .await
    }
    async fn close(self) -> Result<(), StoreError> {
        blocking(move || {
            let mut state = lock(&self.session_state)?;
            let mut lease = lock(&self.file)?;
            let synced = lease
                .active()?
                .sync_all()
                .map_err(io_error("close sync", &self.path));
            let result = match synced {
                Ok(()) if state.pending.is_some() => {
                    Err(StoreError::Uncertain("unresolved JSONL batch".into()))
                }
                outcome => outcome,
            };
            // Retire the writer and unlock under the same state guard. Readers
            // must never borrow a descriptor after another store can acquire it.
            state.writer = Weak::new();
            lease.finish(&self.path, result)
        })
        .await
    }
}

#[cfg(test)]
mod tests;
