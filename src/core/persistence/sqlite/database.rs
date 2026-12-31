//! The worker owns the connection and commits batch headers, records and catalog
//! changes in one transaction. If a writer is abandoned, the last lease owner
//! releases the file lock, even when the worker can no longer accept jobs.

use super::*;
use crate::persistence::wire::RecordV1;
use sqlite_driver::{Connection, OpenFlags, State, Statement};
use std::{
    fs::{self, File, OpenOptions},
    num::NonZeroU64,
    path::PathBuf,
};

/// Defer path and operation attribution until returning to the queue.
#[derive(Debug, thiserror::Error)]
pub(super) enum DatabaseError {
    /// Preserve contract errors exactly for callers.
    #[error(transparent)]
    Contract(#[from] StoreError),
    /// Driver error before confirmation.
    #[error(transparent)]
    Sql(#[from] sqlite_driver::Error),
    /// Failed to encode a validated record.
    #[error(transparent)]
    Encode(#[from] serde_json::Error),
}
/// Worker-local result before adding diagnostic context.
pub(super) type DbResult<T> = Result<T, DatabaseError>;

impl DatabaseError {
    /// Only lock contention permits a retry before commit.
    pub(super) fn context(
        self,
        operation: &'static str,
        path: &Path,
        session: Option<SessionId>,
    ) -> StoreError {
        if let Self::Contract(error) = self {
            return error;
        }
        // SQLite primary result codes SQLITE_BUSY and SQLITE_LOCKED.
        let busy = matches!(&self,Self::Sql(error) if matches!(error.code,Some(5|6)));
        let error = StoreError::Database {
            operation,
            path: path.to_owned(),
            session,
            source: Box::new(self),
        };
        if busy {
            StoreError::Transient(Box::new(error))
        } else {
            error
        }
    }
}

/// One connection and the canonical base of its lease directory.
pub(super) struct Database {
    /// File used for diagnostics and per-session locks.
    pub(super) path: PathBuf,
    /// Never shared with the async executor.
    connection: Connection,
    /// Stop accepting work if rollback cannot be confirmed.
    pub(super) retired: bool,
}

/// Attach the actual affected path to lock and canonicalization failures.
fn io_error<'a>(
    path: &'a Path,
    operation: &'static str,
) -> impl FnOnce(std::io::Error) -> StoreError + 'a {
    move |source| StoreError::Io {
        operation,
        path: path.to_owned(),
        source,
    }
}

/// Exclusive lock shared by a writer and its queued appends. A fork can leave
/// another descriptor referring to the same Linux flock after our file closes.
pub(super) struct SessionLease {
    /// Taken on release so a subsequent drop cannot unlock twice.
    file: Option<File>,
    /// Identify the affected session lock in filesystem errors.
    path: PathBuf,
}

impl SessionLease {
    /// Unlock explicitly and close our descriptor even if the OS reports an error.
    pub(super) fn release(&mut self) -> Result<(), StoreError> {
        if let Some(file) = self.file.take() {
            fs2::FileExt::unlock(&file).map_err(io_error(&self.path, "unlock session"))?;
        }
        Ok(())
    }

    /// Simulate a descriptor inherited across fork without extending the Rust lease.
    #[cfg(all(test, target_os = "linux"))]
    pub(super) fn duplicate_descriptor(&self) -> Result<File, StoreError> {
        self.file
            .as_ref()
            .ok_or(StoreError::Closed)?
            .try_clone()
            .map_err(io_error(&self.path, "duplicate session lock"))
    }
}

impl Drop for SessionLease {
    /// Cover failed creation, cancelled opens and writers dropped without close.
    /// Preserve the caller's original error when there is no waiter for cleanup.
    fn drop(&mut self) {
        if let Err(error) = self.release() {
            tracing::warn!(%error, "failed to release dropped SQLite session lock");
        }
    }
}

impl Database {
    /// Only writable opens may initialize an empty file or configure WAL.
    pub(super) fn open(path: &Path, read_only: bool) -> DbResult<Self> {
        if path.as_os_str().is_empty() || path == Path::new(":memory:") {
            return Err(StoreError::Invalid("SQLite requires a file").into());
        }
        let mut connection = if read_only {
            Connection::open_with_flags(path, OpenFlags::new().with_read_only())?
        } else {
            Connection::open(path)?
        };
        let path = fs::canonicalize(path).map_err(io_error(path, "resolve database"))?;
        connection.set_busy_timeout(500)?;
        // Closing a failed initialization rolls back any pending schema changes.
        if read_only {
            connection.execute("PRAGMA trusted_schema=OFF; BEGIN")?;
        } else {
            connection.execute("PRAGMA foreign_keys=ON; BEGIN IMMEDIATE")?;
        }
        let app = scalar(&connection, "PRAGMA application_id")?;
        let version = scalar(&connection, "PRAGMA user_version")?;
        match (app, version) {
            (0, 0)
                if !read_only
                    && scalar(&connection, "SELECT EXISTS(SELECT 1 FROM sqlite_schema)")? == 0 =>
            {
                connection.execute(include_str!("schema.sql"))?
            }
            (0x414F5844, 1) => {}
            _ => return Err(StoreError::Invalid("unknown SQLite application or schema").into()),
        }
        connection.execute("COMMIT")?;
        if !read_only {
            connection.execute("PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL")?;
            if scalar(
                &connection,
                "SELECT journal_mode='wal' FROM pragma_journal_mode",
            )? != 1
            {
                return Err(StoreError::Invalid("SQLite WAL unavailable").into());
            }
        }
        Ok(Self {
            path,
            connection,
            retired: false,
        })
    }

    /// Keep the lock inode stable across close and process death. Never unlink it.
    pub(super) fn acquire(&mut self, request: OpenWriterRequest) -> DbResult<SessionLease> {
        let id = match &request {
            OpenWriterRequest::CreateNew(first) => {
                if first.expected_last_sequence() != 0 {
                    return Err(StoreError::Invalid("missing creation record").into());
                }
                first.session_id()
            }
            OpenWriterRequest::Resume(id) => id,
        };
        let exists = stored_tail(&self.connection, id)?.is_some();
        match (&request, exists) {
            (OpenWriterRequest::CreateNew(_), true) => {
                return Err(StoreError::Exists(id.clone()).into());
            }
            (OpenWriterRequest::Resume(_), false) => {
                return Err(StoreError::Missing(id.clone()).into());
            }
            _ => {}
        }
        let mut directory = self.path.as_os_str().to_owned();
        directory.push(".locks");
        let directory = PathBuf::from(directory);
        fs::create_dir_all(&directory).map_err(io_error(&directory, "create lock directory"))?;
        let path = directory.join(format!("{}.lock", id.as_str()));
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&path)
            .map_err(io_error(&path, "open lease"))?;
        if let Err(error) = fs2::FileExt::try_lock_exclusive(&file) {
            if error.kind() == std::io::ErrorKind::WouldBlock
                || error.raw_os_error() == fs2::lock_contended_error().raw_os_error()
            {
                return Err(StoreError::Busy(id.clone()).into());
            }
            return Err(io_error(&path, "lock session")(error).into());
        }
        // Guard the lock before the first fallible write, including creation.
        let lease = SessionLease {
            file: Some(file),
            path,
        };
        if let OpenWriterRequest::CreateNew(first) = request {
            self.append(&first, true)?;
        }
        Ok(lease)
    }

    /// Reserve the write slot before comparing the retry key and predecessor.
    pub(super) fn append(&mut self, batch: &RecordBatch, create: bool) -> DbResult<CommitReceipt> {
        let db = &self.connection;
        db.execute("BEGIN IMMEDIATE")?;
        // Statements are finalized before commit or rollback. A failed rollback
        // retires the worker so later jobs cannot see an uncommitted transaction.
        let outcome = write_batch(db, batch, create).and_then(|receipt| {
            db.execute("COMMIT").map_err(|error| {
                StoreError::Uncertain(Box::new(DatabaseError::Sql(error).context(
                    "commit",
                    &self.path,
                    Some(batch.session_id().clone()),
                )))
            })?;
            Ok(receipt)
        });
        if outcome.is_err() && db.execute("ROLLBACK").is_err() {
            self.retired = true;
        }
        outcome
    }

    /// Read one committed catalog entry.
    pub(super) fn metadata(&self, id: &SessionId) -> DbResult<SessionMetadata> {
        let mut row = self.connection.prepare(
            "SELECT session_id,CAST(title AS BLOB),origin,last_seq
             FROM sessions WHERE session_id=?",
        )?;
        row.bind((1, id.as_str()))?;
        if row.next()? == State::Done {
            return Err(StoreError::Missing(id.clone()).into());
        }
        metadata(&row)
    }

    /// Sessions are append-only. A cursor's position cannot change between reads.
    pub(super) fn list(&self, query: SessionQuery) -> DbResult<SessionPage> {
        let start = if let Some(id) = query.after {
            let mut cursor = self
                .connection
                .prepare("SELECT position FROM sessions WHERE session_id=?")?;
            cursor.bind((1, id.as_str()))?;
            if cursor.next()? == State::Done {
                return Err(StoreError::Invalid("unknown session cursor").into());
            }
            cursor.read::<i64, _>(0)?
        } else {
            0
        };
        let mut rows = self.connection.prepare(
            "SELECT session_id,CAST(title AS BLOB),origin,last_seq FROM sessions
             WHERE position>? ORDER BY position LIMIT ?",
        )?;
        let limit = query.limit.get();
        rows.bind((1, start))?;
        rows.bind((2, sql_limit(limit.saturating_add(1))))?;
        let mut sessions: Vec<SessionMetadata> = Vec::new();
        let mut next = None;
        while rows.next()? == State::Row {
            if sessions.len() == limit {
                next = sessions.last().map(|entry| entry.id.clone());
                break;
            }
            sessions.push(metadata(&rows)?);
        }
        Ok(SessionPage { sessions, next })
    }

    /// Validate both batch boundaries even for a one-batch page. The header
    /// cursor keeps a read snapshot open while loading each record range.
    pub(super) fn page(&self, window: ReadWindow) -> DbResult<RecordPage> {
        let id = &window.session_id;
        let after = window.after_exclusive;
        let through = window.through_inclusive.0.get();
        let tail = self.metadata(id)?.last_sequence.0.get();
        if after > through || through > tail {
            return Err(StoreError::Invalid("invalid replay interval").into());
        }
        let mut boundary = self
            .connection
            .prepare("SELECT 1 FROM batches WHERE session_id=? AND last_seq=?")?;
        boundary.bind((1, id.as_str()))?;
        for seq in [after, through] {
            boundary.bind((2, sql_seq(seq)?))?;
            if seq != 0 && boundary.next()? == State::Done {
                return Err(StoreError::Invalid("cursor splits a batch").into());
            }
            boundary.reset()?;
        }
        let mut headers = self.connection.prepare(
            "SELECT batch_id,first_seq,last_seq,schema_version FROM batches
             WHERE session_id=? AND last_seq>? AND last_seq<=? ORDER BY last_seq LIMIT ?",
        )?;
        let limit = window.max_batches.get();
        headers.bind((1, id.as_str()))?;
        headers.bind((2, sql_seq(after)?))?;
        headers.bind((3, sql_seq(through)?))?;
        headers.bind((4, sql_limit(limit)))?;
        let mut records = prepare_records(&self.connection, id)?;
        let mut batches = Vec::new();
        let mut cursor = after;
        while headers.next()? == State::Row {
            let batch = load_batch(&headers, &mut records, id)?;
            if batch.expected_last_sequence() != cursor {
                return Err(StoreError::Corrupt(id.clone(), cursor + 1).into());
            }
            cursor = batch.receipt().last.0.get();
            batches.push(batch);
        }
        if batches.len() < limit && cursor != through {
            return Err(StoreError::Corrupt(id.clone(), cursor + 1).into());
        }
        Ok(RecordPage { batches })
    }
}

/// Validate, deduplicate and write a batch in the caller's transaction.
fn write_batch(db: &Connection, batch: &RecordBatch, create: bool) -> DbResult<CommitReceipt> {
    let id = batch.session_id();
    let receipt = batch.receipt();
    let key = receipt.batch_id.to_string();
    let last = sql_seq(receipt.last.0.get())?;
    let tail = stored_tail(db, id)?;
    if create {
        if tail.is_some() {
            return Err(StoreError::Exists(id.clone()).into());
        }
        let mut insert =
            db.prepare("INSERT INTO sessions(session_id,origin,last_seq) VALUES(?,?,?)")?;
        insert.bind((1, id.as_str()))?;
        insert.bind((
            2,
            serde_json::to_string(&HistoryOrigin::from_creation(batch))?.as_str(),
        ))?;
        insert.bind((3, last))?;
        insert.next()?;
    } else {
        let actual = tail.ok_or_else(|| StoreError::Missing(id.clone()))?;
        let mut prior = db.prepare(
            "SELECT batch_id,first_seq,last_seq,schema_version FROM batches
             WHERE session_id=? AND batch_id=?",
        )?;
        prior.bind((1, id.as_str()))?;
        prior.bind((2, key.as_str()))?;
        if prior.next()? == State::Row {
            let stored = load_batch(&prior, &mut prepare_records(db, id)?, id)?;
            if &stored != batch {
                return Err(StoreError::BatchConflict(receipt.batch_id).into());
            }
            return Ok(stored.receipt());
        }
        let expected = batch.expected_last_sequence();
        if expected != actual {
            return Err(StoreError::Conflict { expected, actual }.into());
        }
    }
    let mut header = db.prepare(
        "INSERT INTO batches(session_id,batch_id,first_seq,last_seq,schema_version)
         VALUES(?,?,?,?,?)",
    )?;
    header.bind((1, id.as_str()))?;
    header.bind((2, key.as_str()))?;
    header.bind((3, sql_seq(receipt.first.0.get())?))?;
    header.bind((4, last))?;
    header.bind((5, i64::from(batch.schema_version())))?;
    header.next()?;

    // Reuse one prepared statement, keeping the number of parameters constant.
    let mut title = None;
    let mut insert =
        db.prepare("INSERT INTO records(session_id,seq,run_id,body) VALUES(?,?,?,?)")?;
    insert.bind((1, id.as_str()))?;
    for (seq, record) in (receipt.first.0.get()..).zip(batch.records()) {
        if let SessionRecord::Renamed(value) = record {
            title = Some(value.as_str());
        }
        let body = serde_json::to_vec(&RecordV1::from(record))?;
        insert.bind((2, sql_seq(seq)?))?;
        insert.bind((3, run_id(record).as_deref()))?;
        insert.bind((4, body.as_slice()))?;
        insert.next()?;
        insert.reset()?;
    }
    if !create {
        let mut update = db
            .prepare("UPDATE sessions SET last_seq=?,title=coalesce(?,title) WHERE session_id=?")?;
        update.bind((1, last))?;
        update.bind((2, title))?;
        update.bind((3, id.as_str()))?;
        update.next()?;
    }
    Ok(receipt)
}

/// Retrieve the committed position or distinguish a missing session.
fn stored_tail(db: &Connection, id: &SessionId) -> DbResult<Option<u64>> {
    let mut statement = db.prepare("SELECT last_seq FROM sessions WHERE session_id=?")?;
    statement.bind((1, id.as_str()))?;
    if statement.next()? == State::Done {
        return Ok(None);
    }
    Ok(Some(sequence(&statement, 0)?))
}

/// Read a scalar pragma or catalog predicate.
pub(super) fn scalar(db: &Connection, sql: &str) -> DbResult<i64> {
    let mut row = db.prepare(sql)?;
    if row.next()? != State::Row {
        return Err(StoreError::Invalid("missing SQLite setting").into());
    }
    Ok(row.read(0)?)
}

/// Preserve embedded NUL bytes in titles by reading the full UTF-8 byte slice.
fn metadata(row: &Statement<'_>) -> DbResult<SessionMetadata> {
    let id: SessionId = row
        .read::<String, _>(0)?
        .parse()
        .map_err(|_| StoreError::Invalid("invalid stored session UUID"))?;
    let corrupt = || StoreError::Corrupt(id.clone(), 1);
    let origin = serde_json::from_str(&row.read::<String, _>(2)?).map_err(|_| corrupt())?;
    let title = row
        .read::<Option<Vec<u8>>, _>(1)?
        .map(String::from_utf8)
        .transpose()
        .map_err(|_| corrupt())?;
    let last_sequence = SequenceNumber(NonZeroU64::new(sequence(row, 3)?).ok_or_else(corrupt)?);
    Ok(SessionMetadata {
        id,
        title,
        origin,
        last_sequence,
    })
}

/// Bind the invariant session ID once for all ranges on a page.
fn prepare_records<'a>(db: &'a Connection, id: &SessionId) -> DbResult<Statement<'a>> {
    let mut rows = db.prepare(
        "SELECT seq,run_id,body FROM records
         WHERE session_id=? AND seq BETWEEN ? AND ? ORDER BY seq",
    )?;
    rows.bind((1, id.as_str()))?;
    Ok(rows)
}

/// Reconstruct one complete batch and check that the run index matches each fact.
fn load_batch(
    header: &Statement<'_>,
    rows: &mut Statement<'_>,
    id: &SessionId,
) -> DbResult<RecordBatch> {
    let first = sequence(header, 1)?;
    let last = sequence(header, 2)?;
    let corrupt = || StoreError::Corrupt(id.clone(), first);
    let version = u32::try_from(header.read::<i64, _>(3)?).map_err(|_| corrupt())?;
    if version != SCHEMA_VERSION {
        return Err(StoreError::UnsupportedVersion(id.clone(), first, version).into());
    }
    let key = header
        .read::<String, _>(0)?
        .parse()
        .map_err(|_| corrupt())?;
    let previous = first.checked_sub(1).ok_or_else(corrupt)?;
    rows.bind((2, sql_seq(first)?))?;
    rows.bind((3, sql_seq(last)?))?;
    let mut records = Vec::new();
    for seq in first..=last {
        let invalid = || StoreError::Corrupt(id.clone(), seq);
        if rows.next()? != State::Row || sequence(rows, 0)? != seq {
            return Err(invalid().into());
        }
        let body = rows.read::<Vec<u8>, _>(2)?;
        let record = serde_json::from_slice::<RecordV1>(&body)
            .map_err(|_| invalid())?
            .into_record(id);
        if rows.read::<Option<String>, _>(1)? != run_id(&record) {
            return Err(invalid().into());
        }
        records.push(record);
    }
    rows.reset()?;
    Ok(RecordBatch::new(id.clone(), key, previous, records).map_err(|_| corrupt())?)
}

/// Reject negative positions instead of reinterpreting their sign bit.
fn sequence(row: &Statement<'_>, column: usize) -> DbResult<u64> {
    u64::try_from(row.read::<i64, _>(column)?)
        .map_err(|_| StoreError::Invalid("negative stored sequence").into())
}
/// SQLite row counts and limits are signed 64-bit integers.
fn sql_limit(limit: usize) -> i64 {
    i64::try_from(limit).unwrap_or(i64::MAX)
}

/// Management records have no run association.
fn run_id(record: &SessionRecord) -> Option<String> {
    match record {
        SessionRecord::Execution(event) => Some(event.run_id.to_string()),
        _ => None,
    }
}

/// Reject values outside SQLite's integer domain before binding.
fn sql_seq(seq: u64) -> Result<i64, StoreError> {
    i64::try_from(seq).map_err(|_| StoreError::Invalid("sequence exceeds SQLite INTEGER"))
}
