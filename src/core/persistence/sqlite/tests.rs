//! Exercise file durability, contention and atomicity against independent connections.
use super::*;
use sqlite_driver::Connection;
use std::num::NonZeroUsize;

/// Propagate setup failures with their original cause.
type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

/// A diagnostic connection must neither initialize a file nor contend for a
/// write transaction. Keep a second connection in BEGIN IMMEDIATE to prove it.
#[tokio::test]
async fn read_only_open_preserves_unknown_files_and_reads_during_writes() -> TestResult {
    let root = tempfile::tempdir()?;
    let path = root.path().join("history.db");
    assert!(SqliteStore::open_read_only(&path).await.is_err());
    assert!(!path.exists());
    std::fs::write(&path, [])?;
    assert!(SqliteStore::open_read_only(&path).await.is_err());
    assert_eq!(std::fs::metadata(&path)?.len(), 0);
    let writer = Arc::new(SqliteStore::open(&path).await?);
    // Keep the original connection alive: the last WAL close may take an
    // exclusive checkpoint lock just as the competing transaction starts.
    let session = Session::create(writer.clone()).await?;
    let id = session.id();
    session.close().await?;
    let other = Connection::open(&path)?;
    other.execute("BEGIN IMMEDIATE")?;
    let reader = Arc::new(SqliteStore::open_read_only(&path).await?);
    assert_eq!(
        load_trajectory(reader.as_ref(), id.clone())
            .await?
            .batches
            .len(),
        1
    );
    assert!(matches!(
        Session::open(reader.clone(), id).await,
        Err(StoreError::Invalid(_))
    ));
    assert!(matches!(
        Session::create(reader).await,
        Err(StoreError::Invalid(_))
    ));
    other.execute("ROLLBACK")?;
    Ok(())
}

/// Run the same cursor, ownership and duplicate-key suite as JSONL.
#[tokio::test]
async fn sqlite_honors_writer_contract() -> TestResult {
    let root = tempfile::tempdir()?;
    let store = SqliteStore::open(root.path().join("sessions.db")).await?;
    crate::persistence::tests::writer_contract(&store).await;
    Ok(())
}

/// Copy exact JSONL batches including identities, then replay on a new connection.
/// The engine fixture also checks each recovered model request and run metrics.
pub(crate) async fn reopen_copy(history: &Trajectory) -> TestResult<Trajectory> {
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("replay.db");
    let (first, rest) = history.batches.split_first().ok_or("missing creation")?;
    let store = SqliteStore::open(&path).await?;
    let mut writer = store
        .open_writer(OpenWriterRequest::CreateNew(first.clone()))
        .await?;
    for batch in rest {
        assert_eq!(writer.append_batch(batch).await?, batch.receipt());
    }
    writer.close().await?;
    drop(store);
    let reopened = SqliteStore::open(&path).await?;
    let recovered = load_trajectory(&reopened, first.session_id().clone()).await?;
    assert_eq!(history.batches, recovered.batches);
    assert_eq!(
        history.restore_memory()?.messages(),
        recovered.restore_memory()?.messages()
    );
    Ok(recovered)
}

/// Inject a failure on the second record and retry after releasing a competing writer.
#[tokio::test]
async fn abort_and_busy_preserve_the_previous_commit() -> TestResult {
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("rollback.db");
    let store = Arc::new(SqliteStore::open(&path).await?);
    let session = Session::create(store.clone()).await?;
    let id = session.id();
    session.close().await?;
    let mut writer = store
        .open_writer(OpenWriterRequest::Resume(id.clone()))
        .await?;
    let batch = RecordBatch::new(
        id.clone(),
        BatchId::fresh(),
        1,
        vec![
            SessionRecord::Renamed("partial".into()),
            SessionRecord::Renamed("final".into()),
        ],
    )?;
    let other = Connection::open(&path)?;
    other.execute(
        "CREATE TRIGGER fail_second BEFORE INSERT ON records
         WHEN NEW.seq=3 BEGIN SELECT RAISE(ABORT,'fault'); END;",
    )?;
    assert!(matches!(
        writer.append_batch(&batch).await,
        Err(StoreError::Database { .. })
    ));
    for sql in [
        "SELECT count(*) FROM records",
        "SELECT count(*) FROM batches",
    ] {
        assert_eq!(database::scalar(&other, sql)?, 1);
    }
    other.execute("DROP TRIGGER fail_second; BEGIN IMMEDIATE")?;
    assert!(matches!(
        writer.append_batch(&batch).await,
        Err(StoreError::Transient(_))
    ));
    let unchanged = store.metadata(id.clone()).await?;
    assert_eq!(unchanged.last_sequence.0.get(), 1);
    assert!(unchanged.title.is_none());
    other.execute("ROLLBACK")?;
    assert_eq!(writer.append_batch(&batch).await?, batch.receipt());
    writer.close().await?;
    let reopened = SqliteStore::open(&path).await?;
    let mut writer = reopened
        .open_writer(OpenWriterRequest::Resume(id.clone()))
        .await?;
    assert_eq!(writer.append_batch(&batch).await?, batch.receipt());
    assert_eq!(
        reopened.metadata(id.clone()).await?.title.as_deref(),
        Some("final")
    );
    writer.close().await?;
    other.execute("DELETE FROM records WHERE seq=2")?;
    assert!(matches!(
        load_trajectory(&reopened, id).await,
        Err(StoreError::Corrupt(_, 2))
    ));
    Ok(())
}

/// Keep a duplicate descriptor open across close to reproduce Linux fork
/// inheritance without depending on the timing of another test's child process.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn close_releases_session_lock_while_a_duplicate_is_open() -> TestResult {
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("inherited.db");
    let owner = Arc::new(SqliteStore::open(&path).await?);
    let competing = SqliteStore::open(&path).await?;
    let session = Session::create(owner.clone()).await?;
    let id = session.id();
    session.close().await?;

    // Duplicate the OS descriptor without retaining a second writer reference.
    let writer = owner
        .open_writer(OpenWriterRequest::Resume(id.clone()))
        .await?;
    let inherited = writer.lease.duplicate_descriptor()?;
    assert!(matches!(
        competing.open_writer(OpenWriterRequest::Resume(id.clone())).await,
        Err(StoreError::Busy(busy)) if busy == id
    ));

    // A successful close must allow an independent writer to acquire immediately.
    writer.close().await?;
    let resumed = competing.open_writer(OpenWriterRequest::Resume(id)).await?;
    drop(inherited);
    resumed.close().await?;
    Ok(())
}

/// A second process can read the committed prefix and acquire only after release.
#[tokio::test]
async fn session_lock_survives_independent_processes() -> TestResult {
    if let Some(path) = std::env::var_os("OXIDE_SQLITE_TEST_PATH") {
        let id: SessionId = std::env::var("OXIDE_SQLITE_TEST_ID")?.parse()?;
        let store = SqliteStore::open(path).await?;
        assert_eq!(store.metadata(id.clone()).await?.last_sequence.0.get(), 1);
        let result = store.open_writer(OpenWriterRequest::Resume(id)).await;
        if std::env::var("OXIDE_SQLITE_PHASE")? == "held" {
            assert!(matches!(result, Err(StoreError::Busy(_))));
        } else {
            result?.close().await?;
        }
        return Ok(());
    }
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("locks.db");
    let store = Arc::new(SqliteStore::open(&path).await?);
    let session = Session::create(store.clone()).await?;
    let id = session.id();
    let child = |phase: &str| -> TestResult {
        let output = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "core::persistence::sqlite::tests::session_lock_survives_independent_processes",
            ])
            .env("OXIDE_SQLITE_TEST_PATH", &path)
            .env("OXIDE_SQLITE_TEST_ID", id.as_str())
            .env("OXIDE_SQLITE_PHASE", phase)
            .output()?;
        assert!(
            output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
            "{output:?}"
        );
        Ok(())
    };
    child("held")?;
    // Another session can make progress even with this lease held.
    let second = Session::create(Arc::new(SqliteStore::open(&path).await?)).await?;
    let page = store
        .list_sessions(SessionQuery {
            after: None,
            limit: NonZeroUsize::MIN,
        })
        .await?;
    assert_eq!(page.next, Some(id.clone()));
    let last = store
        .list_sessions(SessionQuery {
            after: page.next,
            limit: NonZeroUsize::MIN,
        })
        .await?;
    assert_eq!(last.sessions[0].id, second.id());
    assert!(last.next.is_none());
    second.close().await?;
    session.close().await?;
    child("released")
}

/// Never initialize an unrelated database or silently downgrade its schema.
#[tokio::test]
async fn foreign_catalog_and_future_version_are_rejected() -> TestResult {
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("foreign.db");
    let other = Connection::open(&path)?;
    other.execute("CREATE TABLE unrelated(value TEXT)")?;
    assert!(matches!(
        SqliteStore::open(&path).await,
        Err(StoreError::Invalid(_))
    ));
    other.execute("PRAGMA application_id=0x414F5844; PRAGMA user_version=2")?;
    assert!(matches!(
        SqliteStore::open(&path).await,
        Err(StoreError::Invalid(_))
    ));
    assert_eq!(database::scalar(&other, "PRAGMA user_version")?, 2);
    Ok(())
}

/// Pause the worker, cancel a queued append, and release the caller's lease.
/// The queued job must still exclude a competing writer until commit.
#[tokio::test]
async fn cancelled_waiter_preserves_lease_and_exact_retry() -> TestResult {
    let root = tempfile::tempdir()?;
    let path = root.path().join("cancel.db");
    let owner = Arc::new(SqliteStore::open(&path).await?);
    let other = SqliteStore::open(&path).await?;
    let session = Session::create(owner.clone()).await?;
    let id = session.id();
    session.close().await?;
    let mut writer = owner
        .open_writer(OpenWriterRequest::Resume(id.clone()))
        .await?;
    // The last queued job must also explicitly unlock when the writer is dropped.
    #[cfg(target_os = "linux")]
    let inherited = writer.lease.duplicate_descriptor()?;
    let batch = RecordBatch::new(
        id.clone(),
        BatchId::fresh(),
        1,
        vec![SessionRecord::Renamed("confirmed\0title".into())],
    )?;
    // FIFO order makes this independent of thread scheduling and disk latency.
    let (release, gate) = oneshot::channel();
    owner
        .job_sender
        .send(Box::new(move |_| {
            let _ = gate.blocking_recv();
        }))
        .await
        .map_err(|_| StoreError::Closed)?;
    {
        let mut append = std::pin::pin!(writer.append_batch(&batch));
        assert!(futures_util::poll!(append.as_mut()).is_pending());
    }
    drop(writer);
    assert!(matches!(
        other
            .open_writer(OpenWriterRequest::Resume(id.clone()))
            .await,
        Err(StoreError::Busy(_))
    ));
    release.send(()).map_err(|()| StoreError::Closed)?;
    // Metadata is queued behind the append, so this also waits for its lock release.
    let meta = owner.metadata(id.clone()).await?;
    assert_eq!(meta.title.as_deref(), Some("confirmed\0title"));
    let mut resumed = other
        .open_writer(OpenWriterRequest::Resume(id.clone()))
        .await?;
    #[cfg(target_os = "linux")]
    drop(inherited);
    assert_eq!(resumed.append_batch(&batch).await?, batch.receipt());
    assert_eq!(
        other.metadata(id).await?.last_sequence,
        batch.receipt().last
    );
    resumed.close().await?;
    Ok(())
}
