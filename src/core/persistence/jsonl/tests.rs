//! Contract, recovery, disk faults and process isolation.
use super::*;
use std::num::NonZeroUsize;

/// Inspect a file even when Windows cannot open it for FlushFileBuffers.
/// An incomplete line must survive the read byte-for-byte, without a backup.
#[tokio::test]
async fn read_only_inspection_never_claims_a_writer_or_repairs_a_tail()
-> Result<(), Box<dyn std::error::Error>> {
    let root = tempfile::tempdir()?;
    let reader = Arc::new(JsonlStore::open_read_only(root.path()));
    assert!(matches!(
        Session::create(reader.clone()).await,
        Err(StoreError::Invalid(_))
    ));
    assert_eq!(fs::read_dir(root.path())?.count(), 0);
    let session = Session::create(Arc::new(JsonlStore::new(root.path()))).await?;
    let id = session.id();
    assert!(matches!(
        reader.metadata(id.clone()).await,
        Err(StoreError::Busy(_))
    ));
    session.close().await?;
    let path = root.path().join(format!("{}.jsonl", id.as_str()));
    let original = fs::metadata(&path)?.permissions();
    let mut protected = original.clone();
    protected.set_readonly(true);
    fs::set_permissions(&path, protected)?;
    let result = load_trajectory(reader.as_ref(), id.clone()).await;
    fs::set_permissions(&path, original)?;
    assert_eq!(result?.batches.len(), 1);
    assert!(matches!(
        Session::open(reader.clone(), id.clone()).await,
        Err(StoreError::Invalid(_))
    ));
    OpenOptions::new()
        .append(true)
        .open(&path)?
        .write_all(b"{")?;
    let damaged = fs::read(&path)?;
    assert!(matches!(
        reader.metadata(id).await,
        Err(StoreError::IncompleteTail(..))
    ));
    assert_eq!(fs::read(&path)?, damaged);
    assert_eq!(fs::read_dir(root.path())?.count(), 1);
    Ok(())
}

#[tokio::test]
async fn jsonl_passes_shared_contract() {
    let root = tempfile::tempdir().unwrap();
    crate::persistence::tests::writer_contract(&JsonlStore::new(root.path())).await;
}

/// Filesystem timestamps can tie. Check pagination against the actual first
/// page rather than assuming two back-to-back creates have distinct times.
#[tokio::test]
async fn listing_skips_unrelated_files_and_resumes_after_known_cursor()
-> Result<(), Box<dyn std::error::Error>> {
    let root = tempfile::tempdir()?;
    let store = Arc::new(JsonlStore::new(root.path()));
    let page = |after| {
        store.list_sessions(SessionQuery {
            after,
            limit: NonZeroUsize::MIN,
        })
    };
    assert!(page(None).await?.sessions.is_empty());
    std::fs::write(root.path().join("unrelated.jsonl"), b"unrelated")?;
    let mut expected = std::collections::HashSet::new();
    for _ in 0..2 {
        let session = Session::create(store.clone()).await?;
        expected.insert(session.id());
        session.close().await?;
    }
    let first = page(None).await?;
    assert_eq!(first.sessions.len(), 1);
    assert_eq!(first.next.as_ref(), Some(&first.sessions[0].id));
    assert!(expected.remove(&first.sessions[0].id));
    let last = page(first.next).await?;
    assert_eq!(last.sessions.len(), 1);
    assert!(expected.remove(&last.sessions[0].id));
    assert!(last.next.is_none());
    assert!(matches!(
        page(Some(SessionId::fresh())).await,
        Err(StoreError::Invalid(_))
    ));
    Ok(())
}

/// Create a new log and release its initial writer.
async fn empty(store: &JsonlStore) -> SessionId {
    let session = Session::create(Arc::new(store.clone())).await.unwrap();
    let id = session.id();
    session.close().await.unwrap();
    id
}

/// Duplicate the actual descriptor under its lock. This shares the Linux flock
/// just like a child between fork and exec, without relying on process timing.
#[cfg(target_os = "linux")]
fn duplicate_session_file(store: &JsonlStore, id: &SessionId) -> Result<File, StoreError> {
    store.read(id, |_, file, path| {
        file.try_clone()
            .map_err(io_error("duplicate session file", path))
    })
}

/// A read through the live writer must leave its exclusive lock held until close.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn close_releases_exclusive_lock_while_a_duplicate_is_open()
-> Result<(), Box<dyn std::error::Error>> {
    let root = tempfile::tempdir()?;
    let store = Arc::new(JsonlStore::new(root.path()));
    let session = Session::create(store.clone()).await?;
    let id = session.id();
    let inherited = duplicate_session_file(&store, &id)?;

    // An independent store must contend on the OS lock, bypassing the shared map.
    let independent = Arc::new(JsonlStore::new(root.path()));
    assert!(matches!(
        Session::open(independent.clone(), id.clone()).await,
        Err(StoreError::Busy(busy)) if busy == id
    ));
    session.close().await?;
    let reopened = Session::open(independent, id).await?;
    drop(inherited);
    reopened.close().await?;
    Ok(())
}

/// A cold read must release its shared lock even if another descriptor survives it.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn completed_read_allows_a_writer_while_a_duplicate_is_open()
-> Result<(), Box<dyn std::error::Error>> {
    let root = tempfile::tempdir()?;
    let store = JsonlStore::new(root.path());
    let id = empty(&store).await;
    let inherited = duplicate_session_file(&store, &id)?;
    let writer = store.open_writer(OpenWriterRequest::Resume(id)).await?;
    drop(inherited);
    writer.close().await?;
    Ok(())
}

/// Exercise the OS write error path with a read-only descriptor.
#[tokio::test]
async fn failed_write_never_advances_the_confirmed_prefix() -> Result<(), Box<dyn std::error::Error>>
{
    let root = tempfile::tempdir()?;
    let store = JsonlStore::new(root.path());
    let id = empty(&store).await;
    let mut writer = store
        .open_writer(OpenWriterRequest::Resume(id.clone()))
        .await?;
    let rename = RecordBatch::new(
        id.clone(),
        BatchId::fresh(),
        1,
        vec![SessionRecord::Renamed("never published".into())],
    )?;
    // Keep the real descriptor locked while the write uses a read-only file.
    let read_only = File::open(&writer.path)?;
    let lease = std::mem::replace(lock(&writer.file)?.active()?, read_only);
    assert!(matches!(
        writer.append_batch(&rename).await,
        Err(StoreError::Uncertain(_))
    ));
    *lock(&writer.file)?.active()? = lease;
    assert_eq!(store.metadata(id.clone()).await?.title, None);
    // A cancelled append may still have a queued blocking task. Its reference
    // must neither prolong the lock nor permit writes after an uncertain close.
    let queued_file = writer.file.clone();
    assert!(matches!(
        writer.close().await,
        Err(StoreError::Uncertain(_))
    ));
    let mut writer = store.open_writer(OpenWriterRequest::Resume(id)).await?;
    assert!(matches!(
        lock(&queued_file)?.active(),
        Err(StoreError::Closed)
    ));
    assert_eq!(writer.append_batch(&rename).await?, rename.receipt());
    writer.close().await?;
    Ok(())
}

/// The file must be append-only on retries. Never expose a frame before sync.
#[tokio::test]
async fn uncertain_writes_reconcile_or_preserve_incomplete_tail() {
    let root = tempfile::tempdir().unwrap();
    let store = JsonlStore::new(root.path());
    let id = empty(&store).await;
    let mut writer = store
        .open_writer(OpenWriterRequest::Resume(id.clone()))
        .await
        .unwrap();
    let rename = |previous| {
        RecordBatch::new(
            id.clone(),
            BatchId::fresh(),
            previous,
            vec![SessionRecord::Renamed("title".into())],
        )
        .unwrap()
    };
    let first = rename(1);
    lock(&writer.session_state).unwrap().fault = Some(Fault::LostAck);
    assert!(matches!(
        writer.append_batch(&first).await,
        Err(StoreError::Uncertain(_))
    ));
    assert_eq!(
        store
            .metadata(id.clone())
            .await
            .unwrap()
            .last_sequence
            .0
            .get(),
        1
    );
    assert!(matches!(
        writer.append_batch(&rename(1)).await,
        Err(StoreError::Uncertain(_))
    ));
    assert_eq!(writer.append_batch(&first).await.unwrap(), first.receipt());
    lock(&writer.session_state).unwrap().fault = Some(Fault::Partial);
    let next = rename(2);
    assert!(matches!(
        writer.append_batch(&next).await,
        Err(StoreError::Uncertain(_))
    ));
    assert_eq!(
        store
            .metadata(id.clone())
            .await
            .unwrap()
            .last_sequence
            .0
            .get(),
        2
    );
    assert!(matches!(
        writer.close().await,
        Err(StoreError::Uncertain(_))
    ));
    assert!(matches!(
        store.metadata(id.clone()).await,
        Err(StoreError::IncompleteTail(_, _))
    ));
    let mut recovered = store
        .open_writer(OpenWriterRequest::Resume(id.clone()))
        .await
        .unwrap();
    recovered.append_batch(&next).await.unwrap();
    recovered.close().await.unwrap();
    let history = load_trajectory(&store, id.clone()).await.unwrap();
    assert_eq!(history.batches.len(), 3);
    let backup = fs::read_dir(root.path())
        .unwrap()
        .flatten()
        .map(|entry| entry.path())
        .find(|path| {
            path.extension()
                .is_some_and(|extension| extension == "partial")
        })
        .unwrap();
    let line = codec::encode(&next, MAX_FRAME).unwrap();
    assert_eq!(fs::read(backup).unwrap(), line[..line.len() / 2]);
}

/// A complete bad frame is neither ignored nor truncated, even at EOF.
#[tokio::test]
async fn checksum_version_sequence_and_malformed_lines_stop_recovery() {
    let root = tempfile::tempdir().unwrap();
    let store = JsonlStore::new(root.path());
    let id = empty(&store).await;
    let path = store.path(&id);
    let original = fs::read(&path).unwrap();
    let batch = RecordBatch::new(
        id.clone(),
        BatchId::fresh(),
        1,
        vec![SessionRecord::Renamed("abcd".into())],
    )
    .unwrap();
    let valid = String::from_utf8(codec::encode(&batch, MAX_FRAME).unwrap()).unwrap();
    let reframe = |text: String| {
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        let payload = value["batch"].to_string();
        format!(
            "{{\"crc32\":{},\"batch\":{payload}}}\n",
            crc32fast::hash(payload.as_bytes())
        )
    };
    for suffix in [
        "{}\n".into(),
        valid.replace("abcd", "wxyz"),
        reframe(valid.replace("\"schema_version\":1", "\"schema_version\":99")),
        reframe(valid.replace(
            "\"expected_last_sequence\":1",
            "\"expected_last_sequence\":7",
        )),
    ] {
        let damaged = [original.as_slice(), suffix.as_bytes()].concat();
        fs::write(&path, &damaged).unwrap();
        let result = Session::open(Arc::new(store.clone()), id.clone()).await;
        assert!(matches!(
            result,
            Err(StoreError::Corrupt(_, 2) | StoreError::UnsupportedVersion(_, 2, 99))
        ));
        assert_eq!(fs::read(&path).unwrap(), damaged);
    }
}

/// Refuse oversized writes before touching the file. Reads have no creation side effect.
#[tokio::test]
async fn size_limit_and_missing_session_leave_disk_unchanged() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("sessions");
    let store = JsonlStore::new(&path).with_max_batch_bytes(NonZeroUsize::new(512).unwrap());
    assert!(matches!(
        store.metadata(SessionId::fresh()).await,
        Err(StoreError::Missing(_))
    ));
    assert!(!path.exists());
    let id = empty(&store).await;
    let before = fs::read(store.path(&id)).unwrap();
    let mut writer = store
        .open_writer(OpenWriterRequest::Resume(id.clone()))
        .await
        .unwrap();
    let batch = RecordBatch::new(
        id.clone(),
        BatchId::fresh(),
        1,
        vec![SessionRecord::Renamed("x".repeat(1024))],
    )
    .unwrap();
    assert!(matches!(
        writer.append_batch(&batch).await,
        Err(StoreError::TooLarge { .. })
    ));
    writer.close().await.unwrap();
    assert_eq!(fs::read(store.path(&id)).unwrap(), before);
}

/// A genuine second test process must fail while the lease is held, then reopen
/// the exact UUID, inspect the first turn and append a second one.
#[tokio::test]
async fn second_process_resumes_only_after_close() {
    use crate::{Agent, DeepSeekClient, Message, Role};
    if let Ok(directory) = std::env::var("OXIDE_JSONL_TEST_ROOT") {
        let store = Arc::new(JsonlStore::new(directory));
        let id = std::env::var("OXIDE_JSONL_TEST_ID")
            .unwrap()
            .parse::<SessionId>()
            .unwrap();
        if std::env::var("OXIDE_JSONL_TEST_PHASE").unwrap() == "busy" {
            assert!(matches!(
                Session::open(store.clone(), id.clone()).await,
                Err(StoreError::Busy(_))
            ));
            assert!(matches!(store.metadata(id).await, Err(StoreError::Busy(_))));
        } else {
            let session = Session::open(store, id).await.unwrap();
            assert_eq!(
                session.memory().messages(),
                [Message::new(Role::User, "first\n第一轮")]
            );
            let agent = Agent::builder(DeepSeekClient::new("unused"), "m")
                .session(session)
                .max_steps(0)
                .build()
                .unwrap();
            assert!(matches!(
                agent.run("second").await,
                Err(crate::AgentError::MaxStepsReached(0))
            ));
            agent.close().await.unwrap();
        }
        return;
    }
    let root = tempfile::tempdir().unwrap();
    let store = Arc::new(JsonlStore::new(root.path()));
    let session = Session::create(store.clone()).await.unwrap();
    let id = session.id();
    let agent = Agent::builder(DeepSeekClient::new("unused"), "m")
        .session(session)
        .max_steps(0)
        .build()
        .unwrap();
    assert!(agent.run("first\n第一轮").await.is_err());
    let child = |phase: &str| {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "core::persistence::jsonl::tests::second_process_resumes_only_after_close",
            ])
            .env("OXIDE_JSONL_TEST_ROOT", root.path())
            .env("OXIDE_JSONL_TEST_ID", id.as_str())
            .env("OXIDE_JSONL_TEST_PHASE", phase)
            .output()
            .unwrap();
        assert!(
            output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
            "{output:?}"
        );
    };
    child("busy");
    agent.close().await.unwrap();
    child("resume");
    let memory = restore_memory(store.as_ref(), id).await.unwrap();
    assert_eq!(
        memory.messages(),
        [
            Message::new(Role::User, "first\n第一轮"),
            Message::new(Role::User, "second")
        ]
    );
    assert_eq!(fs::read_dir(root.path()).unwrap().count(), 1);
}
