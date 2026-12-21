//! Storage contract checks shared by all physical backends.
use super::*;
use crate::events::*;
use std::{num::NonZeroUsize, sync::Arc};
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
pub(crate) async fn writer_contract<S: SessionStore>(store: &S) {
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
    let later = RecordBatch::new(id.clone(), BatchId::fresh(), 3, vec![rename("later")]).unwrap();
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
    let stale = RecordBatch::new(id.clone(), BatchId::fresh(), 1, vec![rename("stale")]).unwrap();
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

    assert!(reject_orphan_input(store).await.is_ok());
}

/// Import an otherwise well-formed frame through each backend. Restore
/// must identify the orphan at its exact position before exposing memory.
async fn reject_orphan_input<S: SessionStore>(store: &S) -> Result<(), StoreError> {
    let session_id = SessionId::fresh();
    let mut writer = store
        .open_writer(OpenWriterRequest::CreateNew(creation(&session_id)))
        .await?;
    let run_id = RunId::fresh();
    let record = |kind| {
        SessionRecord::Execution(EngineEvent {
            session_id: session_id.clone(),
            run_id,
            kind,
        })
    };
    let invalid = RecordBatch::new(
        session_id.clone(),
        BatchId::fresh(),
        1,
        vec![
            record(EventKind::RunStarted),
            record(EventKind::Input {
                hint: false,
                message: RecordedMessage::new(crate::Message::tool_result("orphan", "unexpected")),
            }),
        ],
    )?;
    writer.append_batch(&invalid).await?;
    writer.close().await?;
    let history = load_trajectory(store, session_id.clone()).await?;
    assert!(
        matches!(history.restore_memory(), Err(StoreError::Corrupt(id, 3)) if id == session_id)
    );
    Ok(())
}
