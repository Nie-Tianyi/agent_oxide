//! Offline JSONL probe. Each turn commits one 64 KiB tool result through the
//! normal engine. A transparent writer measures every append through sync.
//! The temporary workspace is discarded on exit, including on early errors.
use agent_oxide::{
    Agent, DeepSeekClient,
    events::{CommitReceipt, SessionId},
    jsonl::{JsonlStore, JsonlWriter},
    persistence::{
        OpenWriterRequest, ReadWindow, RecordBatch, RecordPage, Session, SessionMetadata,
        SessionPage, SessionQuery, SessionStore, SessionWriter, StoreError,
    },
    provider::{ToolCall, ToolCallFunction, ToolCallKind},
};
use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

/// Bounded by the number of turns below.
type Samples = Arc<Mutex<Vec<Duration>>>;

/// Preserve the ordinary store behavior while wrapping its writer.
struct MeasuredStore {
    /// The actual filesystem backend.
    store: JsonlStore,
    /// Shared with the reporter after shutdown.
    samples: Samples,
}
/// Timing lives outside the measured append.
struct MeasuredWriter {
    /// Own the exclusive JSONL lease.
    writer: JsonlWriter,
    /// Completed durations only.
    samples: Samples,
}
impl SessionStore for MeasuredStore {
    type Writer = MeasuredWriter;
    async fn open_writer(&self, request: OpenWriterRequest) -> Result<Self::Writer, StoreError> {
        Ok(MeasuredWriter {
            writer: self.store.open_writer(request).await?,
            samples: self.samples.clone(),
        })
    }
    async fn metadata(&self, id: SessionId) -> Result<SessionMetadata, StoreError> {
        self.store.metadata(id).await
    }
    async fn list_sessions(&self, query: SessionQuery) -> Result<SessionPage, StoreError> {
        self.store.list_sessions(query).await
    }
    async fn read_page(&self, window: ReadWindow) -> Result<RecordPage, StoreError> {
        self.store.read_page(window).await
    }
}
impl SessionWriter for MeasuredWriter {
    async fn append_batch(&mut self, batch: &RecordBatch) -> Result<CommitReceipt, StoreError> {
        let started = Instant::now();
        let receipt = self.writer.append_batch(batch).await?;
        let elapsed = started.elapsed();
        self.samples
            .lock()
            .map_err(|_| StoreError::Closed)?
            .push(elapsed);
        Ok(receipt)
    }
    async fn close(self) -> Result<(), StoreError> {
        self.writer.close().await
    }
}

/// Count the actual file growth per turn and time a fresh index and replay.
#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    const TURNS: usize = 128;
    let root = tempfile::tempdir()?;
    let samples = Samples::default();
    let store = Arc::new(MeasuredStore {
        store: JsonlStore::new(root.path()),
        samples: samples.clone(),
    });
    let session = Session::create(store).await?;
    let id = session.id();
    let file = root.path().join(format!("{}.jsonl", id.as_str()));
    let mut agent = Agent::builder(DeepSeekClient::new("unused"), "offline")
        .session(session)
        .build()?;
    let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
    drop(receiver);
    let mut previous = file.metadata()?.len();
    let mut sizes = Vec::new();
    let started = Instant::now();
    for index in 0..TURNS {
        let call = ToolCall {
            index: 0,
            id: format!("call-{index:04}"),
            kind: ToolCallKind::Function,
            function: ToolCallFunction {
                name: "fixture".into(),
                arguments: "{}".into(),
            },
        };
        agent
            .run_user_tool(call, async { Ok("x".repeat(65536)) }, &sender)
            .await?;
        let bytes = file.metadata()?.len();
        sizes.push(bytes - previous);
        previous = bytes;
    }
    let elapsed = started.elapsed();
    agent.close().await?;
    let started = Instant::now();
    let restored = Session::open(Arc::new(JsonlStore::new(root.path())), id).await?;
    let recovery = started.elapsed();
    let count = restored.memory().len();
    restored.close().await?;
    if count != 2 * TURNS {
        return Err("incomplete tool pairs".into());
    }
    let mut timings = samples.lock().map_err(|_| "measurement lock poisoned")?;
    timings.sort_unstable();
    let p95 = timings
        .get((timings.len() * 95).div_ceil(100).saturating_sub(1))
        .ok_or("no appends")?;
    println!(
        "turns={TURNS} bytes={previous} first={} last={} turns/s={:.2} appends={} p95={p95:?} reopen={recovery:?}",
        sizes[0],
        sizes[TURNS - 1],
        TURNS as f64 / elapsed.as_secs_f64(),
        timings.len()
    );
    Ok(())
}
