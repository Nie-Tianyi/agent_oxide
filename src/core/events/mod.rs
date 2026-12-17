//! The engine owns run identities and sends execution facts to an optional
//! recorder before notifying observers. No worker, filesystem or global subscriber
//! is installed. A recorder failure stops the run. UI tokens stay on AgentEvent.
//!
//! ```
//! use agent_oxide::events::{EngineEvent, EventObserver};
//! use agent_oxide::{Agent, DeepSeekClient};
//! struct Printer;
//! impl EventObserver for Printer {
//!     fn on_event(&self, event: &EngineEvent) { println!("{}", event.run_id); }
//! }
//! # fn example(client: DeepSeekClient) -> Result<(), agent_oxide::AgentError> {
//! let agent = Agent::builder(client, "model").observer(std::sync::Arc::new(Printer)).build()?;
//! # Ok(())
//! # }
//! ```

use futures_util::future::BoxFuture;
use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
};
use uuid::Uuid;

/// Stable identity of one engine context, shared with string-based hooks.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct SessionId(Arc<str>);

impl std::str::FromStr for SessionId {
    type Err = uuid::Error;
    /// Parse a UUID and normalize it before it can become a filename.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Ok(Self(Uuid::parse_str(value)?.to_string().into()))
    }
}

impl SessionId {
    /// Generate a new session without opening storage.
    pub fn fresh() -> Self {
        Self(Uuid::new_v4().to_string().into())
    }
    /// Borrow the canonical UUID for the duration of a hook call.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Define distinct UUID types so a batch cannot be mistaken for a run.
macro_rules! identity {
    ($name:ident,$description:literal) => {
        #[doc=$description]
        #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, serde::Serialize, serde::Deserialize)]
        pub struct $name(Uuid);
        impl $name {
            /// Allocate a random version-four UUID without shared engine state.
            pub fn fresh() -> Self {
                Self(Uuid::new_v4())
            }
        }
        impl std::str::FromStr for $name {
            type Err = uuid::Error;
            /// Restore a typed identity from its UUID representation.
            fn from_str(value: &str) -> Result<Self, Self::Err> {
                Uuid::parse_str(value).map(Self)
            }
        }
        impl std::fmt::Display for $name {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                std::fmt::Display::fmt(&self.0, formatter)
            }
        }
    };
}
identity!(
    RunId,
    "Identity of one invocation, independent of the session lifetime."
);
identity!(BatchId, "Idempotency key for one ordered commit.");

/// One-based position in a single session's durable log.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct SequenceNumber(pub NonZeroU64);

/// An execution fact shared by the recorder and observers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EngineEvent {
    /// Context that owns this run.
    pub session_id: SessionId,
    /// Invocation that produced this fact.
    pub run_id: RunId,
    /// Lifecycle transition, independent of UI delivery.
    pub kind: EventKind,
}

identity!(
    MessageId,
    "Stable identity for an original assistant, input or tool message."
);

/// One immutable message body. Cloning a fact shares its payload.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordedMessage {
    /// Session-unique reference used for tool pairing.
    pub id: MessageId,
    /// Original provider-compatible message.
    pub body: Arc<crate::Message>,
}
impl RecordedMessage {
    /// Capture one new body before the engine publishes it.
    pub fn new(message: crate::Message) -> Self {
        Self {
            id: MessageId::fresh(),
            body: Arc::new(message),
        }
    }
}

/// Outcome of a requested tool independent of message publication.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolStatus {
    /// Declined before execution.
    Rejected,
    /// Tool returned an output.
    Succeeded,
    /// Lookup, execution or task failed.
    Failed,
}

mod measurement;
pub use measurement::*;

/// Facts emitted by the engine. Token previews never become records.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum EventKind {
    /// The engine accepted a new invocation.
    RunStarted,
    /// A one-based logical model step is about to start.
    StepStarted(NonZeroUsize),
    /// Confirm a user turn or queued hint before publishing its body.
    Input {
        /// True for a queued hint.
        hint: bool,
        /// New active message.
        message: RecordedMessage,
    },
    /// Logical request after hooks and before provider dispatch.
    LlmRequested {
        /// One-based dispatch within this step.
        attempt: NonZeroUsize,
        /// Number of tool definitions supplied.
        tool_count: usize,
        /// Optional generation limit.
        max_tokens: Option<u32>,
        /// Reasoning setting sent to the provider.
        reasoning_effort: Option<crate::provider::ReasoningEffort>,
        /// Committed context at dispatch. Absent in early v1 recordings.
        context_version: Option<u64>,
        /// One-based logical step.
        step: usize,
        /// Provider model label.
        model: String,
        /// Number of committed messages in this append-only context.
        context_len: usize,
        /// Whether the provider uses a stream.
        streaming: bool,
    },
    /// A hook's independent model call, excluded from the main step budget.
    Auxiliary(AuxiliaryCall),
    /// Failure before accepting an assistant message.
    LlmFailed {
        /// Absent for legacy failures.
        failure: Option<AttemptFailure>,
        /// Logical step of the failure.
        step: usize,
    },
    /// Accepted response. Tool requests remain pending until their group commits.
    LlmCompleted {
        /// Time through the last stream chunk, excluding backoff and persistence.
        elapsed: Option<std::time::Duration>,
        /// Logical step of the response.
        step: usize,
        /// Actual provider finish metadata.
        reason: crate::FinishReason,
        /// Missing usage remains unknown.
        usage: Option<crate::Usage>,
        /// Assistant message including any ordered tool requests.
        message: RecordedMessage,
    },
    /// Approval succeeded. Execution may occur after this commit.
    ToolIntent {
        /// Assistant request identity.
        request: MessageId,
        /// Provider call identifier within that request.
        call_id: String,
    },
    /// One final result, stored once independently of context order.
    ToolResult {
        /// Actual dispatch and origin. Missing in earlier recordings.
        execution: Option<ToolExecution>,
        /// Assistant request identity.
        request: MessageId,
        /// Distinguishes rejection from attempted execution.
        status: ToolStatus,
        /// Tool message with its original call identifier.
        message: RecordedMessage,
    },
    /// Publish the assistant and all results in the request's call order.
    ToolGroupCommitted(MessageId),
    /// Cancellation reached a safe boundary and finish hooks returned.
    RunCancelled,
    /// Ordered context delta confirmed before publication.
    ContextEdited(Arc<crate::memory::ContextPatch>),
    /// A direct application invocation, paired with the usual intent and result.
    UserToolRequested(RecordedMessage),
    /// Finish hooks returned. The execution outcome excludes commit errors.
    RunFinished {
        /// True when the model loop returned a final answer.
        succeeded: bool,
    },
}

impl EngineEvent {
    /// Recovery can regenerate the group marker without writing a second copy.
    pub(crate) fn batch_id(&self) -> BatchId {
        match &self.kind {
            EventKind::ToolGroupCommitted(request) => BatchId(request.0),
            _ => BatchId::fresh(),
        }
    }
}

/// One owned, nonempty commit. The engine currently submits one fact per batch.
#[derive(Clone, Debug)]
pub struct EventBatch {
    /// Stable across clones and recorder retries.
    pub id: BatchId,
    /// Immutable ordered facts from the same session.
    events: Arc<[EngineEvent]>,
}
impl EventBatch {
    /// Inspect the ordered facts without taking ownership of their contents.
    pub fn events(&self) -> &[EngineEvent] {
        &self.events
    }
}

/// Acknowledgement of a contiguous inclusive range in the session log.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct CommitReceipt {
    /// Must match the submitted batch.
    pub batch_id: BatchId,
    /// First committed position.
    pub first: SequenceNumber,
    /// Last committed position.
    pub last: SequenceNumber,
}

/// A failed or uncertain commit. Never assume an unacknowledged batch was lost.
#[derive(Debug, thiserror::Error)]
#[error("commit failed for batch {batch_id} (last confirmed {last_confirmed:?})")]
pub struct RecordError {
    /// Identifies the operation for recovery.
    pub batch_id: BatchId,
    /// Highest known confirmed sequence, if available.
    pub last_confirmed: Option<SequenceNumber>,
    /// Backend cause, kept out of the public error message.
    #[source]
    pub source: Box<dyn std::error::Error + Send + Sync>,
}

/// A synchronous consumer. Never block on I/O or reenter the engine.
pub trait EventObserver: Send + Sync {
    /// Inspect a confirmed fact in registration order.
    fn on_event(&self, event: &EngineEvent);
}

/// The sole reliable consumer configured for an engine context.
pub trait EventRecorder: Send + Sync {
    /// Confirm the complete batch. Dropping the future cannot revoke queued work.
    ///
    /// # Errors
    /// Report failed and uncertain commits with the original batch identity.
    fn commit(&self, event_batch: EventBatch) -> BoxFuture<'_, Result<CommitReceipt, RecordError>>;
}

/// Shared configuration collected by both public builders.
#[derive(Default)]
pub(crate) struct EventDelivery {
    /// Subscribers in registration order.
    pub(crate) observers: Vec<Arc<dyn EventObserver>>,
    /// Retain duplicate registrations until synchronous build validation.
    pub(crate) recorders: Vec<Arc<dyn EventRecorder>>,
}

impl EventDelivery {
    /// Skip even constructing a publish future when no consumers are attached.
    pub(crate) fn enabled(&self) -> bool {
        !self.recorders.is_empty() || !self.observers.is_empty()
    }

    /// Confirm one transition before observation. Cancellation can leave a queued
    /// batch outstanding. Observer panics must never trigger another commit.
    pub(crate) async fn publish(
        &self,
        session_id: &SessionId,
        run_id: RunId,
        kind: EventKind,
    ) -> Result<(), RecordError> {
        let event = self.confirm(session_id, run_id, kind).await?;
        self.observe(&event);
        Ok(())
    }

    /// Confirm a transition whose memory update must precede observer notification.
    pub(crate) async fn confirm(
        &self,
        session_id: &SessionId,
        run_id: RunId,
        kind: EventKind,
    ) -> Result<EngineEvent, RecordError> {
        // Construct payloads only for active consumers.
        let event = EngineEvent {
            session_id: session_id.clone(),
            run_id,
            kind,
        };
        if let Some(recorder) = self.recorders.first() {
            // Each transition currently corresponds to exactly one log entry.
            let id = event.batch_id();
            let receipt = recorder
                .commit(EventBatch {
                    id,
                    events: Arc::from([event.clone()]),
                })
                .await?;
            if receipt.batch_id != id || receipt.first != receipt.last {
                return Err(RecordError {
                    batch_id: id,
                    last_confirmed: None,
                    source: "invalid singleton commit receipt".into(),
                });
            }
        }
        Ok(event)
    }

    /// Notify observers only after releasing the memory write guard.
    pub(crate) fn observe(&self, event: &EngineEvent) {
        for observer in &self.observers {
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| observer.on_event(event)))
                .is_err()
            {
                tracing::error!(run_id=%event.run_id,"event observer panicked");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simulate a successful acknowledgement for a different request.
    struct WrongReceipt;
    impl EventRecorder for WrongReceipt {
        fn commit(&self, _batch: EventBatch) -> BoxFuture<'_, Result<CommitReceipt, RecordError>> {
            Box::pin(async {
                // A valid range cannot compensate for a mismatched identity.
                let first = SequenceNumber(NonZeroU64::MIN);
                Ok(CommitReceipt {
                    batch_id: BatchId::fresh(),
                    first,
                    last: first,
                })
            })
        }
    }

    /// Deliberately fail before the second observer gets its turn.
    struct BrokenObserver;
    impl EventObserver for BrokenObserver {
        fn on_event(&self, _event: &EngineEvent) {
            panic!("injected observer failure")
        }
    }

    /// Count deliveries to detect both lost and repeated notifications.
    #[derive(Default)]
    struct Counter(std::sync::atomic::AtomicUsize);
    impl EventObserver for Counter {
        fn on_event(&self, _event: &EngineEvent) {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Invalid receipts block publication. Observer panics leave later consumers active.
    #[tokio::test]
    async fn invalid_receipts_block_observation_but_observer_panics_are_isolated() {
        use std::sync::atomic::Ordering;
        let counter = Arc::new(Counter::default());
        let mut delivery = EventDelivery {
            observers: vec![Arc::new(BrokenObserver), counter.clone()],
            recorders: vec![Arc::new(WrongReceipt)],
        };
        // The first call stops before either observer sees the fact.
        let session = SessionId::fresh();
        assert!(
            delivery
                .publish(&session, RunId::fresh(), EventKind::RunStarted)
                .await
                .is_err()
        );
        assert_eq!(counter.0.load(Ordering::Relaxed), 0);
        delivery.recorders.clear();
        delivery
            .publish(&session, RunId::fresh(), EventKind::RunStarted)
            .await
            .unwrap();
        assert_eq!(counter.0.load(Ordering::Relaxed), 1);
    }
}
