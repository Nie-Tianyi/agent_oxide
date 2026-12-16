//! The engine owns run identities and sends small lifecycle facts to an optional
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
        #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
        pub struct $name(Uuid);
        impl $name {
            /// Allocate a random version-four UUID without shared engine state.
            pub fn fresh() -> Self {
                Self(Uuid::new_v4())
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

/// A body-free execution fact shared by the recorder and observers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EngineEvent {
    /// Context that owns this run.
    pub session_id: SessionId,
    /// Invocation that produced this fact.
    pub run_id: RunId,
    /// Lifecycle transition, independent of UI delivery.
    pub kind: EventKind,
}

/// Lifecycle facts supported before full message recording is available.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EventKind {
    /// The engine accepted a new invocation.
    RunStarted,
    /// A one-based logical model step is about to start.
    StepStarted(NonZeroUsize),
    /// Finish hooks returned. The execution outcome excludes commit errors.
    RunFinished {
        /// True when the model loop returned a final answer.
        succeeded: bool,
    },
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
#[derive(Debug, Clone, Copy)]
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
        // Construct payloads only for active consumers.
        let event = EngineEvent {
            session_id: session_id.clone(),
            run_id,
            kind,
        };
        if let Some(recorder) = self.recorders.first() {
            // Each transition currently corresponds to exactly one log entry.
            let id = BatchId::fresh();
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
        for observer in &self.observers {
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| observer.on_event(&event)))
                .is_err()
            {
                tracing::error!(%run_id,"event observer panicked");
            }
        }
        Ok(())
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
