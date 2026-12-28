//! Each tool call owns an explicit context shared by its hooks and execution.
//! Only request IDs, durations and outcomes enter the tool result. The router
//! owns pending replies and releases waiters on cancellation.

use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::time::Instant;

use tokio::sync::{mpsc, oneshot};

use super::event_sender::EventSender;
use super::response_router::{ResponseRouter, next_request_id};
use super::{AgentEvent, InterventionOption, InterventionRequest, InterventionResponse};
use crate::events::{Intervention, InterventionOutcome};

/// Errors that can occur during an intervention request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InterventionError {
    /// The user did not respond within the timeout.
    Timeout,
    /// No UI was available or the reply route was cancelled.
    Disconnected,
}

/// Remove an outstanding route even when its future is dropped mid-wait.
struct PendingReply<'a> {
    /// Router shared with the command handle.
    router: &'a ResponseRouter,
    /// Unique ID registered before the UI event was sent.
    request_id: &'a str,
}

impl Drop for PendingReply<'_> {
    fn drop(&mut self) {
        self.router.unregister(self.request_id);
    }
}

/// Per-call routing and child accounting, without retaining the argument payload.
struct ActiveInvocation {
    /// Correlates previews with an invocation, including repeated calls.
    id: String,
    /// Name shown in the UI.
    name: String,
    /// Bounded usage collected after the single child worker has stopped.
    child: Option<crate::events::ChildRun>,
}

/// Close progress on return, panic or cancellation of the dispatch future.
pub(super) struct ActiveCall(
    /// Context passed to the selected executor.
    pub(super) ToolContext,
);

impl Drop for ActiveCall {
    fn drop(&mut self) {
        if let Some(state) = &self.0.invocation {
            *state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }
}

/// One invocation's UI connection and intervention history.
///
/// Clone this handle into a worker and finish that work before the
/// call returns. The engine collects the history once at the terminal result.
/// Use a fresh default context for each standalone call without a UI.
#[derive(Clone, Default)]
pub struct ToolContext {
    /// The owning agent's reply router, shared across calls.
    router: Arc<ResponseRouter>,
    /// Absent for runs without a UI.
    pub(super) events: EventSender,
    /// Execution and its clones share a single scope, closed before result delivery.
    invocation: Option<Arc<Mutex<Option<ActiveInvocation>>>>,
    /// Only clones of this invocation share the log. Never lock while waiting.
    interventions: Arc<Mutex<Vec<Intervention>>>,
}

impl ToolContext {
    /// Start an empty history for one call using the current run's UI channel.
    pub fn new(
        router: Arc<ResponseRouter>,
        events: Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Self {
        Self::for_run(router, EventSender::new(events))
    }

    /// Share preview limits across calls while keeping separate intervention logs.
    pub(super) fn for_run(router: Arc<ResponseRouter>, events: EventSender) -> Self {
        Self {
            router,
            events,
            invocation: None,
            interventions: Arc::default(),
        }
    }

    /// Report a best-effort preview without blocking on UI delivery.
    /// Calls outside active execution or without a UI safely produce no events.
    pub fn progress(&self, message: impl Into<String>) {
        // Convert before locking. Serialize the short send with scope closure.
        let message = message.into();
        if let Some(state) = &self.invocation
            && let Some(call) = state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .as_ref()
        {
            self.events.tool_progress(&call.id, &call.name, message);
        }
    }

    /// Share the approval history, but give execution its own progress lifetime.
    pub(super) fn executing(&self, call: &crate::provider::ToolCall) -> ActiveCall {
        ActiveCall(Self {
            invocation: Some(Arc::new(Mutex::new(Some(ActiveInvocation {
                id: call.id.clone(),
                name: call.function.name.clone(),
                child: None,
            })))),
            ..self.clone()
        })
    }

    /// Attach this invocation's sole child summary after its worker stops.
    pub(crate) fn record_child(&self, child: crate::events::ChildRun) {
        // Standalone calls have no parent ledger. A retained context cannot
        // attach a summary after the agent has closed its invocation.
        if let Some(state) = &self.invocation
            && let Some(call) = state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .as_mut()
        {
            call.child = Some(child);
        }
    }

    /// Move child accounting to the parent result exactly once.
    pub(crate) fn take_child_summary(&self) -> Option<crate::events::ChildRun> {
        self.invocation
            .as_ref()?
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_mut()?
            .child
            .take()
    }

    /// Ask the UI and record the outcome, including timeouts and disconnects.
    /// Await a single reply without reserving a thread. Dropping the future
    /// withdraws the request without recording an outcome.
    /// Without a live UI, return [`InterventionError::Disconnected`] immediately.
    ///
    /// # Panics
    /// Waiting for a live UI requires a Tokio runtime with timers enabled.
    ///
    /// ```
    /// use agent_oxide::{ToolContext, engine::intervention::InterventionError};
    /// use std::time::Duration;
    /// # async fn example() {
    /// let ctx = ToolContext::default();
    /// let reply = ctx.request_intervention("Continue?".into(), String::new(),
    ///     vec!["Yes".into()], Duration::from_secs(1)).await;
    /// assert!(matches!(reply, Err(InterventionError::Disconnected)));
    /// # }
    /// ```
    pub async fn request_intervention(
        &self,
        title: String,
        description: String,
        options: Vec<InterventionOption>,
        timeout: Duration,
    ) -> Result<InterventionResponse, InterventionError> {
        let request_id = next_request_id();
        let request = InterventionRequest {
            request_id: request_id.clone(),
            title,
            description,
            options,
        };
        let started = Instant::now();
        let result = self.wait_for_reply(request, timeout).await;
        let outcome = match &result {
            Ok(response) => response.chosen.map_or(
                InterventionOutcome::Dismissed,
                InterventionOutcome::Selected,
            ),
            Err(InterventionError::Timeout) => InterventionOutcome::TimedOut,
            Err(InterventionError::Disconnected) => InterventionOutcome::Disconnected,
        };
        let record = Intervention {
            request_id,
            elapsed: started.elapsed(),
            outcome,
        };
        self.interventions
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .push(record);
        result
    }

    /// Register before sending so even an immediate reply finds its receiver.
    /// Always remove the route after delivery, cancellation or timeout.
    async fn wait_for_reply(
        &self,
        request: InterventionRequest,
        timeout: Duration,
    ) -> Result<InterventionResponse, InterventionError> {
        let events = self
            .events
            .channel()
            .ok_or(InterventionError::Disconnected)?;
        let request_id = request.request_id.clone();
        let (sender, receiver) = oneshot::channel();
        if !self.router.register(request_id.clone(), sender) {
            return Err(InterventionError::Disconnected);
        }
        let _pending = PendingReply {
            router: &self.router,
            request_id: &request_id,
        };
        events
            .send(AgentEvent::InterventionRequired(request))
            .map_err(|_| InterventionError::Disconnected)?;

        // A UI can send its answer and close immediately. Prefer that answer
        // when both notifications are ready on the same poll.
        tokio::select! {
            biased;
            reply = receiver => reply.map_err(|_| InterventionError::Disconnected),
            _ = events.closed() => Err(InterventionError::Disconnected),
            _ = tokio::time::sleep(timeout) => Err(InterventionError::Timeout),
        }
    }

    /// Move the completed history into the engine's tool result exactly once.
    pub(crate) fn take_interventions(&self) -> Vec<Intervention> {
        let mut records = self
            .interventions
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        std::mem::take(&mut *records)
    }
}

/// Ask a standalone question without attaching it to an engine tool result.
/// Await a reply, timeout or disconnection. Requires Tokio timers whenever
/// the UI is live. Dropping the future withdraws its route. Use
/// [`ToolContext::request_intervention`] to include the outcome in the call history.
pub async fn request_intervention(
    response_router: &Arc<ResponseRouter>,
    agent_tx: &mpsc::UnboundedSender<AgentEvent>,
    title: String,
    description: String,
    options: Vec<InterventionOption>,
    timeout: Duration,
) -> Result<InterventionResponse, InterventionError> {
    ToolContext::new(response_router.clone(), Some(agent_tx.clone()))
        .request_intervention(title, description, options, timeout)
        .await
}

#[cfg(test)]
mod tests {
    use super::InterventionResponse;
    use super::*;

    /// Retained handles cannot send late previews or consume another call's budget.
    #[test]
    fn progress_is_scoped_to_active_calls_and_the_shared_budget() {
        use crate::provider::{ToolCall, ToolCallFunction, ToolCallKind};
        let (sender, mut receiver) = mpsc::unbounded_channel();
        let events = EventSender::new(Some(sender)).for_run(Some(2));
        let ctx = ToolContext::for_run(Arc::default(), events);
        let call = |id: &str| ToolCall {
            index: 0,
            id: id.into(),
            kind: ToolCallKind::Function,
            function: ToolCallFunction {
                name: "echo".into(),
                arguments: "{}".into(),
            },
        };
        ctx.progress("outside");
        let first = ctx.executing(&call("a"));
        let second = ctx.executing(&call("b"));
        let retained = first.0.clone();
        retained.progress("first");
        drop(first);
        retained.progress("late");
        second.0.progress("second");
        second.0.progress("over budget");
        for (expected_id, expected_text) in [("a", "first"), ("b", "second")] {
            assert!(
                matches!(receiver.try_recv(), Ok(AgentEvent::ToolProgress { id, name, message })
                if id == expected_id && name == "echo" && message == expected_text)
            );
        }
        assert!(receiver.try_recv().is_err());
    }

    fn make_router() -> Arc<ResponseRouter> {
        Arc::new(ResponseRouter::new())
    }

    fn make_agent_channel() -> (
        mpsc::UnboundedSender<AgentEvent>,
        mpsc::UnboundedReceiver<AgentEvent>,
    ) {
        mpsc::unbounded_channel()
    }

    /// Closing the receiver before submission must fail immediately.
    #[tokio::test]
    async fn closed_ui_returns_disconnected() {
        let (tx, rx) = make_agent_channel();
        drop(rx);
        let result = request_intervention(
            &make_router(),
            &tx,
            "Test?".into(),
            String::new(),
            vec![],
            Duration::from_secs(60),
        )
        .await;
        assert!(matches!(result, Err(InterventionError::Disconnected)));
    }

    /// Run a prompt and its UI on the same worker. A queued answer wins
    /// even if the UI disconnects before the waiting task runs again.
    #[tokio::test]
    async fn immediate_reply_survives_ui_close() {
        let router = make_router();
        let (tx, mut rx) = make_agent_channel();
        let ctx = ToolContext::new(router.clone(), Some(tx));
        let prompt = ctx.request_intervention(
            "Continue?".into(),
            String::new(),
            vec!["Yes".into()],
            Duration::from_secs(5),
        );
        let ui = async move {
            let Some(AgentEvent::InterventionRequired(request)) = rx.recv().await else {
                return false;
            };
            router.route(
                &request.request_id,
                InterventionResponse {
                    chosen: Some(0),
                    custom_text: None,
                },
            )
        };
        let (answer, delivered) = tokio::join!(prompt, ui);
        assert!(delivered);
        assert!(matches!(answer, Ok(response) if response.chosen == Some(0)));
        assert!(matches!(
            ctx.take_interventions().as_slice(),
            [Intervention {
                outcome: InterventionOutcome::Selected(0),
                ..
            }]
        ));
    }

    /// Exercise all exit paths against the actual registered ID. Registering
    /// it again would panic if cancellation left an entry behind.
    #[tokio::test(start_paused = true)]
    async fn timeout_disconnect_and_dropped_future_release_routes() {
        for outcome in [
            Some(InterventionError::Timeout),
            Some(InterventionError::Disconnected),
            None,
        ] {
            let router = make_router();
            let (tx, mut rx) = make_agent_channel();
            let ctx = ToolContext::new(router.clone(), Some(tx));
            let mut prompt = Box::pin(ctx.request_intervention(
                "Continue?".into(),
                String::new(),
                vec![],
                Duration::from_secs(5),
            ));
            assert!(futures_util::poll!(&mut prompt).is_pending());
            let Ok(AgentEvent::InterventionRequired(request)) = rx.try_recv() else {
                panic!("missing request");
            };
            match outcome {
                Some(error) => {
                    if error == InterventionError::Disconnected {
                        drop(rx);
                    }
                    assert_eq!(prompt.await.err(), Some(error));
                    assert_eq!(ctx.take_interventions().len(), 1);
                }
                None => {
                    drop(prompt);
                    assert!(ctx.take_interventions().is_empty());
                }
            }
            let (sender, _receiver) = oneshot::channel();
            assert!(router.register(request.request_id, sender));
        }
    }
}
