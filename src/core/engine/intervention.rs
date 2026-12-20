//! Each tool call owns an explicit context shared by its hooks and execution.
//! Only request IDs, durations and outcomes enter the tool result. The router
//! owns pending replies and releases waiters on cancellation.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::sync::mpsc;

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

/// One invocation's UI connection and intervention history.
///
/// Clone this handle into a stream or worker and finish that work before the
/// stream ends. The engine collects the history once at the terminal result.
/// Use a fresh default context for each standalone call without a UI.
#[derive(Clone, Default)]
pub struct ToolContext {
    /// The owning agent's reply router, shared across calls.
    router: Arc<ResponseRouter>,
    /// Absent for runs without a UI.
    pub(super) events: EventSender,
    /// Only clones of this invocation share the log. Never lock while waiting.
    interventions: Arc<Mutex<Vec<Intervention>>>,
}

impl ToolContext {
    /// Start an empty history for one call using the current run's UI channel.
    pub fn new(
        router: Arc<ResponseRouter>,
        events: Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Self {
        Self {
            router,
            events: EventSender::new(events),
            interventions: Arc::default(),
        }
    }

    /// Ask the UI and record the outcome, including timeouts and disconnects.
    /// Blocks the calling thread until a reply, router cancellation or timeout.
    /// Without a live UI, return [`InterventionError::Disconnected`] immediately.
    ///
    /// ```
    /// use agent_oxide::{ToolContext, engine::intervention::InterventionError};
    /// use std::time::Duration;
    /// let ctx = ToolContext::default();
    /// let reply = ctx.request_intervention("Continue?".into(), String::new(),
    ///     vec!["Yes".into()], Duration::from_secs(1));
    /// assert!(matches!(reply, Err(InterventionError::Disconnected)));
    /// ```
    pub fn request_intervention(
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
        let result = self.wait_for_reply(request, timeout);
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
    fn wait_for_reply(
        &self,
        request: InterventionRequest,
        timeout: Duration,
    ) -> Result<InterventionResponse, InterventionError> {
        let events = self
            .events
            .channel()
            .ok_or(InterventionError::Disconnected)?;
        let request_id = request.request_id.clone();
        let (sender, receiver) = std::sync::mpsc::sync_channel(0);
        self.router.register(request_id.clone(), sender);
        let result = if events
            .send(AgentEvent::InterventionRequired(request))
            .is_err()
        {
            Err(InterventionError::Disconnected)
        } else {
            receiver.recv_timeout(timeout).map_err(|error| match error {
                std::sync::mpsc::RecvTimeoutError::Timeout => {
                    tracing::warn!(%request_id, "intervention request timed out");
                    InterventionError::Timeout
                }
                std::sync::mpsc::RecvTimeoutError::Disconnected => InterventionError::Disconnected,
            })
        };
        self.router.unregister(&request_id);
        result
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
/// Blocks until a reply, timeout or disconnection. Inside hooks and tools use
/// [`ToolContext::request_intervention`] to include the outcome in the call history.
pub fn request_intervention(
    response_router: &Arc<ResponseRouter>,
    agent_tx: &mpsc::UnboundedSender<AgentEvent>,
    title: String,
    description: String,
    options: Vec<InterventionOption>,
    timeout: Duration,
) -> Result<InterventionResponse, InterventionError> {
    ToolContext::new(response_router.clone(), Some(agent_tx.clone())).request_intervention(
        title,
        description,
        options,
        timeout,
    )
}

#[cfg(test)]
mod tests {
    use super::InterventionResponse;
    use super::*;

    fn make_router() -> Arc<ResponseRouter> {
        Arc::new(ResponseRouter::new())
    }

    fn make_agent_channel() -> (
        mpsc::UnboundedSender<AgentEvent>,
        mpsc::UnboundedReceiver<AgentEvent>,
    ) {
        mpsc::unbounded_channel()
    }

    #[test]
    fn closed_ui_returns_disconnected() {
        let router = make_router();
        let (tx, rx) = make_agent_channel();
        drop(rx);
        let result = request_intervention(
            &router,
            &tx,
            "Test?".into(),
            "Description".into(),
            vec!["Yes".into(), "No".into()],
            Duration::from_millis(50),
        );

        assert!(matches!(result, Err(InterventionError::Disconnected)));
    }

    #[test]
    fn unanswered_request_times_out() {
        let router = make_router();
        let (tx, _rx) = make_agent_channel();

        let result = request_intervention(
            &router,
            &tx,
            "Test?".into(),
            "".into(),
            vec!["OK".into()],
            Duration::from_millis(10),
        );
        assert!(matches!(result, Err(InterventionError::Timeout)));
    }

    #[test]
    fn test_router_cleaned_on_timeout() {
        let router = make_router();
        let (tx, _agent_rx) = make_agent_channel();

        // Call request_intervention which will time out.
        let _ = request_intervention(
            &router,
            &tx,
            "Q".into(),
            "".into(),
            vec!["A".into()],
            Duration::from_millis(10),
        );

        // The router should be clean — no leftover entries.
        // Verify by checking that routing to any id returns false.
        assert!(!router.route(
            "req-0000000000000000",
            InterventionResponse {
                chosen: Some(0),
                custom_text: None,
            }
        ));
    }
}
