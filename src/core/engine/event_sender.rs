//! Best-effort notifications for a single run. The recorder confirms durable
//! events separately. Interactive requests need a live channel and check delivery.

use super::{AgentError, AgentEvent, CallOrigin};
use crate::provider::{Message, ToolCall};
use tokio::sync::mpsc::UnboundedSender;

/// An optional UI endpoint. Clones share the same receiver.
#[derive(Clone, Default)]
pub(super) struct EventSender {
    /// Absent for a run without a UI.
    channel: Option<UnboundedSender<AgentEvent>>,
}

impl EventSender {
    /// Attach the caller's channel without creating a background task.
    pub(super) fn new(channel: Option<UnboundedSender<AgentEvent>>) -> Self {
        Self { channel }
    }

    /// Borrow the channel for streaming batches and requests that need a reply.
    pub(super) fn channel(&self) -> Option<&UnboundedSender<AgentEvent>> {
        self.channel.as_ref()
    }

    /// Skip payload construction when no UI is attached. A dropped receiver
    /// cannot change the result of the run.
    pub(super) fn send(&self, event: impl FnOnce() -> AgentEvent) {
        if let Some(channel) = self.channel() {
            let _ = channel.send(event());
        }
    }

    /// Emit reasoning before text for a non-streaming reply.
    pub(super) fn completion(&self, message: &Message) {
        if let Some(reasoning) = &message.reasoning_content
            && !reasoning.is_empty()
        {
            self.send(|| AgentEvent::ReasoningToken(reasoning.clone()));
        }
        self.send(|| AgentEvent::Token(message.content.clone()));
    }

    /// Announce the complete call before approval.
    pub(super) fn tool_call(&self, call: &ToolCall) {
        self.send(|| AgentEvent::ToolCall {
            id: call.id.clone(),
            name: call.function.name.clone(),
            arguments: call.function.arguments.clone(),
            origin: CallOrigin::Llm,
        });
    }

    /// Report the decision after the rejection has been recorded.
    pub(super) fn tool_rejected(&self, call: &ToolCall, reason: String) {
        self.send(|| AgentEvent::ToolRejected {
            id: call.id.clone(),
            name: call.function.name.clone(),
            reason,
        });
    }

    /// Forward a tool's intermediate output.
    pub(super) fn tool_progress(&self, call: &ToolCall, message: String) {
        self.send(|| AgentEvent::ToolProgress {
            id: call.id.clone(),
            name: call.function.name.clone(),
            message,
        });
    }

    /// Report a confirmed success or failure, including cancellation before dispatch.
    pub(super) fn tool_finished(&self, call: &ToolCall, result: Result<String, String>) {
        self.send(|| {
            let id = call.id.clone();
            let name = call.function.name.clone();
            match result {
                Ok(output) => AgentEvent::ToolSuccessful { id, name, output },
                Err(error) => AgentEvent::ToolFailure { id, name, error },
            }
        });
    }

    /// End the UI stream for this turn with its outcome followed by one Done.
    pub(super) fn finish(&self, result: Result<&str, &AgentError>) {
        self.send(|| match result {
            Ok(answer) => AgentEvent::RunCompleted {
                answer: answer.to_owned(),
            },
            Err(AgentError::Cancelled) => AgentEvent::Cancelled,
            Err(error) => AgentEvent::RunFailed {
                error: error.to_string(),
            },
        });
        self.send(|| AgentEvent::Done);
    }
}
