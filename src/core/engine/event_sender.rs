//! Best-effort notifications for a single run. The recorder confirms durable
//! events separately. Interactive requests need a live channel and check delivery.

use super::{AgentError, AgentEvent, CallOrigin};
use crate::provider::{Message, ToolCall};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use tokio::sync::mpsc::UnboundedSender;

/// An optional UI endpoint. Clones share the same receiver.
#[derive(Clone, Default)]
pub(super) struct EventSender {
    /// Absent for a run without a UI.
    channel: Option<UnboundedSender<AgentEvent>>,
    /// Shared by all preview producers within one run only.
    remaining: Option<Arc<AtomicUsize>>,
}

impl EventSender {
    /// Attach the caller's channel without creating a background task.
    pub(super) fn new(channel: Option<UnboundedSender<AgentEvent>>) -> Self {
        Self {
            channel,
            remaining: None,
        }
    }

    /// Start an independent budget on each invocation, including managed turns.
    pub(super) fn for_run(mut self, limit: Option<usize>) -> Self {
        self.remaining = limit.map(|n| Arc::new(AtomicUsize::new(n)));
        self
    }

    /// Only transient previews are eligible for suppression. A lost race
    /// retries against the new remaining count without copying any payload.
    pub(super) fn preview(&self, event: impl FnOnce() -> AgentEvent) {
        if let Some(remaining) = &self.remaining {
            let mut available = remaining.load(Ordering::Relaxed);
            loop {
                if available == 0 {
                    return;
                }
                match remaining.compare_exchange_weak(
                    available,
                    available - 1,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(current) => available = current,
                }
            }
        }
        self.send(event);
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
            self.preview(|| AgentEvent::ReasoningToken(reasoning.clone()));
        }
        self.preview(|| AgentEvent::Token(message.content.text_preview().into_owned()));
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
        self.preview(|| AgentEvent::ToolProgress {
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
