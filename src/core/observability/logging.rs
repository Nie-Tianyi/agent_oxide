//! Opt-in lifecycle tracing. Only explicitly selected fields cross this boundary.
use crate::events::{EngineEvent, EventKind, EventObserver};

/// Body-free tracing adapter. The application owns subscriber installation.
#[derive(Debug, Default)]
pub struct TracingObserver;
impl EventObserver for TracingObserver {
    fn on_event(&self, event: &EngineEvent) {
        use EventKind::*;
        let span =
            tracing::info_span!("engine",session_id=event.session_id.as_str(),run_id=%event.run_id);
        let _entered = span.enter();
        match &event.kind {
            RunStarted => tracing::info!("run started"),
            RunCancelled => tracing::info!("run cancelled"),
            RunFinished { succeeded } => tracing::info!(succeeded, "run finished"),
            StepStarted(step) => tracing::debug!(step = step.get(), "step started"),
            LlmRequested {
                step,
                model,
                attempt,
                streaming,
                context_len,
                ..
            } => tracing::debug!(
                step,
                model,
                attempt = attempt.get(),
                streaming,
                context_len,
                "model dispatched"
            ),
            LlmCompleted {
                step,
                reason,
                usage,
                elapsed,
                ..
            } => {
                // Other may contain arbitrary provider text.
                let finish = match reason {
                    crate::FinishReason::Stop => "stop",
                    crate::FinishReason::Length => "length",
                    crate::FinishReason::ToolCalls => "tool_calls",
                    crate::FinishReason::ContentFilter => "content_filter",
                    crate::FinishReason::InsufficientSystemResource => {
                        "insufficient_system_resource"
                    }
                    _ => "other",
                };
                tracing::info!(
                    step,
                    finish,
                    tokens = usage.as_ref().map(|usage| usage.total_tokens),
                    ?elapsed,
                    "model completed"
                );
            }
            LlmFailed { step, failure } => {
                let report = failure.as_ref();
                tracing::warn!(
                    step,
                    stage = ?report.map(|report| report.stage),
                    elapsed = ?report.map(|report| report.elapsed),
                    backoff = ?report.and_then(|report| report.backoff),
                    "model attempt ended"
                )
            }
            Auxiliary(sample) => {
                tracing::debug!(failed=sample.failed,elapsed=?sample.elapsed,"auxiliary model finished")
            }
            ToolIntent { request, call_id } => tracing::debug!(%request,call_id,"tool approved"),
            ToolResult {
                request,
                status,
                execution,
                message,
            } => {
                let report = execution.as_ref();
                let call_id = message.body.tool_call_id.as_deref();
                if let Some(report) = report {
                    for decision in &report.interventions {
                        tracing::debug!(
                            %request, call_id, request_id = decision.request_id,
                            outcome = ?decision.outcome, elapsed = ?decision.elapsed,
                            "intervention finished"
                        );
                    }
                }
                tracing::info!(
                    %request, call_id, ?status,
                    origin = ?report.map(|item| item.origin),
                    elapsed = ?report.and_then(|item| item.elapsed),
                    child_run = ?report.and_then(|item| item.child.as_ref()).map(|child| child.run_id),
                    "tool result"
                )
            }
            ContextEdited(patch) => tracing::debug!(
                operations = patch.operations().len(),
                previous_version = patch.expected_version(),
                "context edited"
            ),
            ToolGroupCommitted(request) => tracing::debug!(%request,"tool group committed"),
            UserToolRequested(message) => {
                tracing::debug!(request=%message.id,"user tool requested")
            }
            Input { hint, message } => {
                tracing::debug!(hint, bytes = message.body.content.len(), "input accepted")
            }
        }
    }
}
