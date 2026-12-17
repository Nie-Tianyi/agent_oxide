//! Body-free measurements shared by storage, extensions and live observers.
//! Durations use serde's seconds and nanoseconds representation.
use super::RunId;
use crate::{
    FinishReason, Usage,
    engine::CallOrigin,
    provider::{CompletionRequest, CompletionResponse, LLMClient, ProviderError},
};
use serde::{Deserialize, Serialize};
use std::{cell::RefCell, time::Duration};

/// Which boundary failed. Stream failures never reopen a previewed response.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureStage {
    /// Provider did not return a response or open a stream.
    Request,
    /// A stream opened but did not drain cleanly.
    Stream,
    /// The provider returned an unusable response.
    Validation,
    /// Cooperative stop while waiting for provider I/O.
    Cancelled,
}

/// A failed attempt can still have provider usage and a finish reason.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct AttemptFailure {
    /// Last boundary crossed by the attempt.
    pub stage: FailureStage,
    /// Time spent waiting on this invocation.
    pub elapsed: Duration,
    /// Planned wait. Only a later dispatch counts as a retry.
    pub backoff: Option<Duration>,
    /// Reported finish metadata, even on rejected choices.
    pub reason: Option<FinishReason>,
    /// Reported consumption, if known.
    pub usage: Option<Usage>,
}

/// Aggregated consumption for one disjoint category.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct TokenTotals {
    /// Known input tokens.
    pub prompt: u64,
    /// Known generated tokens.
    pub completion: u64,
    /// Provider-reported total, excluding unknown samples.
    pub total: u64,
    /// Number of responses without reported usage.
    pub missing: usize,
}

impl TokenTotals {
    /// Count missing response usage independently from known zero usage.
    pub(crate) fn record(&mut self, usage: Option<&crate::Usage>) {
        if let Some(usage) = usage {
            self.prompt += u64::from(usage.prompt_tokens);
            self.completion += u64::from(usage.completion_tokens);
            self.total += u64::from(usage.total_tokens);
        } else {
            self.missing += 1;
        }
    }

    /// Merge independent samples without replacing unknown usage with an estimate.
    pub(crate) fn merge(&mut self, other: Self) {
        self.prompt += other.prompt;
        self.completion += other.completion;
        self.total += other.total;
        self.missing += other.missing;
    }
}

/// A child summary travels with its parent tool result, never with parent context.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ChildRun {
    /// Unique child invocation.
    pub run_id: RunId,
    /// Number of child steps.
    pub steps: usize,
    /// Child dispatches including retries.
    pub attempts: usize,
    /// Includes child auxiliary work and descendants exactly once.
    pub tokens: TokenTotals,
    /// False for errors, timeout or an interrupted child.
    pub succeeded: bool,
}

/// Body-free outcome of a routed interaction.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Intervention {
    /// Router identifier, independent of question or answer contents.
    pub request_id: String,
    /// Time spent awaiting the user.
    pub elapsed: Duration,
    /// Selection, dismissal, timeout or channel closure.
    pub outcome: InterventionOutcome,
}

/// No user-provided text enters telemetry.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterventionOutcome {
    /// Zero-based option returned by the UI.
    Selected(usize),
    /// Explicit dismissal.
    Dismissed,
    /// No reply within the configured wait.
    TimedOut,
    /// Router closed before a reply.
    Disconnected,
}

/// Execution metadata paired with the owning assistant ID and call ID.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ToolExecution {
    /// Source of the request.
    pub origin: CallOrigin,
    /// Absent if the operation never started.
    pub elapsed: Option<Duration>,
    /// Approvals precede any interactions inside the execution body.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub interventions: Vec<Intervention>,
    /// Child invocation, if this tool delegated a task.
    pub child: Option<ChildRun>,
}

/// Additional generation made by a lifecycle hook.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct AuxiliaryCall {
    /// Application-defined role, e.g. compaction or profile synthesis.
    pub purpose: String,
    /// Provider model identifier.
    pub model: String,
    /// Provider time, excluding hook preparation.
    pub elapsed: Duration,
    /// True for a provider error.
    pub failed: bool,
    /// Reported token counts.
    pub usage: Option<Usage>,
    /// Provider finish reason for the first response choice.
    pub reason: Option<FinishReason>,
}

tokio::task_local! {
    /// Scoped to the polled hook future. Concurrent engines cannot share samples.
    static AUXILIARY: RefCell<Vec<AuxiliaryCall>>;
}

/// Collect completed hook calls without holding a borrow across provider I/O.
pub(crate) async fn collect_auxiliary<T>(work: impl Future<Output = T>) -> (T, Vec<AuxiliaryCall>) {
    AUXILIARY
        .scope(RefCell::default(), async {
            let output = work.await;
            (output, AUXILIARY.with(RefCell::take))
        })
        .await
}

/// Measure a hook-owned generation. Outside an engine hook this simply calls
/// the client. Dropping the future cancels I/O, with no completed sample.
///
/// # Errors
/// Preserves the original provider error.
pub async fn generate_auxiliary(
    client: &impl LLMClient,
    purpose: &'static str,
    request: CompletionRequest,
) -> Result<CompletionResponse, ProviderError> {
    let model = request.model.clone();
    let started = tokio::time::Instant::now();
    let result = client.generate(request).await;
    let response = result.as_ref().ok();
    // Direct hook tests and standalone callers have no enclosing engine.
    let _ = AUXILIARY.try_with(|samples| {
        samples.borrow_mut().push(AuxiliaryCall {
            purpose: purpose.into(),
            model,
            elapsed: started.elapsed(),
            failed: result.is_err(),
            usage: response.and_then(|response| response.usage.clone()),
            reason: response.and_then(|response| response.choices.first()?.finish_reason.clone()),
        })
    });
    result
}
