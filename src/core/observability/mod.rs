//! Live and offline run measurements share one reducer. Each observer belongs
//! to one serial engine. Snapshots hold only counts, durations and identifiers.
//! No global subscriber is installed.
//!
//! ```
//! use agent_oxide::observability::{RunMetrics, TracingObserver};
//! use std::sync::Arc;
//! # async fn example(client: agent_oxide::DeepSeekClient) -> Result<(), agent_oxide::AgentError> {
//! let metrics = Arc::new(RunMetrics::new());
//! let agent = agent_oxide::Agent::builder(client, "model")
//!     .metrics(metrics.clone()).observer(Arc::new(TracingObserver)).build()?;
//! let outcome = agent.run("hello").await;
//! println!("attempts: {}", metrics.snapshot().attempts);
//! outcome?;
//! # Ok(()) }
//! ```
mod logging;
use crate::events::{
    ChildRun, EngineEvent, EventKind, EventObserver, FailureStage, RunId, TokenTotals, ToolStatus,
};
pub use logging::TracingObserver;
use std::{sync::Mutex, time::Duration};

/// Last confirmed lifecycle state. A missing terminal is not a success.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum RunState {
    /// No run since construction or session switch.
    #[default]
    Idle,
    /// Started without a confirmed terminal.
    Running,
    /// Confirmed success.
    Succeeded,
    /// Confirmed failure.
    Failed,
    /// Cooperative stop.
    Cancelled,
}

/// Consistent view for a single run, excluding previous turns.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct RunSnapshot {
    /// None until the first run begins.
    pub run_id: Option<RunId>,
    /// Last confirmed state.
    pub state: RunState,
    /// Started steps, including any stopped during preparation.
    pub steps: usize,
    /// First dispatches, excluding retries.
    pub llm_calls: usize,
    /// All actual provider dispatches.
    pub attempts: usize,
    /// Dispatches after backoff.
    pub retries: usize,
    /// Attempt failures, excluding cooperative cancellation.
    pub llm_errors: usize,
    /// Accepted length-limited responses.
    pub length_stops: usize,
    /// Sum of provider time across attempts, excluding backoff.
    pub llm_elapsed: Duration,
    /// Routed prompts, including policy approvals and tool interactions.
    pub interventions: usize,
    /// Requested tools before policy decisions.
    pub tool_requests: usize,
    /// Direct user invocations within tool requests.
    pub user_tool_requests: usize,
    /// Actual tool executions, excluding rejections and skipped dispatches.
    pub tool_calls: usize,
    /// Failed executions.
    pub tool_errors: usize,
    /// Denied requests.
    pub tool_rejections: usize,
    /// Sum of individual task times. Parallel executions may overlap.
    pub tool_elapsed: Duration,
    /// Main model usage, excluding summaries and descendants.
    pub direct: TokenTotals,
    /// Hook model invocations.
    pub auxiliary_calls: usize,
    /// Usage from hook invocations.
    pub auxiliary: TokenTotals,
    /// Number of immediate child invocations.
    pub child_runs: usize,
    /// Unsuccessful or interrupted children.
    pub child_errors: usize,
    /// All descendants' usage including their auxiliary calls.
    pub children: TokenTotals,
}

impl RunSnapshot {
    /// Fold an ordered run, for example `history.run(id).map(|(_, event)| event)`.
    /// A new RunStarted resets the counters just as it does online.
    pub fn from_events<'a>(events: impl IntoIterator<Item = &'a EngineEvent>) -> Self {
        let mut snapshot = Self::default();
        for event in events {
            snapshot.apply(event);
        }
        snapshot
    }

    /// Sum the three disjoint cost categories.
    pub fn totals(&self) -> TokenTotals {
        let mut totals = self.direct;
        totals.merge(self.auxiliary);
        totals.merge(self.children);
        totals
    }

    /// Bind an isolated child summary to its parent's tool result.
    pub(crate) fn child(&self) -> Option<ChildRun> {
        Some(ChildRun {
            run_id: self.run_id?,
            steps: self.steps,
            attempts: self.attempts,
            tokens: self.totals(),
            succeeded: self.state == RunState::Succeeded,
        })
    }

    /// Consume already-confirmed events only. Metadata-only idle edits have no run.
    fn apply(&mut self, event: &EngineEvent) {
        use EventKind::*;
        if matches!(event.kind, RunStarted) {
            *self = Self {
                run_id: Some(event.run_id),
                state: RunState::Running,
                ..Self::default()
            };
            return;
        }
        if self.run_id != Some(event.run_id) {
            return;
        }
        match &event.kind {
            StepStarted(_) => self.steps += 1,
            LlmRequested { attempt, .. } => {
                self.attempts += 1;
                if attempt.get() == 1 {
                    self.llm_calls += 1;
                } else {
                    self.retries += 1;
                }
            }
            LlmFailed { failure, .. } => {
                if let Some(report) = failure {
                    self.llm_elapsed += report.elapsed;
                    if report.stage == FailureStage::Cancelled {
                        // A trailing chunk may already have supplied billable usage.
                        if report.usage.is_some() {
                            self.direct.record(report.usage.as_ref());
                        }
                        return;
                    }
                    // An unopened request produces no response sample.
                    if report.stage != FailureStage::Request {
                        self.direct.record(report.usage.as_ref());
                    }
                }
                self.llm_errors += 1;
            }
            LlmCompleted {
                usage,
                reason,
                elapsed,
                message,
                ..
            } => {
                self.llm_elapsed += elapsed.unwrap_or_default();
                self.length_stops += usize::from(*reason == crate::FinishReason::Length);
                self.direct.record(usage.as_ref());
                self.tool_requests += message.body.tool_calls.as_ref().map_or(0, Vec::len);
            }
            Auxiliary(sample) => {
                self.auxiliary_calls += 1;
                if !sample.failed {
                    self.auxiliary.record(sample.usage.as_ref());
                }
            }
            UserToolRequested(_) => {
                self.tool_requests += 1;
                self.user_tool_requests += 1;
            }
            ToolResult {
                status, execution, ..
            } => {
                self.interventions += execution
                    .as_ref()
                    .map_or(0, |execution| execution.interventions.len());
                if *status == ToolStatus::Rejected {
                    self.tool_rejections += 1;
                    return;
                }
                if let Some(execution) = execution {
                    let Some(elapsed) = execution.elapsed else {
                        return;
                    };
                    self.tool_elapsed += elapsed;
                    if let Some(child) = &execution.child {
                        self.child_runs += 1;
                        self.child_errors += usize::from(!child.succeeded);
                        self.children.merge(child.tokens);
                    }
                }
                // Older recordings had no elapsed field.
                self.tool_calls += 1;
                self.tool_errors += usize::from(*status == ToolStatus::Failed);
            }
            RunCancelled => self.state = RunState::Cancelled,
            RunFinished { succeeded } => {
                self.state = if *succeeded {
                    RunState::Succeeded
                } else {
                    RunState::Failed
                }
            }
            RunStarted
            | Input { .. }
            | ToolIntent { .. }
            | ToolGroupCommitted(_)
            | ContextEdited(_) => {}
        }
    }
}

/// A single short critical section gives the UI a coherent snapshot.
#[derive(Debug, Default)]
pub struct RunMetrics(Mutex<RunSnapshot>);
impl RunMetrics {
    /// Create empty metrics for one engine.
    pub fn new() -> Self {
        Self::default()
    }
    /// Copy counters without retaining a lock or message bodies.
    pub fn snapshot(&self) -> RunSnapshot {
        self.guard().clone()
    }
    /// Clear the previous session's display at a drained switch boundary.
    pub fn reset(&self) {
        *self.guard() = RunSnapshot::default();
    }
    /// Discard partial counters after a panic without poisoning the engine.
    fn guard(&self) -> std::sync::MutexGuard<'_, RunSnapshot> {
        self.0.lock().unwrap_or_else(|poisoned| {
            let mut guard = poisoned.into_inner();
            *guard = RunSnapshot::default();
            self.0.clear_poison();
            tracing::error!("reset poisoned run metrics");
            guard
        })
    }
}
impl EventObserver for RunMetrics {
    fn on_event(&self, event: &EngineEvent) {
        self.guard().apply(event);
    }
}
