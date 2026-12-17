//! # Agent — Core ReAct Loop
//!
//! Drives autonomous tool-using conversations with an LLM provider.

use std::collections::{BTreeMap, HashSet};
#[cfg(test)]
use std::sync::Arc;
use std::time::Duration;

use futures_util::StreamExt;
use thiserror::Error;
use tokio::sync::mpsc;

use crate::events::{
    EventKind, MessageId, RecordError, RecordedMessage, RunId, SessionId, ToolStatus,
};
use crate::memory::SharedMemory;
use crate::provider::{
    CompletionRequest, FinishReason, LLMClient, Message, ProviderError, ReasoningEffort, Role,
    StreamChunk, ToolCall, ToolCallFunction, ToolCallKind, Usage,
};
use crate::tools::{Progress, ToolError, ToolRegistry};

use super::builder::AgentBuilder;
use super::context::EngineContext;
#[cfg(test)]
use super::hooks::AgentHook;
use super::intervention::DECISIONS;
use crate::events::{AttemptFailure, FailureStage, ToolExecution, collect_auxiliary};
use std::num::NonZeroUsize;
use tokio::time::Instant;

// ── AgentError ────────────────────────────────────────────────────────────────

/// Errors produced during an agent run.
///
/// Source chains are preserved (`Provider(#[source] ProviderError)` →
/// `ProviderError::Http(#[source] …)` → `reqwest::Error`), so callers can
/// trace to the root cause via [`std::error::Error::source`].
#[derive(Debug, Error)]
pub enum AgentError {
    /// A proposed edit or an ownership check failed.
    #[error(transparent)]
    Context(#[from] crate::memory::ContextError),
    /// An application requested a cooperative stop.
    #[error("run cancelled")]
    Cancelled,
    /// Session acquisition, configuration or shutdown failed.
    #[error(transparent)]
    Session(#[from] crate::persistence::StoreError),
    /// A context must have at most one reliable recorder.
    #[error("multiple event recorders configured")]
    DuplicateRecorder,
    /// Execution stopped at an unconfirmed lifecycle transition.
    #[error(transparent)]
    Record(#[from] RecordError),
    /// The LLM provider call failed.
    #[error("provider error: {0}")]
    Provider(#[from] ProviderError),
    /// A tool returned an error.
    #[error("tool '{name}' error: {error}")]
    Tool {
        name: String,
        #[source]
        error: ToolError,
    },
    /// The ReAct loop hit the configured step cap.
    #[error("max steps ({0}) reached")]
    MaxStepsReached(usize),
    /// The model returned an empty final answer.
    #[error("model returned empty output")]
    NoOutput,
    /// The provider response contained no choices.
    #[error("response has no choices")]
    NoChoices,
    /// The provider ended a stream without a terminal choice.
    #[error("stream ended before receiving finish_reason")]
    IncompleteStream,
    /// A non-streaming response omitted its terminal reason.
    #[error("response missing finish_reason")]
    MissingFinishReason,
    /// The provider filtered the response.
    #[error("response filtered by provider")]
    ContentFiltered,
    /// A tool call was incomplete or malformed.
    #[error("invalid tool call at index {index}: {reason}")]
    InvalidToolCall { index: usize, reason: &'static str },
    /// The reason is unsupported or inconsistent with the accumulated calls.
    #[error("invalid finish reason: {0:?}")]
    InvalidFinishReason(FinishReason),
    /// Conversation memory could not be accessed (e.g. lock poisoned).
    #[error("memory error: {0}")]
    Memory(String),
    /// A hook rejected a tool call before execution.
    #[error("tool '{name}' rejected: {reason}")]
    ToolRejected { name: String, reason: String },
    /// The SSE stream produced no chunk within the timeout window.
    #[error("stream timed out — no data received from provider")]
    StreamTimeout,
}

enum CompletionAction {
    FinalAnswer,
    ExecuteTools,
    ContinueGeneration,
}

fn resolve_completion(
    reason: FinishReason,
    message: &Message,
) -> Result<CompletionAction, AgentError> {
    let calls = message.tool_calls.as_deref().unwrap_or_default();
    match reason {
        FinishReason::Stop if calls.is_empty() => {
            if message.content.trim().is_empty() {
                return Err(AgentError::NoOutput);
            }
            Ok(CompletionAction::FinalAnswer)
        }
        FinishReason::Length if calls.is_empty() => Ok(CompletionAction::ContinueGeneration),
        FinishReason::ToolCalls if !calls.is_empty() => {
            // Validate the whole batch before any call can have side effects.
            let mut ids = HashSet::new();
            for (index, call) in calls.iter().enumerate() {
                let invalid = |reason| AgentError::InvalidToolCall { index, reason };
                if call.id.trim().is_empty() {
                    return Err(invalid("missing id"));
                }
                if !ids.insert(&call.id) {
                    return Err(invalid("duplicate id"));
                }
                if call.function.name.trim().is_empty() {
                    return Err(invalid("missing function name"));
                }
                if !matches!(
                    serde_json::from_str(&call.function.arguments),
                    Ok(serde_json::Value::Object(_))
                ) {
                    return Err(invalid("arguments must be a JSON object"));
                }
            }
            Ok(CompletionAction::ExecuteTools)
        }
        FinishReason::ContentFilter => Err(AgentError::ContentFiltered),
        FinishReason::InsufficientSystemResource => {
            Err(ProviderError::InsufficientSystemResource.into())
        }
        _ => Err(AgentError::InvalidFinishReason(reason)),
    }
}

// ── CallOrigin ────────────────────────────────────────────────────────────────

/// Distinguishes who initiated a tool or command invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CallOrigin {
    /// The LLM decided to invoke a tool.
    Llm,
    /// The user initiated this directly (e.g. `!git status` in a TUI).
    User,
}

// ── Intervene ─────────────────────────────────────────────────────────────────

/// A hook or sandbox component is asking the user to make a decision.
///
/// The application renders this as an interactive prompt.  The user picks
/// one of the [`options`](Self::options).  If the chosen option's label
/// ends with `…` (U+2026), the application opens a text-input dialog and
/// the free-form text is returned in [`InterventionResponse::custom_text`].
#[derive(Debug, Clone)]
pub struct InterventionRequest {
    /// Opaque id generated by the requester — echoed back in the response
    /// so the requester can correlate when multiple requests are in flight.
    pub request_id: String,
    /// Short question displayed prominently.
    /// e.g. `"Approve shell command?"`, `"Choose build system"`
    pub title: String,
    /// Detailed context — the shell command, a diff, conflicting paths, etc.
    pub description: String,
    /// One or more choices.  For simple confirmations use
    /// `["Approve", "Deny"]`.  An option whose label ends with `…`
    /// triggers free-form text input.
    pub options: Vec<String>,
}

/// The user's answer to an [`InterventionRequest`].
#[derive(Debug, Clone)]
pub struct InterventionResponse {
    /// Index into [`InterventionRequest::options`] that the user selected,
    /// or `None` if the user dismissed the prompt (Esc / cancel).
    pub chosen: Option<usize>,
    /// Free-form text when the user selected a `…`-suffixed option
    /// and typed a custom answer.
    pub custom_text: Option<String>,
}

// ── RunOutcome ────────────────────────────────────────────────────────────────

/// Describes how an agent run terminated.
///
/// Passed to [`super::AgentHook::on_run_finish`] so
/// hooks can distinguish success, error, and cancellation.
#[derive(Debug, Clone)]
pub enum RunOutcome {
    /// Agent completed successfully with the final answer text.
    Success {
        /// The final assistant text returned to the caller.
        answer: String,
    },
    /// Agent terminated with an error (provider, tool, max-steps, etc.).
    Error {
        /// Human-readable error message formatted from [`AgentError`].
        error: String,
    },
    /// The user cancelled the run (e.g. Ctrl+C in the TUI).
    Cancelled,
}

// ── AgentEvent ────────────────────────────────────────────────────────────────

/// Streaming events produced during an agent run.
///
/// Events flow from the agent loop to the application (e.g. a TUI) over a
/// single [`tokio::sync::mpsc::unbounded_channel`].  Every event type the
/// framework can produce is a variant of this enum — applications never
/// need to define their own custom event type.
#[derive(Debug, Clone)]
pub enum AgentEvent {
    /// An agent run has started — the TUI should enter "streaming" mode.
    RunStarted {
        /// Identity of this invocation.
        run_id: RunId,
        /// Stable session identifier shared with hooks.
        session_id: String,
        /// The user input that triggered this run.
        user_input: String,
    },
    /// A text token from the LLM response stream.
    Token(String),
    /// A reasoning / chain-of-thought token.
    ReasoningToken(String),
    /// A tool call has started streaming — emitted as soon as the tool name
    /// is known from the SSE stream, before arguments are fully accumulated.
    /// This gives the UI immediate feedback rather than waiting for the full
    /// streaming response to finish.
    ToolCallStart { id: String, name: String },
    /// A tool or user-command invocation, emitted before execution begins.
    /// Use [`origin`](CallOrigin) to distinguish LLM tool calls from
    /// user-initiated commands (e.g. `!git status`).
    ToolCall {
        id: String,
        name: String,
        arguments: String,
        /// Who initiated this call — the LLM or the user.
        origin: CallOrigin,
    },
    /// Tool execution completed successfully.
    ToolSuccessful {
        id: String,
        name: String,
        output: String,
    },
    /// A hook rejected the tool before it could execute (e.g. sandbox policy).
    ToolRejected {
        id: String,
        name: String,
        reason: String,
    },
    /// Tool execution failed — the tool returned an error or was not found.
    ToolFailure {
        id: String,
        name: String,
        error: String,
    },
    /// Real-time progress update from a running tool.
    ToolProgress {
        id: String,
        name: String,
        message: String,
    },
    /// A hook is requesting user intervention before proceeding.
    /// The application should render the request, collect an answer, and
    /// send back an [`InterventionResponse`] via the intervention channel.
    InterventionRequired(InterventionRequest),
    /// The agent completed the run successfully — carries the final answer.
    /// Emitted before [`Done`](AgentEvent::Done).
    RunCompleted {
        /// The final assistant text returned by the model.
        answer: String,
    },
    /// The agent run terminated with an error.
    /// Emitted before [`Done`](AgentEvent::Done).
    RunFailed {
        /// Human-readable error message.
        error: String,
    },
    /// The user cancelled the agent run (e.g. Ctrl+C).
    /// Emitted before [`Done`](AgentEvent::Done).
    Cancelled,
    /// The agent has finished the current run — reset streaming state.
    /// Final event on normal return. Dropping the run future can skip delivery.
    Done,
}

// ── Agent ─────────────────────────────────────────────────────────────────────

pub struct Agent<C: LLMClient> {
    ctx: EngineContext<C>,
    /// A single owner sequences context changes, including non-persistent runs.
    active: tokio::sync::Mutex<()>,
}

impl<C: LLMClient> Agent<C> {
    /// Create a new [`Agent`] from a fully-configured [`EngineContext`].
    ///
    /// This is the **advanced** entry point.  Most users should prefer
    /// [`Agent::builder`] which provides a fluent API with sensible defaults.
    pub fn new(ctx: EngineContext<C>) -> Self {
        Self {
            ctx,
            active: Default::default(),
        }
    }

    /// Create an [`AgentBuilder`] with the two **required** dependencies.
    ///
    /// All other settings have sensible defaults:
    ///
    /// | Field | Default |
    /// |-------|---------|
    /// | `memory` | Auto-created empty [`Memory`](crate::memory::Memory) |
    /// | `tools` | Empty registry |
    /// | `hooks` | Empty |
    /// | `system_prompt` | `None` |
    /// | `max_steps` | `50` |
    /// | `max_retries` | `3` |
    /// | `streaming` | `true` |
    /// | Compaction | Off — register compaction hooks explicitly |
    ///
    /// # Example
    ///
    /// ```ignore
    /// let agent = Agent::builder(client, "deepseek-v4")
    ///     .system_prompt("You are a helpful assistant.")
    ///     .tool(calculator_tool)
    ///     .build()?;
    ///
    /// let answer = agent.run("2+2=?").await?;
    /// ```
    pub fn builder(llm: C, model: impl Into<String>) -> AgentBuilder<C> {
        AgentBuilder::new(llm, model.into())
    }

    /// Run the agent with the given user input.
    ///
    /// Executes the ReAct loop: sends the input to the LLM, collects any
    /// tool calls, executes them, and repeats until the model produces a
    /// final text response (no more tool calls).
    ///
    /// This is the simplest entry point.  Use [`run_with_events`](Self::run_with_events)
    /// if you need real-time streaming events (e.g. for a TUI).
    ///
    /// Returns the final assistant text on success.
    pub async fn run(&self, user_input: &str) -> Result<String, AgentError> {
        self.run_inner(user_input, None).await
    }

    /// Run the same ReAct loop as [`run`](Self::run), forwarding events to `tx`.
    ///
    /// Streaming tokens are previews.  A later chunk can still invalidate
    /// the response, so use [`AgentEvent::RunCompleted`] for the final answer.
    /// On success or failure, [`AgentEvent::Done`] follows all finish hooks.
    ///
    /// # Cancellation
    ///
    /// Dropping the receiver stops delivery but leaves the run in progress.
    /// If the caller drops the run future (e.g. in `tokio::select!`), the
    /// engine cannot finish its hooks or send the remaining terminal events.
    pub async fn run_with_events(
        &self,
        user_input: &str,
        tx: mpsc::UnboundedSender<AgentEvent>,
    ) -> Result<String, AgentError> {
        self.run_inner(user_input, Some(tx)).await
    }

    // Finalize only after the loop has returned and dropped all lock guards.
    async fn run_inner(
        &self,
        user_input: &str,
        tx: Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Result<String, AgentError> {
        let Ok(_active) = self.active.try_lock() else {
            let error = AgentError::Session(crate::persistence::StoreError::Busy(
                self.session_id().clone(),
            ));
            if let Some(tx) = tx {
                let _ = tx.send(AgentEvent::RunFailed {
                    error: error.to_string(),
                });
                let _ = tx.send(AgentEvent::Done);
            }
            return Err(error);
        };
        // Keep identity local to the invocation even if futures interleave.
        let run_id = RunId::fresh();
        if let Some(session) = &self.ctx.session
            && let Err(error) = session.enter()
        {
            if let Some(sender) = &tx {
                let _ = sender.send(AgentEvent::RunFailed {
                    error: error.to_string(),
                });
                let _ = sender.send(AgentEvent::Done);
            }
            return Err(error.into());
        }
        let result = match self.begin_run(run_id, user_input, &tx).await {
            Err(err) => Err(err),
            Ok(()) => self.run_loop(run_id, &tx).await,
        };
        let confirmed = self.finish_run(run_id, result, &tx).await;
        if let Some(session) = &self.ctx.session
            && !matches!(confirmed, Err(AgentError::Record(_)))
        {
            session.leave();
        }
        confirmed
    }

    /// Replace an idle agent's session after its caller drains external activity.
    /// Shared UI handles continue to refer to the live context. Pending hints
    /// belong to the old session and are discarded at the handoff.
    ///
    /// # Errors
    /// Validation errors leave the old session intact. If closing the previous
    /// writer fails, the replacement is already installed and the error is returned.
    pub async fn switch_session(
        &mut self,
        mut next: crate::persistence::Session,
    ) -> Result<(), AgentError> {
        if self.ctx.session.is_none() {
            return Err(crate::persistence::StoreError::Invalid("no session attached").into());
        }
        {
            let mut memory = self.lock_memory()?;
            self.ctx
                .pending_hints
                .bind(Some(self.session_id()), next.id(), || {
                    next.shared_memory().follow(&self.ctx.memory)
                })?;
            *memory = std::mem::take(&mut next.memory);
        }
        self.ctx.session_id = next.id();
        self.ctx.delivery.recorders = vec![next.recorder()];
        if let Some(previous) = self.ctx.session.replace(next) {
            previous.close().await?
        }
        Ok(())
    }

    /// Test the application stop flag without holding its watch guard across I/O.
    fn stopping(&self) -> bool {
        self.ctx
            .cancellation
            .as_ref()
            .is_some_and(|signal| *signal.borrow())
    }

    /// Change the attached session title without affecting its identity.
    ///
    /// # Errors
    /// A session must be attached and its writer must confirm the change.
    pub async fn rename_session(&self, title: impl Into<String>) -> Result<(), AgentError> {
        let session = self
            .ctx
            .session
            .as_ref()
            .ok_or(crate::persistence::StoreError::Invalid(
                "no session attached",
            ))?;
        session.rename(title).await?;
        Ok(())
    }

    /// Confirm earlier writes without duplicating active messages.
    pub async fn flush(&self) -> Result<(), AgentError> {
        if let Some(session) = &self.ctx.session {
            session.flush().await?
        }
        Ok(())
    }

    /// Drain the session queue, release exclusive append rights and report close errors.
    pub async fn close(mut self) -> Result<(), AgentError> {
        if let Some(session) = self.ctx.session.take() {
            self.ctx.delivery.recorders.clear();
            session.close().await?;
        }
        Ok(())
    }

    /// Borrow the stable session identity used for all lifecycle callbacks.
    pub fn session_id(&self) -> &SessionId {
        &self.ctx.session_id
    }

    /// Whether model responses are consumed as a stream.
    pub fn streaming(&self) -> bool {
        self.ctx.streaming
    }

    /// Provider model selected for this agent.
    pub fn model(&self) -> &str {
        &self.ctx.model
    }

    /// Maximum number of model steps in a single run.
    pub fn max_steps(&self) -> usize {
        self.ctx.max_steps
    }

    /// Read the active context without taking ownership of its writer.
    pub fn memory(&self) -> &SharedMemory {
        &self.ctx.memory
    }
}

// ── Shared Loop Helpers ────────────────────────────────────────────────────────
//
impl<C: LLMClient> Agent<C> {
    /// Lock conversation memory for writing, mapping poisoning to
    /// [`AgentError::Memory`].
    fn lock_memory(&self) -> Result<crate::memory::Publication<'_>, AgentError> {
        Ok(self.ctx.memory.write()?)
    }

    /// Clear the active context without deleting history or changing the UUID.
    /// Usage remains cumulative. The next run can re-seed dynamic system messages.
    pub async fn clear_context(&mut self) -> Result<(), AgentError> {
        let snapshot = self.memory().read()?;
        if !snapshot.is_empty() {
            let patch = snapshot.patch("clear", vec![crate::memory::ContextOperation::Clear])?;
            self.apply_patch(patch).await?;
        }
        self.ctx.pending_hints.drain(self.session_id())?;
        Ok(())
    }

    /// Apply an idle application edit such as a skill, clear or user action.
    /// A stale snapshot or failed commit leaves the active context intact.
    pub async fn apply_patch(
        &mut self,
        patch: crate::memory::ContextPatch,
    ) -> Result<(), AgentError> {
        if let Some(session) = &self.ctx.session {
            session.enter()?;
        }
        let outcome = self.commit_patch(RunId::fresh(), patch).await;
        if let Some(session) = &self.ctx.session
            && !matches!(outcome, Err(AgentError::Record(_)))
        {
            session.leave();
        }
        outcome
    }

    /// Validate before I/O and publish under the same exclusive run ownership.
    async fn commit_patch(
        &self,
        run: RunId,
        patch: crate::memory::ContextPatch,
    ) -> Result<(), AgentError> {
        let (patch, candidate) = self.memory().read()?.prepare_edit(patch)?;
        let confirmed = if self.ctx.delivery.enabled() {
            Some(
                self.ctx
                    .delivery
                    .confirm(
                        self.session_id(),
                        run,
                        EventKind::ContextEdited(std::sync::Arc::new(patch)),
                    )
                    .await?,
            )
        } else {
            None
        };
        self.memory().publish(candidate)?;
        if let Some(event) = confirmed {
            self.ctx.delivery.observe(&event);
        }
        Ok(())
    }

    /// Record hook work independently from the model step it prepared.
    async fn publish_auxiliary(
        &self,
        run: RunId,
        samples: Vec<crate::events::AuxiliaryCall>,
    ) -> Result<(), AgentError> {
        if self.ctx.delivery.enabled() {
            for sample in samples {
                self.ctx
                    .delivery
                    .publish(self.session_id(), run, EventKind::Auxiliary(sample))
                    .await?;
            }
        }
        Ok(())
    }

    /// Begin a run: notify hooks, emit RunStarted, push user message.
    async fn begin_run(
        &self,
        run_id: RunId,
        user_input: &str,
        tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Result<(), AgentError> {
        let mut initial_samples = Vec::new();
        for hook in &self.ctx.hooks {
            let ((), samples) = collect_auxiliary(hook.on_run_start(
                self.session_id().as_str(),
                user_input,
                &self.ctx.memory,
            ))
            .await;
            initial_samples.extend(samples);
        }
        // Pair start and finish hooks even when initial confirmation fails.
        if self.ctx.delivery.enabled() {
            self.ctx
                .delivery
                .publish(self.session_id(), run_id, EventKind::RunStarted)
                .await?;
            self.publish_auxiliary(run_id, initial_samples).await?;
        }
        if let Some(tx) = tx {
            let _ = tx.send(AgentEvent::RunStarted {
                session_id: self.session_id().as_str().into(),
                run_id,
                user_input: user_input.to_string(),
            });
        }
        self.accept_input(run_id, Message::new(Role::User, user_input), false)
            .await?;
        Ok(())
    }

    /// Run step-level hooks (on_step_start + on_llm_start) and return the
    /// context vector for the LLM call.
    async fn prepare_llm_call(
        &self,
        run_id: RunId,
        steps: usize,
    ) -> Result<Vec<Message>, AgentError> {
        for hook in &self.ctx.hooks {
            hook.on_step_start(self.session_id().as_str(), steps, self.ctx.max_steps);
        }
        for hook in &self.ctx.hooks {
            let ((), samples) =
                collect_auxiliary(hook.on_llm_start(self.session_id().as_str(), &self.ctx.memory))
                    .await;
            self.publish_auxiliary(run_id, samples).await?;
            let snapshot = self.memory().read()?;
            // A proposal may wait on a summary model. Cancellation can drop
            // that work safely until the first submission to the recorder.
            let proposal = collect_auxiliary(hook.context_patch(&snapshot));
            let (edit, samples) = if let Some(mut stop) = self.ctx.cancellation.clone() {
                tokio::select! {
                    biased;
                    Ok(_) = stop.wait_for(|requested|*requested)=>return Err(AgentError::Cancelled),
                    result=proposal=>result,
                }
            } else {
                proposal.await
            };
            self.publish_auxiliary(run_id, samples).await?;
            if let Some(patch) = edit? {
                match self.commit_patch(run_id, patch).await {
                    Err(AgentError::Context(crate::memory::ContextError::Stale)) => {
                        tracing::warn!("discarded stale context edit")
                    }
                    result => result?,
                }
            }
        }
        Ok(self.memory().read()?.to_context_vec())
    }

    /// Await finish hooks before confirming the terminal fact and reporting to UI.
    /// A failed commit forbids further writes. Dropping this future may skip Done.
    async fn finish_run(
        &self,
        run_id: RunId,
        result: Result<String, AgentError>,
        tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Result<String, AgentError> {
        let mut result = result;
        // Hooks observe the execution outcome before any terminal storage error.
        if !self.ctx.hooks.is_empty() {
            let outcome = match &result {
                Ok(answer) => RunOutcome::Success {
                    answer: answer.clone(),
                },
                Err(AgentError::Cancelled) => RunOutcome::Cancelled,
                Err(error) => RunOutcome::Error {
                    error: error.to_string(),
                },
            };
            for hook in &self.ctx.hooks {
                let ((), samples) = collect_auxiliary(hook.on_run_finish(
                    self.session_id().as_str(),
                    &outcome,
                    &self.ctx.memory,
                ))
                .await;
                if !matches!(result, Err(AgentError::Record(_)))
                    && let Err(error) = self.publish_auxiliary(run_id, samples).await
                {
                    result = Err(error);
                }
            }
        }
        // Never submit a second batch after an uncertain or failed commit.
        let confirmed =
            if !self.ctx.delivery.enabled() || matches!(result, Err(AgentError::Record(_))) {
                result
            } else {
                self.ctx
                    .delivery
                    .publish(
                        self.session_id(),
                        run_id,
                        if matches!(result, Err(AgentError::Cancelled)) {
                            EventKind::RunCancelled
                        } else {
                            EventKind::RunFinished {
                                succeeded: result.is_ok(),
                            }
                        },
                    )
                    .await
                    .map_err(AgentError::from)
                    .and(result)
            };
        if let Some(sender) = tx {
            // A disconnected UI cannot revoke a confirmed run.
            let terminal = match &confirmed {
                Ok(answer) => AgentEvent::RunCompleted {
                    answer: answer.clone(),
                },
                Err(AgentError::Cancelled) => AgentEvent::Cancelled,
                Err(error) => AgentEvent::RunFailed {
                    error: error.to_string(),
                },
            };
            if sender.send(terminal).is_err() || sender.send(AgentEvent::Done).is_err() {
                tracing::debug!(%run_id,"run event receiver disconnected");
            }
        }
        confirmed
    }

    /// Record one input before making it visible to the next provider request.
    async fn accept_input(
        &self,
        run_id: RunId,
        message: Message,
        hint: bool,
    ) -> Result<(), AgentError> {
        let confirmed = if self.ctx.delivery.enabled() {
            Some(
                self.ctx
                    .delivery
                    .confirm(
                        self.session_id(),
                        run_id,
                        EventKind::Input {
                            hint,
                            message: RecordedMessage::new(message.clone()),
                        },
                    )
                    .await?,
            )
        } else {
            None
        };
        if let Some(crate::events::EngineEvent {
            kind: EventKind::Input {
                message: recorded, ..
            },
            ..
        }) = &confirmed
        {
            self.lock_memory()?.push_with_id(recorded.id, message);
        } else {
            self.lock_memory()?.push(message);
        }
        if let Some(event) = confirmed {
            self.ctx.delivery.observe(&event)
        }
        Ok(())
    }

    /// Move hints out of the queue before awaiting a commit. Preserve arrival order.
    async fn drain_pending_hints(&self, run_id: RunId) -> Result<(), AgentError> {
        let pending = self.ctx.pending_hints.drain(self.session_id())?;
        for message in pending {
            self.accept_input(run_id, message, true).await?;
        }
        Ok(())
    }

    /// Save each result as soon as it is available. The caller retains the
    /// provider message until all requested IDs have a confirmed result.
    async fn save_result(
        &self,
        run_id: RunId,
        request: Option<MessageId>,
        status: ToolStatus,
        execution: ToolExecution,
        message: &Message,
    ) -> Result<MessageId, AgentError> {
        let id = MessageId::fresh();
        if let Some(request) = request {
            self.ctx
                .delivery
                .publish(
                    self.session_id(),
                    run_id,
                    EventKind::ToolResult {
                        execution: Some(execution),
                        request,
                        status,
                        message: RecordedMessage {
                            id,
                            body: std::sync::Arc::new(message.clone()),
                        },
                    },
                )
                .await?;
        }
        Ok(id)
    }

    /// Record a user-authorized application tool at an idle boundary.
    /// The caller performs policy checks before calling. The operation is polled
    /// only after its intent is confirmed. An interrupted operation requires
    /// recovery, so the caller must drain this future before switching sessions.
    pub async fn run_user_tool(
        &mut self,
        call: crate::provider::ToolCall,
        operation: impl std::future::Future<Output = Result<String, String>> + Send,
        events: &mpsc::UnboundedSender<AgentEvent>,
    ) -> Result<(), AgentError> {
        if call.id.is_empty() || call.function.name.is_empty() {
            return Err(crate::memory::ContextError::Invalid("missing tool identity").into());
        }
        if let Some(session) = &self.ctx.session {
            session.enter()?;
        }
        let run = RunId::fresh();
        let delivery = &self.ctx.delivery;
        let session = self.session_id();
        let id = call.id.clone();
        let name = call.function.name.clone();
        let arguments = call.function.arguments.clone();
        let request = RecordedMessage::new(Message::assistant_with_tools("", vec![call]));
        if delivery.enabled() {
            delivery
                .publish(session, run, EventKind::RunStarted)
                .await?;
            delivery
                .publish(session, run, EventKind::UserToolRequested(request.clone()))
                .await?;
            delivery
                .publish(
                    session,
                    run,
                    EventKind::ToolIntent {
                        request: request.id,
                        call_id: id.clone(),
                    },
                )
                .await?;
        }
        let _ = events.send(AgentEvent::ToolCall {
            id: id.clone(),
            name: name.clone(),
            arguments,
            origin: CallOrigin::User,
        });
        let started = Instant::now();
        let result = operation.await;
        let execution = ToolExecution {
            origin: CallOrigin::User,
            elapsed: Some(started.elapsed()),
            child: None,
            interventions: Vec::new(),
        };
        let (status, output) = match &result {
            Ok(output) => (ToolStatus::Succeeded, output),
            Err(error) => (ToolStatus::Failed, error),
        };
        let body = Message::tool_result(&id, output);
        let key = self
            .save_result(
                run,
                delivery.enabled().then_some(request.id),
                status,
                execution,
                &body,
            )
            .await?;
        let confirmed = if delivery.enabled() {
            Some(
                delivery
                    .confirm(session, run, EventKind::ToolGroupCommitted(request.id))
                    .await?,
            )
        } else {
            None
        };
        self.lock_memory()?
            .append_tool_group((request.id, (*request.body).clone()), vec![(key, body)]);
        if let Some(event) = confirmed {
            delivery.observe(&event);
            delivery
                .publish(
                    session,
                    run,
                    EventKind::RunFinished {
                        succeeded: result.is_ok(),
                    },
                )
                .await?;
        }
        if let Some(session) = &self.ctx.session {
            session.leave();
        }
        let _ = events.send(match result {
            Ok(output) => AgentEvent::ToolSuccessful { id, name, output },
            Err(error) => AgentEvent::ToolFailure { id, name, error },
        });
        Ok(())
    }

    /// Sequential approvals precede dispatch. No approved tool starts before
    /// its intent is confirmed. Completed results can arrive in any order.
    /// On a write failure, drain dispatched work and release all reservations.
    async fn execute_tool_calls(
        &self,
        run_id: RunId,
        request: Option<MessageId>,
        assistant: &Message,
        tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Result<(), AgentError> {
        let calls = assistant.tool_calls.as_deref().unwrap_or_default();
        let session = self.session_id().as_str();
        let skipped = ToolExecution {
            origin: CallOrigin::Llm,
            elapsed: None,
            child: None,
            interventions: Vec::new(),
        };
        // Each slot belongs to one provider call even if tools finish out of order.
        let mut approvals = vec![Vec::new(); calls.len()];
        let mut ready = Vec::new();
        let mut ordered = vec![None; calls.len()];
        if let Some(sender) = tx {
            for call in calls {
                let _ = sender.send(AgentEvent::ToolCall {
                    id: call.id.clone(),
                    name: call.function.name.clone(),
                    arguments: call.function.arguments.clone(),
                    origin: CallOrigin::Llm,
                });
            }
        }
        // Track approvals until dispatch so an intent failure releases even earlier slots.
        let preflight: Result<(), AgentError> = async {
            'approval: for (index, call) in calls.iter().enumerate() {
                if self.stopping() {
                    let message = Message::tool_result(&call.id, "Cancelled before approval");
                    let id = self
                        .save_result(
                            run_id,
                            request,
                            ToolStatus::Rejected,
                            skipped.clone(),
                            &message,
                        )
                        .await?;
                    ordered[index] = Some((id, message));
                    if let Some(sender) = tx {
                        let _ = sender.send(AgentEvent::ToolRejected {
                            id: call.id.clone(),
                            name: call.function.name.clone(),
                            reason: "cancelled".into(),
                        });
                    }
                    continue;
                }
                for (position, hook) in self.ctx.hooks.iter().enumerate() {
                    let decision = DECISIONS.sync_scope(Default::default(), || {
                        let decision = hook.before_tool_call(session, call);
                        DECISIONS.with(|items| approvals[index].append(&mut items.borrow_mut()));
                        decision
                    });
                    if let Err(error) = decision {
                        let reason = error.to_string();
                        for previous in &self.ctx.hooks[..position] {
                            previous.on_tool_rejected(session, call, &reason)
                        }
                        let message =
                            Message::tool_result(&call.id, format!("Tool rejected: {reason}"));
                        let id = self
                            .save_result(
                                run_id,
                                request,
                                ToolStatus::Rejected,
                                ToolExecution {
                                    interventions: std::mem::take(&mut approvals[index]),
                                    ..skipped.clone()
                                },
                                &message,
                            )
                            .await?;
                        ordered[index] = Some((id, message));
                        if let Some(sender) = tx {
                            let _ = sender.send(AgentEvent::ToolRejected {
                                id: call.id.clone(),
                                name: call.function.name.clone(),
                                reason,
                            });
                        }
                        continue 'approval;
                    }
                }
                ready.push(index);
            }
            if let Some(request) = request {
                for &index in &ready {
                    self.ctx
                        .delivery
                        .publish(
                            self.session_id(),
                            run_id,
                            EventKind::ToolIntent {
                                request,
                                call_id: calls[index].id.clone(),
                            },
                        )
                        .await?;
                }
            }
            Ok(())
        }
        .await;
        if let Err(error) = preflight {
            for index in ready {
                for hook in &self.ctx.hooks {
                    hook.on_tool_failed(
                        session,
                        &calls[index],
                        "dispatch cancelled before execution",
                    )
                }
            }
            return Err(error);
        }
        // JoinSet yields in completion order. Catch tool panics inside each task
        // so the original request position remains available for pairing.
        let mut tasks = tokio::task::JoinSet::new();
        let mut positions = std::collections::HashMap::new();
        let mut single = None;
        // Approved calls may be cancelled while waiting for the intent receipt.
        // Give every reserved hook a terminal callback and keep all pairs complete.
        if self.stopping() {
            for &index in &ready {
                for hook in &self.ctx.hooks {
                    hook.on_tool_failed(session, &calls[index], "cancelled before dispatch")
                }
            }
            for index in ready.drain(..) {
                let call = &calls[index];
                let message = Message::tool_result(&call.id, "Cancelled before dispatch");
                let id = self
                    .save_result(
                        run_id,
                        request,
                        ToolStatus::Failed,
                        ToolExecution {
                            interventions: std::mem::take(&mut approvals[index]),
                            ..skipped.clone()
                        },
                        &message,
                    )
                    .await?;
                ordered[index] = Some((id, message));
                if let Some(sender) = tx {
                    let _ = sender.send(AgentEvent::ToolFailure {
                        id: call.id.clone(),
                        name: call.function.name.clone(),
                        error: "cancelled before dispatch".into(),
                    });
                }
            }
        }
        if let [index] = ready.as_slice() {
            single = Some((
                *index,
                execute_guarded(&self.ctx.tools, &calls[*index], tx).await,
            ));
        } else {
            for index in ready {
                let tools = self.ctx.tools.clone();
                let call = calls[index].clone();
                let sender = tx.clone();
                let task =
                    tasks.spawn(async move { execute_guarded(&tools, &call, &sender).await });
                positions.insert(task.id(), index);
            }
        }
        let mut failure = None;
        loop {
            let (index, (result, mut execution)) = match single.take() {
                Some(result) => result,
                None => {
                    let Some(joined) = tasks.join_next_with_id().await else {
                        break;
                    };
                    let (task_id, output) = match joined {
                        Ok(completed) => completed,
                        Err(error) => (
                            error.id(),
                            (Err("Tool task cancelled".into()), skipped.clone()),
                        ),
                    };
                    let index = positions
                        .remove(&task_id)
                        .ok_or_else(|| AgentError::Memory("untracked tool task".into()))?;
                    (index, output)
                }
            };
            let call = &calls[index];
            if !approvals[index].is_empty() {
                approvals[index].append(&mut execution.interventions);
                execution.interventions = std::mem::take(&mut approvals[index]);
            }
            for hook in &self.ctx.hooks {
                match &result {
                    Ok(output) => hook.after_tool_call(session, call, output),
                    Err(error) => hook.on_tool_failed(session, call, error),
                }
            }
            if failure.is_some() {
                continue;
            }
            let (status, content) = match &result {
                Ok(output) => (ToolStatus::Succeeded, output),
                Err(error) => (ToolStatus::Failed, error),
            };
            let message = Message::tool_result(&call.id, content);
            match self
                .save_result(run_id, request, status, execution, &message)
                .await
            {
                Ok(id) => ordered[index] = Some((id, message)),
                Err(error) => {
                    failure = Some(error);
                    continue;
                }
            }
            if let Some(sender) = tx {
                let id = call.id.clone();
                let name = call.function.name.clone();
                let _ = sender.send(match result {
                    Ok(output) => AgentEvent::ToolSuccessful { id, name, output },
                    Err(error) => AgentEvent::ToolFailure { id, name, error },
                });
            }
        }
        if let Some(error) = failure {
            return Err(error);
        }
        // Only the marker publishes these already recorded bodies. One write
        // lock prevents a reader from seeing an incomplete group.
        let messages = ordered
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| AgentError::Memory("missing tool result".into()))?;
        let confirmed = if let Some(request) = request {
            Some(
                self.ctx
                    .delivery
                    .confirm(
                        self.session_id(),
                        run_id,
                        EventKind::ToolGroupCommitted(request),
                    )
                    .await?,
            )
        } else {
            None
        };
        self.lock_memory()?.append_tool_group(
            (request.unwrap_or_else(MessageId::fresh), assistant.clone()),
            messages,
        );
        if let Some(event) = confirmed {
            self.ctx.delivery.observe(&event)
        }
        Ok(())
    }

    /// Drive the ReAct loop shared by streaming and non-streaming runs.
    ///
    /// # High-level flow
    ///
    /// ```text
    /// begin_run
    ///     │
    ///     ▼
    /// ┌─► drain_pending_hints
    /// │   prepare_llm_call       ← run hooks, then snapshot memory
    /// │       │
    /// │       ├─ streaming ─────► stream_completion   ──┐
    /// │       └─ non-streaming ─► generate_completion ─┤
    /// │                                                │
    /// │   handle_completion ◄── message, reason, usage ┘
    /// │       │
    /// ├───────┤ ToolCalls → execute the validated batch
    /// └───────┤ Length    → keep partial text for continuation
    ///         └ Stop      → return the final answer
    ///                           │
    ///                           ▼
    ///                       finish_run (also called on error)
    /// ```
    ///
    /// # Step budget
    ///
    /// Each logical LLM call consumes one step.  Provider retries, individual
    /// tools and a subagent's own steps do not advance the parent's counter.
    /// The last allowed step may still return a final answer.  If it calls
    /// tools, their results are committed before the loop reports
    /// [`AgentError::MaxStepsReached`].  A zero budget skips the first call.
    async fn run_loop(
        &self,
        run_id: RunId,
        tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Result<String, AgentError> {
        for step in (1..=self.ctx.max_steps).filter_map(std::num::NonZeroUsize::new) {
            if self.stopping() {
                return Err(AgentError::Cancelled);
            }
            if self.ctx.delivery.enabled() {
                self.ctx
                    .delivery
                    .publish(self.session_id(), run_id, EventKind::StepStarted(step))
                    .await?;
            }
            self.drain_pending_hints(run_id).await?;
            let messages = self.prepare_llm_call(run_id, step.get()).await?;
            let request = CompletionRequest::new(&self.ctx.model, messages)
                .with_stream(self.ctx.streaming)
                .with_tools(self.ctx.tools.to_tool_defs())
                .with_reasoning_effort(ReasoningEffort::Max);
            let AcceptedResponse {
                message,
                reason,
                usage,
                action,
                elapsed,
            } = self.dispatch_model(run_id, step.get(), request, tx).await?;
            let confirmed = if self.ctx.delivery.enabled() {
                let recorded = RecordedMessage::new(message.clone());
                let id = recorded.id;
                let event = self
                    .ctx
                    .delivery
                    .confirm(
                        self.session_id(),
                        run_id,
                        EventKind::LlmCompleted {
                            elapsed: Some(elapsed),
                            step: step.get(),
                            reason,
                            usage: usage.clone(),
                            message: recorded,
                        },
                    )
                    .await?;
                Some((id, event))
            } else {
                None
            };
            if let Some(answer) = self
                .handle_completion(run_id, confirmed, message, action, usage, tx)
                .await?
            {
                return Ok(answer);
            }
        }
        if self.stopping() {
            return Err(AgentError::Cancelled);
        }
        Err(AgentError::MaxStepsReached(self.ctx.max_steps))
    }

    /// Commit each dispatch before I/O. A stop during backoff prevents the
    /// next request. A stop after dispatch can cancel I/O but never a commit.
    async fn dispatch_model(
        &self,
        run_id: RunId,
        step: usize,
        request: CompletionRequest,
        tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Result<AcceptedResponse, AgentError> {
        let mut attempt = NonZeroUsize::MIN;
        let mut delay = Duration::from_millis(500);
        let mut pending = Some(request);
        loop {
            if self.stopping() {
                return Err(AgentError::Cancelled);
            }
            // Retain a copy only while a retry remains possible.
            let request = if attempt.get() <= self.ctx.max_retries {
                pending.clone()
            } else {
                pending.take()
            }
            .ok_or_else(|| AgentError::Memory("missing retry request".into()))?;
            if self.ctx.delivery.enabled() {
                let context_version = Some(self.memory().read()?.version());
                self.ctx
                    .delivery
                    .publish(
                        self.session_id(),
                        run_id,
                        EventKind::LlmRequested {
                            step,
                            attempt,
                            model: request.model.clone(),
                            context_len: request.messages.len(),
                            context_version,
                            streaming: request.stream,
                            tool_count: request.tools.as_ref().map_or(0, Vec::len),
                            max_tokens: request.max_tokens,
                            reasoning_effort: request.reasoning_effort,
                        },
                    )
                    .await?;
            }
            if attempt.get() > 1 {
                for hook in &self.ctx.hooks {
                    hook.on_llm_retry(self.session_id().as_str(), attempt.get());
                }
            }
            let mut report = AttemptFailure {
                stage: FailureStage::Request,
                elapsed: Duration::ZERO,
                reason: None,
                usage: None,
                backoff: None,
            };
            let started = Instant::now();
            let response = {
                let generation = async {
                    if request.stream {
                        self.stream_completion(request, tx, &mut report).await
                    } else {
                        self.generate_completion(request, &mut report).await
                    }
                };
                if let Some(mut stop) = self.ctx.cancellation.clone() {
                    tokio::select! {
                        biased;
                        result = generation => result,
                        Ok(_) = stop.wait_for(|flag| *flag) => Err(AgentError::Cancelled),
                    }
                } else {
                    generation.await
                }
            };
            report.elapsed = started.elapsed();
            let validated = response.and_then(|(message, reason)| {
                let action = resolve_completion(reason.clone(), &message)?;
                Ok(AcceptedResponse {
                    message,
                    reason,
                    usage: report.usage.take(),
                    action,
                    elapsed: report.elapsed,
                })
            });
            let error = match validated {
                Ok(accepted) => return Ok(accepted),
                Err(error) => error,
            };
            if matches!(error, AgentError::Cancelled) {
                report.stage = FailureStage::Cancelled;
            }
            if let AgentError::Provider(source) = &error {
                // Reopening a stream could duplicate already displayed previews.
                let retry = report.stage == FailureStage::Request
                    && attempt.get() <= self.ctx.max_retries
                    && attempt.get() < usize::MAX
                    && is_retryable(source);
                report.backoff = retry.then_some(delay);
                for hook in &self.ctx.hooks {
                    hook.on_llm_error(self.session_id().as_str(), source, attempt.get(), retry);
                }
            }
            let retry = report.backoff.is_some();
            if self.ctx.delivery.enabled() {
                self.ctx
                    .delivery
                    .publish(
                        self.session_id(),
                        run_id,
                        EventKind::LlmFailed {
                            step,
                            failure: Some(report),
                        },
                    )
                    .await?;
            }
            if !retry {
                return Err(error);
            }
            if let Some(mut stop) = self.ctx.cancellation.clone() {
                tokio::select! {
                    Ok(_) = stop.wait_for(|flag| *flag) => return Err(AgentError::Cancelled),
                    () = tokio::time::sleep(delay) => {}
                }
            } else {
                tokio::time::sleep(delay).await;
            }
            delay = delay.saturating_mul(2);
            attempt = attempt.saturating_add(1);
        }
    }

    /// Preserve metadata even if response validation rejects the assistant body.
    async fn generate_completion(
        &self,
        request: CompletionRequest,
        report: &mut AttemptFailure,
    ) -> Result<(Message, FinishReason), AgentError> {
        let response = self.ctx.llm.generate(request).await?;
        report.stage = FailureStage::Validation;
        report.usage = response.usage;
        let choice = response
            .choices
            .into_iter()
            .next()
            .ok_or(AgentError::NoChoices)?;
        report.reason = choice.finish_reason.clone();
        let reason = choice
            .finish_reason
            .ok_or(AgentError::MissingFinishReason)?;
        let msg = Message {
            role: Role::Assistant,
            content: choice.message.content.unwrap_or_default(),
            reasoning_content: choice.message.reasoning_content,
            tool_calls: choice.message.tool_calls.filter(|calls| !calls.is_empty()),
            tool_call_id: None,
            name: None,
        };

        Ok((msg, reason))
    }

    /// Open the SSE stream and assemble one complete assistant message.
    ///
    /// # Chunk handling
    ///
    /// [`emit_chunk_events`] forwards previews and feeds the accumulator.
    /// Without an event sender, feed it directly so that each chunk is
    /// ingested exactly once in either mode.
    ///
    /// A provider may send usage in a separate chunk after the finish reason.
    /// Drain to EOF before validating the response.  Each read has its own
    /// 120-second timeout, including the wait for trailing usage.
    async fn stream_completion(
        &self,
        request: CompletionRequest,
        tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
        report: &mut AttemptFailure,
    ) -> Result<(Message, FinishReason), AgentError> {
        let mut stream = self.ctx.llm.stream(request).await?;
        report.stage = FailureStage::Stream;
        // ── Per-chunk timeout — prevents hanging forever on a stalled
        //    SSE connection.  120s is long enough for the provider to
        //    generate a very large token, but short enough that the user
        //    isn't waiting indefinitely.
        const STREAM_CHUNK_TIMEOUT_SECS: u64 = 120;

        // ── Inner loop: drain the SSE stream chunk by chunk ──
        let mut acc = StreamAccumulator::new();
        loop {
            let chunk_result = match tokio::time::timeout(
                Duration::from_secs(STREAM_CHUNK_TIMEOUT_SECS),
                stream.next(),
            )
            .await
            {
                Ok(Some(result)) => result,
                Ok(None) => break, // validate completion after draining usage
                Err(_elapsed) => {
                    tracing::error!(
                        timeout_secs = STREAM_CHUNK_TIMEOUT_SECS,
                        "SSE stream timed out — no chunk received from provider",
                    );
                    return Err(AgentError::StreamTimeout);
                }
            };
            let chunk = chunk_result?;
            if let Some(tx) = tx {
                emit_chunk_events(tx, &chunk, &mut acc);
            } else {
                acc.ingest(&chunk);
            }
            report.usage = acc.usage.clone();
            report.reason = acc.finish_reason.clone();
        }
        report.stage = FailureStage::Validation;
        acc.finish()
    }

    /// Commit a validated step. Only a final answer ends the run.
    async fn handle_completion(
        &self,
        run_id: RunId,
        confirmed: Option<(MessageId, crate::events::EngineEvent)>,
        msg: Message,
        action: CompletionAction,
        usage: Option<Usage>,
        tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Result<Option<String>, AgentError> {
        {
            let mut memory = self.lock_memory()?;
            memory.accept_usage(usage);
            if !matches!(action, CompletionAction::ExecuteTools) {
                if let Some((id, _)) = &confirmed {
                    memory.push_with_id(*id, msg.clone())
                } else {
                    memory.push(msg.clone())
                }
            }
        }
        let request_id = confirmed.map(|(id, event)| {
            self.ctx.delivery.observe(&event);
            id
        });
        for hook in &self.ctx.hooks {
            hook.on_llm_end(self.session_id().as_str(), &msg);
        }

        // Streaming already emitted previews while accumulating deltas.
        if !self.ctx.streaming
            && let Some(tx) = tx
        {
            if let Some(r) = &msg.reasoning_content
                && !r.is_empty()
            {
                let _ = tx.send(AgentEvent::ReasoningToken(r.clone()));
            }
            let _ = tx.send(AgentEvent::Token(msg.content.clone()));
        }
        match action {
            CompletionAction::ExecuteTools => {
                self.execute_tool_calls(run_id, request_id, &msg, tx)
                    .await?
            }
            CompletionAction::ContinueGeneration => {}
            CompletionAction::FinalAnswer => return Ok(Some(msg.content)),
        }
        Ok(None)
    }
}

// ── StreamAccumulator ─────────────────────────────────────────────────────────
//
// The SSE protocol delivers LLM responses as a sequence of small, incremental
// "deltas" (chunks).  A single assistant message can span dozens of chunks:
// content tokens arrive one at a time, tool-call fragments are spread across
// multiple chunks, and reasoning (chain-of-thought) is interleaved with
// everything else.  `StreamAccumulator` is the buffer that stitches these
// deltas back into a complete [`Message`].

/// Accumulates incremental SSE deltas into a complete assistant [`Message`].
///
/// # Why this exists
///
/// The DeepSeek (and OpenAI-compatible) streaming API sends responses as
/// Server-Sent Events.  Each chunk carries a [`StreamChunk`] with a `delta`
/// field that contains **partial** updates:
///
/// | Delta field | Arrival pattern |
/// |-------------|-----------------|
/// | `content` | One or a few text tokens per chunk, concatenated in order |
/// | `reasoning_content` | Same as content, but for chain-of-thought |
/// | `tool_calls` | Fragmented — `id` and `name` may arrive in one chunk, |
/// |             | `arguments` dribble in over many subsequent chunks |
/// | `finish_reason` | `null` on every chunk except the final one |
///
/// # Tool-call fragmentation
///
/// This is the tricky part.  The provider sends tool calls incrementally:
///
/// ```text
/// Chunk 1:  delta.tool_calls[0] = { index: 0, id: "call_1", function.name: "read" }
/// Chunk 2:  delta.tool_calls[0] = { index: 0, function.arguments: "{\"file" }
/// Chunk 3:  delta.tool_calls[0] = { index: 0, function.arguments: "_path\": " }
/// Chunk 4:  delta.tool_calls[0] = { index: 0, function.arguments: "\"src/main.rs\"}" }
/// Chunk 5:  (final — finish_reason: "tool_calls")
/// ```
///
/// We key by `tc.index` (a `u32`), creating a [`ToolCallAccumulator`] on first
/// sight and appending argument fragments on subsequent chunks.  The `id` and
/// `name` are set once (first non-empty value wins — they're typically only
/// populated in the first chunk for a given index).
///
/// # `BTreeMap` ordering
///
/// A [`BTreeMap<u32, _>`] is used instead of [`HashMap`](std::collections::HashMap) so that when we
/// materialize the tool calls in [`StreamAccumulator::finish`], they are emitted
/// in the same order the LLM declared them.  Tool execution order matters:
/// the LLM may intend `tool[0]` to run before `tool[1]`.
struct StreamAccumulator {
    /// Usage-only chunks do not count as model choices.
    saw_choice: bool,
    /// Accumulated text content (the assistant's "answer" text).
    content: String,
    /// Accumulated reasoning / chain-of-thought text.
    reasoning: String,
    /// In-progress tool calls, keyed by the LLM-assigned index.
    tool_calls: BTreeMap<u32, ToolCallAccumulator>,
    /// The `finish_reason` from the terminal chunk; `None` until the
    /// final chunk arrives.
    finish_reason: Option<FinishReason>,
    /// Usage may arrive in a separate chunk after the terminal choice.
    usage: Option<Usage>,
    /// Indices of tool calls that have already been announced via a
    /// [`ToolCallStart`](AgentEvent::ToolCallStart) event.  Prevents
    /// duplicate announcements across multiple chunks for the same index.
    announced: HashSet<u32>,
}

/// Buffers incremental fields for a single tool call during streaming.
///
/// The SSE protocol fragments tool calls across multiple chunks —
/// `id` and `name` typically arrive in one chunk, while `arguments`
/// stream in as incremental JSON fragments over subsequent chunks.
struct ToolCallAccumulator {
    id: String,
    name: String,
    arguments: String,
}

impl StreamAccumulator {
    fn new() -> Self {
        Self {
            saw_choice: false,
            content: String::new(),
            reasoning: String::new(),
            tool_calls: BTreeMap::new(),
            finish_reason: None,
            usage: None,
            announced: HashSet::new(),
        }
    }

    /// Ingest one SSE chunk, appending its deltas to the internal buffers.
    ///
    /// Called once per chunk in the inner streaming loop.  For each
    /// [`choice`](StreamChunk::choices) in the chunk:
    ///
    /// - **Text content** and **reasoning** are appended verbatim to their
    ///   respective `String` buffers.  These are simple concatenations —
    ///   the provider sends them in display order.
    ///
    /// - **Tool calls** are merged by `index`.  A [`ToolCallAccumulator`] is
    ///   created on first encounter; subsequent chunks append `function.arguments`
    ///   fragments and overwrite `id`/`function.name` if the incoming chunk
    ///   carries non-empty values for those fields.
    ///
    /// - **`finish_reason`** is captured from the final chunk (it's `null` on
    ///   all intermediate chunks).  Only the last non-null value is retained.
    ///
    /// This method is deliberately infallible — SSE parse errors are handled
    /// upstream in `stream_completion`, and this is pure string accumulation.
    fn ingest(&mut self, chunk: &StreamChunk) {
        self.saw_choice |= !chunk.choices.is_empty();
        for choice in &chunk.choices {
            if let Some(ref c) = choice.delta.content {
                self.content.push_str(c);
            }
            if let Some(ref r) = choice.delta.reasoning_content {
                self.reasoning.push_str(r);
            }
            if let Some(ref tool_calls) = choice.delta.tool_calls {
                for tc in tool_calls {
                    let entry =
                        self.tool_calls
                            .entry(tc.index)
                            .or_insert_with(|| ToolCallAccumulator {
                                id: tc.id.clone(),
                                name: String::new(),
                                arguments: String::new(),
                            });
                    // id and name are typically set in the first chunk for a
                    // given index; subsequent chunks carry only argument fragments.
                    // Non-empty checks prevent clobbering with empty strings.
                    if !tc.id.is_empty() {
                        entry.id = tc.id.clone();
                    }
                    if !tc.function.name.is_empty() {
                        entry.name = tc.function.name.clone();
                    }
                    // Arguments are always appended — they arrive as JSON
                    // fragments spread across multiple chunks.
                    entry.arguments.push_str(&tc.function.arguments);
                }
            }
            // finish_reason is `null` on every intermediate chunk.  Only the
            // terminal chunk carries a value like `"stop"`, `"tool_calls"`,
            // or `"length"`.
            if let Some(ref fr) = choice.finish_reason {
                self.finish_reason = Some(fr.clone());
            }
        }
        if let Some(ref u) = chunk.usage {
            self.usage = Some(u.clone());
        }
    }

    /// Drain newly-announced `(id, name)` pairs since the last call.
    ///
    /// Called after [`ingest`](Self::ingest) in the streaming loop.  A tool call is
    /// "announceable" when its name is non-empty and its index has not
    /// yet been announced.  Once announced, an index is tracked in the
    /// [`announced`](StreamAccumulator::announced) set to prevent duplicates.
    fn take_announcements(&mut self) -> Vec<(String, String)> {
        let mut announcements = Vec::new();
        for (&idx, tc) in &self.tool_calls {
            if !tc.name.is_empty() && !self.announced.contains(&idx) {
                self.announced.insert(idx);
                announcements.push((tc.id.clone(), tc.name.clone()));
            }
        }
        announcements
    }

    /// Materialize all accumulated deltas into a single assistant [`Message`].
    ///
    /// Require an explicit terminal reason before committing any deltas.
    ///
    /// # Tool-call materialization
    ///
    /// The `BTreeMap<u32, ToolCallAccumulator>` is drained in index order,
    /// producing a `Vec<ToolCall>` where each entry has:
    /// - `index: 0` (set after draining — the field is not meaningful on
    ///   constructed messages, only for the provider protocol)
    /// - `id`, `function.name`, `function.arguments` — the fully accumulated values
    ///
    /// An empty tool-calls list is normalized to `None` (the provider
    /// distinguishes "no tool calls" from "empty tool-calls list").
    fn finish(self) -> Result<(Message, FinishReason), AgentError> {
        if !self.saw_choice {
            return Err(AgentError::NoChoices);
        }
        let reason = self.finish_reason.ok_or(AgentError::IncompleteStream)?;

        let tool_calls: Vec<ToolCall> = self
            .tool_calls
            .into_values()
            .map(|acc| ToolCall {
                index: 0,
                id: acc.id,
                kind: ToolCallKind::Function,
                function: ToolCallFunction {
                    name: acc.name,
                    arguments: acc.arguments,
                },
            })
            .collect();

        let tool_calls = if tool_calls.is_empty() {
            None
        } else {
            Some(tool_calls)
        };

        let msg = Message {
            role: Role::Assistant,
            content: self.content,
            reasoning_content: if self.reasoning.is_empty() {
                None
            } else {
                Some(self.reasoning)
            },
            tool_calls,
            tool_call_id: None,
            name: None,
        };
        Ok((msg, reason))
    }
}

// ── Event emission ────────────────────────────────────────────────────────────

/// Push per-chunk events to the TUI channel and update the accumulator.
///
/// This is the glue between the streaming pipeline and the user interface.
/// For each choice in the chunk:
///
/// - **`content` delta** → emits [`AgentEvent::Token`] so the TUI can render
///   text character-by-character as the model generates it.
/// - **`reasoning_content` delta** → emits [`AgentEvent::ReasoningToken`] for
///   chain-of-thought display (typically rendered in a collapsible section or
///   dimmed style in the TUI).
///
/// After emitting events, the chunk is passed to [`StreamAccumulator::ingest`]
/// so the full message can be materialized later.
///
/// # Why two paths?
///
/// The TUI needs **immediate** text for real-time rendering, but the agent
/// loop needs the **complete** message for tool-call extraction and memory
/// storage.  Events are fire-and-forget (the `let _ =` drops send errors
/// when the TUI has gone away), while accumulation is infallible.
///
/// When `tx` is `None` (library mode — no TUI attached), this function is
/// not called at all; the inner loop calls `acc.ingest()` directly to skip
/// the event-send overhead.
fn emit_chunk_events(
    tx: &mpsc::UnboundedSender<AgentEvent>,
    chunk: &StreamChunk,
    acc: &mut StreamAccumulator,
) {
    for choice in &chunk.choices {
        if let Some(ref c) = choice.delta.content {
            let _ = tx.send(AgentEvent::Token(c.clone()));
        }
        if let Some(ref r) = choice.delta.reasoning_content {
            let _ = tx.send(AgentEvent::ReasoningToken(r.clone()));
        }
    }
    acc.ingest(chunk);

    // Emit ToolCallStart for tool calls whose name just became known.
    // This gives the TUI immediate feedback — the tool name appears
    // with a spinner while arguments are still streaming in.
    for (id, name) in acc.take_announcements() {
        let _ = tx.send(AgentEvent::ToolCallStart { id, name });
    }
}

// ── Parallel tool execution helpers ──────────────────────────────────────────

/// Drive a single tool's [`ProgressStream`](crate::tools::ProgressStream) to completion, emitting
/// [`AgentEvent::ToolProgress`] events in real-time.
///
/// Called from spawned tasks (parallel path) or inline (fast path).
async fn execute_one_tool(
    tools: &ToolRegistry,
    tc: &ToolCall,
    tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
    execution: &mut ToolExecution,
) -> Result<String, String> {
    let mut stream = tools
        .execute_stream(&tc.function.name, &tc.function.arguments)
        .ok_or_else(|| format!("Tool not found: {}", tc.function.name))?
        .map_err(|err| err.to_string())?;
    let mut final_output = String::new();
    while let Some(progress) = stream.next().await {
        match progress {
            Progress::InProgress(msg) => {
                if let Some(tx) = tx {
                    let _ = tx.send(AgentEvent::ToolProgress {
                        id: tc.id.clone(),
                        name: tc.function.name.clone(),
                        message: msg,
                    });
                }
            }
            Progress::Done(output) => final_output = output,
        }
    }
    execution.child = stream.child_summary();
    Ok(final_output)
}

/// Keep the original call identity when either a synchronous tool or its stream panics.
async fn execute_guarded(
    tools: &ToolRegistry,
    call: &ToolCall,
    sender: &Option<mpsc::UnboundedSender<AgentEvent>>,
) -> (Result<String, String>, ToolExecution) {
    use futures_util::FutureExt;
    // Time inside the task, excluding approval, queueing and join order.
    let started = Instant::now();
    let mut execution = ToolExecution {
        origin: CallOrigin::Llm,
        elapsed: None,
        child: None,
        interventions: Vec::new(),
    };
    let result = DECISIONS
        .scope(Default::default(), async {
            let output =
                std::panic::AssertUnwindSafe(execute_one_tool(tools, call, sender, &mut execution))
                    .catch_unwind()
                    .await
                    .unwrap_or_else(|payload| {
                        Err(format!(
                            "Tool task panicked: {}",
                            super::panic_message(&*payload)
                        ))
                    });
            execution.interventions = DECISIONS.with(std::cell::RefCell::take);
            output
        })
        .await;
    execution.elapsed = Some(started.elapsed());
    (result, execution)
}

// ── Retry helpers ─────────────────────────────────────────────────────────────

/// One validated assistant body ready for a single atomic publication.
struct AcceptedResponse {
    /// Provider body.
    message: Message,
    /// Actual terminal reason.
    reason: FinishReason,
    /// Provider-reported consumption.
    usage: Option<Usage>,
    /// Validated loop transition.
    action: CompletionAction,
    /// Provider time including trailing usage.
    elapsed: Duration,
}

/// Classify provider errors before opening a stream.
fn is_retryable(err: &ProviderError) -> bool {
    match err {
        ProviderError::Http(_) => true,
        ProviderError::Api { status, .. } => status >= &500u16,
        ProviderError::Parse(_) => false,
        ProviderError::StreamingNotSupported | ProviderError::InsufficientSystemResource => false,
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stream_accumulator_text_only() {
        let mut acc = StreamAccumulator::new();
        let chunk: StreamChunk = serde_json::from_str(
            r#"{"id":"1","object":"c","created":1,"model":"m","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}],"usage":null}"#,
        )
        .unwrap();
        acc.ingest(&chunk);
        assert!(matches!(acc.finish(), Err(AgentError::IncompleteStream)));
    }

    #[test]
    fn test_stream_accumulator_captures_usage() {
        let mut acc = StreamAccumulator::new();

        // Intermediate chunk — usage is null
        let chunk1: StreamChunk = serde_json::from_str(
            r#"{"id":"1","object":"c","created":1,"model":"m","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}],"usage":null}"#,
        )
        .unwrap();
        acc.ingest(&chunk1);
        assert!(acc.usage.is_none());

        // Final chunk — carries usage alongside finish_reason
        let chunk2: StreamChunk = serde_json::from_str(
            r#"{"id":"1","object":"c","created":1,"model":"m","choices":[{"index":0,"delta":{"content":""},"finish_reason":"stop"}],"usage":{"prompt_tokens":297,"completion_tokens":48,"total_tokens":345}}"#,
        )
        .unwrap();
        acc.ingest(&chunk2);
        let usage = acc.usage.as_ref().unwrap();
        assert_eq!(usage.prompt_tokens, 297);
        assert_eq!(usage.completion_tokens, 48);
        assert_eq!(usage.total_tokens, 345);
    }

    #[test]
    fn test_agent_error_display() {
        assert!(AgentError::MaxStepsReached(10).to_string().contains("10"));
        assert!(AgentError::NoOutput.to_string().contains("empty"));
    }

    #[test]
    fn test_is_retryable() {
        assert!(is_retryable(&ProviderError::http_message("timeout")));
        assert!(is_retryable(&ProviderError::Api {
            status: 503,
            body: "".into()
        }));
        assert!(!is_retryable(&ProviderError::Api {
            status: 400,
            body: "".into()
        }));
        assert!(!is_retryable(&ProviderError::Parse("oops".into())));
    }

    #[test]
    fn test_provider_error_source_chain() {
        // The source chain must survive the provider → agent boundary:
        // AgentError::Provider → ProviderError::Http → the transport
        // error (a boxed io::Error stands in for reqwest::Error here —
        // reqwest 0.13 does not allow constructing Error values outside
        // the crate, but the boxing path is identical).
        let io = std::io::Error::new(std::io::ErrorKind::ConnectionRefused, "refused");
        let provider_err = ProviderError::Http(Box::new(io));
        let agent_err = AgentError::from(provider_err);

        let transport = std::error::Error::source(&agent_err)
            .and_then(std::error::Error::source)
            .expect("chain: AgentError → ProviderError → transport error");
        assert!(
            transport.to_string().contains("refused"),
            "transport error must survive the chain, got: {transport}"
        );
    }

    // ── Hook terminal-callback pairing (integration) ──────────────

    use crate::provider::{Choice, ChoiceMessage, CompletionResponse};
    use std::collections::VecDeque;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// Scripted LLM client — pops responses from a queue.
    struct ScriptedClient {
        responses: Mutex<VecDeque<CompletionResponse>>,
    }

    impl LLMClient for ScriptedClient {
        async fn generate(
            &self,
            _req: CompletionRequest,
        ) -> Result<CompletionResponse, ProviderError> {
            Ok(self
                .responses
                .lock()
                .unwrap()
                .pop_front()
                .expect("no scripted response left"))
        }

        async fn stream(
            &self,
            _req: CompletionRequest,
        ) -> Result<
            futures_util::stream::BoxStream<'static, Result<StreamChunk, ProviderError>>,
            ProviderError,
        > {
            unreachable!("ScriptedClient::stream should not be called (streaming disabled)")
        }
    }

    /// Records every `on_tool_rejected` notification it receives.
    struct RecordingHook {
        rejections: Arc<Mutex<Vec<(String, String)>>>,
    }

    impl AgentHook for RecordingHook {
        fn on_tool_rejected(&self, _session_id: &str, tool_call: &ToolCall, error: &str) {
            self.rejections
                .lock()
                .unwrap()
                .push((tool_call.id.clone(), error.to_string()));
        }
    }

    /// Rejects every tool call it sees.
    struct RejectAllHook;

    impl AgentHook for RejectAllHook {
        fn before_tool_call(
            &self,
            _session_id: &str,
            tool_call: &ToolCall,
        ) -> Result<(), AgentError> {
            Err(AgentError::ToolRejected {
                name: tool_call.function.name.clone(),
                reason: "blocked by test hook".into(),
            })
        }
    }

    fn assistant_with_tool_calls(tc: ToolCall) -> CompletionResponse {
        CompletionResponse {
            id: "1".into(),
            object: "chat.completion".into(),
            created: 0,
            model: "test".into(),
            choices: vec![Choice {
                index: 0,
                message: ChoiceMessage {
                    role: Role::Assistant,
                    content: None,
                    reasoning_content: None,
                    tool_calls: Some(vec![tc]),
                },
                finish_reason: Some(FinishReason::ToolCalls),
            }],
            usage: None,
        }
    }

    fn plain_response(text: &str) -> CompletionResponse {
        CompletionResponse {
            id: "2".into(),
            object: "chat.completion".into(),
            created: 0,
            model: "test".into(),
            choices: vec![Choice {
                index: 0,
                message: ChoiceMessage {
                    role: Role::Assistant,
                    content: Some(text.into()),
                    reasoning_content: None,
                    tool_calls: None,
                },
                finish_reason: Some(FinishReason::Stop),
            }],
            usage: None,
        }
    }

    /// End-to-end: a tool call rejected by a later hook must deliver
    /// `on_tool_rejected` to every hook that approved it beforehand —
    /// the terminal-callback pairing guarantee that keeps hook side
    /// effects (quota slots, timing records) from leaking.
    #[test]
    fn test_hooks_before_rejector_get_on_tool_rejected() {
        let tc = ToolCall {
            index: 0,
            id: "call_1".into(),
            kind: ToolCallKind::Function,
            function: ToolCallFunction {
                name: "shell".into(),
                arguments: "{}".into(),
            },
        };
        let client = ScriptedClient {
            responses: Mutex::new(VecDeque::from([
                assistant_with_tool_calls(tc),
                plain_response("done"),
            ])),
        };
        let rejections = Arc::new(Mutex::new(Vec::new()));

        let agent = Agent::builder(client, "test-model")
            .streaming(false)
            .hook(RecordingHook {
                rejections: Arc::clone(&rejections),
            })
            .hook(RejectAllHook)
            .build()
            .unwrap();

        let answer = futures_executor::block_on(agent.run("hi")).unwrap();
        assert_eq!(answer, "done", "run must complete after the rejection");

        // The recording hook approved the call (its before_tool_call is
        // a no-op Ok) and must therefore receive the terminal callback.
        let got = rejections.lock().unwrap().clone();
        assert_eq!(
            got,
            vec![(
                "call_1".to_string(),
                "tool 'shell' rejected: blocked by test hook".to_string()
            )],
            "hooks before the rejector must receive on_tool_rejected with the full error"
        );
    }

    // ── finish_run must not hold the memory write lock ──────────────

    /// Records whether memory was write-locked while `on_run_finish`
    /// hooks were notified.
    ///
    /// Application hooks may take
    /// `memory.read()` in `on_run_finish` — if the engine still holds
    /// its write guard when calling `finish_run`, that read blocks the
    /// agent task forever (self-deadlock) and every save path behind
    /// the hook stalls.  `try_read` turns the deadlock into a
    /// deterministic test failure instead of a hung test.
    struct WriteLockFreeHook {
        write_locked: Arc<AtomicBool>,
    }

    #[crate::async_trait]
    impl AgentHook for WriteLockFreeHook {
        async fn on_run_finish(
            &self,
            _session_id: &str,
            _outcome: &RunOutcome,
            memory: &SharedMemory,
        ) {
            if memory.read().is_err() {
                self.write_locked.store(true, Ordering::SeqCst);
            }
        }
    }

    type Script = Vec<Result<StreamChunk, ProviderError>>;

    /// One chunk sequence per model step.
    struct ScriptedStreamClient {
        /// Capture exact provider inputs independently of the session recorder.
        requests: Arc<Mutex<Vec<Vec<Message>>>>,
        steps: Mutex<VecDeque<Script>>,
    }

    impl ScriptedStreamClient {
        fn new<const N: usize>(steps: [Script; N]) -> Self {
            Self {
                requests: Default::default(),
                steps: Mutex::new(steps.into()),
            }
        }
    }

    impl LLMClient for ScriptedStreamClient {
        async fn generate(
            &self,
            req: CompletionRequest,
        ) -> Result<CompletionResponse, ProviderError> {
            // Single-chunk fixtures can exercise the same step in either mode.
            self.requests.lock().unwrap().push(req.messages);
            let mut chunks = self
                .steps
                .lock()
                .unwrap()
                .pop_front()
                .expect("unexpected model step");
            assert_eq!(chunks.len(), 1);
            let chunk = chunks.pop().unwrap()?;
            let mut response = plain_response("");
            response.usage = chunk.usage;
            response.choices = chunk
                .choices
                .into_iter()
                .map(|choice| Choice {
                    index: choice.index,
                    finish_reason: choice.finish_reason,
                    message: ChoiceMessage {
                        role: Role::Assistant,
                        content: choice.delta.content,
                        reasoning_content: choice.delta.reasoning_content,
                        tool_calls: choice.delta.tool_calls,
                    },
                })
                .collect();
            Ok(response)
        }

        async fn stream(
            &self,
            req: CompletionRequest,
        ) -> Result<
            futures_util::stream::BoxStream<'static, Result<StreamChunk, ProviderError>>,
            ProviderError,
        > {
            self.requests.lock().unwrap().push(req.messages);
            let chunks = self
                .steps
                .lock()
                .unwrap()
                .pop_front()
                .expect("unexpected model step");
            Ok(Box::pin(futures_util::stream::iter(chunks)))
        }
    }

    /// Two-chunk final-answer stream: a content delta followed by the
    /// terminal `"stop"` chunk (no tool calls, no truncation).
    fn final_answer_chunks(text: &str) -> Vec<Result<StreamChunk, ProviderError>> {
        let chunk = |content: &str, finish_reason: Option<&str>| {
            serde_json::from_value(serde_json::json!({
                "id": "1",
                "object": "c",
                "created": 1,
                "model": "m",
                "choices": [{
                    "index": 0,
                    "delta": {"content": content},
                    "finish_reason": finish_reason,
                }],
                "usage": null,
            }))
            .unwrap()
        };
        vec![Ok(chunk(text, None)), Ok(chunk("", Some("stop")))]
    }

    fn delta(value: serde_json::Value, reason: Option<&str>) -> StreamChunk {
        serde_json::from_value(serde_json::json!({
            "id":"1","object":"c","created":1,"model":"m",
            "choices":[{"index":0,"delta":value,"finish_reason":reason}]
        }))
        .unwrap()
    }

    fn usage_only() -> StreamChunk {
        let mut chunk = delta(serde_json::json!({}), None);
        chunk.choices.clear();
        chunk.usage = Some(Usage {
            prompt_tokens: 2,
            completion_tokens: 1,
            total_tokens: 3,
        });
        chunk
    }

    fn tool_chunk(reason: Option<&str>) -> StreamChunk {
        delta(
            serde_json::json!({"tool_calls":[{
                "index":0,"id":"call_1","type":"function",
                "function":{"name":"echo","arguments":"{}"}
            }]}),
            reason,
        )
    }

    struct RecordingTool(Arc<AtomicBool>);

    impl crate::tools::Tool for RecordingTool {
        fn name(&self) -> &str {
            "echo"
        }
        fn description(&self) -> &str {
            "Record execution"
        }
        fn parameter_schema(&self) -> serde_json::Value {
            serde_json::json!({"type":"object"})
        }
        fn execute_stream(&self, _: &str) -> Result<crate::tools::ProgressStream, ToolError> {
            self.0.store(true, Ordering::SeqCst);
            Ok(crate::tools::ProgressStream::done("ok".into()))
        }
    }

    struct RejectCompletionHook;

    impl AgentHook for RejectCompletionHook {
        fn on_llm_end(&self, _: &str, _: &Message) {
            panic!("unvalidated response reached on_llm_end");
        }
    }

    #[tokio::test]
    async fn failures_never_commit_or_execute() {
        let text = |reason| delta(serde_json::json!({"content":"partial"}), reason);
        let batch = |id: &str, name: &str, args: &str, reason| {
            let mut chunk = tool_chunk(Some(reason));
            chunk.choices[0]
                .delta
                .tool_calls
                .as_mut()
                .unwrap()
                .push(ToolCall {
                    index: 1,
                    id: id.into(),
                    kind: ToolCallKind::Function,
                    function: ToolCallFunction {
                        name: name.into(),
                        arguments: args.into(),
                    },
                });
            vec![Ok(chunk)]
        };
        let invalid = |reason| AgentError::InvalidToolCall { index: 1, reason };
        for streaming in [true, false] {
            for (mut chunks, expected) in [
                (
                    batch("2", "echo", "{", "length"),
                    AgentError::InvalidFinishReason(FinishReason::Length),
                ),
                (
                    batch(" ", "echo", "{}", "tool_calls"),
                    invalid("missing id"),
                ),
                (
                    batch("2", "", "{}", "tool_calls"),
                    invalid("missing function name"),
                ),
                (
                    batch("2", "echo", "{", "tool_calls"),
                    invalid("arguments must be a JSON object"),
                ),
                (
                    batch("2", "echo", "[]", "tool_calls"),
                    invalid("arguments must be a JSON object"),
                ),
                (
                    vec![Ok(tool_chunk(Some("content_filter")))],
                    AgentError::ContentFiltered,
                ),
                (vec![Ok(text(None))], AgentError::IncompleteStream),
                (vec![], AgentError::NoChoices),
                (vec![Ok(usage_only())], AgentError::NoChoices),
                (
                    vec![Ok(delta(serde_json::json!({"role":"assistant"}), None))],
                    AgentError::IncompleteStream,
                ),
                (
                    vec![Ok(text(None)), Ok(usage_only())],
                    AgentError::IncompleteStream,
                ),
                (vec![Ok(tool_chunk(None))], AgentError::IncompleteStream),
                (final_answer_chunks("  "), AgentError::NoOutput),
                (
                    vec![Ok(tool_chunk(Some("stop")))],
                    AgentError::InvalidFinishReason(FinishReason::Stop),
                ),
                (
                    vec![Ok(tool_chunk(Some("length")))],
                    AgentError::InvalidFinishReason(FinishReason::Length),
                ),
                (
                    vec![Ok(text(Some("tool_calls")))],
                    AgentError::InvalidFinishReason(FinishReason::ToolCalls),
                ),
                (
                    vec![Ok(text(Some("content_filter")))],
                    AgentError::ContentFiltered,
                ),
                (
                    vec![Ok(text(Some("insufficient_system_resource")))],
                    AgentError::Provider(ProviderError::InsufficientSystemResource),
                ),
                (
                    vec![Ok(text(Some("unknown")))],
                    AgentError::InvalidFinishReason(FinishReason::Other("unknown".into())),
                ),
            ] {
                if !streaming && chunks.len() != 1 {
                    continue; // Stream-only EOF and trailing usage cases.
                }
                let expected = match expected {
                    AgentError::IncompleteStream if !streaming => AgentError::MissingFinishReason,
                    other => other,
                };
                if let [Ok(chunk)] = chunks.as_mut_slice() {
                    chunk.usage = usage_only().usage;
                }
                let executed = Arc::new(AtomicBool::new(false));
                let agent = Agent::builder(ScriptedStreamClient::new([chunks]), "test")
                    .hook(RejectCompletionHook)
                    .tool(RecordingTool(executed.clone()))
                    .streaming(streaming)
                    .build()
                    .unwrap();
                let (tx, mut rx) = mpsc::unbounded_channel();
                let err = agent.run_with_events("hi", tx).await.unwrap_err();
                assert!(!executed.load(Ordering::SeqCst));
                assert_eq!(format!("{err:?}"), format!("{expected:?}"));
                let mut lifecycle = Vec::new();
                while let Some(event) = rx.recv().await {
                    match event {
                        AgentEvent::RunStarted { .. } => lifecycle.push("started"),
                        AgentEvent::RunFailed { .. } => lifecycle.push("failed"),
                        AgentEvent::Done => lifecycle.push("done"),
                        AgentEvent::RunCompleted { .. } | AgentEvent::ToolCall { .. } => {
                            panic!("invalid response committed")
                        }
                        _ => {}
                    }
                }
                assert_eq!(lifecycle, ["started", "failed", "done"]);
                let memory = agent.memory().read().unwrap();
                assert!(memory.usage_totals == Default::default() && memory.last_usage.is_none());
                assert!(!memory.messages().iter().any(|m| m.role == Role::Assistant));
            }
        }
    }

    #[tokio::test]
    async fn stream_read_errors_survive_partial_output() {
        for error in [
            ProviderError::Parse("bad JSON".into()),
            ProviderError::http_message("disconnect"),
        ] {
            let chunks = vec![
                Ok(delta(serde_json::json!({"content":"partial"}), None)),
                Err(error),
            ];
            // A failed stream retains the user turn but no assistant preview.
            let store = Arc::new(crate::in_ram::InRAMStore::new());
            let session = crate::persistence::Session::create(store.clone())
                .await
                .unwrap();
            let id = session.id();
            let agent = Agent::builder(ScriptedStreamClient::new([chunks]), "test")
                .session(session)
                .streaming(true)
                .build()
                .unwrap();
            assert!(matches!(
                agent.run("hi").await,
                Err(AgentError::Provider(
                    ProviderError::Parse(_) | ProviderError::Http(_)
                ))
            ));
            assert_eq!(
                agent.memory().read().unwrap().messages(),
                [Message::new(Role::User, "hi")]
            );
            agent.close().await.unwrap();
            let history = crate::persistence::load_trajectory(store.as_ref(), id)
                .await
                .unwrap();
            assert_eq!(
                history.restore_memory().unwrap().messages(),
                [Message::new(Role::User, "hi")]
            );
            assert!(
                history
                    .events()
                    .any(|(_, event)| matches!(event.kind, EventKind::LlmFailed { step: 1, .. }))
            );
            assert!(matches!(
                history.events().last().unwrap().1.kind,
                EventKind::RunFinished { succeeded: false }
            ));
        }
    }

    #[tokio::test]
    async fn continues_after_length_and_tools_and_keeps_trailing_usage() {
        for streaming in [true, false] {
            let answer = if streaming {
                let mut answer = final_answer_chunks("done");
                answer.push(Ok(usage_only()));
                answer
            } else {
                let mut chunk = delta(serde_json::json!({"content":"done"}), Some("stop"));
                chunk.usage = usage_only().usage;
                vec![Ok(chunk)]
            };
            let client = ScriptedStreamClient::new([
                vec![Ok(delta(
                    serde_json::json!({"content":"prefix"}),
                    Some("length"),
                ))],
                vec![Ok(tool_chunk(Some("tool_calls")))],
                answer,
            ]);
            let executed = Arc::new(AtomicBool::new(false));
            let agent = Agent::builder(client, "test")
                .streaming(streaming)
                .tool(RecordingTool(executed.clone()))
                .build()
                .unwrap();
            assert_eq!(agent.run("hi").await.unwrap(), "done");
            assert!(executed.load(Ordering::SeqCst));
            let memory = agent.memory().read().unwrap();
            assert!(memory.messages().iter().any(|m| m.content == "prefix"));
            assert!(memory.messages().iter().any(|m| m.role == Role::Tool));
            assert_eq!(memory.last_usage.as_ref().unwrap().total_tokens, 3);
        }
    }

    /// Regression: the final-answer branch must release its memory
    /// write guard before `finish_run` notifies hooks — 0.6.1 held it
    /// across the call, self-deadlocking any hook that reads memory
    /// (observability, persistence) and killing auto-save.
    #[tokio::test]
    async fn finish_run_releases_memory_lock() {
        for streaming in [false, true] {
            let locked = Arc::new(AtomicBool::new(false));
            let agent = Agent::builder(
                ScriptedStreamClient::new([vec![Ok(delta(
                    serde_json::json!({"content":"done"}),
                    Some("stop"),
                ))]]),
                "m",
            )
            .streaming(streaming)
            .hook(WriteLockFreeHook {
                write_locked: locked.clone(),
            })
            .build()
            .unwrap();
            assert_eq!(agent.run("hi").await.unwrap(), "done");
            assert!(!locked.load(Ordering::SeqCst), "streaming={streaming}");
        }
    }

    struct OrderedHook {
        first: bool,
        log: Arc<Mutex<Vec<&'static str>>>,
    }

    #[crate::async_trait]
    impl AgentHook for OrderedHook {
        async fn on_run_start(&self, _: &str, _: &str, memory: &SharedMemory) {
            if self.first {
                tokio::task::yield_now().await;
                memory
                    .write()
                    .unwrap()
                    .push(Message::new(Role::System, "seed"));
            }
            assert_eq!(memory.read().unwrap().messages().len(), 1);
            self.log
                .lock()
                .unwrap()
                .push(if self.first { "a-start" } else { "b-start" });
        }

        async fn on_llm_start(&self, _: &str, memory: &SharedMemory) {
            assert_eq!(memory.read().unwrap().messages().len(), 2);
            if self.first {
                tokio::task::yield_now().await;
            }
            self.log
                .lock()
                .unwrap()
                .push(if self.first { "a-llm" } else { "b-llm" });
        }

        async fn on_run_finish(&self, _: &str, outcome: &RunOutcome, memory: &SharedMemory) {
            assert!(memory.read().is_ok());
            if self.first {
                tokio::task::yield_now().await;
            }
            self.log.lock().unwrap().push(match (self.first, outcome) {
                (true, RunOutcome::Success { .. }) => "a-ok",
                (false, RunOutcome::Success { .. }) => "b-ok",
                (true, RunOutcome::Error { .. }) => "a-error",
                (false, RunOutcome::Error { .. }) => "b-error",
                _ => panic!("unexpected cancellation"),
            });
        }
    }

    /// Pause the finish hook so the UI queue can be inspected deterministically.
    #[tokio::test]
    async fn result_and_done_wait_for_finish_hooks() {
        /// Signal entry and wait for the test to release the hook.
        struct FinishGate {
            /// Notified when the hook starts.
            entered: Arc<tokio::sync::Notify>,
            /// Notified after checking the event queue.
            release: Arc<tokio::sync::Notify>,
        }
        #[async_trait::async_trait]
        impl AgentHook for FinishGate {
            async fn on_run_finish(
                &self,
                _session: &str,
                _outcome: &RunOutcome,
                _memory: &SharedMemory,
            ) {
                self.entered.notify_one();
                self.release.notified().await;
            }
        }
        // Exercise both outcomes without relying on wall-clock delays.
        for fail in [false, true] {
            let entered = Arc::new(tokio::sync::Notify::new());
            let release = Arc::new(tokio::sync::Notify::new());
            let agent = Agent::builder(
                ScriptedStreamClient::new([final_answer_chunks("ok")]),
                "model",
            )
            .max_steps(if fail { 0 } else { 1 })
            .hook(FinishGate {
                entered: entered.clone(),
                release: release.clone(),
            })
            .build()
            .unwrap();
            // The run owns the only sender, so closure proves Done was last.
            let (sender, mut receiver) = mpsc::unbounded_channel();
            let task = tokio::spawn(async move { agent.run_with_events("input", sender).await });
            entered.notified().await;
            let mut outcomes = Vec::new();
            while let Ok(event) = receiver.try_recv() {
                match event {
                    AgentEvent::RunCompleted { .. } => outcomes.push(false),
                    AgentEvent::RunFailed { .. } => outcomes.push(true),
                    AgentEvent::Done => panic!("early Done"),
                    _ => {}
                }
            }
            assert!(outcomes.is_empty());
            release.notify_one();
            assert_eq!(task.await.unwrap().is_err(), fail);
            assert!(matches!(
                (fail, receiver.recv().await),
                (true, Some(AgentEvent::RunFailed { .. }))
                    | (false, Some(AgentEvent::RunCompleted { .. }))
            ));
            assert!(matches!(receiver.recv().await, Some(AgentEvent::Done)));
            assert!(receiver.recv().await.is_none());
        }
    }

    async fn check_order<C: LLMClient + 'static>(client: C, streaming: bool, fail: bool) {
        let log = Arc::new(Mutex::new(Vec::new()));
        let hook = |first| OrderedHook {
            first,
            log: log.clone(),
        };
        let agent = Agent::builder(client, "test")
            .streaming(streaming)
            .max_steps(if fail { 0 } else { 1 })
            .hook(hook(true))
            .hook(hook(false))
            .build()
            .unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel();
        let task = tokio::spawn(async move { agent.run_with_events("test", tx).await });
        let mut events = Vec::new();
        while let Some(event) = rx.recv().await {
            match event {
                AgentEvent::RunStarted { .. } => events.push("start"),
                AgentEvent::RunCompleted { .. } => events.push("ok"),
                AgentEvent::RunFailed { .. } => events.push("error"),
                AgentEvent::Done => {
                    assert!(matches!(
                        log.lock().unwrap().last(),
                        Some(&"b-ok" | &"b-error")
                    ));
                    events.push("done");
                }
                _ => {}
            }
        }
        assert_eq!(task.await.unwrap().is_err(), fail);
        assert_eq!(events, ["start", if fail { "error" } else { "ok" }, "done"]);
        let expected = if fail {
            vec!["a-start", "b-start", "a-error", "b-error"]
        } else {
            vec!["a-start", "b-start", "a-llm", "b-llm", "a-ok", "b-ok"]
        };
        assert_eq!(*log.lock().unwrap(), expected);
    }

    #[tokio::test]
    async fn ordered_hooks_current_thread() {
        for fail in [false, true] {
            check_order(
                ScriptedClient {
                    responses: Mutex::new(VecDeque::from([plain_response("done")])),
                },
                false,
                fail,
            )
            .await;
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ordered_hooks_streaming_multi_thread() {
        for fail in [false, true] {
            check_order(
                ScriptedStreamClient::new([final_answer_chunks("done")]),
                true,
                fail,
            )
            .await;
        }
    }

    #[test]
    fn builder_defaults_and_overrides_match() {
        let client = || ScriptedStreamClient::new([]);
        let ctx = || EngineContext::builder(client(), Default::default(), Default::default(), "m");
        let settings =
            |c: &EngineContext<ScriptedStreamClient>| (c.max_steps, c.max_retries, c.streaming);
        let kit = crate::agent_kit::BuildConfig::default();
        let defaults = (kit.max_steps, kit.max_retries, kit.streaming);
        assert_eq!(defaults, (50, 3, true));
        assert_eq!(settings(&ctx().build().unwrap()), defaults);
        assert_eq!(
            settings(&Agent::builder(client(), "m").build().unwrap().ctx),
            defaults
        );
        let custom = (4, 0, false);
        let assembled = crate::agent_kit::AgentAssembler::new(client(), "m")
            .config(kit.max_steps(4).max_retries(0).streaming(false))
            .build()
            .unwrap();
        assert_eq!(settings(&assembled.ctx), custom);
        assert_eq!(
            settings(
                &ctx()
                    .max_steps(4)
                    .max_retries(0)
                    .streaming(false)
                    .build()
                    .unwrap()
            ),
            custom
        );
        assert_eq!(
            settings(
                &Agent::builder(client(), "m")
                    .max_steps(4)
                    .max_retries(0)
                    .streaming(false)
                    .build()
                    .unwrap()
                    .ctx
            ),
            custom
        );
    }

    #[tokio::test]
    async fn hints_follow_all_tool_results_and_step_limit_is_inclusive() {
        struct Hints(crate::memory::PendingHints);
        impl AgentHook for Hints {
            fn after_tool_call(&self, session: &str, _: &ToolCall, _: &str) {
                for text in ["first", "second"] {
                    self.0.push(&session.parse().unwrap(), text).unwrap();
                }
            }
        }
        let mut reference = None;
        for streaming in [true, false] {
            for limit in 0..=2 {
                let client = ScriptedStreamClient::new([
                    vec![Ok(tool_chunk(Some("tool_calls")))],
                    vec![Ok(delta(
                        serde_json::json!({"content":"done"}),
                        Some("stop"),
                    ))],
                ]);
                let executed = Arc::new(AtomicBool::new(false));
                let store = Arc::new(crate::in_ram::InRAMStore::new());
                let session = crate::persistence::Session::create(store.clone())
                    .await
                    .unwrap();
                let id = session.id();
                let mut agent = Agent::builder(client, "m")
                    .session(session)
                    .streaming(streaming)
                    .max_steps(limit)
                    .tool(RecordingTool(executed.clone()))
                    .build()
                    .unwrap();
                agent
                    .ctx
                    .hooks
                    .push(Box::new(Hints(agent.ctx.pending_hints.clone())));
                let result = agent.run("hi").await;
                let restored = crate::persistence::restore_memory(store.as_ref(), id)
                    .await
                    .unwrap();
                let mem = agent.memory().read().unwrap().clone();
                assert_eq!(restored.messages(), mem.messages());
                assert_eq!(executed.load(Ordering::SeqCst), limit > 0);
                assert_eq!(agent.ctx.llm.steps.lock().unwrap().len(), 2 - limit);
                if limit == 2 {
                    assert!(agent.ctx.pending_hints.snapshot().unwrap().is_empty());
                }
                agent.close().await.unwrap();
                if limit < 2 {
                    assert!(matches!(result,Err(AgentError::MaxStepsReached(n)) if n==limit));
                    assert_eq!(mem.len(), if limit == 0 { 1 } else { 3 });
                    continue;
                }
                assert_eq!(result.unwrap(), "done");
                assert_eq!(
                    mem.messages()
                        .iter()
                        .map(|m| m.content.as_str())
                        .collect::<Vec<_>>(),
                    ["hi", "", "ok", "first", "second", "done"]
                );
                assert_eq!(mem.messages()[2].role, Role::Tool);

                if let Some(previous) = reference.as_ref() {
                    assert_eq!(previous, mem.messages());
                }
                reference = Some(mem.messages().to_vec());
            }
        }
    }

    /// First open fails. The next stream returns Length and a delayed usage
    /// chunk. Subsequent Stop responses deliberately omit usage.
    struct RetryingStream(std::sync::atomic::AtomicUsize);
    impl LLMClient for RetryingStream {
        async fn generate(
            &self,
            _: CompletionRequest,
        ) -> Result<CompletionResponse, ProviderError> {
            unreachable!()
        }
        async fn stream(
            &self,
            _: CompletionRequest,
        ) -> Result<
            futures_util::stream::BoxStream<'static, Result<StreamChunk, ProviderError>>,
            ProviderError,
        > {
            use futures_util::stream;
            match self.0.fetch_add(1, Ordering::Relaxed) {
                0 => Err(ProviderError::http_message("failed opening")),
                1 => Ok(Box::pin(
                    stream::iter([Ok(delta(
                        serde_json::json!({"content":"partial"}),
                        Some("length"),
                    ))])
                    .chain(stream::once(async {
                        tokio::time::sleep(Duration::from_millis(75)).await;
                        Ok(usage_only())
                    })),
                )),
                _ => Ok(Box::pin(stream::iter([Ok(delta(
                    serde_json::json!({"content":"done"}),
                    Some("stop"),
                ))]))),
            }
        }
    }

    /// The same reducer must account for every attempt across a cold JSONL read.
    #[tokio::test(start_paused = true)]
    async fn retries_length_and_trailing_usage_match_each_replayed_run()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::{
            jsonl::JsonlStore,
            observability::{RunMetrics, RunSnapshot, RunState, TracingObserver},
            persistence::{Session, load_trajectory},
        };
        let directory = tempfile::tempdir()?;
        let store = Arc::new(JsonlStore::new(directory.path()));
        let session = Session::create(store.clone()).await?;
        let id = session.id();
        let metrics = Arc::new(RunMetrics::new());
        let agent = Agent::builder(RetryingStream(Default::default()), "m")
            .session(session)
            .streaming(true)
            .metrics(metrics.clone())
            .observer(Arc::new(TracingObserver))
            .max_retries(2)
            .build()?;
        agent.run("first").await?;
        let first = metrics.snapshot();
        assert_eq!(
            (
                first.steps,
                first.llm_calls,
                first.attempts,
                first.retries,
                first.length_stops,
                first.llm_errors
            ),
            (2, 2, 3, 1, 1, 1)
        );
        assert_eq!(first.llm_elapsed, Duration::from_millis(75));
        assert_eq!((first.direct.total, first.direct.missing), (3, 1));
        agent.run("second").await?;
        let second = metrics.snapshot();
        assert_eq!(
            (
                second.steps,
                second.retries,
                second.direct.total,
                second.direct.missing
            ),
            (1, 0, 0, 1)
        );
        agent.close().await?;
        let history = load_trajectory(store.as_ref(), id).await?;
        for snapshot in [first, second] {
            assert_eq!(snapshot.state, RunState::Succeeded);
            let run = snapshot.run_id.ok_or("missing run ID")?;
            assert_eq!(
                snapshot,
                RunSnapshot::from_events(history.run(run).map(|(_, event)| event))
            );
        }
        Ok(())
    }

    /// A retry decision is not an additional dispatch.
    #[tokio::test(start_paused = true)]
    async fn stopping_during_backoff_records_only_one_dispatch() -> Result<(), AgentError> {
        let (stop, signal) = tokio::sync::watch::channel(false);
        let metrics = Arc::new(crate::observability::RunMetrics::new());
        let agent = Agent::new(
            EngineContext::builder(
                RetryingStream(Default::default()),
                crate::SharedMemory::from(crate::Memory::new()),
                Default::default(),
                "m",
            )
            .streaming(true)
            .max_retries(2)
            .cancellation(signal)
            .metrics(metrics.clone())
            .build()?,
        );
        let (result, ()) = tokio::join!(agent.run("stop"), async {
            tokio::time::sleep(Duration::from_millis(100)).await;
            stop.send_replace(true);
        });
        assert!(matches!(result, Err(AgentError::Cancelled)));
        let snapshot = metrics.snapshot();
        assert_eq!(
            (snapshot.attempts, snapshot.retries, snapshot.llm_errors),
            (1, 0, 1)
        );
        assert_eq!(snapshot.state, crate::observability::RunState::Cancelled);
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn retry_contract() {
        /// Return the programmed HTTP status for the first N dispatches.
        struct RetryClient {
            status: u16,
            failures: usize,
            calls: Arc<AtomicUsize>,
        }
        impl LLMClient for RetryClient {
            async fn generate(
                &self,
                _: CompletionRequest,
            ) -> Result<CompletionResponse, ProviderError> {
                if self.calls.fetch_add(1, Ordering::Relaxed) < self.failures {
                    Err(ProviderError::Api {
                        status: self.status,
                        body: String::new(),
                    })
                } else {
                    Ok(plain_response("done"))
                }
            }
            async fn stream(
                &self,
                _: CompletionRequest,
            ) -> Result<
                futures_util::stream::BoxStream<'static, Result<StreamChunk, ProviderError>>,
                ProviderError,
            > {
                unreachable!()
            }
        }
        use std::sync::atomic::AtomicUsize;
        struct Errors(Arc<Mutex<Vec<(usize, bool)>>>);
        impl AgentHook for Errors {
            fn on_llm_error(&self, _: &str, _: &ProviderError, n: usize, retry: bool) {
                self.0.lock().unwrap().push((n, retry));
            }
        }
        for (limit, status, failures, expected) in [
            (0, 500, 1, vec![(1, false)]),
            (2, 500, 1, vec![(1, true)]),
            (2, 503, 3, vec![(1, true), (2, true), (3, false)]),
            (3, 400, 1, vec![(1, false)]),
        ] {
            let errors = Arc::new(Mutex::new(vec![]));
            let calls = Arc::new(AtomicUsize::new(0));
            let client = RetryClient {
                status,
                failures,
                calls: calls.clone(),
            };
            let agent = Agent::builder(client, "test")
                .streaming(false)
                .max_retries(limit)
                .hook(Errors(errors.clone()))
                .build()
                .unwrap();
            let start = Instant::now();
            let result = agent.run("retry").await;
            let calls = calls.load(Ordering::Relaxed);
            let success = expected.last().unwrap().1;
            assert_eq!(result.is_ok(), success);
            assert_eq!(calls, expected.len() + usize::from(success));
            assert_eq!(*errors.lock().unwrap(), expected);
            assert_eq!(
                start.elapsed(),
                Duration::from_millis([0, 500, 1500][calls - 1])
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn stalled_stream_can_time_out_or_be_cancelled_without_committing_an_answer() {
        struct Stalled(Arc<tokio::sync::Notify>);
        impl LLMClient for Stalled {
            async fn generate(
                &self,
                _: CompletionRequest,
            ) -> Result<CompletionResponse, ProviderError> {
                unreachable!()
            }
            async fn stream(
                &self,
                _: CompletionRequest,
            ) -> Result<
                futures_util::stream::BoxStream<'static, Result<StreamChunk, ProviderError>>,
                ProviderError,
            > {
                self.0.notify_one();
                Ok(Box::pin(futures_util::stream::pending()))
            }
        }
        let entered = Arc::new(tokio::sync::Notify::new());
        let agent = Agent::builder(Stalled(entered.clone()), "m")
            .build()
            .unwrap();
        let start = tokio::time::Instant::now();
        assert!(matches!(
            agent.run("hi").await,
            Err(AgentError::StreamTimeout)
        ));
        assert_eq!(start.elapsed(), Duration::from_secs(120));
        assert_eq!(agent.memory().read().unwrap().len(), 1);

        use crate::persistence::{Session, load_trajectory};
        let entered = Arc::new(tokio::sync::Notify::new());
        let store = Arc::new(crate::in_ram::InRAMStore::new());
        let session = Session::create(store.clone()).await.unwrap();
        let id = session.id();
        let (stop, signal) = tokio::sync::watch::channel(false);
        let agent = Agent::new(
            EngineContext::from_session(Stalled(entered.clone()), session, Default::default(), "m")
                .cancellation(signal)
                .build()
                .unwrap(),
        );
        let (tx, mut rx) = mpsc::unbounded_channel();
        let (result, ()) = tokio::join!(agent.run_with_events("cancel", tx), async {
            entered.notified().await;
            stop.send(true).unwrap();
        });
        assert!(matches!(result, Err(AgentError::Cancelled)));
        agent.close().await.unwrap();
        let mut events = Vec::new();
        while let Ok(event) = rx.try_recv() {
            events.push(event);
        }
        assert!(matches!(events.last(), Some(AgentEvent::Done)));
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, AgentEvent::Done))
                .count(),
            1
        );
        let history = load_trajectory(store.as_ref(), id).await.unwrap();
        assert!(history.unfinished_runs().is_empty());
        assert_eq!(
            history
                .events()
                .filter(|(_, event)| event.kind == EventKind::RunCancelled)
                .count(),
            1
        );
    }

    #[tokio::test(start_paused = true)]
    async fn parallel_results_follow_completion_but_memory_keeps_request_order() {
        use crate::tools::{ProgressStream, Tool};
        use crate::{
            in_ram::InRAMStore,
            persistence::{
                OpenWriterRequest, Session, SessionStore, SessionWriter, StoreError,
                load_trajectory,
            },
        };
        struct Batch(Arc<tokio::sync::Notify>);
        impl Tool for Batch {
            fn name(&self) -> &str {
                "batch"
            }
            fn description(&self) -> &str {
                "batch"
            }
            fn parameter_schema(&self) -> serde_json::Value {
                serde_json::json!({})
            }
            fn execute_stream(&self, args: &str) -> Result<ProgressStream, ToolError> {
                let arguments: serde_json::Value = serde_json::from_str(args).unwrap();
                match arguments["case"].as_str().unwrap() {
                    "slow" => {
                        let gate = self.0.clone();
                        Ok(ProgressStream::new(Box::pin(futures_util::stream::once(
                            async move {
                                gate.notified().await;
                                tokio::time::sleep(Duration::from_millis(80)).await;
                                Progress::Done("first".into())
                            },
                        ))))
                    }
                    "fast" => {
                        self.0.notify_one();
                        Ok(ProgressStream::done("second".into()))
                    }
                    "panic" => panic!("batch panic"),
                    "fail" => Err(ToolError::Execution("expected".into())),
                    _ => unreachable!(),
                }
            }
        }
        struct Reject;
        impl AgentHook for Reject {
            fn before_tool_call(&self, s: &str, tc: &ToolCall) -> Result<(), AgentError> {
                if tc.id == "reject" {
                    // An unanswered policy prompt must be associated only with this call.
                    let (sender, _receiver) = mpsc::unbounded_channel();
                    let decision = crate::engine::intervention::request_intervention(
                        &Arc::new(crate::engine::ResponseRouter::new()),
                        &sender,
                        "policy".into(),
                        "sensitive".into(),
                        vec!["Yes".into()],
                        Duration::from_millis(1),
                    );
                    assert!(decision.is_err());
                    RejectAllHook.before_tool_call(s, tc)
                } else {
                    Ok(())
                }
            }
        }
        let calls = ["slow", "panic", "fast", "reject", "fail", "missing"]
            .into_iter()
            .map(|id| ToolCall {
                index: 0,
                id: id.into(),
                kind: ToolCallKind::Function,
                function: ToolCallFunction {
                    name: if id == "missing" { "absent" } else { "batch" }.into(),
                    arguments: serde_json::json!({"case":id}).to_string(),
                },
            })
            .collect();
        let mut response = plain_response("");
        response.choices[0].finish_reason = Some(FinishReason::ToolCalls);
        response.choices[0].message.tool_calls = Some(calls);
        let client = ScriptedClient {
            responses: Mutex::new(VecDeque::from([response, plain_response("done")])),
        };
        let store = Arc::new(InRAMStore::new());
        let session = Session::create(store.clone()).await.unwrap();
        let id = session.id();
        let metrics = Arc::new(crate::observability::RunMetrics::new());
        let agent = Agent::builder(client, "model")
            .metrics(metrics.clone())
            .streaming(false)
            .session(session)
            .hook(Reject)
            .tool(Batch(Default::default()))
            .build()
            .unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel();
        tokio::time::timeout(Duration::from_secs(3), agent.run_with_events("input", tx))
            .await
            .unwrap()
            .unwrap();
        let mut terminal = Vec::new();
        while let Ok(event) = rx.try_recv() {
            match event {
                AgentEvent::ToolRejected { id, .. } => terminal.push((id, "reject")),
                AgentEvent::ToolSuccessful { id, .. } => terminal.push((id, "ok")),
                AgentEvent::ToolFailure { id, .. } => terminal.push((id, "error")),
                _ => {}
            }
        }
        // The fast tool unblocks the slow one. Results are displayed as
        // available while provider messages always follow request order.
        assert_eq!(terminal[0].0, "reject");
        assert!(
            terminal.iter().position(|item| item.0 == "fast")
                < terminal.iter().position(|item| item.0 == "slow")
        );
        terminal.sort();
        assert_eq!(
            terminal,
            [
                ("fail", "error"),
                ("fast", "ok"),
                ("missing", "error"),
                ("panic", "error"),
                ("reject", "reject"),
                ("slow", "ok")
            ]
            .map(|(id, status)| (id.to_owned(), status))
        );
        let memory = agent.memory().read().unwrap().clone();
        let results = &memory.messages()[2..8];
        assert_eq!(
            results
                .iter()
                .map(|message| message.tool_call_id.as_deref().unwrap())
                .collect::<Vec<_>>(),
            ["slow", "panic", "fast", "reject", "fail", "missing"]
        );
        assert!(results[1].content.contains("batch panic"));
        assert_eq!(results[5].content, "Tool not found: absent");

        agent.close().await.unwrap();
        let history = load_trajectory(store.as_ref(), id.clone()).await.unwrap();
        assert_eq!(
            history.restore_memory().unwrap().messages(),
            memory.messages()
        );
        let live = metrics.snapshot();
        assert_eq!(
            (
                live.tool_requests,
                live.tool_calls,
                live.tool_rejections,
                live.tool_errors
            ),
            (6, 5, 1, 3)
        );
        assert_eq!(live.tool_elapsed, Duration::from_millis(80));
        assert_eq!(live.interventions, 1);
        assert!(history.events().any(|(_, event)| matches!(&event.kind,
            EventKind::ToolResult {status:ToolStatus::Rejected,execution:Some(report),..}
            if report.elapsed.is_none() && report.interventions.len()==1 &&
            report.interventions[0].outcome==crate::events::InterventionOutcome::TimedOut)));
        assert_eq!(
            live,
            crate::observability::RunSnapshot::from_events(
                history.events().map(|(_, event)| event)
            )
        );
        let result_ids = history
            .events()
            .filter_map(|(_, event)| match &event.kind {
                EventKind::ToolResult { message, .. } => message.body.tool_call_id.as_deref(),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(result_ids.len(), 6);
        assert_eq!(result_ids[0], "reject");
        assert!(
            result_ids.iter().position(|id| *id == "fast")
                < result_ids.iter().position(|id| *id == "slow")
        );
        assert_eq!(
            history
                .events()
                .filter(|(_, event)| matches!(event.kind, EventKind::ToolIntent { .. }))
                .count(),
            5
        );
        // Rebuild the exact log prefixes immediately before the last result
        // and immediately before the marker. Recovery may only repair the latter.
        let marker=history.batches.iter().position(|batch|matches!(&batch.records()[0],
            crate::persistence::SessionRecord::Execution(event) if matches!(event.kind,EventKind::ToolGroupCommitted(_)))).unwrap();
        for cutoff in [marker - 1, marker] {
            let interrupted = Arc::new(InRAMStore::new());
            let mut writer = interrupted
                .open_writer(OpenWriterRequest::CreateNew(history.batches[0].clone()))
                .await
                .unwrap();
            for batch in &history.batches[1..cutoff] {
                writer.append_batch(batch).await.unwrap();
            }
            writer.close().await.unwrap();
            for _ in 0..2 {
                let reopened = Session::open(interrupted.clone(), id.clone()).await;
                if cutoff < marker {
                    assert!(
                        matches!(reopened,Err(StoreError::Pending(calls)) if calls.len()==1 && calls[0].has_intent)
                    );
                } else {
                    let session = reopened.unwrap();
                    assert_eq!(session.memory().messages(), &memory.messages()[..8]);
                    session.close().await.unwrap();
                    let repaired = load_trajectory(interrupted.as_ref(), id.clone())
                        .await
                        .unwrap();
                    assert_eq!(repaired.batches, history.batches[..=marker]);
                    assert_eq!(repaired.unfinished_runs().len(), 1);
                }
            }
        }
    }

    /// Abandon the caller after external dispatch. No retry, synthetic tool
    /// body or successful terminal can be inferred from a durable intent.
    #[tokio::test]
    async fn interrupted_user_operation_stays_unresolved_on_repeated_open()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::{
            jsonl::JsonlStore,
            persistence::{Session, StoreError, load_trajectory},
        };
        let root = tempfile::tempdir()?;
        let store = Arc::new(JsonlStore::new(root.path()));
        let session = Session::create(store.clone()).await?;
        let id = session.id();
        let mut agent = Agent::builder(ScriptedStreamClient::new([]), "test")
            .session(session)
            .build()?;
        let (sender, _receiver) = mpsc::unbounded_channel();
        let call = serde_json::from_value(
            serde_json::json!({"id":"external","function":{"name":"probe","arguments":"{}"}}),
        )?;
        let entered = tokio::sync::Notify::new();
        let operation = async {
            entered.notify_one();
            std::future::pending().await
        };
        tokio::select! {
            ()=entered.notified()=>{},
            _=agent.run_user_tool(call,operation,&sender)=>return Err("unexpected dispatch result".into()),
        }
        agent.close().await?;
        for _ in 0..2 {
            assert!(
                matches!(Session::open(store.clone(),id.clone()).await,Err(StoreError::Pending(calls)) if calls.len()==1 && calls[0].has_intent)
            );
        }
        let history = load_trajectory(store.as_ref(), id).await?;
        assert_eq!(history.unfinished_runs().len(), 1);
        assert_eq!(history.events().count(), 3);
        Ok(())
    }

    /// Drop the run at two safe boundaries without giving the engine a
    /// cancellation signal. Neither a summary nor a terminal may be invented.
    #[tokio::test]
    async fn interrupted_summary_and_finish_reopen_at_confirmed_context()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::{
            compact::MacroCompactHook,
            jsonl::JsonlStore,
            persistence::{Session, load_trajectory},
        };
        /// Both gates signal before waiting indefinitely.
        struct Gate(Arc<tokio::sync::Notify>);
        impl LLMClient for Gate {
            async fn generate(
                &self,
                _: CompletionRequest,
            ) -> Result<CompletionResponse, ProviderError> {
                self.0.notify_one();
                std::future::pending().await
            }
            async fn stream(
                &self,
                _: CompletionRequest,
            ) -> Result<
                futures_util::stream::BoxStream<'static, Result<StreamChunk, ProviderError>>,
                ProviderError,
            > {
                unreachable!()
            }
        }
        #[crate::async_trait]
        impl AgentHook for Gate {
            async fn on_run_finish(&self, _: &str, _: &RunOutcome, _: &SharedMemory) {
                self.0.notify_one();
                std::future::pending().await
            }
        }
        for summary in [true, false] {
            let root = tempfile::tempdir()?;
            let session = Session::create(Arc::new(JsonlStore::new(root.path()))).await?;
            let id = session.id();
            let entered = Arc::new(tokio::sync::Notify::new());
            let reason = if summary { "length" } else { "stop" };
            let client = ScriptedStreamClient::new([vec![
                Ok(delta(serde_json::json!({"content":"kept"}), Some(reason))),
                Ok(usage_only()),
            ]]);
            let builder = Agent::builder(client, "test")
                .session(session)
                .streaming(true);
            let gate = Gate(entered.clone());
            let agent = if summary {
                builder.hook(MacroCompactHook::new("summary".into(), 1, 1, gate))
            } else {
                builder.hook(gate)
            }
            .build()?;
            let (sender, mut receiver) = mpsc::unbounded_channel();
            tokio::select! {
                ()=entered.notified()=>{},
                _=agent.run_with_events("input",sender)=>return Err("unexpected run result".into()),
            }
            let before = agent.memory().read()?;
            agent.close().await?;
            while let Ok(event) = receiver.try_recv() {
                assert!(!matches!(
                    event,
                    AgentEvent::Done | AgentEvent::RunCompleted { .. }
                ));
            }
            let store = Arc::new(JsonlStore::new(root.path()));
            let history = load_trajectory(store.as_ref(), id.clone()).await?;
            assert_eq!(history.unfinished_runs().len(), 1);
            assert_eq!(before.messages().len(), 2);
            for _ in 0..2 {
                let restored = Session::open(store.clone(), id.clone()).await?;
                assert_eq!(restored.memory().messages(), before.messages());
                assert_eq!(restored.memory().version(), before.version());
                restored.close().await?;
            }
        }
        Ok(())
    }

    /// Both provider modes restore system input, length continuations and usage.
    /// Three tool steps in one run exercise repeated summary replacement.
    /// Compare provider inputs against the replay prefix at every request.
    #[tokio::test]
    async fn cold_replay_preserves_original_tools_and_every_compacted_request()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::{
            compact::{MacroCompactHook, MicroCompactHook},
            jsonl::JsonlStore,
            persistence::{Session, load_trajectory},
        };
        for compact in [true, false] {
            let directory = tempfile::tempdir()?;
            let store = || Arc::new(JsonlStore::new(directory.path()));
            let session =
                Session::create_with_messages(store(), vec![Message::new(Role::System, "seed")])
                    .await
                    .unwrap();
            let id = session.id();
            let tool_step = || vec![Ok(tool_chunk(Some("tool_calls"))), Ok(usage_only())];
            let client = ScriptedStreamClient::new([
                tool_step(),
                tool_step(),
                tool_step(),
                final_answer_chunks("done"),
            ]);
            let requests = client.requests.clone();
            let metrics = Arc::new(crate::observability::RunMetrics::new());
            let mut builder = Agent::builder(client, "m")
                .metrics(metrics.clone())
                .session(session)
                .tool(RecordingTool(Default::default()));
            if compact {
                let summaries = ScriptedClient {
                    responses: Mutex::new(["first", "second", "third"].map(plain_response).into()),
                };
                builder = builder
                    .hook(MicroCompactHook::new(0, ["echo".to_owned()].into()))
                    .hook(MacroCompactHook::new("cheap".into(), 1, 1, summaries));
            }
            let agent = builder.build().unwrap();
            assert_eq!(agent.run("input").await.unwrap(), "done");
            let before = agent.memory().read().unwrap();
            agent.close().await.unwrap();
            let history = load_trajectory(store().as_ref(), id.clone()).await.unwrap();
            #[cfg(feature = "persistence-sqlite")]
            let history = crate::sqlite::tests::reopen_copy(&history).await?;
            let live = metrics.snapshot();
            assert_eq!(live.auxiliary_calls, if compact { 3 } else { 0 });
            assert_eq!(
                live,
                crate::observability::RunSnapshot::from_events(
                    history.events().map(|(_, event)| event)
                )
            );
            let mut original = 0;
            let mut edits = Vec::new();
            let mut dispatch = 0;
            for (seq, event) in history.events() {
                match &event.kind {
                    EventKind::ToolResult { message, .. } => {
                        assert_eq!(message.body.content, "ok");
                        original += 1;
                    }
                    EventKind::ContextEdited(patch) => edits.push(patch.origin()),
                    EventKind::LlmRequested {
                        context_version, ..
                    } => {
                        let batches = history
                            .batches
                            .iter()
                            .take_while(|batch| batch.receipt().last.0.get() < seq)
                            .cloned()
                            .collect::<Vec<_>>();
                        let through = batches.last().unwrap().receipt().last;
                        let prefix = crate::persistence::Trajectory { through, batches }
                            .restore_memory()
                            .unwrap();
                        assert_eq!(Some(prefix.version()), *context_version);
                        assert_eq!(prefix.messages(), requests.lock().unwrap()[dispatch]);
                        dispatch += 1;
                    }
                    _ => {}
                }
            }
            assert_eq!((original, dispatch), (3, 4));
            if compact {
                assert_eq!(edits, ["micro_compact", "macro_compact"].repeat(3));
                assert!(
                    before
                        .messages()
                        .iter()
                        .any(|msg| msg.content.contains("third"))
                );
            } else {
                assert!(edits.is_empty());
            }
            let session = Session::open(store(), id).await.unwrap();
            assert_eq!(before.references(), session.memory().references());
            assert_eq!(before.version(), session.memory().version());
            let client = ScriptedStreamClient::new([final_answer_chunks("again")]);
            let next = client.requests.clone();
            let resumed = Agent::builder(client, "m")
                .session(session)
                .build()
                .unwrap();
            resumed.run("next").await.unwrap();
            let mut expected = before.to_context_vec();
            expected.push(Message::new(Role::User, "next"));
            assert_eq!(next.lock().unwrap()[0], expected);
            resumed.close().await.unwrap();
            assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
        }
        Ok(())
    }

    #[tokio::test]
    async fn jsonl_replays_a_tool_group_after_cold_open() {
        use crate::{jsonl::JsonlStore, persistence::Session};
        let directory = tempfile::tempdir().unwrap();
        let store = || Arc::new(JsonlStore::new(directory.path()));
        let session = Session::create(store()).await.unwrap();
        let id = session.id();
        let executed = Arc::new(AtomicBool::new(false));
        let client = ScriptedStreamClient::new([
            vec![Ok(tool_chunk(Some("tool_calls")))],
            final_answer_chunks("done"),
        ]);
        let agent = Agent::builder(client, "m")
            .session(session)
            .tool(RecordingTool(executed.clone()))
            .build()
            .unwrap();
        assert_eq!(agent.run("hi").await.unwrap(), "done");
        assert!(executed.load(Ordering::SeqCst));
        let before = agent.memory().read().unwrap().clone();
        agent.close().await.unwrap();
        let session = Session::open(store(), id).await.unwrap();
        assert_eq!(session.memory().messages(), before.messages());
        session.close().await.unwrap();
    }

    #[tokio::test]
    async fn session_reopens_with_original_context_and_continues_without_duplicate_prompt()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::{
            in_ram::InRAMStore,
            persistence::{Session, load_trajectory, restore_memory},
        };
        for streaming in [false, true] {
            exercise(Arc::new(InRAMStore::new()), streaming).await;
            #[cfg(feature = "persistence-sqlite")]
            {
                let directory = tempfile::tempdir()?;
                let store =
                    crate::sqlite::SqliteStore::open(directory.path().join("sessions.db")).await?;
                exercise(Arc::new(store), streaming).await;
            }
            let directory = tempfile::tempdir()?;
            exercise(
                Arc::new(crate::jsonl::JsonlStore::new(directory.path())),
                streaming,
            )
            .await;
            assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
        }
        async fn exercise<S: crate::persistence::SessionStore>(store: Arc<S>, streaming: bool) {
            let session = Session::create_with_messages(
                store.clone(),
                vec![Message::new(Role::System, "seed")],
            )
            .await
            .unwrap();
            let id = session.id();
            let mut partial = delta(serde_json::json!({"content":"partial"}), Some("length"));
            partial.usage = usage_only().usage;
            let client = ScriptedStreamClient::new([
                vec![Ok(partial)],
                vec![Ok(delta(
                    serde_json::json!({"content":"end"}),
                    Some("stop"),
                ))],
            ]);
            let agent = Agent::builder(client, "model")
                .session(session)
                .streaming(streaming)
                .build()
                .unwrap();
            assert_eq!(agent.run("hi").await.unwrap(), "end");
            agent.flush().await.unwrap();
            let original = agent.memory().read().unwrap().clone();
            agent.close().await.unwrap();
            let session = Session::open(store.clone(), id.clone()).await.unwrap();
            assert_eq!(session.memory().messages(), original.messages());
            assert_eq!(session.memory().usage_totals, original.usage_totals);
            assert_eq!(session.memory().usage_totals.missing, 1);
            assert!(session.memory().last_usage.is_none());
            let context = EngineContext::from_session(
                ScriptedStreamClient::new([final_answer_chunks("again")]),
                session,
                Default::default(),
                "model",
            )
            .build()
            .unwrap();
            let resumed = Agent::new(context);
            assert_eq!(resumed.run("next").await.unwrap(), "again");
            resumed.close().await.unwrap();
            let history = load_trajectory(store.as_ref(), id.clone()).await.unwrap();
            assert!(history.unfinished_runs().is_empty());
            let starts = history
                .events()
                .filter(|(_, event)| event.kind == EventKind::RunStarted)
                .map(|(_, event)| event.run_id)
                .collect::<Vec<_>>();
            assert_eq!(starts.len(), 2);
            assert_eq!(history.run(starts[1]).count(), 6);
            let restored = restore_memory(store.as_ref(), id).await.unwrap();
            assert_eq!(
                restored
                    .messages()
                    .iter()
                    .map(|message| message.content.as_str())
                    .collect::<Vec<_>>(),
                ["seed", "hi", "partial", "end", "next", "again"]
            );
        }
        Ok(())
    }

    /// Exercise delivery at the engine boundary with an in-process writer.
    mod delivery {
        use super::*;
        use crate::events::{
            CommitReceipt, EngineEvent, EventBatch, EventObserver, EventRecorder, SequenceNumber,
        };
        use std::num::NonZeroU64;

        /// One log records both acceptance and observation in wall-clock order.
        type Log = Arc<Mutex<Vec<(&'static str, EngineEvent)>>>;

        /// Synchronous consumer labeled by registration position.
        struct Observer {
            /// Name placed beside each observed fact.
            name: &'static str,
            /// Shared timeline used to verify recorder precedence.
            log: Log,
        }
        impl EventObserver for Observer {
            fn on_event(&self, event: &EngineEvent) {
                self.log.lock().unwrap().push((self.name, event.clone()));
            }
        }

        /// A recorder that can reject a selected batch before confirmation.
        #[derive(Default)]
        struct Writer {
            /// Ordered submissions including the failed attempt.
            log: Log,
            /// One-based rejection position, zero disables injection.
            fail_at: usize,
        }
        impl EventRecorder for Writer {
            fn commit(
                &self,
                batch: EventBatch,
            ) -> futures_util::future::BoxFuture<'_, Result<CommitReceipt, RecordError>>
            {
                Box::pin(async move {
                    // Yield before acknowledgement to exercise the asynchronous boundary.
                    tokio::task::yield_now().await;
                    assert_eq!(batch.events().len(), 1);
                    let mut timeline = self.log.lock().unwrap();
                    timeline.push(("commit", batch.events()[0].clone()));
                    let position = timeline.iter().filter(|entry| entry.0 == "commit").count();
                    if position == self.fail_at {
                        return Err(RecordError {
                            batch_id: batch.id,
                            last_confirmed: NonZeroU64::new(position as u64 - 1)
                                .map(SequenceNumber),
                            source: std::io::Error::other("injected failure").into(),
                        });
                    }
                    let sequence = SequenceNumber(NonZeroU64::new(position as u64).unwrap());
                    Ok(CommitReceipt {
                        batch_id: batch.id,
                        first: sequence,
                        last: sequence,
                    })
                })
            }
        }

        /// A fresh script supports two runs on the same agent.
        fn client() -> ScriptedStreamClient {
            ScriptedStreamClient::new([final_answer_chunks("ok"), final_answer_chunks("ok")])
        }

        /// A queue owned by another agent must fail before claiming fresh memory.
        #[test]
        fn failed_hint_binding_leaves_memory_available_for_retry() -> Result<(), AgentError> {
            let occupied = crate::PendingHints::default();
            let build = |memory, hints| {
                EngineContext::builder(client(), memory, Default::default(), "model")
                    .pending_hints(hints)
                    .build()
            };
            let _owner = build(crate::SharedMemory::default(), occupied.clone())?;
            let memory = crate::SharedMemory::default();
            assert!(matches!(
                build(memory.clone(), occupied),
                Err(AgentError::Context(crate::memory::ContextError::Stale))
            ));
            let _retry = build(memory.clone(), crate::PendingHints::default())?;
            assert!(build(memory, crate::PendingHints::default()).is_err());
            Ok(())
        }

        /// Retained snapshots stay fixed while both sets of readers follow later runs.
        #[tokio::test]
        async fn switching_sessions_preserves_readers_and_isolates_history()
        -> Result<(), Box<dyn std::error::Error>> {
            use crate::{PendingHints, in_ram::InRAMStore, persistence::Session};
            let store = Arc::new(InRAMStore::new());
            let original = Session::create(store.clone()).await?;
            let original_id = original.id();
            let original_reader = original.shared_memory();
            let hints = PendingHints::default();
            let context =
                EngineContext::from_session(client(), original, Default::default(), "model")
                    .pending_hints(hints.clone())
                    .build()?;
            let mut agent = Agent::new(context);
            agent.run("first").await?;
            let before = original_reader.read()?;
            hints.push(&original_id, "old hint")?;

            let next = Session::create_with_messages(
                store.clone(),
                vec![Message::new(crate::Role::System, "second")],
            )
            .await?;
            let next_reader = next.shared_memory();
            let next_id = next.id();
            agent.switch_session(next).await?;
            assert_eq!(agent.session_id(), &next_id);
            assert_eq!(next_reader.read()?.messages()[0].content, "second");
            assert!(hints.snapshot()?.is_empty());
            assert!(matches!(
                hints.push(&original_id, "late"),
                Err(crate::memory::ContextError::Stale)
            ));
            hints.push(&next_id, "current")?;
            agent.run("second input").await?;
            assert!(Arc::ptr_eq(&original_reader.read()?, &next_reader.read()?));
            assert!(
                next_reader
                    .read()?
                    .messages()
                    .iter()
                    .any(|body| body.content == "current")
            );
            assert_eq!(before.context_id(), &original_id);

            // Reopening immediately also verifies that the previous writer drained.
            let restored = Session::open(store.clone(), original_id).await?;
            assert_eq!(restored.memory().messages(), before.messages());
            agent.switch_session(restored).await?;
            assert!(Arc::ptr_eq(&next_reader.read()?, &agent.memory().read()?));
            assert_eq!(next_reader.read()?.messages(), before.messages());
            agent.close().await?;
            Ok(())
        }

        /// Clear removes messages and queued hints while preserving usage and title.
        #[tokio::test]
        async fn clear_and_rename_survive_reopen_without_resetting_usage()
        -> Result<(), Box<dyn std::error::Error>> {
            use crate::{
                in_ram::InRAMStore,
                persistence::{Session, SessionStore},
            };
            let store = Arc::new(InRAMStore::new());
            let session = Session::create(store.clone()).await?;
            let id = session.id();
            let hints = crate::PendingHints::default();
            let mut agent = Agent::new(
                EngineContext::from_session(client(), session, Default::default(), "model")
                    .pending_hints(hints.clone())
                    .build()?,
            );
            agent.run("question").await?;
            let usage = agent.memory().read()?.usage_totals;
            assert_eq!(usage.missing, 1);
            hints.push(&id, "pending")?;
            agent.rename_session("saved").await?;
            agent.clear_context().await?;
            assert!(hints.snapshot()?.is_empty());
            assert!(agent.memory().read()?.is_empty());
            agent.close().await?;
            assert_eq!(
                store.metadata(id.clone()).await?.title.as_deref(),
                Some("saved")
            );
            let restored = Session::open(store, id).await?;
            assert!(restored.memory().is_empty());
            assert_eq!(restored.memory().usage_totals, usage);
            restored.close().await?;
            Ok(())
        }

        /// Renaming requires a session and must respect its durable projection.
        #[tokio::test]
        async fn rename_requires_session_and_masks_private_title()
        -> Result<(), Box<dyn std::error::Error>> {
            use crate::{
                in_ram::InRAMStore,
                persistence::{BodyPolicy, Session, SessionStore, StoreError},
            };
            let detached = Agent::builder(client(), "model").build()?;
            assert!(matches!(
                detached.rename_session("unused").await,
                Err(AgentError::Session(StoreError::Invalid(_)))
            ));
            let store = Arc::new(InRAMStore::new());
            let session =
                Session::create_with_policy(store.clone(), Vec::new(), BodyPolicy::Mask).await?;
            let id = session.id();
            let agent = Agent::builder(client(), "model").session(session).build()?;
            agent.rename_session("private").await?;
            agent.close().await?;
            assert_eq!(
                store.metadata(id).await?.title.as_deref(),
                Some("[redacted]")
            );
            Ok(())
        }

        /// A failed operation still produces a paired tool response and a failed run.
        #[tokio::test]
        async fn failed_user_tool_reports_failure_and_replays_the_complete_group()
        -> Result<(), Box<dyn std::error::Error>> {
            use crate::{
                in_ram::InRAMStore,
                persistence::{Session, load_trajectory},
            };
            let store = Arc::new(InRAMStore::new());
            let session = Session::create(store.clone()).await?;
            let id = session.id();
            let mut agent = Agent::builder(client(), "model").session(session).build()?;
            let (sender, mut events) = mpsc::unbounded_channel();
            let call = serde_json::from_value(serde_json::json!({
                "id":"external","function":{"name":"probe","arguments":"{}"}
            }))?;
            agent
                .run_user_tool(call, async { Err("operation failed".into()) }, &sender)
                .await?;
            assert!(matches!(
                events.try_recv()?,
                AgentEvent::ToolCall {
                    origin: CallOrigin::User,
                    ..
                }
            ));
            assert!(
                matches!(events.try_recv()?, AgentEvent::ToolFailure {error, ..} if error == "operation failed")
            );
            let snapshot = agent.memory().read()?;
            assert_eq!(snapshot.len(), 2);
            agent.close().await?;
            let history = load_trajectory(store.as_ref(), id).await?;
            assert!(matches!(
                history.events().last().map(|(_, event)| &event.kind),
                Some(EventKind::RunFinished { succeeded: false })
            ));
            assert_eq!(history.restore_memory()?.messages(), snapshot.messages());
            Ok(())
        }

        /// Failure on the third commit rejects intent before polling the operation.
        #[tokio::test]
        async fn unconfirmed_user_tool_intent_prevents_dispatch_and_ui_events()
        -> Result<(), Box<dyn std::error::Error>> {
            let mut agent = Agent::builder(client(), "model")
                .recorder(Arc::new(Writer {
                    log: Log::default(),
                    fail_at: 3,
                }))
                .build()?;
            let (sender, events) = mpsc::unbounded_channel();
            let call = serde_json::from_value(serde_json::json!({
                "id":"external","function":{"name":"probe","arguments":"{}"}
            }))?;
            let mut dispatched = false;
            let operation = async {
                dispatched = true;
                Ok(String::new())
            };
            assert!(matches!(
                agent.run_user_tool(call, operation, &sender).await,
                Err(AgentError::Record(_))
            ));
            assert!(!dispatched);
            assert!(events.is_empty());
            assert!(agent.memory().read()?.is_empty());
            Ok(())
        }

        /// Fault injection on the edit itself must prevent provider dispatch,
        /// observer publication and replacement of the accepted user input.
        #[tokio::test]
        async fn unconfirmed_patch_is_invisible_to_memory_observers_and_provider() {
            struct Inject;
            #[crate::async_trait]
            impl AgentHook for Inject {
                async fn context_patch(
                    &self,
                    snapshot: &crate::Memory,
                ) -> Result<Option<crate::memory::ContextPatch>, AgentError> {
                    Ok(snapshot.system_patch("test", "[test]", vec!["[test] seed".into()])?)
                }
            }
            let log = Log::default();
            let model = client();
            let requests = model.requests.clone();
            let agent = Agent::builder(model, "m")
                .hook(Inject)
                .recorder(Arc::new(Writer {
                    log: log.clone(),
                    fail_at: 4,
                }))
                .observer(Arc::new(Observer {
                    name: "observer",
                    log: log.clone(),
                }))
                .build()
                .unwrap();
            assert!(matches!(
                agent.run("input").await,
                Err(AgentError::Record(_))
            ));
            assert_eq!(
                agent.memory().read().unwrap().messages(),
                [Message::new(Role::User, "input")]
            );
            assert!(requests.lock().unwrap().is_empty());
            assert!(
                !log.lock()
                    .unwrap()
                    .iter()
                    .any(|(name, event)| *name == "observer"
                        && matches!(event.kind, EventKind::ContextEdited(_)))
            );
        }

        /// Compare both APIs and all observer/recorder combinations.
        #[tokio::test]
        async fn runs_share_session_and_confirm_before_ordered_observers() {
            for observe in [false, true] {
                for record in [false, true] {
                    // The recorder and two observers write distinguishable timeline entries.
                    let log = Log::default();
                    let mut builder = Agent::builder(client(), "model");
                    let mut labels = Vec::new();
                    if record {
                        builder = builder.recorder(Arc::new(Writer {
                            log: log.clone(),
                            fail_at: 0,
                        }));
                        labels.push("commit");
                    }
                    if observe {
                        for name in ["first", "second"] {
                            builder = builder.observer(Arc::new(Observer {
                                name,
                                log: log.clone(),
                            }));
                            labels.push(name);
                        }
                    }
                    let agent = builder.build().unwrap();
                    let other = Agent::builder(client(), "model").build().unwrap();
                    assert_ne!(agent.session_id(), other.session_id());
                    assert_eq!(agent.run("first").await.unwrap(), "ok");
                    let (sender, mut receiver) = mpsc::unbounded_channel();
                    assert_eq!(agent.run_with_events("second", sender).await.unwrap(), "ok");
                    let Some(AgentEvent::RunStarted {
                        run_id, session_id, ..
                    }) = receiver.recv().await
                    else {
                        panic!("missing UI identity")
                    };
                    assert_eq!(session_id, agent.session_id().as_str());
                    let timeline = log.lock().unwrap();
                    assert_eq!(timeline.len(), labels.len() * 12);
                    if labels.is_empty() {
                        continue;
                    }
                    // Each turn has six confirmed transitions.
                    let first_id = timeline[0].1.run_id;
                    assert_ne!(first_id, run_id);
                    for (index, group) in timeline.chunks_exact(labels.len()).enumerate() {
                        let expected_kind = &group[0].1.kind;
                        assert!(matches!(
                            (index % 6, expected_kind),
                            (0, EventKind::RunStarted)
                                | (1, EventKind::Input { hint: false, .. })
                                | (2, EventKind::StepStarted(_))
                                | (3, EventKind::LlmRequested { .. })
                                | (4, EventKind::LlmCompleted { .. })
                                | (5, EventKind::RunFinished { succeeded: true })
                        ));
                        for ((name, event), label) in group.iter().zip(&labels) {
                            assert_eq!(name, label);
                            assert_eq!(&event.session_id, agent.session_id());
                            assert_eq!(event.run_id, if index < 6 { first_id } else { run_id });
                            assert_eq!(&event.kind, expected_kind);
                        }
                    }
                }
            }
        }

        /// Inject errors at start, step and terminal commit using the advanced builder.
        #[tokio::test]
        async fn failed_commit_stops_delivery_and_sends_one_failure_before_done() {
            for fail_at in 1..=6 {
                let log = Log::default();
                let context = EngineContext::builder(
                    client(),
                    Default::default(),
                    Default::default(),
                    "model",
                )
                .recorder(Arc::new(Writer {
                    log: log.clone(),
                    fail_at,
                }))
                .observer(Arc::new(Observer {
                    name: "observe",
                    log: log.clone(),
                }))
                .build()
                .unwrap();
                let agent = Agent::new(context);
                let (sender, mut receiver) = mpsc::unbounded_channel();
                let Err(AgentError::Record(error)) = agent.run_with_events("input", sender).await
                else {
                    panic!("missing recorder error")
                };
                assert_eq!(error.source.to_string(), "injected failure");
                assert_eq!(log.lock().unwrap().len(), fail_at * 2 - 1);
                // Only completion and terminal commits follow an actual model call.
                assert_eq!(
                    agent.ctx.llm.steps.lock().unwrap().len(),
                    if fail_at >= 5 { 1 } else { 2 }
                );
                let mut terminal = Vec::new();
                while let Some(event) = receiver.recv().await {
                    match event {
                        AgentEvent::RunCompleted { .. } => panic!("premature success"),
                        AgentEvent::RunFailed { .. } => terminal.push("failed"),
                        AgentEvent::Done => terminal.push("done"),
                        _ => assert!(terminal.is_empty()),
                    }
                }
                assert_eq!(terminal, ["failed", "done"]);
            }
        }

        /// A failure before dispatch must release approvals without running
        /// the tool. Later failures leave no half-paired messages in memory.
        #[tokio::test]
        async fn failed_tool_commits_release_hooks_and_never_publish_half_a_group() {
            use std::sync::atomic::AtomicUsize;
            /// Count paired terminal callbacks for one approved invocation.
            struct Terminal(Arc<AtomicUsize>);
            impl AgentHook for Terminal {
                fn after_tool_call(&self, _session: &str, _call: &ToolCall, _output: &str) {
                    self.0.fetch_add(1, Ordering::SeqCst);
                }
                fn on_tool_failed(&self, _session: &str, _call: &ToolCall, _error: &str) {
                    self.0.fetch_add(1, Ordering::SeqCst);
                }
            }
            // The first five facts end with the assistant tool request.
            for fail_at in 6..=8 {
                let executed = Arc::new(AtomicBool::new(false));
                let terminals = Arc::new(AtomicUsize::new(0));
                let client = ScriptedStreamClient::new([vec![Ok(tool_chunk(Some("tool_calls")))]]);
                let agent = Agent::builder(client, "model")
                    .tool(RecordingTool(executed.clone()))
                    .hook(Terminal(terminals.clone()))
                    .recorder(Arc::new(Writer {
                        log: Log::default(),
                        fail_at,
                    }))
                    .build()
                    .unwrap();
                assert!(matches!(
                    agent.run("input").await,
                    Err(AgentError::Record(_))
                ));
                assert_eq!(terminals.load(Ordering::SeqCst), 1);
                assert_eq!(executed.load(Ordering::SeqCst), fail_at > 6);
                assert_eq!(
                    agent.memory().read().unwrap().messages(),
                    [Message::new(Role::User, "input")]
                );
            }
        }

        /// A dropped run cannot allow a later request to bypass an unresolved write.
        #[tokio::test]
        async fn overlapping_and_abandoned_session_runs_require_reopen() {
            use crate::{
                in_ram::InRAMStore,
                persistence::{Session, StoreError},
            };
            let store = Arc::new(InRAMStore::new());
            let session = Session::create(store.clone()).await.unwrap();
            let id = session.id();
            let agent = Agent::builder(client(), "model")
                .session(session)
                .build()
                .unwrap();
            {
                // The queued start cannot be confirmed in the first poll on a current-thread runtime.
                let mut first = Box::pin(agent.run("first"));
                assert!(futures_util::poll!(&mut first).is_pending());
                assert!(matches!(
                    agent.run("competing").await,
                    Err(AgentError::Session(StoreError::Busy(_)))
                ));
            }
            assert!(matches!(
                agent.run("abandoned").await,
                Err(AgentError::Session(StoreError::Busy(_)))
            ));
            agent.close().await.unwrap();
            let history = crate::persistence::load_trajectory(store.as_ref(), id.clone())
                .await
                .unwrap();
            assert_eq!(history.unfinished_runs().len(), 1);
            let session = Session::open(store, id).await.unwrap();
            assert!(session.memory().is_empty());
            session.close().await.unwrap();
        }

        /// A session exclusively supplies the initial context and recorder.
        #[tokio::test]
        async fn session_rejects_conflicting_memory_prompt_or_recorder() {
            use crate::{in_ram::InRAMStore, persistence::Session};
            let store = Arc::new(InRAMStore::new());
            let session = Session::create(store.clone()).await.unwrap();
            assert!(matches!(
                Agent::builder(client(), "model")
                    .session(session)
                    .memory(SharedMemory::default())
                    .build(),
                Err(AgentError::Session(_))
            ));
            let session = Session::create(store.clone()).await.unwrap();
            assert!(matches!(
                Agent::builder(client(), "model")
                    .session(session)
                    .system_prompt("duplicate")
                    .build(),
                Err(AgentError::Session(_))
            ));
            let session = Session::create(store).await.unwrap();
            assert!(matches!(
                EngineContext::from_session(client(), session, Default::default(), "model")
                    .recorder(Arc::new(Writer::default()))
                    .build(),
                Err(AgentError::DuplicateRecorder)
            ));
        }

        /// Validation must leave externally owned memory untouched on failure.
        #[test]
        fn duplicate_writers_and_poisoned_memory_fail_before_prompt_insertion() {
            let memory = SharedMemory::default();
            let writer = Arc::new(Writer::default());
            let result = Agent::builder(client(), "model")
                .memory(memory.clone())
                .system_prompt("seed")
                .recorder(writer.clone())
                .recorder(writer)
                .build();
            assert!(matches!(result, Err(AgentError::DuplicateRecorder)));
            assert!(memory.read().unwrap().is_empty());
            // Panic under a write guard to simulate an earlier failed owner.
            let poisoned = memory.clone();
            assert!(
                std::thread::spawn(move || {
                    let _guard = poisoned.write().unwrap();
                    panic!("inject poisoning")
                })
                .join()
                .is_err()
            );
            assert!(matches!(
                EngineContext::builder(client(), memory, Default::default(), "model").build(),
                Err(AgentError::Memory(_))
            ));
        }
    }
}
