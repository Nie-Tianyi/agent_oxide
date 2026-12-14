//! # Agent — Core ReAct Loop
//!
//! Drives autonomous tool-using conversations with an LLM provider.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use futures_util::StreamExt;
use thiserror::Error;
use tokio::sync::mpsc;

use crate::memory::SharedMemory;
use crate::provider::{
    CompletionRequest, CompletionResponse, FinishReason, LLMClient, Message, ProviderError,
    ReasoningEffort, Role, StreamChunk, ToolCall, ToolCallFunction, ToolCallKind, Usage,
};
use crate::tools::{Progress, ToolError, ToolRegistry};

use super::builder::AgentBuilder;
use super::context::EngineContext;
use super::hooks::AgentHook;

// ── AgentError ────────────────────────────────────────────────────────────────

/// Errors produced during an agent run.
///
/// Source chains are preserved (`Provider(#[source] ProviderError)` →
/// `ProviderError::Http(#[source] …)` → `reqwest::Error`), so callers can
/// trace to the root cause via [`std::error::Error::source`].
#[derive(Debug, Error)]
pub enum AgentError {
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
            for (index, call) in calls.iter().enumerate() {
                let invalid = |reason| AgentError::InvalidToolCall { index, reason };
                if call.id.trim().is_empty() {
                    return Err(invalid("missing id"));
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
#[derive(Debug, Clone, PartialEq, Eq)]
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
/// Passed to [`AgentHook::on_run_finish`](crate::AgentHook::on_run_finish) so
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
        /// Human-readable error message from [`AgentError::to_string`].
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
        /// Opaque session identifier (currently `"default"`).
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
    /// Always the final event, regardless of success, failure, or cancellation.
    Done,
}

// ── Agent ─────────────────────────────────────────────────────────────────────

pub struct Agent<C: LLMClient> {
    ctx: EngineContext<C>,
}

impl<C: LLMClient> Agent<C> {
    /// Create a new [`Agent`] from a fully-configured [`EngineContext`].
    ///
    /// This is the **advanced** entry point.  Most users should prefer
    /// [`Agent::builder`] which provides a fluent API with sensible defaults.
    pub fn new(ctx: EngineContext<C>) -> Self {
        Self { ctx }
    }

    /// Create an [`AgentBuilder`] with the two **required** dependencies.
    ///
    /// All other settings have sensible defaults:
    ///
    /// | Field | Default |
    /// |-------|---------|
    /// | `memory` | Auto-created empty [`Memory`] |
    /// | `tools` | Empty registry |
    /// | `hooks` | Empty |
    /// | `system_prompt` | `None` |
    /// | `max_steps` | `50` |
    /// | `max_retries` | `3` |
    /// | `streaming` | `true` |
    /// | Compaction | Off — opt in via `.with_micro_compact()` / `.with_macro_compact()` |
    ///
    /// # Example
    ///
    /// ```ignore
    /// let agent = Agent::builder(client, "deepseek-v4")
    ///     .system_prompt("You are a helpful assistant.")
    ///     .tool(calculator_tool)
    ///     .build();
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
        let result = match self.begin_run(user_input, &tx).await {
            Err(err) => Err(err),
            Ok(()) if self.ctx.streaming => self.run_streaming_loop(tx.clone()).await,
            Ok(()) => self.run_non_streaming_loop(tx.clone()).await,
        };
        match result {
            Ok(answer) => self.finish_run(answer, &tx).await,
            Err(err) => self.fail_run(err, &tx).await,
        }
    }

    pub fn streaming(&self) -> bool {
        self.ctx.streaming
    }

    pub fn model(&self) -> &str {
        &self.ctx.model
    }

    pub fn max_steps(&self) -> usize {
        self.ctx.max_steps
    }

    pub fn memory(&self) -> &SharedMemory {
        &self.ctx.memory
    }
}

// ── Shared Loop Helpers ────────────────────────────────────────────────────────
//
// Extracted from run_streaming_loop and run_non_streaming_loop to eliminate
// ~500 lines of duplication. These methods are called by both loops.

/// Map a poisoned memory lock to a run-level error instead of panicking
/// the whole run.
fn memory_poisoned<T>(_: std::sync::PoisonError<T>) -> AgentError {
    AgentError::Memory("memory lock poisoned".into())
}

impl<C: LLMClient> Agent<C> {
    /// Lock conversation memory for writing, mapping poisoning to
    /// [`AgentError::Memory`].
    fn lock_memory(
        &self,
    ) -> Result<std::sync::RwLockWriteGuard<'_, crate::memory::Memory>, AgentError> {
        self.ctx.memory.write().map_err(memory_poisoned)
    }

    /// Lock conversation memory for reading, mapping poisoning to
    /// [`AgentError::Memory`].
    fn lock_memory_read(
        &self,
    ) -> Result<std::sync::RwLockReadGuard<'_, crate::memory::Memory>, AgentError> {
        self.ctx.memory.read().map_err(memory_poisoned)
    }

    /// Begin a run: notify hooks, emit RunStarted, push user message.
    async fn begin_run(
        &self,
        user_input: &str,
        tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Result<(), AgentError> {
        for hook in &self.ctx.hooks {
            hook.on_run_start("default", user_input, &self.ctx.memory)
                .await;
        }
        if let Some(tx) = tx {
            let _ = tx.send(AgentEvent::RunStarted {
                session_id: "default".into(),
                user_input: user_input.to_string(),
            });
        }
        self.lock_memory()?
            .push(Message::new(Role::User, user_input));
        tracing::debug!(
            model = %self.ctx.model,
            input = %user_input.chars().take(200).collect::<String>(),
            "agent run started",
        );
        Ok(())
    }

    /// Run step-level hooks (on_step_start + on_llm_start) and return the
    /// context vector for the LLM call.
    async fn prepare_llm_call(&self, steps: usize) -> Result<Vec<Message>, AgentError> {
        for hook in &self.ctx.hooks {
            hook.on_step_start("default", steps, self.ctx.max_steps);
        }
        for hook in &self.ctx.hooks {
            hook.on_llm_start("default", &self.ctx.memory).await;
        }
        Ok(self.lock_memory_read()?.to_context_vec())
    }

    /// Emit failure events, notify hooks, and return the error.
    async fn fail_run(
        &self,
        err: AgentError,
        tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Result<String, AgentError> {
        tracing::error!(error = %err, "agent run failed");
        if let Some(tx) = tx {
            let _ = tx.send(AgentEvent::RunFailed {
                error: err.to_string(),
            });
        }
        for hook in &self.ctx.hooks {
            hook.on_run_finish(
                "default",
                &RunOutcome::Error {
                    error: err.to_string(),
                },
                &self.ctx.memory,
            )
            .await;
        }
        if let Some(tx) = tx {
            let _ = tx.send(AgentEvent::Done);
        }
        Err(err)
    }

    /// Emit success events, notify hooks, and return the answer.
    async fn finish_run(
        &self,
        answer: String,
        tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Result<String, AgentError> {
        if let Some(tx) = tx {
            let _ = tx.send(AgentEvent::RunCompleted {
                answer: answer.clone(),
            });
        }
        for hook in &self.ctx.hooks {
            hook.on_run_finish(
                "default",
                &RunOutcome::Success {
                    answer: answer.clone(),
                },
                &self.ctx.memory,
            )
            .await;
        }
        if let Some(tx) = tx {
            let _ = tx.send(AgentEvent::Done);
        }
        Ok(answer)
    }

    /// Execute all tool calls from an assistant message.
    ///
    /// Three-phase pipeline:
    /// 1. **Pre-flight** — run `before_tool_call` hooks sequentially (hooks can block
    ///    the calling thread for user intervention, so they must not run in parallel).
    ///    Blocked calls get rejection events + results pushed to memory immediately.
    /// 2. **Execution** — non-blocked tools run in parallel via `tokio::spawn`.
    ///    Each task drives its own [`ProgressStream`] and emits [`AgentEvent::ToolProgress`]
    ///    events in real time.  When there is only a single tool, the spawn overhead is
    ///    avoided and it runs inline.
    /// 3. **Post-flight** — after all tasks complete, results are merged with
    ///    blocked entries, sorted by original index, and `after_tool_call`/`on_tool_failed`
    ///    hooks are called in the parent.  Memory writes and terminal events
    ///    (`ToolSuccessful`/`ToolFailure`) are emitted in LLM tool-call order.
    async fn execute_tool_calls(
        &self,
        assistant_msg: &Message,
        tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Result<(), AgentError> {
        // ── Emit ToolCall events before execution ──
        if let Some(tx) = tx
            && let Some(ref tool_calls) = assistant_msg.tool_calls
        {
            for tc in tool_calls {
                let _ = tx.send(AgentEvent::ToolCall {
                    id: tc.id.clone(),
                    name: tc.function.name.clone(),
                    arguments: tc.function.arguments.clone(),
                    origin: CallOrigin::Llm,
                });
            }
        }

        // ── Push assistant message to memory ──
        {
            self.lock_memory()?.push(assistant_msg.clone());
        }

        let tool_calls = match assistant_msg.tool_calls.as_ref() {
            Some(tcs) => tcs,
            None => return Ok(()),
        };

        // ═══════════════════════════════════════════════════════════════
        // Phase 1 — Pre-flight: run before_tool_call hooks sequentially.
        // ═══════════════════════════════════════════════════════════════
        let mut ready: Vec<(usize, ToolCall)> = Vec::with_capacity(tool_calls.len());

        for (i, tc) in tool_calls.iter().enumerate() {
            let mut blocked = false;
            for (j, hook) in self.ctx.hooks.iter().enumerate() {
                if let Err(e) = hook.before_tool_call("default", tc) {
                    // Blocked — write rejection to memory + emit event immediately.
                    tracing::warn!(
                        tool = %tc.function.name,
                        reason = %e,
                        "tool call blocked by hook",
                    );
                    let rejection_msg = format!("Tool rejected: {e}");
                    self.lock_memory()?
                        .push(Message::tool_result(&tc.id, &rejection_msg));
                    if let Some(tx) = tx {
                        let _ = tx.send(AgentEvent::ToolRejected {
                            id: tc.id.clone(),
                            name: tc.function.name.clone(),
                            reason: e.to_string(),
                        });
                    }
                    // ── Terminal-callback pairing guarantee ──────────
                    // Every hook BEFORE the rejector approved this call
                    // in before_tool_call and would otherwise never get
                    // a terminal callback — its side effects (quota
                    // slots, timing records) would leak.  The rejector
                    // cleans up its own state; hooks after it never saw
                    // the call and need no callback.
                    let reason = e.to_string();
                    for hook in &self.ctx.hooks[..j] {
                        hook.on_tool_rejected("default", tc, &reason);
                    }
                    blocked = true;
                    break;
                }
            }
            if !blocked {
                ready.push((i, tc.clone()));
            }
        }

        // ═══════════════════════════════════════════════════════════════
        // Phase 2 — Execute ready tools (inline for 1, parallel for N).
        // ═══════════════════════════════════════════════════════════════
        tracing::debug!(tool_count = ready.len(), "executing tool calls");
        let outcomes: Vec<ToolOutcome> = if ready.len() == 1 {
            // Fast path: single tool — no spawn overhead.
            let (index, tc) = ready.into_iter().next().unwrap();
            let result = execute_one_tool(&self.ctx.tools, &tc, tx).await;
            vec![ToolOutcome { index, tc, result }]
        } else if ready.is_empty() {
            Vec::new()
        } else {
            // Parallel path: spawn one tokio task per tool.
            execute_parallel(&self.ctx.tools, ready, tx).await
        };

        // ═══════════════════════════════════════════════════════════════
        // Phase 3 — Post-flight: hooks, memory, terminal events (in order).
        // ═══════════════════════════════════════════════════════════════
        for outcome in &outcomes {
            match &outcome.result {
                ToolExecResult::Success { output } => {
                    for hook in &self.ctx.hooks {
                        hook.after_tool_call("default", &outcome.tc, output);
                    }
                    self.lock_memory()?
                        .push(Message::tool_result(&outcome.tc.id, output));
                    if let Some(tx) = tx {
                        let _ = tx.send(AgentEvent::ToolSuccessful {
                            id: outcome.tc.id.clone(),
                            name: outcome.tc.function.name.clone(),
                            output: output.clone(),
                        });
                    }
                }
                ToolExecResult::Failure { error } => {
                    for hook in &self.ctx.hooks {
                        hook.on_tool_failed("default", &outcome.tc, error);
                    }
                    self.lock_memory()?
                        .push(Message::tool_result(&outcome.tc.id, error));
                    if let Some(tx) = tx {
                        let _ = tx.send(AgentEvent::ToolFailure {
                            id: outcome.tc.id.clone(),
                            name: outcome.tc.function.name.clone(),
                            error: error.clone(),
                        });
                    }
                }
                ToolExecResult::NotFound { name } => {
                    let err_msg = format!("Tool not found: {name}");
                    for hook in &self.ctx.hooks {
                        hook.on_tool_failed("default", &outcome.tc, &err_msg);
                    }
                    self.lock_memory()?
                        .push(Message::tool_result(&outcome.tc.id, &err_msg));
                    if let Some(tx) = tx {
                        let _ = tx.send(AgentEvent::ToolFailure {
                            id: outcome.tc.id.clone(),
                            name: outcome.tc.function.name.clone(),
                            error: err_msg,
                        });
                    }
                }
            }
        }
        Ok(())
    }
}

// ── Streaming Loop ────────────────────────────────────────────────────────────

impl<C: LLMClient> Agent<C> {
    /// Execute the **ReAct** (Reasoning + Acting) loop with SSE streaming.
    ///
    /// This is the core of the agent framework.  It implements a two-level
    /// loop that drives the LLM conversation until a terminal state is reached.
    ///
    /// # High-level flow
    ///
    /// ```text
    /// begin_run()                         // notify hooks, push user msg to memory
    ///   │
    ///   ▼
    /// ┌─────────────────────────────────┐
    /// │  Outer loop (step 1..max_steps)  │  ←─ ReAct loop
    /// │  ┌─────────────────────────────┐ │
    /// │  │ 1. prepare_llm_call()       │ │  ←─ run hooks, build context from memory
    /// │  │ 2. stream_with_retry()      │ │  ←─ open SSE connection to provider
    /// │  │                             │ │
    /// │  │  Inner loop (chunk by chunk)│ │  ←─ read SSE stream with 120s timeout
    /// │  │  ├─ emit_chunk_events()     │ │  ←─ forward Token/ReasoningToken to TUI
    /// │  │  └─ acc.ingest()            │ │  ←─ accumulate into final message
    /// │  │                             │ │
    /// │  │ 3. finish()                 │ │  ←─ validate and materialize the response
    /// │  │ 4. on_llm_end() hooks       │ │
    /// │  └──────────┬──────────────────┘ │
    /// │             │                     │
    /// │     ┌───────┼───────┐             │
    /// │     ▼       ▼       ▼             │
    /// │  tool     length  final           │
    /// │  calls    (trunc) answer          │
    /// └─────┬───────┬───────┬─────────────┘
    ///       │       │       │
    ///       ▼       ▼       ▼
    ///   execute    push    finish_run()
    ///   tools      to      (success)
    ///   ──► loop   memory
    ///              ──► loop
    /// ```
    ///
    /// # The ReAct loop (outer loop)
    ///
    /// Each iteration of the outer loop is one "step."  The agent sends the
    /// full conversation context to the LLM, collects the response, and
    /// either (a) executes tool calls, (b) handles a truncated response, or
    /// (c) returns the final answer.
    ///
    /// The counter starts at 1 and is compared against [`EngineContext::max_steps`]
    /// (default 50).  If the counter is exceeded **before** the next LLM call,
    /// the run fails with [`AgentError::MaxStepsReached`].  Tools that produce
    /// their own content (e.g. a subagent that runs its own multi-step loop)
    /// do **not** count against this limit — only LLM calls count.
    ///
    /// # The chunk loop (inner loop)
    ///
    /// The SSE stream is read one chunk at a time.  Each chunk goes through
    /// two paths in parallel:
    ///
    /// | Component | Role |
    /// |-----------|------|
    /// | [`emit_chunk_events`] | Push `Token` / `ReasoningToken` events to the |
    /// |                       | TUI so the user sees text as it arrives.      |
    /// | [`StreamAccumulator`] | Buffer content, reasoning, and tool-call |
    /// |                       | fragments into a complete [`Message`].  |
    ///
    /// Both paths are driven from the same chunk — the accumulator always
    /// ingests; the TUI event sender is optional (no-op when `tx` is `None`,
    /// e.g. library mode).
    ///
    /// A per-chunk timeout of **120 seconds** guards against stalled SSE
    /// connections.  If no chunk arrives within that window, the run fails
    /// with [`AgentError::StreamTimeout`].
    ///
    /// # Terminal branches (after the inner loop completes)
    ///
    /// Validate the terminal choice before updating memory or invoking hooks.
    /// A missing or inconsistent finish reason fails the run, even after tokens
    /// have been displayed. Only the following validated outcomes proceed:
    ///
    /// - Stop returns a non-blank answer.
    /// - Length keeps partial text for continuation, but rejects tool calls.
    /// - ToolCalls executes a validated batch and continues the loop.
    ///
    /// # Cancellation
    ///
    /// This method does **not** directly handle cancellation — the caller
    /// (typically a TUI) should wrap the future in a [`tokio::select!`] with
    /// a cancellation channel, then send `AgentEvent::Cancelled` and `AgentEvent::Done`
    /// externally.  See the downstream binary for the TUI-side cancellation pattern.
    async fn run_streaming_loop(
        &self,
        tx: Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Result<String, AgentError> {
        let mut steps = 0;
        loop {
            if steps >= self.ctx.max_steps {
                tracing::error!(
                    step = steps,
                    max_steps = self.ctx.max_steps,
                    "max steps reached"
                );
                return Err(AgentError::MaxStepsReached(self.ctx.max_steps));
            }
            steps += 1;

            // ── Drain any user hints queued during tool execution. ──
            // Must happen here — after the previous step's tool results
            // are committed to memory, but before building the context
            // vector for the next LLM call.  Inserting a user message
            // between an assistant tool_calls message and its tool
            // results violates the provider API contract.
            {
                let mut pending = self.ctx.pending_hints.lock().map_err(memory_poisoned)?;
                if !pending.is_empty() {
                    let mut mem = self.lock_memory()?;
                    tracing::debug!(hint_count = pending.len(), "draining pending user hints");
                    for msg in pending.drain(..) {
                        mem.push(msg);
                    }
                }
            }

            // ── Build context: run on_step_start + on_llm_start hooks, then
            //    snapshot the full conversation history from memory.  The
            //    context includes the system prompt, all prior user/assistant
            //    messages, and any tool-call results from previous steps.
            let messages = self.prepare_llm_call(steps).await?;
            let tools = self.ctx.tools.to_tool_defs();
            let request = CompletionRequest::new(&self.ctx.model, messages)
                .with_stream(true)
                .with_tools(tools)
                .with_reasoning_effort(ReasoningEffort::Max);

            // ── Open SSE stream with retry + exponential backoff ──
            let mut stream = stream_with_retry(
                &self.ctx.llm,
                request.clone(),
                self.ctx.max_retries,
                &self.ctx.hooks,
            )
            .await?;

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
                let chunk = match chunk_result {
                    Ok(c) => c,
                    Err(e) => return Err(AgentError::Provider(e)),
                };
                if let Some(ref tx) = tx {
                    emit_chunk_events(tx, &chunk, &mut acc);
                } else {
                    acc.ingest(&chunk);
                }
            }

            let usage = acc.usage.take();
            let (msg, reason) = acc.finish()?;
            if let Some(answer) = self.handle_completion(msg, reason, usage, &tx).await? {
                return Ok(answer);
            }
        }
    }

    async fn run_non_streaming_loop(
        &self,
        tx: Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Result<String, AgentError> {
        let mut steps = 0;
        loop {
            if steps >= self.ctx.max_steps {
                tracing::error!(
                    step = steps,
                    max_steps = self.ctx.max_steps,
                    "max steps reached"
                );
                return Err(AgentError::MaxStepsReached(self.ctx.max_steps));
            }
            steps += 1;

            // ── Drain any user hints queued during tool execution. ──
            {
                let mut pending = self.ctx.pending_hints.lock().map_err(memory_poisoned)?;
                if !pending.is_empty() {
                    let mut mem = self.lock_memory()?;
                    tracing::debug!(hint_count = pending.len(), "draining pending user hints");
                    for msg in pending.drain(..) {
                        mem.push(msg);
                    }
                }
            }

            let messages = self.prepare_llm_call(steps).await?;
            let tools = self.ctx.tools.to_tool_defs();
            let request = CompletionRequest::new(&self.ctx.model, messages)
                .with_stream(false)
                .with_tools(tools)
                .with_reasoning_effort(ReasoningEffort::Max);

            let response = generate_with_retry(
                &self.ctx.llm,
                request,
                self.ctx.max_retries,
                &self.ctx.hooks,
            )
            .await?;

            let choice = response
                .choices
                .into_iter()
                .next()
                .ok_or(AgentError::NoChoices)?;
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
            if let Some(answer) = self
                .handle_completion(msg, reason, response.usage, &tx)
                .await?
            {
                return Ok(answer);
            }
        }
    }

    /// Commit a validated step. Only a final answer ends the run.
    async fn handle_completion(
        &self,
        msg: Message,
        reason: FinishReason,
        usage: Option<Usage>,
        tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Result<Option<String>, AgentError> {
        let action = resolve_completion(reason, &msg)?;
        {
            let mut mem = self.lock_memory()?;
            if let Some(ref u) = usage {
                mem.usage_history.push(u.clone());
            }
            mem.last_usage = usage;
        }
        for hook in &self.ctx.hooks {
            hook.on_llm_end("default", &msg);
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
            CompletionAction::ExecuteTools => self.execute_tool_calls(&msg, tx).await?,
            CompletionAction::ContinueGeneration => self.lock_memory()?.push(msg),
            CompletionAction::FinalAnswer => {
                let answer = msg.content.clone();
                self.lock_memory()?.push(msg);
                return Ok(Some(answer));
            }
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
/// A [`BTreeMap<u32, _>`] is used instead of [`HashMap`] so that when we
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
    /// upstream in [`stream_with_retry`], and this is pure string accumulation.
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
    /// Called after [`ingest`] in the streaming loop.  A tool call is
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

/// Outcome of a single tool execution, produced by a spawned task or inline
/// execution in Phase 2.
struct ToolOutcome {
    /// Original position in the LLM's tool-call list (used for ordering).
    index: usize,
    /// The tool call that was executed.
    tc: ToolCall,
    /// Execution result.
    result: ToolExecResult,
}

/// Final result of driving a tool's [`ProgressStream`] to completion.
enum ToolExecResult {
    /// Tool completed successfully — carries the final output from
    /// [`Progress::Done`].
    Success { output: String },
    /// The tool returned an error from [`ToolRegistry::execute_stream`].
    Failure { error: String },
    /// The tool name was not found in the registry.
    NotFound { name: String },
}

/// Drive a single tool's [`ProgressStream`] to completion, emitting
/// [`AgentEvent::ToolProgress`] events in real-time.
///
/// Called from spawned tasks (parallel path) or inline (fast path).
async fn execute_one_tool(
    tools: &ToolRegistry,
    tc: &ToolCall,
    tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
) -> ToolExecResult {
    let tool_result = tools.execute_stream(&tc.function.name, &tc.function.arguments);

    match tool_result {
        Some(Ok(mut stream)) => {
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
            ToolExecResult::Success {
                output: final_output,
            }
        }
        Some(Err(e)) => ToolExecResult::Failure {
            error: e.to_string(),
        },
        None => ToolExecResult::NotFound {
            name: tc.function.name.clone(),
        },
    }
}

/// Spawn one tokio task per tool and collect results.
///
/// Each task owns a cloned [`ToolCall`], an `Arc<ToolRegistry>`, and a
/// clone of the event sender.  Results are collected and sorted by the
/// original index so the parent can process them in LLM tool-call order.
async fn execute_parallel(
    tools: &Arc<ToolRegistry>,
    ready: Vec<(usize, ToolCall)>,
    tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
) -> Vec<ToolOutcome> {
    let tools = Arc::clone(tools);
    let mut handles: Vec<tokio::task::JoinHandle<ToolOutcome>> = Vec::with_capacity(ready.len());

    for (index, tc) in ready {
        let tools = Arc::clone(&tools);
        let tx = tx.clone();
        handles.push(tokio::spawn(async move {
            let result = execute_one_tool(&tools, &tc, &tx).await;
            ToolOutcome { index, tc, result }
        }));
    }

    // Collect results, tolerating panics in spawned tasks.
    let mut outcomes = Vec::with_capacity(handles.len());
    for handle in handles {
        match handle.await {
            Ok(outcome) => outcomes.push(outcome),
            Err(join_err) => {
                // A spawned task panicked — fabricate a synthetic failure.
                // The ToolOutcome struct needs a tc; use a minimal one with
                // the panic message.  Since we can't recover the original
                // ToolCall from a JoinError, log the panic and skip.
                // (tokio::spawn panics are extremely rare in tool execution.)
                let panic_msg = if let Ok(reason) = join_err.try_into_panic() {
                    let reason = reason
                        .downcast_ref::<&str>()
                        .map(|s| s.to_string())
                        .or_else(|| reason.downcast_ref::<String>().cloned())
                        .unwrap_or_else(|| "unknown panic".into());
                    format!("Tool task panicked: {reason}")
                } else {
                    "Tool task was cancelled".into()
                };
                tracing::error!(error = %panic_msg, "tool task panicked during parallel execution");
                // We lost the original index and tc — this is an edge case.
                // Push a synthetic outcome with an impossible index so it
                // appears at the end of the sorted list.
                outcomes.push(ToolOutcome {
                    index: usize::MAX,
                    tc: ToolCall {
                        index: 0,
                        id: String::new(),
                        kind: ToolCallKind::Function,
                        function: ToolCallFunction {
                            name: "unknown".into(),
                            arguments: String::new(),
                        },
                    },
                    result: ToolExecResult::Failure { error: panic_msg },
                });
            }
        }
    }

    // Restore LLM's original tool-call order.
    outcomes.sort_by_key(|o| o.index);
    outcomes
}

// ── Retry helpers ─────────────────────────────────────────────────────────────

/// Base delay in milliseconds for exponential backoff on retryable failures.
const RETRY_BASE_MS: u64 = 500;
/// Exponential factor applied to the retry count.
const RETRY_EXP_FACTOR: u32 = 2;

async fn generate_with_retry(
    client: &impl LLMClient,
    request: CompletionRequest,
    max_retries: usize,
    hooks: &[Box<dyn AgentHook>],
) -> Result<CompletionResponse, AgentError> {
    let mut last_err = None;
    for attempt in 0..=max_retries {
        if attempt > 0 {
            let backoff = Duration::from_millis(
                RETRY_BASE_MS * (RETRY_EXP_FACTOR as u64).pow(attempt as u32 - 1),
            );
            tracing::debug!(
                attempt = attempt,
                max_retries = max_retries,
                backoff_ms = backoff.as_millis() as u64,
                "retrying LLM call after backoff",
            );
            tokio::time::sleep(backoff).await;
        }
        match client.generate(request.clone()).await {
            Ok(resp) => return Ok(resp),
            Err(e) => {
                let will_retry = is_retryable(&e) && attempt < max_retries;
                for hook in hooks {
                    hook.on_llm_error("default", &e, attempt, will_retry);
                }
                if !is_retryable(&e) {
                    tracing::error!(error = %e, "LLM call failed with non-retryable error");
                    return Err(AgentError::Provider(e));
                }
                last_err = Some(e);
            }
        }
    }
    tracing::error!(
        error = %last_err.as_ref().unwrap(),
        max_retries = max_retries,
        "LLM call failed after exhausting retries",
    );
    Err(AgentError::Provider(last_err.unwrap()))
}

async fn stream_with_retry(
    client: &impl LLMClient,
    request: CompletionRequest,
    max_retries: usize,
    hooks: &[Box<dyn AgentHook>],
) -> Result<futures_util::stream::BoxStream<'static, Result<StreamChunk, ProviderError>>, AgentError>
{
    let mut last_err = None;
    for attempt in 0..=max_retries {
        if attempt > 0 {
            let backoff = Duration::from_millis(
                RETRY_BASE_MS * (RETRY_EXP_FACTOR as u64).pow(attempt as u32 - 1),
            );
            tracing::debug!(
                attempt = attempt,
                max_retries = max_retries,
                backoff_ms = backoff.as_millis() as u64,
                "retrying LLM stream after backoff",
            );
            tokio::time::sleep(backoff).await;
        }
        match client.stream(request.clone()).await {
            Ok(stream) => return Ok(stream),
            Err(e) => {
                let will_retry = is_retryable(&e) && attempt < max_retries;
                for hook in hooks {
                    hook.on_llm_error("default", &e, attempt, will_retry);
                }
                if !is_retryable(&e) {
                    tracing::error!(error = %e, "LLM stream failed with non-retryable error");
                    return Err(AgentError::Provider(e));
                }
                last_err = Some(e);
            }
        }
    }
    tracing::error!(
        error = %last_err.as_ref().unwrap(),
        max_retries = max_retries,
        "LLM stream failed after exhausting retries",
    );
    Err(AgentError::Provider(last_err.unwrap()))
}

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

    use crate::provider::{Choice, ChoiceMessage};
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
            .build();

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
    /// Real hooks (ObservabilityHook, PersistenceHook) take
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
            if memory.try_read().is_err() {
                self.write_locked.store(true, Ordering::SeqCst);
            }
        }
    }

    type Script = Vec<Result<StreamChunk, ProviderError>>;

    /// One chunk sequence per model step.
    struct ScriptedStreamClient {
        steps: Mutex<VecDeque<Script>>,
    }

    impl ScriptedStreamClient {
        fn new<const N: usize>(steps: [Script; N]) -> Self {
            Self {
                steps: Mutex::new(steps.into()),
            }
        }
    }

    impl LLMClient for ScriptedStreamClient {
        async fn generate(
            &self,
            _req: CompletionRequest,
        ) -> Result<CompletionResponse, ProviderError> {
            // Single-chunk fixtures can exercise the same step in either mode.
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
            _req: CompletionRequest,
        ) -> Result<
            futures_util::stream::BoxStream<'static, Result<StreamChunk, ProviderError>>,
            ProviderError,
        > {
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
        use crate::persistence::{PersistenceConfig, load_conversation, save_conversation};
        let dir = tempfile::tempdir().unwrap();
        let config = PersistenceConfig::default();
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
                    .build();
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
                assert!(memory.usage_history.is_empty() && memory.last_usage.is_none());
                assert!(!memory.messages.iter().any(|m| m.role == Role::Assistant));
                save_conversation("failed", dir.path(), &memory, &config).unwrap();
                let restored = load_conversation("failed", dir.path(), &config).unwrap();
                assert!(!restored.messages.iter().any(|m| m.role == Role::Assistant));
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
            let agent = Agent::builder(ScriptedStreamClient::new([chunks]), "test")
                .streaming(true)
                .build();
            assert!(matches!(
                agent.run("hi").await,
                Err(AgentError::Provider(
                    ProviderError::Parse(_) | ProviderError::Http(_)
                ))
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
                .build();
            assert_eq!(agent.run("hi").await.unwrap(), "done");
            assert!(executed.load(Ordering::SeqCst));
            let memory = agent.memory().read().unwrap();
            assert!(memory.messages.iter().any(|m| m.content == "prefix"));
            assert!(memory.messages.iter().any(|m| m.role == Role::Tool));
            assert_eq!(memory.last_usage.as_ref().unwrap().total_tokens, 3);
        }
    }

    /// Regression: the final-answer branch must release its memory
    /// write guard before `finish_run` notifies hooks — 0.6.1 held it
    /// across the call, self-deadlocking any hook that reads memory
    /// (observability, persistence) and killing auto-save.
    #[test]
    fn test_finish_run_releases_memory_lock_non_streaming() {
        let client = ScriptedClient {
            responses: Mutex::new(VecDeque::from([plain_response("done")])),
        };
        let write_locked = Arc::new(AtomicBool::new(false));
        let agent = Agent::builder(client, "test-model")
            .streaming(false)
            .hook(WriteLockFreeHook {
                write_locked: Arc::clone(&write_locked),
            })
            .build();

        let answer = futures_executor::block_on(agent.run("hi")).unwrap();
        assert_eq!(answer, "done", "run must complete");
        assert!(
            !write_locked.load(Ordering::SeqCst),
            "engine must release the memory write lock before on_run_finish hooks run"
        );
    }

    /// Streaming-loop variant of the regression above.
    ///
    /// Needs a real tokio reactor — the inner loop's per-chunk
    /// `tokio::time::timeout` panics under a bare `block_on`.
    #[test]
    fn test_finish_run_releases_memory_lock_streaming() {
        let client = ScriptedStreamClient::new([final_answer_chunks("done")]);
        let write_locked = Arc::new(AtomicBool::new(false));
        let agent = Agent::builder(client, "test-model")
            .streaming(true)
            .hook(WriteLockFreeHook {
                write_locked: Arc::clone(&write_locked),
            })
            .build();

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        let answer = rt.block_on(agent.run("hi")).unwrap();
        assert_eq!(answer, "done", "run must complete");
        assert!(
            !write_locked.load(Ordering::SeqCst),
            "engine must release the memory write lock before on_run_finish hooks run"
        );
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
                    .try_write()
                    .unwrap()
                    .push(Message::new(Role::System, "seed"));
            }
            assert_eq!(memory.try_read().unwrap().messages.len(), 1);
            self.log
                .lock()
                .unwrap()
                .push(if self.first { "a-start" } else { "b-start" });
        }

        async fn on_llm_start(&self, _: &str, memory: &SharedMemory) {
            assert_eq!(memory.try_read().unwrap().messages.len(), 2);
            if self.first {
                tokio::task::yield_now().await;
            }
            self.log
                .lock()
                .unwrap()
                .push(if self.first { "a-llm" } else { "b-llm" });
        }

        async fn on_run_finish(&self, _: &str, outcome: &RunOutcome, memory: &SharedMemory) {
            assert!(memory.try_write().is_ok());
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
            .build();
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
        assert_eq!(settings(&ctx().build()), defaults);
        assert_eq!(
            settings(&Agent::builder(client(), "m").build().ctx),
            defaults
        );
        let custom = (4, 0, false);
        assert_eq!(
            settings(&ctx().max_steps(4).max_retries(0).streaming(false).build()),
            custom
        );
        assert_eq!(
            settings(
                &Agent::builder(client(), "m")
                    .max_steps(4)
                    .max_retries(0)
                    .streaming(false)
                    .build()
                    .ctx
            ),
            custom
        );
    }
}
