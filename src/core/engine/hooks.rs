//! Ordered notifications and validated edit proposals. The engine owns
//! publication and propagates failures before the next provider request.

use crate::memory::SharedMemory;
use crate::provider::{Message, ProviderError, ToolCall};

use super::agent::{AgentError, RunOutcome};

/// Lifecycle hook for observing and intervening in agent execution.
///
/// All methods have default no-op implementations — implement only
/// the events you care about. The engine awaits each hook in registration order
/// within a run. Never hold a synchronous lock across an await point.
/// Use `#[agent_oxide::async_trait]` on implementations with async methods.
///
/// ## Naming convention
///
/// | Prefix | Meaning |
/// |--------|---------|
/// | `on_<event>` | Pure notification — cannot intervene |
/// | `before_<action>` | Can intervene — return `Err` to block |
/// | `after_<action>` | Observe a result or return an edit where documented |
///
/// ## Extension points
///
/// | Method | Called | Phase |
/// |--------|--------|-------|
/// | [`on_run_start`](Self::on_run_start) | When a new task begins | Run |
/// | [`on_run_finish`](Self::on_run_finish) | When the task terminates | Run |
/// | [`on_step_start`](Self::on_step_start) | Top of each ReAct loop iteration | Step |
/// | [`before_llm_call`](Self::before_llm_call) | Edit before building the request | LLM |
/// | [`after_llm_call`](Self::after_llm_call) | Edit after an ordinary response is committed | LLM |
/// | [`on_llm_retry`](Self::on_llm_retry) | After backoff, before a retry | LLM |
/// | [`on_llm_end`](Self::on_llm_end) | After LLM response (success) | LLM |
/// | [`on_llm_error`](Self::on_llm_error) | When an LLM call fails | LLM |
/// | [`before_tool_call`](Self::before_tool_call) | Before tool execution | Tool |
/// | [`after_tool_call`](Self::after_tool_call) | After tool execution (success) | Tool |
/// | [`on_tool_failed`](Self::on_tool_failed) | When tool execution fails | Tool |
/// | [`on_tool_rejected`](Self::on_tool_rejected) | When a later hook rejects the call | Tool |
#[crate::async_trait]
pub trait AgentHook: Send + Sync {
    // ── Run lifecycle ─────────────────────────────────────────────────────────

    /// Called when a new user input begins a full task run.
    async fn on_run_start(&self, _session_id: &str, _user_input: &str, _memory: &SharedMemory) {}

    /// Called after the loop returns, before terminal recording and UI delivery.
    /// A later recording failure can still change the result seen by the caller.
    /// Aborting the task can interrupt this callback or skip cleanup.
    ///
    /// The [`RunOutcome`] discriminates the three cases.  This is the single
    /// place to hook run-level teardown (audit trail closure, resource summary,
    /// persistence triggers, cleanup).
    async fn on_run_finish(
        &self,
        _session_id: &str,
        _outcome: &RunOutcome,
        _memory: &SharedMemory,
    ) {
    }

    // ── Step lifecycle ───────────────────────────────────────────────────────

    /// Called at the top of each ReAct loop iteration, before
    /// [`before_llm_call`](Self::before_llm_call).
    ///
    /// `step` is 1-indexed; `max_steps` is the configured limit.  Use this to
    /// track progress or emit early warnings when approaching the limit.
    fn on_step_start(&self, _session_id: &str, _step: usize, _max_steps: usize) {}

    // ── LLM lifecycle ────────────────────────────────────────────────────────

    /// Propose an edit before building this step's request. Retries reuse the request.
    /// Each hook sees the preceding confirmed edits. Return Ok(None) to leave memory
    /// unchanged. Errors stop the run. Cancellation can drop a pending proposal.
    async fn before_llm_call(
        &self,
        _session_id: &str,
        _memory: &crate::Memory,
    ) -> Result<Option<crate::memory::ContextPatch>, AgentError> {
        Ok(None)
    }

    /// Edit committed history after a final or length-limited reply. The original
    /// answer and streamed tokens are unaffected. Errors stop the run without
    /// undoing the reply. Tool requests skip this callback.
    async fn after_llm_call(
        &self,
        _session_id: &str,
        _response: &Message,
        _memory: &crate::Memory,
    ) -> Result<Option<crate::memory::ContextPatch>, AgentError> {
        Ok(None)
    }

    /// Called after backoff, immediately before a retry request is sent.
    /// The first retry has attempt number 2.
    fn on_llm_retry(&self, _session_id: &str, _attempt: usize) {}

    /// Called after receiving a response from the LLM.
    fn on_llm_end(&self, _session_id: &str, _response: &Message) {}

    /// Called when an LLM provider call fails.
    ///
    /// `attempt` is one-based (1 = first request).  `will_retry` is `true`
    /// when the framework will retry after exponential backoff, `false`
    /// when this is the terminal failure (retries exhausted or non-retryable
    /// error).
    fn on_llm_error(
        &self,
        _session_id: &str,
        _error: &ProviderError,
        _attempt: usize,
        _will_retry: bool,
    ) {
    }

    // ── Tool lifecycle ───────────────────────────────────────────────────────

    /// Called before executing a tool. Use the call's [`crate::ToolContext`]
    /// to record approval questions alongside requests made during execution.
    ///
    /// Return `Err(AgentError::ToolRejected)` to skip the tool and add
    /// the error message as the observation instead.
    fn before_tool_call(
        &self,
        _session_id: &str,
        _tool_call: &ToolCall,
        _ctx: &crate::ToolContext,
    ) -> Result<(), AgentError> {        Ok(())
    }

    /// Called after a tool has been executed successfully, with its
    /// observation output.
    fn after_tool_call(&self, _session_id: &str, _tool_call: &ToolCall, _observation: &str) {}

    /// Called when a tool execution fails — the tool returned an error
    /// or was not found in the registry.
    ///
    /// Pairs with [`after_tool_call`](Self::after_tool_call) which fires
    /// only on success.  Use this to distinguish failures in audit logs
    /// and track per-tool error rates.
    fn on_tool_failed(&self, _session_id: &str, _tool_call: &ToolCall, _error: &str) {}

    /// Called when a tool call is rejected **after this hook's
    /// [`before_tool_call`](Self::before_tool_call) returned `Ok`** —
    /// i.e. a later hook in the chain blocked it, or the engine refused
    /// it before execution.
    ///
    /// ## Terminal-callback pairing guarantee
    ///
    /// For each tool call, a hook receives **exactly one** terminal
    /// callback — [`after_tool_call`](Self::after_tool_call),
    /// [`on_tool_failed`](Self::on_tool_failed), or this method — **iff**
    /// its `before_tool_call` returned `Ok` for that call.  Hooks that
    /// run before the rejecting hook in the chain get
    /// [`on_tool_rejected`](Self::on_tool_rejected); hooks after it
    /// never saw the call and get no terminal callback.
    ///
    /// Use this to roll back side effects taken in `before_tool_call`
    /// (quota slots, timing records, …) when some *other* hook rejects
    /// the call — the rejector itself must clean up its own state.
    fn on_tool_rejected(&self, _session_id: &str, _tool_call: &ToolCall, _error: &str) {}
}
