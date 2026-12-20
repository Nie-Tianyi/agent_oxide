//! Ordered notifications and validated edit proposals. The engine owns
//! publication and propagates failures before the next provider request.

use crate::events::AuxiliaryCall;
use crate::memory::SharedMemory;
use crate::provider::{
    CompletionRequest, CompletionResponse, LLMClient, Message, ProviderError, ToolCall,
};
use futures_util::future::BoxFuture;

use super::agent::{AgentError, RunOutcome};

/// Erase only the non-streaming request used by hooks. Main-loop dispatch
/// continues to use the provider's native future without boxing it.
trait HookModel: Send + Sync {
    /// Forward one request without rewriting the model or provider error.
    fn complete(
        &self,
        request: CompletionRequest,
    ) -> BoxFuture<'_, Result<CompletionResponse, ProviderError>>;
}

impl<C: LLMClient> HookModel for C {
    fn complete(
        &self,
        request: CompletionRequest,
    ) -> BoxFuture<'_, Result<CompletionResponse, ProviderError>> {
        Box::pin(self.generate(request))
    }
}

/// One hook and its optional client override, kept together in registration order.
pub struct HookRegistration {
    /// Lifecycle callbacks for this registration.
    pub hook: Box<dyn AgentHook>,
    /// An absent override selects the agent's client at invocation time.
    client: Option<Box<dyn HookModel>>,
}

impl HookRegistration {
    /// Register a hook that borrows the main client for its auxiliary calls.
    pub fn new(hook: impl AgentHook + 'static) -> Self {
        Self {
            hook: Box::new(hook),
            client: None,
        }
    }

    /// Own a dedicated client for this hook. It may use a different provider.
    pub fn with_client(hook: impl AgentHook + 'static, client: impl LLMClient + 'static) -> Self {
        Self {
            hook: Box::new(hook),
            client: Some(Box::new(client)),
        }
    }

    /// Start an isolated measurement buffer for a single callback.
    pub(super) fn context<'a>(&'a self, main: &'a impl LLMClient) -> HookContext<'a> {
        HookContext {
            client: Some(self.client.as_deref().unwrap_or(main)),
            purpose: self.hook.name(),
            calls: Vec::new(),
        }
    }
}

impl From<Box<dyn AgentHook>> for HookRegistration {
    /// Preserve boxed hook identity when registering a list on the default client.
    fn from(hook: Box<dyn AgentHook>) -> Self {
        Self { hook, client: None }
    }
}

/// Model access for one asynchronous hook callback.
///
/// The engine selects the registered client and publishes completed measurements
/// after the callback returns. Dropping the callback discards unpublished records.
/// For direct calls outside an agent use [`Self::new`] or a clientless default
/// for hooks that never generate.
#[derive(Default)]
pub struct HookContext<'a> {
    /// Engine callbacks always have a client. Standalone tests may omit one.
    client: Option<&'a dyn HookModel>,
    /// Stable event label supplied by [`AgentHook::name`].
    purpose: &'static str,
    /// Completed calls without request or response bodies.
    pub(super) calls: Vec<AuxiliaryCall>,
}

impl<'a> HookContext<'a> {
    /// Borrow a client for direct invocation without an engine event sink.
    pub fn new(client: &'a impl LLMClient) -> Self {
        Self {
            client: Some(client),
            purpose: "standalone",
            calls: Vec::new(),
        }
    }

    /// Send a non-streaming request using its own model without consuming a step.
    /// Await each call before starting the next one on this context.
    ///
    /// Returns the provider response or original error. Both are measured.
    /// A clientless default returns [`ProviderError::ClientUnavailable`].
    /// Cancelling an unfinished request produces no record for that request.
    ///
    /// ```
    /// use agent_oxide::{HookContext, provider::{CompletionRequest, ProviderError}};
    ///
    /// async fn summarize(ctx: &mut HookContext<'_>, request: CompletionRequest)
    ///     -> Result<Option<String>, ProviderError> {
    ///     let reply = ctx.generate(request).await?;
    ///     Ok(reply.choices.into_iter().next().and_then(|choice| choice.message.content))
    /// }
    /// ```
    ///
    /// ```
    /// # use agent_oxide::{HookContext, provider::{CompletionRequest, ProviderError}};
    /// # async fn missing_client() {
    /// let request = CompletionRequest::new("flash", Vec::new());
    /// let error = HookContext::default().generate(request).await;
    /// assert!(matches!(error, Err(ProviderError::ClientUnavailable)));
    /// # }
    /// # futures_executor::block_on(missing_client());
    /// ```
    pub async fn generate(
        &mut self,
        request: CompletionRequest,
    ) -> Result<CompletionResponse, ProviderError> {
        let client = self.client.ok_or(ProviderError::ClientUnavailable)?;
        let model = request.model.clone();
        let started = tokio::time::Instant::now();
        let result = client.complete(request).await;
        let response = result.as_ref().ok();
        self.calls.push(AuxiliaryCall {
            purpose: self.purpose.into(),
            model,
            elapsed: started.elapsed(),
            failed: result.is_err(),
            usage: response.and_then(|reply| reply.usage.clone()),
            reason: response.and_then(|reply| reply.choices.first()?.finish_reason.clone()),
        });
        result
    }
}

/// Lifecycle hook for observing and intervening in agent execution.
///
/// All methods have default no-op implementations — implement only
/// the events you care about. The engine awaits each hook in registration order
/// within a run. Never hold a synchronous lock across an await point.
/// Use `#[agent_oxide::async_trait]` on implementations with async methods.
///
/// The run and model callbacks receive a [`HookContext`] for auxiliary requests.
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
    /// Label auxiliary calls in metrics and replay. Override for a stable name
    /// across crate or type renames. Keep user data out of this label.
    fn name(&self) -> &'static str {
        std::any::type_name::<Self>()
    }

    // ── Run lifecycle ─────────────────────────────────────────────────────────

    /// Called when a new user input begins a full task run.
    async fn on_run_start(
        &self,
        _session_id: &str,
        _user_input: &str,
        _memory: &SharedMemory,
        _ctx: &mut HookContext<'_>,
    ) {
    }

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
        _ctx: &mut HookContext<'_>,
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
        _ctx: &mut HookContext<'_>,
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
        _ctx: &mut HookContext<'_>,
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
    /// Await user input through the context and release locks before waiting.
    async fn before_tool_call(
        &self,
        _session_id: &str,
        _tool_call: &ToolCall,
        _ctx: &crate::ToolContext,
    ) -> Result<(), AgentError> {
        Ok(())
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
    /// Execution errors include raw panic text by default. Avoid logging bodies.
    /// This notification receives the tool filter's output when configured.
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
