//! Both builder APIs share the same settings and validation. Memory ownership
//! and session identity are resolved once, when the context is built.

use crate::persistence::Session;
use std::sync::Arc;

use crate::memory::{PendingHints, SharedMemory};
use crate::provider::LLMClient;
use crate::tools::ToolRegistry;

use super::{AgentError, AgentHook, HookRegistration};
use crate::events::{EventDelivery, EventObserver, EventRecorder, SessionId};

/// Configuration and dependencies for an [`Agent`](struct@crate::Agent).
///
/// Use the builder to validate event delivery before constructing an agent.
/// Most users should prefer the builder API via [`EngineContext::builder`]
/// or the even simpler [`Agent::builder`](crate::Agent::builder).
///
/// **Compaction**: both micro-compaction (tool-output clearing) and
/// macro-compaction (LLM summarisation) are provided as hooks in the
/// `compact` crate — register [`MicroCompactHook`](crate::compact::MicroCompactHook)
/// and [`MacroCompactHook`](crate::compact::MacroCompactHook) via
/// [`EngineContextBuilder::hooks`].
pub struct EngineContext<C: LLMClient> {
    /// Stable identity shared by all invocations of this context.
    pub(crate) session_id: SessionId,
    /// Owns the serial writer until explicit shutdown.
    pub(crate) session: Option<Session>,
    /// Optional application-owned stop signal, reset between invocations.
    pub(crate) cancellation: Option<tokio::sync::watch::Receiver<bool>>,
    /// Validated observers and optional recorder.
    pub(crate) delivery: EventDelivery,
    /// Approval endpoint shared by tools and the command sender.
    pub(super) router: Arc<super::ResponseRouter>,
    /// LLM provider implementation.
    pub llm: C,
    /// Shared conversation memory.
    pub(crate) memory: SharedMemory,
    /// Tool registry (shared ownership).
    pub tools: Arc<ToolRegistry>,
    /// Lifecycle hooks (optional).
    pub hooks: Vec<HookRegistration>,
    /// Model name to send in API requests.
    pub model: String,
    /// Safety cap — maximum loop iterations before returning an error.
    pub max_steps: usize,
    /// Maximum retry attempts for transient failures.
    pub max_retries: usize,
    /// Whether to use SSE streaming.
    pub streaming: bool,
    /// Provider deadlines and resource bounds shared by all runs.
    pub(super) policy: crate::engine::ExecutionPolicy,
    /// Queue for user hints injected during active runs.
    /// Drained at the start of each ReAct loop iteration.
    pub(crate) pending_hints: PendingHints,
}

impl<C: LLMClient> EngineContext<C> {
    /// Read-only context handle for observers and UI components.
    pub fn memory(&self) -> &SharedMemory {
        &self.memory
    }

    /// Borrow the current session bindings for a serialized memory operation.
    pub(super) fn manager(&self) -> crate::memory::MemoryManager<'_> {
        crate::memory::MemoryManager {
            memory: &self.memory,
            id: &self.session_id,
            delivery: &self.delivery,
            hints: &self.pending_hints,
        }
    }

    /// Build from a restored session instead of accepting unrelated initial memory.
    pub fn from_session(
        llm: C,
        session: Session,
        tools: Arc<ToolRegistry>,
        model: impl Into<String>,
    ) -> EngineContextBuilder<C> {
        EngineContextBuilder {
            session: Some(session),
            tools: Some(tools),
            ..EngineContextBuilder::new(llm, model.into())
        }
    }

    /// Create a new [`EngineContextBuilder`] with the four **required**
    /// dependencies.
    ///
    /// All other fields use sensible defaults:
    ///
    /// | Field | Default |
    /// |-------|---------|
    /// | `hooks` | empty |
    /// | `max_steps` | `50` |
    /// | `max_retries` | `3` |
    /// | `streaming` | `true` |
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use agent_oxide::prelude::*;
    /// # async fn demo(client: DeepSeekClient) -> Result<(), Box<dyn std::error::Error>> {
    /// use agent_oxide::EngineContext;
    /// let memory = SharedMemory::default();
    /// let registry = std::sync::Arc::new(ToolRegistry::new());
    /// let context = EngineContext::builder(client, memory, registry, "deepseek-chat")
    ///     .max_steps(100)
    ///     .build()?;
    /// let agent = Agent::new(context);
    /// # Ok(())
    /// # }
    /// ```
    pub fn builder(
        llm: C,
        memory: SharedMemory,
        tools: Arc<ToolRegistry>,
        model: impl Into<String>,
    ) -> EngineContextBuilder<C> {
        EngineContextBuilder {
            memory: Some(memory),
            tools: Some(tools),
            ..EngineContextBuilder::new(llm, model.into())
        }
    }
}

// ── EngineContextBuilder ────────────────────────────────────────────────────

/// Fluent builder for [`EngineContext`].
///
/// Created via [`EngineContext::builder`].  Call [`build`](Self::build) to
/// produce the final [`EngineContext`].
pub struct EngineContextBuilder<C: LLMClient> {
    /// Provider used by the main loop.
    llm: C,
    /// Default model for the main conversation.
    model: String,
    /// Explicit history, mutually exclusive with a session.
    pub(super) memory: Option<SharedMemory>,
    /// A session supplies its own history, identifier and recorder.
    pub(super) session: Option<Session>,
    /// Shared registry, supplied at build time by the simple builder.
    pub(super) tools: Option<Arc<ToolRegistry>>,
    /// Ordered hooks with optional client overrides.
    hooks: Vec<HookRegistration>,
    /// Reply routing shared by tool contexts and the command handle.
    router: Arc<super::ResponseRouter>,
    /// Registrations awaiting recorder validation.
    delivery: EventDelivery,
    /// Maximum steps in one run.
    max_steps: usize,
    /// Maximum retries for one model call.
    max_retries: usize,
    /// Whether model responses are streamed.
    streaming: bool,
    /// Limits checked before claiming the context.
    policy: super::ExecutionPolicy,
    /// Queue for input received during a run.
    pending_hints: PendingHints,
    /// Optional application-owned stop signal.
    cancellation: Option<tokio::sync::watch::Receiver<bool>>,
}

impl<C: LLMClient> EngineContextBuilder<C> {
    /// Set common defaults without allocating placeholder memory or a registry.
    pub(super) fn new(llm: C, model: String) -> Self {
        Self {
            llm,
            model,
            memory: None,
            session: None,
            tools: None,
            hooks: Vec::new(),
            router: Arc::default(),
            delivery: EventDelivery::default(),
            max_steps: super::DEFAULT_MAX_STEPS,
            max_retries: super::DEFAULT_MAX_RETRIES,
            streaming: super::DEFAULT_STREAMING,
            policy: Default::default(),
            pending_hints: PendingHints::default(),
            cancellation: None,
        }
    }

    /// Register a single lifecycle hook.
    pub fn hook(mut self, hook: impl AgentHook + 'static) -> Self {
        self.hooks.push(HookRegistration::new(hook));
        self
    }

    /// Bind a dedicated provider to this hook only. Requests still choose their
    /// own model and contribute to the run's auxiliary usage in registration order.
    pub fn hook_with_client(
        mut self,
        hook: impl AgentHook + 'static,
        client: impl LLMClient + 'static,
    ) -> Self {
        self.hooks.push(HookRegistration::with_client(hook, client));
        self
    }

    /// Register multiple lifecycle hooks at once.
    pub fn hooks(mut self, hooks: impl IntoIterator<Item = Box<dyn AgentHook>>) -> Self {
        self.hooks
            .extend(hooks.into_iter().map(HookRegistration::from));
        self
    }

    /// Preserve overrides when forwarding registrations from another builder.
    pub(crate) fn registrations(mut self, hooks: Vec<HookRegistration>) -> Self {
        self.hooks.extend(hooks);
        self
    }

    /// Override the router shared by the agent handle and each tool context.
    /// Use a dedicated router for each agent so cancellation only releases its waiters.
    pub fn response_router(mut self, router: Arc<super::ResponseRouter>) -> Self {
        self.router = router;
        self
    }

    /// Override the default maximum loop iterations (default: `50`).
    pub fn max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }

    /// Override the default maximum retry attempts (default: `3`).
    pub fn max_retries(mut self, max_retries: usize) -> Self {
        self.max_retries = max_retries;
        self
    }

    /// Enable or disable SSE streaming (default: `true`).
    pub fn streaming(mut self, streaming: bool) -> Self {
        self.streaming = streaming;
        self
    }

    /// Set the main model's reasoning effort, or pass `None` for the provider
    /// default. Other limits stay intact. A later `execution_policy` replaces
    /// the whole policy, including this setting.
    pub fn reasoning_effort(mut self, effort: impl Into<Option<crate::ReasoningEffort>>) -> Self {
        self.policy.reasoning_effort = effort.into();
        self
    }

    /// Replace all model parameters and resource limits. Validation runs at build time.
    pub fn execution_policy(mut self, policy: crate::engine::ExecutionPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Provide a shared pending-hints queue for user messages injected
    /// during active agent runs (default: empty queue).
    ///
    /// Hints are drained into memory at the start of each ReAct loop
    /// iteration — after tool results from the previous step are
    /// committed, before building context for the next LLM call.
    pub fn pending_hints(mut self, pending_hints: PendingHints) -> Self {
        self.pending_hints = pending_hints;
        self
    }

    /// Stop model waits on true and drain dispatched tools before finishing.
    /// The caller resets the signal only after the previous run returns.
    pub fn cancellation(mut self, receiver: tokio::sync::watch::Receiver<bool>) -> Self {
        self.cancellation = Some(receiver);
        self
    }

    /// Subscribe a per-run counter using the same path as offline replay.
    pub fn metrics(self, metrics: Arc<crate::observability::RunMetrics>) -> Self {
        self.observer(metrics)
    }

    /// Add a short synchronous observer in registration order.
    pub fn observer(mut self, observer: Arc<dyn EventObserver>) -> Self {
        self.delivery.observers.push(observer);
        self
    }

    /// Install one reliable recorder. Duplicate registrations fail at build time.
    pub fn recorder(mut self, recorder: Arc<dyn EventRecorder>) -> Self {
        self.delivery.recorders.push(recorder);
        self
    }

    /// Validate configuration without starting workers or opening storage.
    ///
    /// # Errors
    /// Reject multiple recorders, poisoned memory and unpaired tool messages.
    pub fn build(mut self) -> Result<EngineContext<C>, AgentError> {
        self.policy.validate()?;
        // A session already owns a recorder. Validate before attaching its memory.
        let recorders = self.delivery.recorders.len() + usize::from(self.session.is_some());
        if recorders > 1 {
            return Err(AgentError::DuplicateRecorder);
        }
        let (session_id, memory) = if let Some(session) = self.session.as_mut() {
            let memory = crate::memory::MemoryManager::attach(session)?;
            self.delivery.recorders.push(session.recorder());
            (session.id(), memory)
        } else {
            let memory = self.memory.unwrap_or_default();
            let id = memory
                .with_read(|memory| {
                    // Detached histories must meet the same pairing contract as session seeds.
                    crate::memory::validate_pairs(memory.messages())
                        .map(|()| memory.context_id().clone())
                })
                .map_err(|_| AgentError::Memory("memory lock poisoned".into()))??;
            (id, memory)
        };

        // Sessions reserve their view at creation. Claim detached memory only
        // once the remaining configuration has passed validation.
        self.pending_hints.bind(
            None,
            session_id.clone(),
            self.policy.max_pending_prompts,
            || {
                if self.session.is_none() {
                    memory.claim()?;
                }
                Ok(())
            },
        )?;
        Ok(EngineContext {
            session_id,
            memory,
            llm: self.llm,
            model: self.model,
            session: self.session,
            tools: self.tools.unwrap_or_default(),
            hooks: self.hooks,
            router: self.router,
            delivery: self.delivery,
            max_steps: self.max_steps,
            max_retries: self.max_retries,
            streaming: self.streaming,
            policy: self.policy,
            pending_hints: self.pending_hints,
            cancellation: self.cancellation,
        })
    }
}
