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
/// [`hooks()`](Self::hooks).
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
        let mut builder = Self::builder(llm, SharedMemory::default(), tools, model);
        builder.inner.session = Some(session);
        builder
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
    /// ```ignore
    /// let ctx = EngineContext::builder(client, memory, registry, "deepseek-v4")
    ///     .hook(my_hook)
    ///     .max_steps(100)
    ///     .build()?;
    /// let agent = Agent::new(ctx);
    /// ```
    pub fn builder(
        llm: C,
        memory: SharedMemory,
        tools: Arc<ToolRegistry>,
        model: impl Into<String>,
    ) -> EngineContextBuilder<C> {
        EngineContextBuilder {
            inner: EngineContext {
                session_id: SessionId::fresh(),
                session: None,
                cancellation: None,
                delivery: EventDelivery::default(),
                router: Arc::default(),
                llm,
                memory,
                tools,
                model: model.into(),
                hooks: Vec::new(),
                max_steps: crate::engine::DEFAULT_MAX_STEPS,
                max_retries: crate::engine::DEFAULT_MAX_RETRIES,
                streaming: crate::engine::DEFAULT_STREAMING,
                pending_hints: PendingHints::default(),
            },
        }
    }
}

// ── EngineContextBuilder ────────────────────────────────────────────────────

/// Fluent builder for [`EngineContext`].
///
/// Created via [`EngineContext::builder`].  Call [`build`](Self::build) to
/// produce the final [`EngineContext`].
pub struct EngineContextBuilder<C: LLMClient> {
    inner: EngineContext<C>,
}

impl<C: LLMClient> EngineContextBuilder<C> {
    /// Register a single lifecycle hook.
    pub fn hook(mut self, hook: impl AgentHook + 'static) -> Self {
        self.inner.hooks.push(HookRegistration::new(hook));
        self
    }

    /// Bind a dedicated provider to this hook only. Requests still choose their
    /// own model and contribute to the run's auxiliary usage in registration order.
    pub fn hook_with_client(
        mut self,
        hook: impl AgentHook + 'static,
        client: impl LLMClient + 'static,
    ) -> Self {
        self.inner
            .hooks
            .push(HookRegistration::with_client(hook, client));
        self
    }

    /// Register multiple lifecycle hooks at once.
    pub fn hooks(mut self, hooks: impl IntoIterator<Item = Box<dyn AgentHook>>) -> Self {
        self.inner
            .hooks
            .extend(hooks.into_iter().map(HookRegistration::from));
        self
    }

    /// Preserve overrides when forwarding registrations from another builder.
    pub(crate) fn registrations(mut self, hooks: Vec<HookRegistration>) -> Self {
        self.inner.hooks.extend(hooks);
        self
    }

    /// Override the router shared by the agent handle and each tool context.
    /// Use a dedicated router for each agent so cancellation only releases its waiters.
    pub fn response_router(mut self, router: Arc<super::ResponseRouter>) -> Self {
        self.inner.router = router;
        self
    }

    /// Override the default maximum loop iterations (default: `50`).
    pub fn max_steps(mut self, max_steps: usize) -> Self {
        self.inner.max_steps = max_steps;
        self
    }

    /// Override the default maximum retry attempts (default: `3`).
    pub fn max_retries(mut self, max_retries: usize) -> Self {
        self.inner.max_retries = max_retries;
        self
    }

    /// Enable or disable SSE streaming (default: `true`).
    pub fn streaming(mut self, streaming: bool) -> Self {
        self.inner.streaming = streaming;
        self
    }

    /// Provide a shared pending-hints queue for user messages injected
    /// during active agent runs (default: empty queue).
    ///
    /// Hints are drained into memory at the start of each ReAct loop
    /// iteration — after tool results from the previous step are
    /// committed, before building context for the next LLM call.
    pub fn pending_hints(mut self, pending_hints: PendingHints) -> Self {
        self.inner.pending_hints = pending_hints;
        self
    }

    /// Stop model waits on true and drain dispatched tools before finishing.
    /// The caller resets the signal only after the previous run returns.
    pub fn cancellation(mut self, receiver: tokio::sync::watch::Receiver<bool>) -> Self {
        self.inner.cancellation = Some(receiver);
        self
    }

    /// Subscribe a per-run counter using the same path as offline replay.
    pub fn metrics(self, metrics: Arc<crate::observability::RunMetrics>) -> Self {
        self.observer(metrics)
    }

    /// Add a short synchronous observer in registration order.
    pub fn observer(mut self, observer: Arc<dyn EventObserver>) -> Self {
        self.inner.delivery.observers.push(observer);
        self
    }

    /// Install one reliable recorder. Duplicate registrations fail at build time.
    pub fn recorder(mut self, recorder: Arc<dyn EventRecorder>) -> Self {
        self.inner.delivery.recorders.push(recorder);
        self
    }

    /// Transfer registrations collected by the simple builder.
    pub(super) fn delivery(mut self, delivery: EventDelivery) -> Self {
        self.inner.delivery = delivery;
        self
    }

    /// Validate configuration without starting workers or opening storage.
    ///
    /// # Errors
    /// Reject multiple recorders and previously poisoned shared memory.
    pub fn build(mut self) -> Result<EngineContext<C>, AgentError> {
        if let Some(session) = self.inner.session.as_mut() {
            if !self.inner.delivery.recorders.is_empty() {
                return Err(AgentError::DuplicateRecorder);
            }
            self.inner.session_id = session.id();
            self.inner.memory = crate::memory::MemoryManager::attach(session)?;
            self.inner.delivery.recorders.push(session.recorder());
        }
        if self.inner.delivery.recorders.len() > 1 {
            return Err(AgentError::DuplicateRecorder);
        }
        if self.inner.session.is_none() {
            self.inner.session_id = self
                .inner
                .memory
                .with_read(|memory| memory.context_id().clone())
                .map_err(|_| AgentError::Memory("memory lock poisoned".into()))?;
        }
        self.inner
            .pending_hints
            .bind(None, self.inner.session_id.clone(), || {
                // Sessions reserve their view at creation. For detached memory,
                // claim only after every other fallible validation has passed.
                if self.inner.session.is_none() {
                    self.inner.memory.claim()?;
                }
                Ok(())
            })?;
        Ok(self.inner)
    }
}
