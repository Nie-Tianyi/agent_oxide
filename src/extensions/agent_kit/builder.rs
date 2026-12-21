//! # Builder — assemble a `core::engine::Agent` from a user-defined agent struct
//!
//! The `#[derive(Agent)]` macro generates a `into_agent` / `into_agent_with`
//! method on the user's struct. This module provides the [`BuildConfig`]
//! those methods accept, plus a manual [`AgentAssembler`] for cases where
//! the derive macro is not used.

use std::sync::Arc;

use crate::engine::{Agent, AgentError, AgentHook, EngineContext, HookRegistration};
use crate::memory::{Memory, PendingHints, SharedMemory};
use crate::provider::{LLMClient, Message, Role};
use crate::tools::ToolRegistry;

/// Configuration for assembling an agent from an agent struct.
///
/// Mirrors the per-method configuration in NVIDIA OO Agents
/// (`max_iterations`, `max_steps`, ...) plus the Agent Oxide-specific knobs.
pub struct BuildConfig {
    /// Max ReAct loop iterations (default 50).
    pub max_steps: usize,
    /// Max retries for transient provider failures (default 3).
    pub max_retries: usize,
    /// Enable SSE streaming (default true).
    pub streaming: bool,
    /// Provider deadlines and resource bounds shared by all runs.
    pub policy: crate::engine::ExecutionPolicy,
    /// Shared memory override — auto-created (with the system prompt
    /// seeded) when `None`.
    pub memory: Option<SharedMemory>,
    /// A prepared session supplies its own system seed and restored context.
    pub session: Option<crate::persistence::Session>,
    /// Optional per-run counters shared with the caller.
    pub metrics: Option<Arc<crate::observability::RunMetrics>>,
    /// Extra lifecycle hooks appended after the derive-generated ones.
    pub extra_hooks: Vec<HookRegistration>,
    /// Queue for user hints injected during active runs.
    pub pending_hints: Option<PendingHints>,
}

impl std::fmt::Debug for BuildConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BuildConfig")
            .field("max_steps", &self.max_steps)
            .field("max_retries", &self.max_retries)
            .field("streaming", &self.streaming)
            .field("policy", &self.policy)
            .field("session", &self.session.is_some())
            .field("metrics", &self.metrics.is_some())
            .field("memory", &self.memory.is_some())
            .field("extra_hooks", &self.extra_hooks.len())
            .field("pending_hints", &self.pending_hints.is_some())
            .finish()
    }
}

impl Default for BuildConfig {
    fn default() -> Self {
        Self {
            max_steps: crate::engine::DEFAULT_MAX_STEPS,
            max_retries: crate::engine::DEFAULT_MAX_RETRIES,
            streaming: crate::engine::DEFAULT_STREAMING,
            policy: Default::default(),
            memory: None,
            session: None,
            metrics: None,
            extra_hooks: Vec::new(),
            pending_hints: None,
        }
    }
}

impl BuildConfig {
    /// Subscribe a run counter independently of policy hooks.
    pub fn metrics(mut self, metrics: Arc<crate::observability::RunMetrics>) -> Self {
        self.metrics = Some(metrics);
        self
    }

    /// Limit model steps per run, including tool turns.
    pub fn max_steps(mut self, n: usize) -> Self {
        self.max_steps = n;
        self
    }

    /// Limit additional attempts after a retryable model request failure.
    pub fn max_retries(mut self, n: usize) -> Self {
        self.max_retries = n;
        self
    }

    /// Choose streaming or a single response for each model request.
    pub fn streaming(mut self, on: bool) -> Self {
        self.streaming = on;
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

    /// Use existing memory. Combining this with a session fails at build time.
    pub fn memory(mut self, memory: SharedMemory) -> Self {
        self.memory = Some(memory);
        self
    }

    /// Attach a session seeded with the blueprint prompt at creation time.
    /// The derived prompt is never injected again on recovery.
    pub fn session(mut self, session: crate::persistence::Session) -> Self {
        self.session = Some(session);
        self
    }

    /// Append a lifecycle hook in notification order.
    pub fn hook(mut self, hook: impl AgentHook + 'static) -> Self {
        self.extra_hooks.push(HookRegistration::new(hook));
        self
    }

    /// Bind a dedicated provider to this hook only. Requests still choose their
    /// own model and contribute to the run's auxiliary usage in registration order.
    pub fn hook_with_client(
        mut self,
        hook: impl AgentHook + 'static,
        client: impl LLMClient + 'static,
    ) -> Self {
        self.extra_hooks
            .push(HookRegistration::with_client(hook, client));
        self
    }
}

/// Manual assembler — the runtime half of `#[derive(Agent)]`'s
/// `into_agent_with`, exposed for hand-written agents that don't use
/// the macro.
///
/// ```no_run
/// # use agent_oxide::prelude::*;
/// # async fn demo(client: DeepSeekClient) -> Result<(), Box<dyn std::error::Error>> {
/// use agent_oxide::{AgentAssembler, BuildConfig};
/// let agent = AgentAssembler::new(client, "deepseek-chat")
///     .system_prompt("You are a helpful assistant.")
///     .config(BuildConfig::default().max_steps(100))
///     .build()?;
/// # Ok(())
/// # }
/// ```
pub struct AgentAssembler<C: LLMClient> {
    client: C,
    model: String,
    system_prompt: Option<String>,
    tools: ToolRegistry,
    config: BuildConfig,
}

impl<C: LLMClient + 'static> AgentAssembler<C> {
    /// Begin with a provider, model, empty tool registry and default settings.
    pub fn new(client: C, model: impl Into<String>) -> Self {
        Self {
            client,
            model: model.into(),
            system_prompt: None,
            tools: ToolRegistry::new(),
            config: BuildConfig::default(),
        }
    }

    /// Replace the initial prompt used when creating fresh memory.
    pub fn system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    /// Register tools via a closure (called with the registry).
    pub fn tools<F: FnOnce(&mut ToolRegistry)>(mut self, f: F) -> Self {
        f(&mut self.tools);
        self
    }

    /// Replace the complete build configuration, including hooks.
    pub fn config(mut self, config: BuildConfig) -> Self {
        self.config = config;
        self
    }

    /// Assemble the agent or return the configuration or session ownership error.
    pub fn build(self) -> Result<Agent<C>, AgentError> {
        let context = if let Some(session) = self.config.session {
            if self.config.memory.is_some() {
                return Err(crate::persistence::StoreError::Invalid(
                    "session already owns its initial context",
                )
                .into());
            }
            EngineContext::from_session(self.client, session, Arc::new(self.tools), self.model)
        } else {
            let memory = self.config.memory.unwrap_or_else(|| {
                let mut mem = Memory::new();
                if let Some(prompt) = self.system_prompt {
                    mem.push(Message::new(Role::System, prompt));
                }
                mem.into()
            });

            EngineContext::builder(self.client, memory, Arc::new(self.tools), self.model)
        };
        let mut builder = context
            .registrations(self.config.extra_hooks)
            .max_steps(self.config.max_steps)
            .max_retries(self.config.max_retries)
            .streaming(self.config.streaming)
            .execution_policy(self.config.policy);
        if let Some(metrics) = self.config.metrics {
            builder = builder.metrics(metrics);
        }
        if let Some(hints) = self.config.pending_hints {
            builder = builder.pending_hints(hints);
        }
        Ok(Agent::new(builder.build()?))
    }
}
