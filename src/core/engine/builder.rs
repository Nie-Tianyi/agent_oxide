//! Builder for [`Agent`] — the primary entry point for most users.
//!
//! [`AgentBuilder`] provides a fluent API for assembling an [`Agent`] with
//! its LLM client, model, tools, memory, and hooks.  Compaction and other
//! policy concerns are handled by [`AgentHook`] implementations.
//!
//! # Quick start
//!
//! ```no_run
//! # use agent_oxide::prelude::*;
//! # async fn demo(client: DeepSeekClient) -> Result<(), Box<dyn std::error::Error>> {
//! let agent = Agent::builder(client, "deepseek-chat")
//!     .system_prompt("You are a helpful assistant.")
//!     .build()?;
//! let answer = agent.run("What is 2+2?").await?;
//! # Ok(())
//! # }
//! ```
//!
//! # Advanced usage (with compaction hooks)
//!
//! ```no_run
//! # use agent_oxide::prelude::*;
//! # async fn demo(client: DeepSeekClient) -> Result<(), Box<dyn std::error::Error>> {
//! use agent_oxide::compact::MicroCompactHook;
//! let compact = MicroCompactHook::new(3, ["read".to_owned()].into());
//! let agent = Agent::builder(client, "deepseek-chat")
//!     .hook(compact)
//!     .max_steps(100)
//!     .build()?;
//! # Ok(())
//! # }
//! ```

use crate::events::{EventObserver, EventRecorder};
use std::sync::Arc;

use crate::memory::SharedMemory;
use crate::provider::{LLMClient, Message, Role};
use crate::tools::{Tool, ToolRegistry};

use super::agent::Agent;
use super::context::EngineContextBuilder;
use super::hooks::AgentHook;

/// Fluent builder for [`Agent`].
///
/// Created via [`Agent::builder`].  All optional fields have sensible
/// defaults; call the builder methods to override them.
///
/// Call [`build`](Self::build) to produce the final [`Agent`].
///
/// # Defaults
///
/// | Field | Default |
/// |-------|---------|
/// | [`memory`](Self::memory) | Auto-created empty [`crate::Memory`] |
/// | [`tools`](Self::tool) | Empty registry |
/// | [`hooks`](Self::hook) | Empty vec |
/// | [`system_prompt`](Self::system_prompt) | No system messages |
/// | [`max_steps`](Self::max_steps) | `50` |
/// | [`max_retries`](Self::max_retries) | `3` |
/// | [`streaming`](Self::streaming) | `true` |
pub struct AgentBuilder<C: LLMClient> {
    /// Owns all engine settings and validates them before prompt insertion.
    inner: EngineContextBuilder<C>,
    /// Duplicate session registrations must fail even if the first session was dropped.
    duplicate_session: bool,
    /// Preserve registration order until the final registry is built.
    tools: Vec<Arc<dyn Tool>>,
    /// Separate system messages in registration order.
    system_prompts: Vec<Message>,
}

impl<C: LLMClient> AgentBuilder<C> {
    /// Internal constructor — use [`Agent::builder`](crate::Agent::builder) instead.
    pub(crate) fn new(llm: C, model: String) -> Self {
        Self {
            inner: EngineContextBuilder::new(llm, model),
            duplicate_session: false,
            tools: Vec::new(),
            system_prompts: Vec::new(),
        }
    }

    /// Provide a shared-memory instance.
    ///
    /// If not called, a fresh [`crate::Memory`] is created internally in
    /// [`build`](Self::build). Use this to seed history or retain a read
    /// handle. Only one live agent may claim the memory for writing.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use agent_oxide::prelude::*;
    /// # async fn demo(client: DeepSeekClient) -> Result<(), Box<dyn std::error::Error>> {
    /// let memory = SharedMemory::default();
    /// let agent = Agent::builder(client, "m").memory(memory.clone()).build()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn memory(mut self, memory: SharedMemory) -> Self {
        self.inner.memory = Some(memory);
        self
    }

    /// Register a single tool.
    ///
    /// The tool is wrapped in `Arc` automatically.  Tools are registered
    /// in insertion order; duplicate tool names are silently replaced
    /// (last wins).
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use agent_oxide::prelude::*;
    /// # async fn demo(client: DeepSeekClient, calculator: impl Tool + 'static) -> Result<(), Box<dyn std::error::Error>> {
    /// let agent = Agent::builder(client, "m").tool(calculator).build()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn tool(mut self, tool: impl Tool + 'static) -> Self {
        self.tools.push(Arc::new(tool));
        self
    }

    /// Register multiple pre-wrapped tools at once.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use agent_oxide::prelude::*;
    /// # async fn demo(client: DeepSeekClient, calculator: impl Tool + 'static) -> Result<(), Box<dyn std::error::Error>> {
    /// use std::sync::Arc;
    /// let tools: Vec<Arc<dyn Tool>> = vec![Arc::new(calculator)];
    /// let agent = Agent::builder(client, "m").tools(tools).build()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn tools(mut self, tools: impl IntoIterator<Item = Arc<dyn Tool>>) -> Self {
        self.tools.extend(tools);
        self
    }

    /// Register a single lifecycle hook.
    ///
    /// Hooks are called in registration order for each lifecycle event.
    /// See [`AgentHook`] for the available events.
    pub fn hook(mut self, hook: impl AgentHook + 'static) -> Self {
        self.inner = self.inner.hook(hook);
        self
    }

    /// Bind a dedicated provider to this hook only. Requests still choose their
    /// own model and contribute to the run's auxiliary usage in registration order.
    pub fn hook_with_client(
        mut self,
        hook: impl AgentHook + 'static,
        client: impl LLMClient + 'static,
    ) -> Self {
        self.inner = self.inner.hook_with_client(hook, client);
        self
    }

    /// Append one system message. Repeated calls preserve order and message boundaries.
    ///
    /// Appended to the initial context at construction. For a session, seed
    /// the prompt through [`crate::persistence::Session::create_with_messages`].
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use agent_oxide::prelude::*;
    /// # async fn demo(client: DeepSeekClient) -> Result<(), Box<dyn std::error::Error>> {
    /// let agent = Agent::builder(client, "m")
    ///     .system_prompt("Review the code.")
    ///     .system_prompt("Keep answers concise.")
    ///     .build()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompts.push(Message::new(Role::System, prompt));
        self
    }

    /// Override the router shared by the agent handle and each tool context.
    /// Use a dedicated router for each agent so cancellation only releases its waiters.
    pub fn response_router(mut self, router: Arc<super::ResponseRouter>) -> Self {
        self.inner = self.inner.response_router(router);
        self
    }

    /// Override the default maximum loop iterations (default: `50`).
    ///
    /// When the agent reaches this many ReAct loop steps it returns
    /// [`AgentError::MaxStepsReached`](crate::AgentError::MaxStepsReached).
    pub fn max_steps(mut self, max_steps: usize) -> Self {
        self.inner = self.inner.max_steps(max_steps);
        self
    }

    /// Override the default maximum retry attempts (default: `3`).
    ///
    /// Transient LLM provider failures are retried with exponential
    /// backoff up to this many times.
    pub fn max_retries(mut self, max_retries: usize) -> Self {
        self.inner = self.inner.max_retries(max_retries);
        self
    }

    /// Enable or disable SSE streaming (default: `true`).
    ///
    /// When enabled the agent uses `LLMClient::stream()` and emits
    /// [`crate::AgentEvent::Token`] and [`crate::AgentEvent::ToolCall`] events
    /// in real time via [`Agent::run_with_events`].  When disabled it uses
    /// `LLMClient::generate()` and emits a single [`crate::AgentEvent::Token`]
    /// with the full response.
    pub fn streaming(mut self, streaming: bool) -> Self {
        self.inner = self.inner.streaming(streaming);
        self
    }

    /// Set the main model's reasoning effort, or pass `None` for the provider
    /// default. Other limits stay intact. A later `execution_policy` replaces
    /// the whole policy, including this setting.
    pub fn reasoning_effort(mut self, effort: impl Into<Option<crate::ReasoningEffort>>) -> Self {
        self.inner = self.inner.reasoning_effort(effort);
        self
    }

    /// Replace all model parameters and resource limits. Validation runs at build time.
    pub fn execution_policy(mut self, policy: crate::engine::ExecutionPolicy) -> Self {
        self.inner = self.inner.execution_policy(policy);
        self
    }

    /// Attach a new or restored session. Seed prompts via Session::create_with_messages.
    /// Explicit memory, prompt, recorder or a second session will fail validation.
    pub fn session(mut self, session: crate::persistence::Session) -> Self {
        self.duplicate_session = self.inner.session.replace(session).is_some();
        self
    }

    /// Subscribe a per-run counter using the same path as offline replay.
    pub fn metrics(self, metrics: Arc<crate::observability::RunMetrics>) -> Self {
        self.observer(metrics)
    }

    /// Add a short synchronous observer in registration order.
    pub fn observer(mut self, observer: Arc<dyn EventObserver>) -> Self {
        self.inner = self.inner.observer(observer);
        self
    }

    /// Install one reliable recorder. Duplicate registrations fail at build time.
    pub fn recorder(mut self, recorder: Arc<dyn EventRecorder>) -> Self {
        self.inner = self.inner.recorder(recorder);
        self
    }

    /// Consume the builder and produce a fully-wired [`Agent`].
    ///
    /// # Errors
    /// Configuration and lock errors are reported before seeding the prompt.
    pub fn build(mut self) -> Result<Agent<C>, crate::AgentError> {
        if self.duplicate_session
            || (self.inner.session.is_some()
                && (self.inner.memory.is_some() || !self.system_prompts.is_empty()))
        {
            return Err(crate::AgentError::Session(
                crate::persistence::StoreError::Invalid("session already owns its initial context"),
            ));
        }
        let mut registry = ToolRegistry::new();
        for tool in self.tools {
            registry.register(tool);
        }
        self.inner.tools = Some(Arc::new(registry));
        let context = self.inner.build()?;
        if !self.system_prompts.is_empty() {
            context.manager().seed_prompts(self.system_prompts)?;
        }
        Ok(Agent::new(context))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::{CompletionRequest, CompletionResponse, ProviderError, StreamChunk};
    use futures_util::stream::BoxStream;

    // ── Mock LLM client ────────────────────────────────────────────────

    struct MockClient;

    impl LLMClient for MockClient {
        async fn generate(
            &self,
            req: CompletionRequest,
        ) -> Result<CompletionResponse, ProviderError> {
            let tools = req.tools.unwrap();
            assert_eq!(tools.len(), 1);
            assert_eq!(tools[0].function.name, "mock_tool");
            assert_eq!(
                tools[0].function.parameters,
                Some(serde_json::json!({"type":"object","properties":{}}))
            );
            Err(ProviderError::StreamingNotSupported)
        }

        async fn stream(
            &self,
            _req: CompletionRequest,
        ) -> Result<BoxStream<'static, Result<StreamChunk, ProviderError>>, ProviderError> {
            unreachable!("MockClient::stream should not be called in builder tests")
        }
    }

    // ── Mock tool ──────────────────────────────────────────────────────

    /// A minimal [`Tool`] for testing builder registration.
    struct MockTool {
        name: &'static str,
    }

    impl MockTool {
        const fn new(name: &'static str) -> Self {
            Self { name }
        }
    }

    impl Tool for MockTool {
        fn name(&self) -> &str {
            self.name
        }
        fn description(&self) -> &str {
            "A mock tool for testing"
        }
        fn parameter_schema(&self) -> serde_json::Value {
            serde_json::json!({"type": "object", "properties": {}})
        }
        fn execute_stream(
            &self,
            _args: &str,
            _ctx: &crate::ToolContext,
        ) -> Result<crate::tools::ProgressStream, crate::tools::ToolError> {
            Ok(crate::tools::ProgressStream::done("mock output".into()))
        }
    }

    // ── Tests ──────────────────────────────────────────────────────────

    #[test]
    fn minimal_builder_produces_valid_agent() {
        let agent = Agent::builder(MockClient, "test-model").build().unwrap();
        assert_eq!(agent.model(), "test-model");
        assert_eq!(agent.max_steps(), 50);
        assert!(agent.streaming());
        // Auto-created memory is empty.
        assert!(
            agent
                .memory()
                .read()
                .expect("memory lock poisoned")
                .is_empty()
        );
    }

    #[test]
    fn system_prompt_is_pushed_to_memory() {
        let agent = Agent::builder(MockClient, "m")
            .system_prompt("You are a test bot.")
            .build()
            .unwrap();
        let mem = agent.memory().read().expect("memory lock poisoned");
        assert_eq!(mem.len(), 1);
        assert_eq!(mem.messages()[0].role, Role::System);
        assert!(
            mem.messages()[0]
                .content
                .text_preview()
                .contains("test bot")
        );
    }

    #[tokio::test]
    async fn tools_and_hooks_reach_the_request() {
        struct Record(usize, Arc<std::sync::Mutex<Vec<usize>>>);
        impl AgentHook for Record {
            fn on_step_start(&self, _: &str, _: usize, _: usize) {
                self.1.lock().unwrap().push(self.0);
            }
        }
        let log = Arc::new(std::sync::Mutex::new(vec![]));
        let agent = Agent::builder(MockClient, "m")
            .streaming(false)
            .tool(MockTool::new("mock_tool"))
            .hook(Record(1, log.clone()))
            .hook(Record(2, log.clone()))
            .build()
            .unwrap();
        assert!(matches!(
            agent.run("go").await,
            Err(crate::engine::AgentError::Provider(
                ProviderError::StreamingNotSupported
            ))
        ));
        assert_eq!(*log.lock().unwrap(), [1, 2]);
    }

    #[test]
    fn custom_max_steps_and_streaming() {
        let agent = Agent::builder(MockClient, "m")
            .max_steps(10)
            .streaming(false)
            .build()
            .unwrap();
        assert_eq!(agent.max_steps(), 10);
        assert!(!agent.streaming());
    }

    #[test]
    fn explicit_memory_is_used_instead_of_auto_created() {
        let mem: SharedMemory = SharedMemory::default();
        mem.write()
            .expect("memory lock poisoned")
            .push(Message::new(Role::User, "hello"));

        let agent = Agent::builder(MockClient, "m")
            .memory(mem.clone())
            .build()
            .unwrap();

        assert_eq!(
            mem.with_read(|memory| memory.context_id().clone()).unwrap(),
            *agent.session_id()
        );
        assert_eq!(
            agent.memory().read().expect("memory lock poisoned").len(),
            1
        );
    }

    #[test]
    fn system_prompt_with_explicit_memory_appends_to_it() {
        let mem: SharedMemory = SharedMemory::default();
        mem.write()
            .unwrap()
            .push(Message::new(Role::User, "existing"));

        let agent = Agent::builder(MockClient, "m")
            .memory(mem.clone())
            .system_prompt("SYSTEM PROMPT")
            .build()
            .unwrap();

        let messages = agent.memory().read().expect("memory lock poisoned");
        assert_eq!(messages.len(), 2);
        assert_eq!(messages.messages()[0].role, Role::User);
        assert_eq!(messages.messages()[1].role, Role::System);
    }
}
