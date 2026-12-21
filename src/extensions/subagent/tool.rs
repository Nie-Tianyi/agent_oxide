//! [`SubagentTool`] — a `Tool` that spawns a child [`Agent`] for complex sub-tasks.
//!
//! When the parent LLM calls the tool, this implementation creates a
//! fresh agent with its own memory and a filtered tool set, runs it to
//! completion, and streams progress events back to the parent via
//! [`ProgressStream`].

use std::sync::Arc;

use crate::engine::{Agent, EngineContext};
use crate::memory::{Memory, SharedMemory};
use crate::observability::RunMetrics;
use crate::provider::{LLMClient, Message, Role};
use crate::tools::{
    Progress, ProgressStream, Tool, ToolContext, ToolError, ToolRegistry, generate_schema,
};
use schemars::JsonSchema;
use serde::Deserialize;
use tokio::sync::mpsc;

use super::config::SubagentConfig;
use super::def::SubagentDef;
use super::filter::filter_tools;

/// Default timeout in seconds when `SubagentConfig::timeout_secs` is `None`.
const DEFAULT_SUBAGENT_TIMEOUT_SECS: u64 = 300;
/// Maximum chars of tool arguments to show in progress messages before truncating.
const TRUNCATE_ARGS_CHARS: usize = 120;
/// Maximum chars of tool output to show in summary before truncating.
const OUTPUT_SUMMARY_CHARS: usize = 160;

// ── SubagentTool ──────────────────────────────────────────────────────────────

/// A tool that spawns a fresh sub-agent to complete a complex sub-task.
///
/// Generic over `C` — any LLM client that is cloneable.  Each invocation
/// clones the client and runs a new [`Agent`].
///
/// This is the [`Tool`] impl the `#[tool(...)]` macro would generate; it is
/// written by hand because the macro's generated code references
/// `agent_oxide::` paths that cannot resolve inside the crate itself.
pub struct SubagentTool<C: LLMClient + Clone + 'static> {
    llm: C,
    config: SubagentConfig,
    subagent_tools: Arc<ToolRegistry>,
    parent_memory: SharedMemory,
    /// Limits apply independently to each child invocation.
    policy: crate::ExecutionPolicy,
    /// Construct fresh policy hooks for each independent child invocation.
    child_hooks: Arc<dyn Fn() -> Vec<Box<dyn crate::AgentHook>> + Send + Sync>,
    /// Tool name — the definition name the parent LLM calls.
    tool_name: String,
    /// Tool description — the routing signal the parent LLM sees when
    /// deciding which subagent to delegate to.
    tool_description: String,
}

impl<C: LLMClient + Clone + 'static> Tool for SubagentTool<C> {
    fn name(&self) -> &str {
        &self.tool_name
    }

    fn description(&self) -> &str {
        &self.tool_description
    }

    fn parameter_schema(&self) -> serde_json::Value {
        static SCHEMA: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
        SCHEMA.get_or_init(generate_schema::<TaskArgs>).clone()
    }

    fn execute_stream(
        &self,
        raw_args: &str,
        ctx: &ToolContext,
    ) -> Result<ProgressStream, ToolError> {
        let args: TaskArgs = serde_json::from_str(raw_args)
            .map_err(|e| ToolError::InvalidArgs(format!("invalid args: {e}")))?;
        SubagentTool::execute_stream(self, args, ctx)
    }
}

impl<C: LLMClient + Clone + 'static> SubagentTool<C> {
    /// Create a new subagent tool from a [`SubagentDef`].
    ///
    /// The tool's name and description come from the definition (the
    /// description is the routing signal the parent LLM sees); the run
    /// configuration is resolved from the def's fields with `parent_model`
    /// as the model fallback; the child's tool set is the definition's
    /// `tools` allowlist filtered against `parent_registry`.
    ///
    /// * `llm` — A cloneable LLM client.  Each sub-agent invocation creates
    ///   a fresh clone so concurrent sub-agents are independent.
    /// * `def` — The subagent definition (parsed from a Markdown file, or
    ///   built programmatically).
    /// * `parent_registry` — The parent's tool set **without any subagent
    ///   tools** (recursion is prevented by construction).
    /// * `parent_memory` — Reference to the parent agent's conversation
    ///   memory.  Used only for reading optional context inheritance;
    ///   the sub-agent's own memory is always isolated.
    /// * `parent_model` — Fallback model for definitions that don't set one
    ///   (use the same string given to `Agent::builder`).
    pub fn new(
        llm: C,
        def: SubagentDef,
        parent_registry: &ToolRegistry,
        parent_memory: SharedMemory,
        parent_model: &str,
    ) -> Self {
        let tool_name = def.name.clone();
        let tool_description = def.description.clone();
        // Borrow the def first, then consume it into the config.
        let subagent_tools = def_tool_registry(parent_registry, &def.tools);
        let config = def.into_config(parent_model);
        Self {
            llm,
            config,
            subagent_tools,
            parent_memory,
            child_hooks: Arc::new(Vec::new),
            policy: Default::default(),
            tool_name,
            tool_description,
        }
    }

    /// Set independent child limits. Invalid limits fail child assembly before dispatch.
    pub fn with_execution_policy(mut self, policy: crate::ExecutionPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Install a factory for child approval, quota and audit hooks. Parent
    /// hooks are not copied. Only allow tools safe under the chosen policy.
    /// Interactive approval requests return Disconnected in a child.
    pub fn with_child_hooks(
        mut self,
        factory: impl Fn() -> Vec<Box<dyn crate::AgentHook>> + Send + Sync + 'static,
    ) -> Self {
        self.child_hooks = Arc::new(factory);
        self
    }
}

/// Child tool registry for a definition: the def's `tools` allowlist
/// filtered against the parent registry.
///
/// Names not present in the parent registry (including other subagent
/// definitions — the parent registry must not contain subagent tools) are
/// dropped, so recursion is prevented by construction.
fn def_tool_registry(parent_registry: &ToolRegistry, tools: &[String]) -> Arc<ToolRegistry> {
    let names: Vec<&str> = tools.iter().map(String::as_str).collect();
    Arc::new(filter_tools(parent_registry, &names))
}

// ── TaskArgs ─────────────────────────────────────────────────────────────────

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct TaskArgs {
    /// High-level description for progress reporting.
    description: String,
    /// The full prompt passed to the sub-agent.
    prompt: String,
}

// ── execute_stream (called by the manual Tool impl above) ─────────────────────

impl<C: LLMClient + Clone + 'static> SubagentTool<C> {
    fn execute_stream(
        &self,
        args: TaskArgs,
        _ctx: &ToolContext,
    ) -> Result<ProgressStream, ToolError> {
        // Channel: the spawned task sends Progress events here, and the
        // wrapping stream yields them to the parent agent's tool loop.
        let (progress_tx, progress_rx) = mpsc::unbounded_channel::<Progress>();

        // Clone everything the async task needs.
        let llm = self.llm.clone();
        let config = self.config.clone();
        let subagent_tools = Arc::clone(&self.subagent_tools);
        let parent_memory = self.parent_memory.clone();
        let child_metrics = Arc::new(RunMetrics::new());
        let run = SubagentRun {
            child_metrics: child_metrics.clone(),
            hooks: (self.child_hooks)(),
            policy: self.policy,
            description: args.description,
            prompt: args.prompt,
            progress_tx,
        };

        // Spawn the sub-agent on the current tokio runtime.
        // `execute_stream` is called from within the async agent loop,
        // so `tokio::spawn` always has an active runtime context.
        tokio::spawn(async move {
            run_subagent(llm, config, subagent_tools, parent_memory, run).await;
        });

        // Return a ProgressStream backed by the channel receiver.
        let stream = futures_util::stream::unfold(progress_rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        });
        Ok(ProgressStream::new(Box::pin(stream))
            .with_child(move || child_metrics.snapshot().child()))
    }
}

// ── Async runner ─────────────────────────────────────────────────────────────

/// Inputs and per-run state for one invocation of a subagent.
struct SubagentRun {
    /// Limits used to build this isolated child.
    policy: crate::ExecutionPolicy,
    /// Per-invocation policy hooks registered before the first request.
    hooks: Vec<Box<dyn crate::AgentHook>>,
    /// Isolated counters remain readable after cancellation.
    child_metrics: Arc<RunMetrics>,
    /// User-visible task label.
    description: String,
    /// The task sent to the child as user input.
    prompt: String,
    /// Reports activity and one terminal result to the parent tool.
    progress_tx: mpsc::UnboundedSender<Progress>,
}

/// Run a child with separate hooks, router and metrics. Forward progress,
/// disconnect unsupported approvals and abort the child on its own timeout.
async fn run_subagent<C: LLMClient + 'static>(
    llm: C,
    config: SubagentConfig,
    subagent_tools: Arc<ToolRegistry>,
    parent_memory: SharedMemory,
    run: SubagentRun,
) {
    let SubagentRun {
        policy,
        child_metrics,
        hooks,
        description,
        prompt,
        progress_tx,
    } = run;

    // 1. Build fresh, isolated memory (user prompt is pushed automatically
    //    by `run_with_events` when the agent loop starts).
    let memory = build_subagent_memory(&config, &parent_memory);

    // Child events never enter the parent context. Return only a bounded summary.
    let router = Arc::new(crate::ResponseRouter::new());
    let ctx = EngineContext::builder(llm, memory, subagent_tools, &config.model)
        .response_router(router.clone())
        .hooks(hooks)
        .execution_policy(policy)
        .max_steps(config.max_steps)
        .max_retries(config.max_retries)
        .streaming(config.streaming)
        .metrics(child_metrics.clone())
        .build();
    // A failed assembly produces a terminal tool result without spawning a task.
    let agent = match ctx {
        Ok(context) => Agent::new(context),
        Err(error) => {
            if progress_tx
                .send(Progress::Failed(format!("Sub-agent error: {error}")))
                .is_err()
            {
                tracing::debug!("sub-agent progress receiver disconnected");
            }
            return;
        }
    };

    // 3. Channel for sub-agent events.
    let (sub_tx, mut sub_rx) = mpsc::unbounded_channel();

    // 4. Notify the parent: task started.
    let _ = progress_tx.send(progress_line("Task", &description, ""));

    // 5. Spawn the agent loop in its own task.
    let agent_handle = tokio::spawn(async move { agent.run_with_events(&prompt, sub_tx).await });

    // 6. Drive event forwarding, racing against timeout.
    let timeout = config
        .timeout_secs
        .map(std::time::Duration::from_secs)
        .unwrap_or_else(|| std::time::Duration::from_secs(DEFAULT_SUBAGENT_TIMEOUT_SECS));
    let deadline = tokio::time::Instant::now() + timeout;

    let result = loop {
        tokio::select! {
            event = sub_rx.recv() => {
                match event {
                    Some(evt) => forward_event_to_progress(evt, &progress_tx, &router),
                    None => {
                        // Channel closed — agent task finished or panicked.
                        break agent_handle.await;
                    }
                }
            }
            _ = tokio::time::sleep_until(deadline) => {
                tracing::warn!(
                    timeout_secs = timeout.as_secs(),
                    tool_calls = child_metrics.snapshot().tool_calls,
                    "sub-agent timed out, aborting",
                );
                agent_handle.abort();
                let _ = agent_handle.await;

                let _ = progress_tx.send(Progress::Failed(format!(
                    "Sub-agent timed out after {:.0}s",
                    timeout.as_secs_f64()
                )));
                return;
            }
        }
    };

    // The child has stopped updating metrics before the parent sees the terminal event.
    match result {
        Ok(Ok(answer)) => {
            let _ = progress_tx.send(Progress::Done(answer));
        }
        Ok(Err(e)) => {
            let _ = progress_tx.send(Progress::Failed(format!("Sub-agent error: {e}")));
        }
        Err(join_err) => {
            // The agent task panicked.
            let msg = if join_err.is_panic() {
                "Sub-agent panicked"
            } else {
                "Sub-agent task was cancelled"
            };
            tracing::error!("{msg}");
            let _ = progress_tx.send(Progress::Failed(msg.into()));
        }
    }
}

// ── Memory builder ───────────────────────────────────────────────────────────

/// Copy the largest complete suffix within the configured limit. A poisoned
/// parent is reported through tracing and yields only the child system prompt.
fn build_subagent_memory(config: &SubagentConfig, parent_memory: &SharedMemory) -> SharedMemory {
    let mut memory = Memory::new();

    // System prompt.
    memory.push(Message::new(Role::System, &config.system_prompt));

    // Optional context inheritance — copy the last N non-System messages
    // from the parent's conversation.
    if let Some(n) = config.inherit_context_messages
        && n > 0
    {
        // Walk backwards to find the requested suffix, copying only inherited bodies.
        match parent_memory.with_read(|parent| {
            let messages = parent.messages();
            let start = messages
                .iter()
                .enumerate()
                .rev()
                .filter(|(_, message)| message.role != Role::System)
                .nth(n - 1)
                .map_or(0, |(index, _)| index);
            // A cut inside a group loses its assistant. Drop its remaining
            // results rather than exposing older history beyond the limit.
            messages[start..]
                .iter()
                .filter(|message| message.role != Role::System)
                .skip_while(|message| message.role == Role::Tool)
                .cloned()
                .collect::<Vec<_>>()
        }) {
            Ok(recent) => {
                for message in recent {
                    memory.push(message);
                }
            }
            Err(error) => tracing::warn!(%error, "subagent starts without inherited context"),
        }
    }

    memory.into()
}

// ── Event forwarding ─────────────────────────────────────────────────────────

/// Align short status labels and leave indentation to the parent display.
fn progress_line(status: &str, subject: &str, detail: &str) -> Progress {
    let mut line = format!("{status:<8}  {subject}");
    if !detail.is_empty() {
        line.push_str("  ");
        line.push_str(detail);
    }
    Progress::InProgress(line)
}

/// Forward tool activity while the parent is listening. The caller sends
/// the final answer separately, so tokens and terminal events stay local.
fn forward_event_to_progress(
    event: crate::engine::AgentEvent,
    tx: &mpsc::UnboundedSender<Progress>,
    router: &crate::ResponseRouter,
) {
    use crate::engine::AgentEvent;

    let progress = match event {
        AgentEvent::ToolCallStart { name, .. } => progress_line("Starting", &name, ""),
        AgentEvent::ToolCall {
            name, arguments, ..
        } => {
            let args_summary = if arguments.len() > TRUNCATE_ARGS_CHARS {
                let boundary = crate::util::floor_char_boundary(&arguments, TRUNCATE_ARGS_CHARS);
                format!("{}…", &arguments[..boundary])
            } else {
                arguments
            };
            progress_line("Running", &name, &args_summary)
        }
        AgentEvent::ToolProgress { name, message, .. } => {
            progress_line("Progress", &name, &message)
        }
        AgentEvent::ToolSuccessful { name, output, .. } => {
            progress_line("Done", &name, &summarize_output(&output))
        }
        AgentEvent::ToolFailure { name, error, .. } => progress_line("Failed", &name, &error),
        AgentEvent::ToolRejected { name, reason, .. } => progress_line("Rejected", &name, &reason),
        AgentEvent::Token(_)
        | AgentEvent::ReasoningToken(_)
        | AgentEvent::RunCompleted { .. }
        | AgentEvent::RunFailed { .. }
        | AgentEvent::Cancelled
        | AgentEvent::Done
        | AgentEvent::RunStarted { .. } => return,
        AgentEvent::InterventionRequired(request) => {
            // Progress has no reply channel. Disconnect the waiting tool now
            // instead of leaving it blocked until the entire child times out.
            router.unregister(&request.request_id);
            return;
        }
    };
    let _ = tx.send(progress);
}

/// Produce a one-line summary of a tool result for progress display.
fn summarize_output(output: &str) -> String {
    let first_line = output.lines().next().unwrap_or("");
    let trimmed = first_line.trim();
    if trimmed.len() > OUTPUT_SUMMARY_CHARS {
        let boundary = crate::util::floor_char_boundary(trimmed, OUTPUT_SUMMARY_CHARS);
        format!("{}…", &trimmed[..boundary])
    } else if trimmed.is_empty() {
        "(empty output)".into()
    } else {
        trimmed.to_string()
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// The tool name starts in the same column with and without details.
    #[test]
    fn progress_aligns_statuses_without_trailing_spaces() {
        for (status, detail, expected) in [
            ("Starting", "", "Starting  read"),
            ("Running", "file.txt", "Running   read  file.txt"),
            ("Done", "内容", "Done      read  内容"),
            ("Failed", "missing", "Failed    read  missing"),
            ("Rejected", "denied", "Rejected  read  denied"),
        ] {
            assert!(
                matches!(progress_line(status, "read", detail), Progress::InProgress(line) if line == expected)
            );
        }
    }

    #[test]
    fn summarize_truncates_long_output() {
        let long = "a".repeat(200);
        let s = summarize_output(&long);
        assert!(s.ends_with('…'));
        assert!(s.len() <= OUTPUT_SUMMARY_CHARS + "…".len());
    }

    #[test]
    fn summarize_truncates_cjk_boundary() {
        // Chinese characters are 3 bytes each in UTF-8.
        // 160 bytes could land mid-character; must not panic.
        let cjk = "将".repeat(100); // 300 bytes, well over 160
        let s = summarize_output(&cjk);
        assert!(s.ends_with('…'));
        // Should be on a valid char boundary — no panic is the real test.
        assert!(s.len() <= OUTPUT_SUMMARY_CHARS + "…".len());
    }

    #[test]
    fn summarize_handles_empty() {
        assert_eq!(summarize_output(""), "(empty output)");
        assert_eq!(summarize_output("\nline2"), "(empty output)"); // first line is empty
    }

    #[test]
    fn summarize_preserves_short() {
        assert_eq!(summarize_output("hello world"), "hello world");
    }

    #[test]
    fn task_args_deserialize_valid() {
        let json = r#"{"description": "test", "prompt": "do something"}"#;
        let args: TaskArgs = serde_json::from_str(json).unwrap();
        assert_eq!(args.description, "test");
        assert_eq!(args.prompt, "do something");
    }

    #[test]
    fn task_args_reject_unknown_fields() {
        let json = r#"{"description": "t", "prompt": "p", "extra": 1}"#;
        let err = serde_json::from_str::<TaskArgs>(json).unwrap_err();
        assert!(err.to_string().contains("extra"));
    }

    // ── Dynamic definitions ────────────────────────────────────────────────────

    use crate::extensions::subagent::def::SubagentDef;

    use crate::provider::{CompletionRequest, CompletionResponse, ProviderError, StreamChunk};
    use futures_util::stream::BoxStream;

    /// Mock LLM client — never called by these tests.
    #[derive(Clone)]
    struct MockClient;

    impl LLMClient for MockClient {
        async fn generate(
            &self,
            _req: CompletionRequest,
        ) -> Result<CompletionResponse, ProviderError> {
            unreachable!("generate must not be called in tool tests")
        }

        async fn stream(
            &self,
            _req: CompletionRequest,
        ) -> Result<BoxStream<'static, Result<StreamChunk, ProviderError>>, ProviderError> {
            unreachable!("stream must not be called in tool tests")
        }
    }

    struct MockTool {
        name: &'static str,
    }

    impl Tool for MockTool {
        fn name(&self) -> &str {
            self.name
        }
        fn description(&self) -> &str {
            "mock"
        }
        fn parameter_schema(&self) -> serde_json::Value {
            serde_json::json!({})
        }
        fn execute_stream(
            &self,
            _args: &str,
            _ctx: &ToolContext,
        ) -> Result<ProgressStream, ToolError> {
            Ok(ProgressStream::done("ok".into()))
        }
    }

    /// Every possible cut through two tool results must preserve the hard cap.
    #[test]
    fn inherited_history_never_starts_with_orphan_results() -> Result<(), Box<dyn std::error::Error>>
    {
        let calls = serde_json::from_value(serde_json::json!([
            {"id":"a","function":{"name":"one","arguments":"{}"}},
            {"id":"b","function":{"name":"two","arguments":"{}"}}
        ]))?;
        let parent: SharedMemory = Memory::from(vec![
            Message::assistant_with_tools("", calls),
            Message::tool_result("a", "one"),
            Message::tool_result("b", "two"),
            Message::new(Role::User, "tail"),
        ])
        .into();
        for (limit, retained) in [0, 1, 1, 1, 4].into_iter().enumerate() {
            let config = SubagentConfig {
                inherit_context_messages: Some(limit),
                ..Default::default()
            };
            let child = build_subagent_memory(&config, &parent).read()?;
            assert_eq!(child.len(), retained + 1);
            crate::memory::validate_pairs(child.messages())?;
        }
        Ok(())
    }

    /// A child approval without a return path must fail before its deadline.
    #[tokio::test(start_paused = true)]
    async fn unsupported_intervention_disconnects_without_waiting()
    -> Result<(), Box<dyn std::error::Error>> {
        let router = Arc::new(crate::ResponseRouter::new());
        let (events, mut incoming) = mpsc::unbounded_channel();
        let (progress, _receiver) = mpsc::unbounded_channel();
        let context = ToolContext::new(router.clone(), Some(events));
        let started = tokio::time::Instant::now();
        let (reply, forwarded) = tokio::join!(
            context.request_intervention(
                "approve".into(),
                String::new(),
                vec![],
                std::time::Duration::from_secs(60)
            ),
            async {
                let event = incoming.recv().await.ok_or("missing request")?;
                forward_event_to_progress(event, &progress, &router);
                Ok::<_, &'static str>(())
            }
        );
        forwarded?;
        assert!(matches!(
            reply,
            Err(crate::engine::intervention::InterventionError::Disconnected)
        ));
        assert_eq!(started.elapsed(), std::time::Duration::ZERO);
        Ok(())
    }

    fn parent_memory() -> SharedMemory {
        crate::SharedMemory::default()
    }

    fn parent_registry(names: &[&'static str]) -> ToolRegistry {
        let mut r = ToolRegistry::new();
        for name in names {
            r.register(Arc::new(MockTool { name }));
        }
        r
    }

    fn sample_def(name: &str, description: &str, tools: &[&str]) -> SubagentDef {
        SubagentDef {
            name: name.into(),
            description: description.into(),
            model: None,
            tools: tools.iter().map(|s| s.to_string()).collect(),
            max_steps: None,
            max_retries: None,
            streaming: None,
            timeout_secs: None,
            inherit_context_messages: None,
            system_prompt: format!("You are {name}."),
        }
    }

    #[test]
    fn new_sets_name_and_description_from_def() {
        let registry = parent_registry(&["read", "grep"]);
        let tool = SubagentTool::new(
            MockClient,
            sample_def("code-reviewer", "Review code for bugs.", &["read"]),
            &registry,
            parent_memory(),
            "parent-model",
        );
        assert_eq!(tool.name(), "code-reviewer");
        assert_eq!(tool.description(), "Review code for bugs.");
    }

    /// Follow a recovered description through discovery and request serialization.
    #[test]
    fn recovered_description_reaches_parent_request() -> Result<(), Box<dyn std::error::Error>> {
        let root = tempfile::tempdir()?;
        let description = "Review a diff: check #[async_trait] and the caller's tools.";
        let markdown =
            format!("---\nname: reviewer\ndescription: {description}\ntools: [read]\n---\nReview.");
        let path = root.path().join("reviewer.md");
        std::fs::write(&path, &markdown)?;
        let registry = crate::subagent::SubagentRegistry::discover(&[root.path().to_owned()]);
        let definition = registry.by_name("reviewer").ok_or("reviewer missing")?;
        assert_eq!(definition.tools, ["read"]);
        let tool = SubagentTool::new(
            MockClient,
            definition.clone(),
            &parent_registry(&["read"]),
            parent_memory(),
            "parent-model",
        );
        let request = serde_json::to_value(tool.to_def())?;
        assert_eq!(request["function"]["description"], description);
        assert_eq!(std::fs::read_to_string(path)?, markdown);
        Ok(())
    }

    #[test]
    fn new_parameter_schema_has_task_args() {
        let registry = parent_registry(&["read"]);
        let tool = SubagentTool::new(
            MockClient,
            sample_def("code-reviewer", "Desc.", &["read"]),
            &registry,
            parent_memory(),
            "parent-model",
        );
        let schema = tool.parameter_schema();
        let properties = schema.get("properties").unwrap();
        assert!(properties.get("description").is_some());
        assert!(properties.get("prompt").is_some());
    }

    #[test]
    fn def_tool_registry_filters_to_existing_parent_tools() {
        let parent = parent_registry(&["read", "grep"]);
        let child = def_tool_registry(&parent, &["read".into(), "missing".into()]);
        assert_eq!(child.len(), 1);
        assert!(child.has("read"));
    }

    #[test]
    fn def_tool_registry_drops_referenced_subagent_names() {
        // A def referencing another def's name: the name is not in the
        // parent registry (which must not contain subagent tools), so it
        // is dropped — recursion is prevented by construction.
        let parent = parent_registry(&["read"]);
        let child = def_tool_registry(&parent, &["other-subagent".into(), "read".into()]);
        assert_eq!(child.len(), 1);
        assert!(child.has("read"));
        assert!(!child.has("other-subagent"));
    }

    #[test]
    fn def_tool_registry_empty_allowlist_yields_empty_registry() {
        let parent = parent_registry(&["read", "grep"]);
        let child = def_tool_registry(&parent, &[]);
        assert!(child.is_empty());
    }

    /// The parent calls an actual SubagentTool. Each model response costs
    /// three tokens. Only the parent messages belong in the restored context.
    #[tokio::test]
    async fn child_cost_is_counted_once_on_parent_replay() -> Result<(), Box<dyn std::error::Error>>
    {
        use crate::{
            events::EventKind,
            observability::RunSnapshot,
            persistence::{Session, load_trajectory},
        };
        use serde_json::json;

        /// Select the scripted response by model and current context.
        #[derive(Clone)]
        struct Delegation;
        impl LLMClient for Delegation {
            async fn generate(
                &self,
                _: CompletionRequest,
            ) -> Result<CompletionResponse, ProviderError> {
                unreachable!()
            }
            async fn stream(
                &self,
                request: CompletionRequest,
            ) -> Result<BoxStream<'static, Result<StreamChunk, ProviderError>>, ProviderError>
            {
                // Child policy must not leak into the parent's next step.
                let expected = if request.model == "parent" {
                    crate::ReasoningEffort::Max
                } else {
                    crate::ReasoningEffort::Low
                };
                assert_eq!(request.reasoning_effort, Some(expected));
                let (delta, reason) = if request.model == "parent" && request.messages.len() == 1 {
                    (
                        json!({"tool_calls":[{"index":0,"id":"parent-call","type":"function","function":{"name":"research","arguments":json!({"description":"task","prompt":"private input"}).to_string()}}]}),
                        "tool_calls",
                    )
                } else {
                    (json!({"content":"done"}), "stop")
                };
                let chunk = serde_json::from_value(json!({
                    "id":"1","model":"m","object":"c","created":1,
                    "choices":[{"index":0,"delta":delta,"finish_reason":reason}],
                    "usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}
                }))
                .map_err(|error| ProviderError::Parse(error.to_string()))?;
                Ok(Box::pin(futures_util::stream::iter([Ok(chunk)])))
            }
        }
        let directory = tempfile::tempdir()?;
        let store = Arc::new(crate::jsonl::JsonlStore::new(directory.path()));
        let session = Session::create(store.clone()).await?;
        let id = session.id();
        let mut definition = sample_def("research", "task", &[]);
        definition.streaming = Some(true);
        let tool = SubagentTool::new(
            Delegation,
            definition,
            &ToolRegistry::new(),
            session.shared_memory(),
            "child",
        )
        .with_execution_policy(crate::ExecutionPolicy {
            reasoning_effort: Some(crate::ReasoningEffort::Low),
            ..Default::default()
        });
        let metrics = Arc::new(RunMetrics::new());
        let agent = Agent::builder(Delegation, "parent")
            .session(session)
            .tool(tool)
            .streaming(true)
            .metrics(metrics.clone())
            .build()?;
        agent.run("go").await?;
        agent.close().await?;
        let history = load_trajectory(store.as_ref(), id).await?;
        let snapshot = metrics.snapshot();
        assert_eq!(
            (
                snapshot.direct.total,
                snapshot.children.total,
                snapshot.totals().total
            ),
            (6, 3, 9)
        );
        assert_eq!(
            (snapshot.steps, snapshot.child_runs, snapshot.child_errors),
            (2, 1, 0)
        );
        assert_eq!(
            snapshot,
            RunSnapshot::from_events(history.events().map(|(_, event)| event))
        );
        assert!(history.events().any(|(_,event)|matches!(&event.kind,EventKind::ToolResult{execution,message,..}
            if execution.child.as_ref().is_some_and(|child|child.run_id!=event.run_id) && message.body.tool_call_id.as_deref()==Some("parent-call"))));
        assert!(
            !history
                .restore_memory()?
                .messages()
                .iter()
                .any(|message| message.content == "private input")
        );
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn child_metrics_cover_retries_failures_and_timeout() {
        use serde_json::json;
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct Script(&'static str, AtomicUsize);
        impl LLMClient for Script {
            async fn generate(
                &self,
                _: CompletionRequest,
            ) -> Result<CompletionResponse, ProviderError> {
                unreachable!()
            }
            async fn stream(
                &self,
                request: CompletionRequest,
            ) -> Result<BoxStream<'static, Result<StreamChunk, ProviderError>>, ProviderError>
            {
                assert_eq!(request.reasoning_effort, None);
                let n = self.1.fetch_add(1, Ordering::Relaxed);
                if n == 0 {
                    return Err(ProviderError::http_message("retry"));
                }
                let (delta, reason) = if n == 1 {
                    (
                        json!({"tool_calls":[
                        {"index":0,"id":"a","type":"function","function":{"name":"read","arguments":"{}"}},
                        {"index":1,"id":"b","type":"function","function":{"name":"absent","arguments":"{}"}}
                        ]}),
                        "tool_calls",
                    )
                } else {
                    match self.0 {
                        "timeout" => return Ok(Box::pin(futures_util::stream::pending())),
                        "failure" => return Err(ProviderError::Parse("bad".into())),
                        "interrupted" => {
                            return Ok(Box::pin(futures_util::stream::iter([Err(
                                ProviderError::http_message("lost"),
                            )])));
                        }
                        _ => (json!({"content":"done"}), "stop"),
                    }
                };
                let chunk = serde_json::from_value(json!({
                    "id":"1", "model":"m", "object":"c", "created":1,
                    "choices":[{"index":0,"delta":delta,"finish_reason":reason}],
                    "usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}
                }))
                .unwrap();
                Ok(Box::pin(futures_util::stream::iter([Ok(chunk)])))
            }
        }
        for (case, prefix, tokens) in [
            ("success", "done", 6),
            ("timeout", "Sub-agent timed out", 3),
            ("failure", "Sub-agent error", 3),
            ("interrupted", "Sub-agent error", 3),
        ] {
            let child = Arc::new(RunMetrics::new());
            let (progress_tx, mut rx) = mpsc::unbounded_channel();
            let run = SubagentRun {
                child_metrics: child.clone(),
                hooks: Vec::new(),
                policy: crate::ExecutionPolicy {
                    reasoning_effort: None,
                    ..Default::default()
                },
                description: case.into(),
                prompt: "go".into(),
                progress_tx,
            };
            run_subagent(
                Script(case, AtomicUsize::new(0)),
                SubagentConfig {
                    timeout_secs: Some(3),
                    ..Default::default()
                },
                Arc::new(parent_registry(&["read"])),
                parent_memory(),
                run,
            )
            .await;
            let mut answers = vec![];
            while let Some(event) = rx.recv().await {
                match event {
                    Progress::InProgress(_) => continue,
                    Progress::Done(answer) => {
                        assert_eq!(case, "success");
                        answers.push(answer);
                    }
                    Progress::Failed(error) => {
                        assert_ne!(case, "success");
                        answers.push(error);
                    }
                }
            }
            assert_eq!(answers.len(), 1, "{case}");
            assert!(answers[0].starts_with(prefix), "{case}: {answers:?}");
            let m = child.snapshot();
            assert_eq!((m.steps, m.llm_calls, m.attempts), (2, 2, 3), "{case}");
            // Both calls were requested, but only "read" has an execution body.
            assert_eq!(
                (
                    m.tool_requests,
                    m.tool_calls,
                    m.tool_errors,
                    m.tool_rejections
                ),
                (2, 1, 0, 0),
                "{case}"
            );
            assert_eq!(m.direct.total, tokens, "{case}");
            assert_eq!(
                m.child().map(|child| child.tokens.total),
                Some(tokens),
                "{case}"
            );
        }
    }
}
