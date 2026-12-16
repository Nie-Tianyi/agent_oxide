//! [`SubagentTool`] — a `Tool` that spawns a child [`Agent`] for complex sub-tasks.
//!
//! When the parent LLM calls the tool, this implementation creates a
//! fresh agent with its own memory and a filtered tool set, runs it to
//! completion, and streams progress events back to the parent via
//! [`ProgressStream`].

use std::sync::Arc;
use std::time::Instant;

use crate::engine::{Agent, EngineContext};
use crate::memory::{Memory, SharedMemory};
use crate::observability::{ObservabilityHook, TraceEvent, TraceStore};
use crate::provider::{LLMClient, Message, Role};
use crate::tools::{Progress, ProgressStream, Tool, ToolError, ToolRegistry, generate_schema};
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
    /// Tool name — the definition name the parent LLM calls.
    tool_name: String,
    /// Tool description — the routing signal the parent LLM sees when
    /// deciding which subagent to delegate to.
    tool_description: String,
    /// Optional trace store — when set, subagent runs emit
    /// [`TraceEvent::SubagentFinished`] on completion.
    trace_store: Option<Arc<TraceStore>>,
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

    fn execute_stream(&self, raw_args: &str) -> Result<ProgressStream, ToolError> {
        let args: TaskArgs = serde_json::from_str(raw_args)
            .map_err(|e| ToolError::InvalidArgs(format!("invalid args: {e}")))?;
        SubagentTool::execute_stream(self, args)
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
            tool_name,
            tool_description,
            trace_store: None,
        }
    }

    /// Attach a trace store for subagent observability.
    pub fn with_trace_store(mut self, store: Arc<TraceStore>) -> Self {
        self.trace_store = Some(store);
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
    fn execute_stream(&self, args: TaskArgs) -> Result<ProgressStream, ToolError> {
        // Channel: the spawned task sends Progress events here, and the
        // wrapping stream yields them to the parent agent's tool loop.
        let (progress_tx, progress_rx) = mpsc::unbounded_channel::<Progress>();

        // Clone everything the async task needs.
        let llm = self.llm.clone();
        let config = self.config.clone();
        let subagent_tools = Arc::clone(&self.subagent_tools);
        let parent_memory = Arc::clone(&self.parent_memory);
        let trace_store = self.trace_store.clone();
        let run = SubagentRun {
            child_store: Arc::default(),
            description: args.description,
            prompt: args.prompt,
            progress_tx,
        };

        // Spawn the sub-agent on the current tokio runtime.
        // `execute_stream` is called from within the async agent loop,
        // so `tokio::spawn` always has an active runtime context.
        tracing::info!(
            model = %self.config.model,
            max_steps = self.config.max_steps,
            timeout_secs = self
                .config
                .timeout_secs
                .unwrap_or(DEFAULT_SUBAGENT_TIMEOUT_SECS),
            description = %run.description.chars().take(100).collect::<String>(),
            "sub-agent spawned",
        );
        tokio::spawn(async move {
            run_subagent(llm, config, subagent_tools, parent_memory, trace_store, run).await;
        });

        // Return a ProgressStream backed by the channel receiver.
        let stream = futures_util::stream::unfold(progress_rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        });
        Ok(ProgressStream::new(Box::pin(stream)))
    }
}

// ── Async runner ─────────────────────────────────────────────────────────────

/// Inputs and per-run state for one invocation of a subagent.
struct SubagentRun {
    /// Shared with the child's observability hook.  A run has only one
    /// terminal event, even when the child makes several LLM calls.
    /// Read the hook's counters for both normal completion and timeout.
    child_store: Arc<TraceStore>,
    description: String,
    prompt: String,
    progress_tx: mpsc::UnboundedSender<Progress>,
}

async fn run_subagent<C: LLMClient + 'static>(
    llm: C,
    config: SubagentConfig,
    subagent_tools: Arc<ToolRegistry>,
    parent_memory: SharedMemory,
    trace_store: Option<Arc<TraceStore>>,
    run: SubagentRun,
) {
    let SubagentRun {
        child_store,
        description,
        prompt,
        progress_tx,
    } = run;
    let start = Instant::now();

    // 1. Build fresh, isolated memory (user prompt is pushed automatically
    //    by `run_with_events` when the agent loop starts).
    let memory = build_subagent_memory(&config, &parent_memory);

    // 2. Build EngineContext for the sub-agent, with its own observability
    //    hook so internal steps, LLM calls, and tool calls are traced.

    let obs_hook = ObservabilityHook::new(child_store.clone(), memory.clone());
    let ctx = EngineContext::builder(llm, memory.clone(), subagent_tools, &config.model)
        .max_steps(config.max_steps)
        .max_retries(config.max_retries)
        .streaming(config.streaming)
        .hook(obs_hook)
        .build();
    // A failed assembly produces a terminal tool result without spawning a task.
    let agent = match ctx {
        Ok(context) => Agent::new(context),
        Err(error) => {
            if progress_tx
                .send(Progress::Done(format!("Sub-agent error: {error}")))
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
    let _ = progress_tx.send(Progress::InProgress(format!(
        "⚙ Starting sub-agent: {description}"
    )));

    // 5. Spawn the agent loop in its own task.
    let agent_handle = tokio::spawn(async move { agent.run_with_events(&prompt, sub_tx).await });

    // 6. Drive event forwarding, racing against timeout.
    let timeout = config
        .timeout_secs
        .map(std::time::Duration::from_secs)
        .unwrap_or_else(|| std::time::Duration::from_secs(DEFAULT_SUBAGENT_TIMEOUT_SECS));
    let deadline = tokio::time::Instant::now() + timeout;

    let metrics = &child_store.metrics;
    let result = loop {
        tokio::select! {
            event = sub_rx.recv() => {
                match event {
                    Some(evt) => forward_event_to_progress(evt, &progress_tx),
                    None => {
                        // Channel closed — agent task finished or panicked.
                        break agent_handle.await;
                    }
                }
            }
            _ = tokio::time::sleep_until(deadline) => {
                tracing::warn!(
                    timeout_secs = timeout.as_secs(),
                    tool_calls = metrics.tool_calls(),
                    "sub-agent timed out, aborting",
                );
                agent_handle.abort();
                let _ = agent_handle.await;
                emit_subagent_trace(&trace_store, &description, start, &memory, metrics);
                let _ = progress_tx.send(Progress::Done(format!(
                    "Sub-agent timed out after {:.0}s",
                    timeout.as_secs_f64()
                )));
                return;
            }
        }
    };

    // 7. Emit subagent trace before the final result.
    emit_subagent_trace(&trace_store, &description, start, &memory, metrics);

    // 8. Agent finished (or panicked).  Emit final result.
    let duration_ms = start.elapsed().as_millis() as u64;
    match result {
        Ok(Ok(answer)) => {
            tracing::info!(
                duration_ms = duration_ms,
                answer_len = answer.len(),
                tool_calls = metrics.tool_calls(),
                "sub-agent finished successfully",
            );
            let _ = progress_tx.send(Progress::Done(answer));
        }
        Ok(Err(e)) => {
            tracing::error!(error = %e, duration_ms = duration_ms, "sub-agent run failed");
            let _ = progress_tx.send(Progress::Done(format!("Sub-agent error: {e}")));
        }
        Err(join_err) => {
            // The agent task panicked.
            let msg = if let Ok(reason) = join_err.try_into_panic() {
                let reason = crate::engine::panic_message(&*reason);
                format!("Sub-agent panicked: {reason}")
            } else {
                "Sub-agent task was cancelled".into()
            };
            tracing::error!(error = %msg, "sub-agent task panicked");
            let _ = progress_tx.send(Progress::Done(msg));
        }
    }
}

/// Helper — emit a [`TraceEvent::SubagentFinished`] if a trace store is attached.
fn emit_subagent_trace(
    trace_store: &Option<Arc<TraceStore>>,
    description: &str,
    start: Instant,
    memory: &SharedMemory,
    metrics: &crate::observability::RunMetrics,
) {
    if let Some(store) = trace_store {
        let duration = start.elapsed();
        let usage = memory
            .read()
            .map(|mem| mem.cumulative_usage())
            .unwrap_or_default();
        store.metrics.add_subagent(description.to_string());
        store.metrics.add_token_usage(&usage);

        store.emit(TraceEvent::SubagentFinished {
            description: description.to_string(),
            steps: metrics.steps(),
            llm_calls: metrics.llm_calls(),
            tool_calls: metrics.tool_calls(),
            usage,
            duration,
        });
    }
}

// ── Memory builder ───────────────────────────────────────────────────────────

fn build_subagent_memory(config: &SubagentConfig, parent_memory: &SharedMemory) -> SharedMemory {
    let mut memory = Memory::new();

    // System prompt.
    memory.push(Message::new(Role::System, &config.system_prompt));

    // Optional context inheritance — copy the last N non-System messages
    // from the parent's conversation.
    if let Some(n) = config.inherit_context_messages
        && n > 0
    {
        let Ok(parent) = parent_memory.read() else {
            tracing::warn!(
                "parent memory lock poisoned — subagent starts without inherited context"
            );
            // Skip inheritance entirely — the subagent runs on a fresh
            // memory seeded with its system prompt.
            return Arc::new(std::sync::RwLock::new(memory));
        };
        // Collect all non-System messages, then take the last `n`.
        let all_non_system: Vec<&Message> = parent
            .messages()
            .iter()
            .filter(|m| m.role != Role::System)
            .collect();
        let start = all_non_system.len().saturating_sub(n);
        for msg in &all_non_system[start..] {
            memory.push((*msg).clone());
        }
    }

    Arc::new(std::sync::RwLock::new(memory))
}

// ── Event forwarding ─────────────────────────────────────────────────────────

/// Map a sub-agent [`crate::engine::AgentEvent`] to a [`Progress`] event.
///
/// Non-terminal events emit `Progress::InProgress` so the parent TUI
/// shows the sub-agent's activity in real time.  Terminal events
/// (`RunCompleted`, `RunFailed`, `Cancelled`, `Done`) are NOT forwarded
/// to progress — the caller handles those to produce the final
/// `Progress::Done`.
fn forward_event_to_progress(
    event: crate::engine::AgentEvent,
    tx: &mpsc::UnboundedSender<Progress>,
) {
    use crate::engine::AgentEvent;

    match event {
        // Token streaming is intentionally NOT forwarded — sub-agent
        // output would flood the parent conversation.  The final answer
        // is delivered via Progress::Done in run_subagent().
        AgentEvent::Token(_) | AgentEvent::ReasoningToken(_) => {}
        AgentEvent::ToolCallStart { name, .. } => {
            let _ = tx.send(Progress::InProgress(format!("🔧 {name}")));
        }
        AgentEvent::ToolCall {
            name, arguments, ..
        } => {
            let args_summary = if arguments.len() > TRUNCATE_ARGS_CHARS {
                let boundary = crate::util::floor_char_boundary(&arguments, TRUNCATE_ARGS_CHARS);
                format!("{}…", &arguments[..boundary])
            } else {
                arguments
            };
            let _ = tx.send(Progress::InProgress(format!("🔧 {name}({args_summary})")));
        }
        AgentEvent::ToolProgress { name, message, .. } => {
            let _ = tx.send(Progress::InProgress(format!("  {name}: {message}")));
        }
        AgentEvent::ToolSuccessful { name, output, .. } => {
            let summary = summarize_output(&output);
            let _ = tx.send(Progress::InProgress(format!("  ✓ {name}: {summary}")));
        }
        AgentEvent::ToolFailure { name, error, .. } => {
            let _ = tx.send(Progress::InProgress(format!("  ✗ {name}: {error}")));
        }
        AgentEvent::ToolRejected { name, reason, .. } => {
            let _ = tx.send(Progress::InProgress(format!(
                "  ⊘ {name} rejected: {reason}"
            )));
        }
        // Terminal events — the caller produces the final Done from these.
        AgentEvent::RunCompleted { .. } | AgentEvent::RunFailed { .. } | AgentEvent::Cancelled => {}
        AgentEvent::Done | AgentEvent::RunStarted { .. } | AgentEvent::InterventionRequired(_) => {}
    }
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
    use crate::memory::Memory;
    use crate::provider::{CompletionRequest, CompletionResponse, ProviderError, StreamChunk};
    use futures_util::stream::BoxStream;
    use std::sync::RwLock;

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
        fn execute_stream(&self, _args: &str) -> Result<ProgressStream, ToolError> {
            Ok(ProgressStream::done("ok".into()))
        }
    }

    fn parent_memory() -> SharedMemory {
        Arc::new(RwLock::new(Memory::new()))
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
                _: CompletionRequest,
            ) -> Result<BoxStream<'static, Result<StreamChunk, ProviderError>>, ProviderError>
            {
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
            let parent = Arc::new(TraceStore::new());
            let child = Arc::new(TraceStore::new());
            let (progress_tx, mut rx) = mpsc::unbounded_channel();
            let run = SubagentRun {
                child_store: child.clone(),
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
                Some(parent.clone()),
                run,
            )
            .await;
            let mut answers = vec![];
            while let Some(event) = rx.recv().await {
                if let Progress::Done(answer) = event {
                    answers.push(answer);
                }
            }
            assert_eq!(answers.len(), 1, "{case}");
            assert!(answers[0].starts_with(prefix), "{case}: {answers:?}");
            let m = &child.metrics;
            assert_eq!(
                (m.steps(), m.llm_calls(), m.llm_calls_total()),
                (2, 2, 3),
                "{case}"
            );
            assert_eq!(
                (m.tool_calls(), m.tool_errors(), m.tool_rejections()),
                (2, 1, 0),
                "{case}"
            );
            assert_eq!(m.total_tokens(), tokens, "{case}");
            assert_eq!(parent.metrics.total_tokens(), tokens, "{case}");
        }
    }
}
