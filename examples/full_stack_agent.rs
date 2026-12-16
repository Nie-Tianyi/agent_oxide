//! FullStackAgent — the **core API** reference wiring (no NOOA / no `agent_kit`).
//!
//! Every other example in this directory is written NOOA-style
//! (`#[derive(Agent)]` + `#[agent_impl]`).  This one deliberately uses the
//! plain core API instead: `Agent::builder(...)` + `ToolRegistry` +
//! `register_subagents(...)`, with a hand-written `AgentHook` chain.
//!
//! It puts **every hook and every tool this crate ships** onto one agent:
//!
//! | Kind | Item | Defined in |
//! |------|------|------------|
//! | Tool | `ShellTool` | `agent_oxide::sandbox` (sandbox layers 2 + 4 + 5) |
//! | Tool | `SkillTool` | `agent_oxide::skills` (writer of `ActiveSkills`) |
//! | Tool | `SubagentTool` (one per `agents/*.md`) | `agent_oxide::subagent` |
//! | Tool | `read` / `ls` *(example-local)* | built here on `WorkspaceFs` (sandbox layer 1) |
//! | Hook | `ObservabilityHook` | `agent_oxide::observability` |
//! | Hook | `PersistenceHook` | `agent_oxide::persistence` |
//! | Hook | `SkillHook` | `agent_oxide::skills` |
//! | Hook | `MicroCompactHook` | `agent_oxide::compact` |
//! | Hook | `MacroCompactHook` | `agent_oxide::compact` |
//! | Hook | `SandboxHook` | `agent_oxide::sandbox` |
//!
//! Two deliberate exclusions:
//!
//! - `agent_kit::ContextBlockHook` — it only exists to serve NOOA
//!   `#[context]` fields, which this example does not use.
//! - File tools (`read`/`write`/`edit`/`glob`/`grep`/`ls`) are **not**
//!   shipped as `Tool` impls by the crate — `WorkspaceFs` is a library, not
//!   a tool.  The `read`/`ls` tools below are the minimal `#[tool]` wrappers
//!   that make the sandbox and the subagents usable end to end; they are the
//!   same shape a downstream harness would write.
//!
//! # Chronological hook map — what each assembled hook does, phase by phase
//!
//! Registration order is policy order: hooks run in registration order for
//! every callback, and the first `Err` from `before_tool_call` blocks the
//! call.  So `ObservabilityHook` is registered **first** (it still receives a
//! terminal callback when a later hook rejects a call), and `SandboxHook` is
//! registered **last** (it is the final gate before execution).
//!
//! | # | Phase (time flows down) | Callback | Hook | What it implements |
//! |---|-------------------------|----------|------|--------------------|
//! | 1 | Run begins | `on_run_start` | `PersistenceHook` | First query of a fresh thread → LLM-generates a thread title, writes `.agent/current` |
//! |   |            | `on_run_start` | `ObservabilityHook` | Resets per-run counters/timers, emits `RunStarted` |
//! |   |            | `on_run_start` | `MacroCompactHook` | Clears the failed-summarisation retry gate |
//! |   |            | `on_run_start` | `SandboxHook` | Releases shell-quota slots leaked by a cancelled run |
//! | 2 | Each ReAct iteration | `on_step_start` | `ObservabilityHook` | Records the 1-indexed step, emits `StepStarted` |
//! | 3 | Before each LLM call | `on_llm_start` | `MicroCompactHook` | In-place clears stale tool outputs (keeps the most recent 15) |
//! |   |                     | `on_llm_start` | `MacroCompactHook` | `prompt_tokens` > 1M → summarises old messages via the cheap model (`.await`) |
//! |   |                     | `on_llm_start` | `SkillHook` | Drains activated skills into `[SKILL]` System messages, before the history |
//! |   |                     | `on_llm_start` | `ObservabilityHook` | Starts the LLM-call timer |
//! | 4 | LLM responds | `on_llm_end` | `ObservabilityHook` | Records call duration + token usage |
//! |   |              | `on_llm_error` | `ObservabilityHook` | Records retries/backoff and terminal provider errors |
//! | 5 | Tool call requested | `before_tool_call` | `SandboxHook` | Total-ops quota; for `shell`: concurrent-slot + deny/auto-approve/user prompt (`ResponseRouter`) + JSONL audit |
//! |   |                      | `before_tool_call` | `ObservabilityHook` | Starts the per-call tool timer |
//! | 6 | Tool result | `after_tool_call` | `SandboxHook` | Commits the shell slot, records the op, audits the observation |
//! |   |             | `after_tool_call` | `ObservabilityHook` | Records tool duration + success |
//! |   |             | `on_tool_failed` | `SandboxHook` + `ObservabilityHook` | Releases quota + audits the failure / counts the error |
//! |   |             | `on_tool_rejected` | `SandboxHook` + `ObservabilityHook` | Cancels the reserved slot / counts the rejection |
//! | 7 | Run ends | `on_run_finish` | `PersistenceHook` | Saves the thread as JSON + Markdown |
//! |   |          | `on_run_finish` | `SandboxHook` | Backstop slot release + `__run_finish__` audit entry |
//! |   |          | `on_run_finish` | `ObservabilityHook` | Emits `RunFinished` with totals; stops streaming |
//!
//! # Run it
//!
//! ```text
//! cargo run -p agent_oxide --example full_stack_agent          # assembly audit, no LLM
//! DEEPSEEK_API=sk-... cargo run -p agent_oxide --example full_stack_agent
//! ```
//!
//! The demo workspace is created under `target/full-stack-demo/` (gitignored)
//! with a skill file, a subagent definition and a couple of text files, so
//! discovery (`SkillRegistry::discover` / `SubagentRegistry::discover`) has
//! real files to find.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use futures_util::StreamExt;

use agent_oxide::compact::{
    DEFAULT_COMPACT_ELIGIBLE_TOOLS, DEFAULT_COMPACT_TOKEN_LIMIT, DEFAULT_KEEP_LAST_N,
    DEFAULT_KEEP_RECENT_TOOL_OUTPUTS, MacroCompactHook, MicroCompactHook,
};
use agent_oxide::observability::{ObservabilityHook, TraceStore};
use agent_oxide::persistence::{PersistenceConfig, PersistenceHook};
use agent_oxide::sandbox::audit_logger::AuditLogger;
use agent_oxide::sandbox::resource_tracker::ResourceTracker;
use agent_oxide::sandbox::{SandboxConfig, SandboxHook, ShellFilter, ShellTool, WorkspaceFs};
use agent_oxide::skills::{ActiveSkills, SkillHook, SkillRegistry, SkillTool};
use agent_oxide::subagent::{SubagentRegistry, register_subagents};
use agent_oxide::tools::{Progress, ProgressStream, ToolError};
use agent_oxide::{
    Agent, AgentEvent, DeepSeekClient, InterventionResponse, Memory, ResponseRouter, SharedMemory,
    ToolRegistry, tool,
};

// ── Configuration ────────────────────────────────────────────────────────────

/// Main model.  Any provider works — `DeepSeekClient` is the reference impl.
const MODEL: &str = "deepseek-chat";
/// Cheap model for the two LLM-side housekeeping calls: thread titles
/// (`PersistenceHook`) and macro-compaction summaries (`MacroCompactHook`).
const CHEAP_MODEL: &str = "deepseek-chat";

const SYSTEM_PROMPT: &str = "\
You are a coding assistant running on the Agent Oxide core engine.
Use the tools available to you:
- `ls` / `read` to inspect the workspace,
- `skill` to activate a skill when the task matches one of the skills listed below,
- `shell` for shell commands (the sandbox may ask the user to approve them),
- `workspace-reporter` to delegate multi-file reconnaissance to a sub-agent.
Answer concisely.";

/// The live prompt.  It is written to touch every tool layer: `ls` + `read`
/// (example-local tools), `skill` (skill activation), and optionally the
/// `workspace-reporter` subagent.
const LIVE_PROMPT: &str = "\
先 ls 看一下工作区里有什么，再读 notes.txt；\
然后用 skill 工具激活 demo-notes 技能，并按它的格式汇报。\
如果文件很多，可以委派给 workspace-reporter 子代理。";

// ── Example-local tools (the `#[tool]` path — no NOOA macros involved) ───────
//
// The crate ships `WorkspaceFs` (sandbox layer 1: path canonicalization,
// size caps, extension blocklist, TOCTOU re-check) but no `Tool` impls for
// it, so every harness writes its own.  These are the minimal read-only pair.

/// Arguments for the `read` tool.
#[derive(Debug, agent_oxide::serde::Deserialize, agent_oxide::schemars::JsonSchema)]
#[serde(crate = "agent_oxide::serde", deny_unknown_fields)]
#[schemars(crate = "agent_oxide::schemars")]
struct ReadArgs {
    /// Path of the file to read, relative to the workspace root.
    path: String,
    /// 1-indexed line to start from (optional).
    offset: Option<usize>,
    /// Maximum number of lines to return (optional).
    limit: Option<usize>,
}

/// Read a text file (line-numbered) from the sandboxed workspace.
#[tool(
    name = "read",
    description = "Read a text file from the workspace (line-numbered). Paths are sandboxed to the workspace root.",
    args = ReadArgs
)]
struct ReadFileTool {
    fs: Arc<WorkspaceFs>,
}

impl ReadFileTool {
    fn execute_stream(&self, args: ReadArgs) -> Result<ProgressStream, ToolError> {
        let text = self
            .fs
            .read(&args.path, args.offset, args.limit)
            .map_err(|e| ToolError::Execution(e.to_string()))?;
        Ok(ProgressStream::done(text))
    }
}

/// Arguments for the `ls` tool.
#[derive(Debug, agent_oxide::serde::Deserialize, agent_oxide::schemars::JsonSchema)]
#[serde(crate = "agent_oxide::serde", deny_unknown_fields)]
#[schemars(crate = "agent_oxide::schemars")]
struct LsArgs {
    /// Directory to list, relative to the workspace root; omit for the root.
    path: Option<String>,
}

/// List a directory inside the sandboxed workspace.
#[tool(
    name = "ls",
    description = "List a workspace directory (dirs first, then files). Omit `path` for the workspace root.",
    args = LsArgs
)]
struct ListDirTool {
    fs: Arc<WorkspaceFs>,
}

impl ListDirTool {
    fn execute_stream(&self, args: LsArgs) -> Result<ProgressStream, ToolError> {
        let entries = self
            .fs
            .ls(args.path.as_deref())
            .map_err(|e| ToolError::Execution(e.to_string()))?;
        let rendered = entries
            .iter()
            .map(|e| {
                let kind = match e.entry_type {
                    agent_oxide::sandbox::EntryType::Dir => "dir ",
                    agent_oxide::sandbox::EntryType::File => "file",
                    agent_oxide::sandbox::EntryType::Symlink => "link",
                };
                format!("{kind} {:>8}  {}", e.size, e.name)
            })
            .collect::<Vec<_>>()
            .join("\n");
        Ok(ProgressStream::done(rendered))
    }
}

// ── Demo workspace ───────────────────────────────────────────────────────────

const DEMO_README: &str = "\
# Full-stack demo workspace

Created by `examples/full_stack_agent.rs`.

- `notes.txt` — what the `read` / `ls` tools read
- `skills/demo-notes.md` — a skill `SkillTool` can activate
- `agents/workspace-reporter.md` — a subagent definition (`SubagentTool`)
- `.agent/` — written by `PersistenceHook` (threads) and `SandboxHook` (audit)
";

const DEMO_NOTES: &str = "\
Release checklist
1. cargo fmt --all --check
2. cargo clippy --all --all-targets
3. cargo test --all
4. update CHANGELOG.md
";

const DEMO_SKILL: &str = "\
---
name: demo-notes
description: Report workspace findings in a fixed three-part format.
---

When you report findings from this workspace, always answer in exactly
three parts:

1. **Read** — the files you actually read.
2. **Found** — the key facts, with file names.
3. **Not verified** — what you did not check.
";

const DEMO_SUBAGENT: &str = "\
---
name: workspace-reporter
description: Read-only workspace reconnaissance. Delegate when a task needs several files inspected before answering.
tools: [read, ls]
timeout_secs: 60
---

You are a read-only workspace reporter. Investigate the assigned task
with the `read` and `ls` tools and report concise findings with file
names. Never guess — if you did not read a file, say so.
";

/// Create (or refresh) the demo workspace under `target/full-stack-demo/`.
fn prepare_demo_workspace() -> std::io::Result<PathBuf> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("full-stack-demo");
    std::fs::create_dir_all(root.join("skills"))?;
    std::fs::create_dir_all(root.join("agents"))?;
    std::fs::write(root.join("README.md"), DEMO_README)?;
    std::fs::write(root.join("notes.txt"), DEMO_NOTES)?;
    std::fs::write(root.join("skills").join("demo-notes.md"), DEMO_SKILL)?;
    std::fs::write(
        root.join("agents").join("workspace-reporter.md"),
        DEMO_SUBAGENT,
    )?;
    Ok(root)
}

// ── The assembled stack ──────────────────────────────────────────────────────

/// Everything the assembly produces, kept together so the audit and the live
/// run can both read it.
struct FullStack {
    agent: Agent<DeepSeekClient>,
    router: Arc<ResponseRouter>,
    trace_store: Arc<TraceStore>,
    /// Sender half of the agent-event channel — the live run hands it to
    /// `run_with_events`; `SandboxHook` holds a clone of it.
    event_tx: tokio::sync::mpsc::UnboundedSender<AgentEvent>,
    /// Parent tool registry — **without** subagent tools (recursion guard).
    tools: ToolRegistry,
    skills: Arc<SkillRegistry>,
    subagents: SubagentRegistry,
    workspace: PathBuf,
}

/// Assemble tools + hooks onto one agent, exactly as `docs/harness-ui-guide.md`
/// prescribes (policy order: Observability → Persistence → Skills → Compact →
/// Sandbox; subagents registered last).
fn build_stack(
    client: DeepSeekClient,
    workspace: &Path,
    event_tx: tokio::sync::mpsc::UnboundedSender<AgentEvent>,
) -> Result<FullStack, agent_oxide::AgentError> {
    // ── Shared state ─────────────────────────────────────────────────────
    let memory: SharedMemory = Arc::new(RwLock::new(Memory::new()));
    let sandbox_config = SandboxConfig::default();
    let response_router = Arc::new(ResponseRouter::new());
    let trace_store = Arc::new(TraceStore::new());

    // ── Tools ────────────────────────────────────────────────────────────
    // Discovery first: skills and subagents are plain `.md` files on disk.
    let skills = Arc::new(SkillRegistry::discover(&[workspace.join("skills")]));
    let active_skills: ActiveSkills = Arc::new(RwLock::new(HashMap::new()));
    let subagents = SubagentRegistry::discover(&[workspace.join("agents")]);

    let fs = Arc::new(
        WorkspaceFs::new(workspace.to_path_buf(), &sandbox_config.filesystem)
            .expect("demo workspace is created above, so it exists"),
    );

    let mut tools = ToolRegistry::new();
    tools.register(Arc::new(ReadFileTool { fs: fs.clone() }));
    tools.register(Arc::new(ListDirTool { fs: fs.clone() }));
    // `ShellTool` already composes sandbox layers 2 (second-pass classify),
    // 4 (env sanitizer) and 5 (watchdog); layer 3 (SandboxHook) joins below.
    tools.register(Arc::new(ShellTool::from_config(
        workspace.to_path_buf(),
        &sandbox_config,
    )));
    tools.register(Arc::new(SkillTool::new(
        skills.clone(),
        active_skills.clone(),
    )));

    // ── Hooks, in registration = policy order ────────────────────────────
    //
    // 1. Observability — first so it observes the terminal callback even when
    //    a later hook (Sandbox) rejects a tool call.
    let observability = ObservabilityHook::new(trace_store.clone(), memory.clone());

    // 2. Persistence — thread titles on run start, JSON + Markdown on finish.
    let persistence = PersistenceHook::new(
        workspace.to_path_buf(),
        PersistenceConfig::default(),
        client.clone(),
        CHEAP_MODEL.to_string(),
    );

    // 3. Skills — the reading half of the SkillTool/ActiveSkills/SkillHook trio.
    let skill_hook = SkillHook::new(active_skills.clone());

    // 4. Micro compaction — clears stale tool outputs in place.
    let micro_compact = MicroCompactHook::new(
        DEFAULT_KEEP_RECENT_TOOL_OUTPUTS,
        DEFAULT_COMPACT_ELIGIBLE_TOOLS
            .iter()
            .map(|s| s.to_string())
            .collect::<HashSet<_>>(),
    );

    // 5. Macro compaction — LLM summarisation above the token threshold.
    let macro_compact = MacroCompactHook::new(
        CHEAP_MODEL.to_string(),
        DEFAULT_COMPACT_TOKEN_LIMIT,
        DEFAULT_KEEP_LAST_N,
        client.clone(),
    );

    // 6. Sandbox — quotas + shell approval + audit log.
    let sandbox_hook = SandboxHook::new(
        ShellFilter::from_config(&sandbox_config),
        Arc::new(ResourceTracker::new(&sandbox_config)),
        Arc::new(AuditLogger::new(&sandbox_config, workspace)),
        response_router.clone(),
    );
    // The hook sends `AgentEvent::InterventionRequired` through this channel
    // and blocks on the `ResponseRouter` until the app answers.
    sandbox_hook.set_agent_tx(event_tx.clone());

    // ── System prompt: static text + the discovered-skill list ───────────
    let mut system_prompt = String::from(SYSTEM_PROMPT);
    if let Some(section) = skills.system_prompt_section() {
        system_prompt.push_str("\n\n");
        system_prompt.push_str(&section);
    }

    // ── Agent: simple builder, parent tools + all hooks ──────────────────
    let parent_tools: Vec<Arc<dyn agent_oxide::Tool>> =
        tools.iter().map(|(_, t)| t.clone()).collect();
    let mut builder = Agent::builder(client.clone(), MODEL)
        .memory(memory.clone())
        .system_prompt(system_prompt)
        .tools(parent_tools)
        .hook(observability)
        .hook(persistence)
        .hook(skill_hook)
        .hook(micro_compact)
        .hook(macro_compact)
        .hook(sandbox_hook)
        .max_steps(24)
        .max_retries(2);

    // ── Subagents last: one `SubagentTool` per definition ────────────────
    // `tools` (the parent registry) is passed as the recursion guard — child
    // tool sets are filtered against it, and it contains no subagent tools.
    builder = register_subagents(builder, client, &subagents, &tools, memory.clone(), MODEL);

    Ok(FullStack {
        agent: builder.build()?,
        router: response_router,
        trace_store,
        event_tx,
        tools,
        skills,
        subagents,
        workspace: workspace.to_path_buf(),
    })
}

// ── Static report: what got assembled, and when each hook fires ──────────────

fn print_assembly_report(stack: &FullStack) {
    println!("══ Assembly ══════════════════════════════════════════════════");
    println!("workspace : {}", stack.workspace.display());
    println!("model     : {MODEL}  (title/compaction model: {CHEAP_MODEL})");
    println!();

    println!("── Tools registered on the parent ──");
    let mut names: Vec<&str> = stack.tools.iter().map(|(n, _)| n).collect();
    names.sort_unstable();
    for name in names {
        let origin = match name {
            "read" | "ls" => "example-local #[tool] over WorkspaceFs (sandbox layer 1)",
            "shell" => "agent_oxide::sandbox::ShellTool (layers 2 + 4 + 5)",
            "skill" => "agent_oxide::skills::SkillTool (writes ActiveSkills)",
            _ => "?",
        };
        println!("  {name:<20} {origin}");
    }
    for name in stack.subagents.names() {
        println!("  {name:<20} agent_oxide::subagent::SubagentTool (agents/{name}.md)");
    }
    println!();

    println!("── Hook chain (registration order = policy order) ──");
    for (i, (name, callbacks)) in [
        (
            "ObservabilityHook",
            "on_run_start/finish, on_step_start, on_llm_start/end/error, before/after_tool_call, on_tool_failed/rejected",
        ),
        ("PersistenceHook", "on_run_start, on_run_finish"),
        ("SkillHook", "on_llm_start"),
        ("MicroCompactHook", "on_llm_start"),
        ("MacroCompactHook", "on_run_start, on_llm_start"),
        (
            "SandboxHook",
            "on_run_start/finish, before_tool_call, after_tool_call, on_tool_failed/rejected",
        ),
    ]
    .iter()
    .enumerate()
    {
        println!("  {}. {name:<20} {callbacks}", i + 1);
    }
    println!();

    println!("── Chronological phases (see the module docs for the full table) ──");
    for line in [
        "1  run begins        Persistence(title) · Observability(reset) · MacroCompact(gate) · Sandbox(stale slots)",
        "2  per ReAct step    Observability(step counter)",
        "3  before LLM call   MicroCompact(clear) → MacroCompact(summarise) → Skill(inject) → Observability(timer)",
        "4  LLM responds      Observability(duration, tokens, retries)",
        "5  before tool call  Observability(timer) → Sandbox(quota, classify, prompt, audit)",
        "6  tool result       Sandbox(slot commit/release) + Observability(metrics)   [after_tool_call / on_tool_failed / on_tool_rejected]",
        "7  run ends          Persistence(save) · Sandbox(backstop + audit) · Observability(final metrics)",
    ] {
        println!("  {line}");
    }
    println!();
}

// ── Offline audit: exercise the tools without any LLM ────────────────────────

async fn audit_without_llm(stack: &FullStack) -> Result<(), Box<dyn std::error::Error>> {
    println!("══ Assembly audit (no LLM calls) ═══════════════════════");

    // 1. Every shipped tool is registered.
    for expected in ["read", "ls", "shell", "skill"] {
        assert!(stack.tools.has(expected), "tool `{expected}` registered");
    }
    assert_eq!(
        stack.subagents.list().len(),
        1,
        "one subagent definition discovered"
    );
    assert!(
        stack.skills.by_name("demo-notes").is_some(),
        "skill discovered"
    );
    println!(
        "[ok] tools + discovery: {} tools, {} skill(s), {} subagent(s)",
        stack.tools.len() + stack.subagents.list().len(),
        stack.skills.list().len(),
        stack.subagents.list().len()
    );

    // 2. The example-local tools actually work, through the registry.
    let listing = run_tool(&stack.tools, "ls", "{}").await?;
    assert!(listing.contains("notes.txt"), "ls sees the demo file");
    println!("[ok] ls →\n{listing}");

    let notes = run_tool(&stack.tools, "read", r#"{"path": "notes.txt"}"#).await?;
    assert!(notes.contains("cargo test"), "read returns file content");
    println!(
        "[ok] read → first line: {}",
        notes.lines().next().unwrap_or("")
    );

    // 3. The sandbox path sandbox rejects escapes — layer 1, no hooks needed.
    match run_tool(&stack.tools, "read", r#"{"path": "../Cargo.toml"}"#).await {
        Err(e) => println!("[ok] read '../Cargo.toml' rejected by WorkspaceFs: {e}"),
        Ok(text) => panic!("path escape must be rejected, got: {text}"),
    }

    // 4. The shell tool runs an auto-approved command (policy layer 2) with
    //    env sanitization + watchdog (layers 4 + 5).  The `SandboxHook`
    //    approval layer (layer 3) is NOT exercised here — it lives in the
    //    hook chain, which only runs inside `agent.run*()`.
    match run_tool(
        &stack.tools,
        "shell",
        r#"{"command": "echo full-stack-ok"}"#,
    )
    .await
    {
        Ok(out) => println!("[ok] shell → {}", out.replace('\n', " ").trim()),
        Err(e) => println!("[skip] shell unavailable in this environment: {e}"),
    }

    println!("assembly audit passed — set DEEPSEEK_API to run the live round.");
    Ok(())
}

/// Execute a registered tool and collect its final `Progress::Done` output.
async fn run_tool(registry: &ToolRegistry, name: &str, args: &str) -> Result<String, String> {
    let stream = registry
        .execute_stream(name, args)
        .ok_or_else(|| format!("tool `{name}` is not registered"))?
        .map_err(|e| e.to_string())?;
    let mut stream = Box::pin(stream);
    let mut output = String::new();
    while let Some(progress) = stream.next().await {
        match progress {
            Progress::InProgress(msg) => println!("    [progress] {msg}"),
            Progress::Done(done) => output = done,
        }
    }
    Ok(output)
}

// ── Event stream: the UI half (phase-tagged, auto-approving) ─────────────────

/// Drain `AgentEvent`s, print them phase-tagged, and answer intervention
/// requests through the `ResponseRouter`.
///
/// A real harness renders the prompt and waits for the human; this example
/// auto-approves anything the sandbox asks about, so the demo never stalls.
/// Ends on `AgentEvent::Done` (always the last event).
async fn drain_events(
    mut rx: tokio::sync::mpsc::UnboundedReceiver<AgentEvent>,
    router: Arc<ResponseRouter>,
) {
    let mut mid_line = false;
    while let Some(event) = rx.recv().await {
        // Streaming tokens are printed raw; everything else gets its own line.
        if let AgentEvent::Token(text) | AgentEvent::ReasoningToken(text) = &event {
            print!("{text}");
            mid_line = true;
            continue;
        }
        if mid_line {
            println!();
            mid_line = false;
        }

        match &event {
            AgentEvent::RunStarted { user_input, .. } => {
                println!("[P1 run  ] started: {user_input}")
            }
            AgentEvent::ToolCallStart { name, .. } => {
                println!("[P5 tool ] streaming call → {name}")
            }
            AgentEvent::ToolCall { name, origin, .. } => {
                println!("[P5 tool ] {origin:?} → {name}")
            }
            AgentEvent::ToolProgress { name, message, .. } => {
                println!("[P6 tool ] {name}: {message}")
            }
            AgentEvent::ToolSuccessful { name, output, .. } => {
                println!("[P6 tool ] {name} ok ({} chars)", output.chars().count())
            }
            AgentEvent::ToolFailure { name, error, .. } => {
                println!("[P6 tool ] {name} FAILED: {error}")
            }
            AgentEvent::ToolRejected { name, reason, .. } => {
                println!("[P6 tool ] {name} REJECTED: {reason}")
            }
            AgentEvent::InterventionRequired(request) => {
                println!(
                    "[P5 sandbox] intervention: {} ({})",
                    request.title, request.description
                );
                let delivered = router.route(
                    &request.request_id,
                    InterventionResponse {
                        chosen: Some(0), // "Approve" — demo policy only
                        custom_text: None,
                    },
                );
                println!("[P5 sandbox] auto-approved={delivered}");
            }
            AgentEvent::RunCompleted { .. } | AgentEvent::RunFailed { .. } => {}
            AgentEvent::Cancelled => println!("[P7 run  ] cancelled"),
            AgentEvent::Done => {
                println!("[P7 run  ] Done");
                break;
            }
            AgentEvent::Token(_) | AgentEvent::ReasoningToken(_) => unreachable!(),
        }
    }
}

// ── Post-run: what the hooks left on disk ────────────────────────────────────

fn print_artifacts(stack: &FullStack) {
    let metrics = &stack.trace_store.metrics;
    println!(
        "[metrics] steps={} llm_calls={} tool_calls={} tool_errors={} rejections={} tokens={}",
        metrics.steps(),
        metrics.llm_calls(),
        metrics.tool_calls(),
        metrics.tool_errors(),
        metrics.tool_rejections(),
        metrics.total_tokens(),
    );

    let threads = stack.workspace.join(".agent").join("threads");
    if let Ok(entries) = std::fs::read_dir(&threads) {
        let files: Vec<String> = entries
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        println!(
            "[PersistenceHook] {} file(s) in {}",
            files.len(),
            threads.display()
        );
        for f in files {
            println!("  - {f}");
        }
    }
    let audit = stack.workspace.join(".agent").join("audit.jsonl");
    if let Ok(text) = std::fs::read_to_string(&audit) {
        println!(
            "[SandboxHook] audit entries: {} ({})",
            text.lines().count(),
            audit.display()
        );
    }
    if let Ok(mem) = stack.agent.memory().read() {
        println!(
            "[memory] {} messages in the transcript",
            mem.messages().len()
        );
    }
}

// ── Entry point ──────────────────────────────────────────────────────────────

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let workspace = prepare_demo_workspace()?;
    let api_key = std::env::var("DEEPSEEK_API").ok();
    let client = DeepSeekClient::new(api_key.clone().unwrap_or_else(|| "sk-offline".to_string()));

    // The agent-event channel exists before the agent: `SandboxHook` holds a
    // sender so it can emit `InterventionRequired` from inside a sync hook.
    let (event_tx, event_rx) = tokio::sync::mpsc::unbounded_channel();
    let stack = build_stack(client, &workspace, event_tx)?;
    print_assembly_report(&stack);

    if api_key.is_none() {
        println!("DEEPSEEK_API not set — assembly audit only (no LLM calls).");
        audit_without_llm(&stack).await?;
        println!("example finished (set DEEPSEEK_API to run the live round)");
        return Ok(());
    }

    println!("══ Live run ═════════════════════════════════════════════");
    let printer = tokio::spawn(drain_events(event_rx, stack.router.clone()));
    // The same channel the `SandboxHook` holds — the run and the hook feed
    // one event stream, which the printer consumes and phase-tags.
    let answer = stack
        .agent
        .run_with_events(LIVE_PROMPT, stack.event_tx.clone())
        .await?;
    println!("\n[final] {answer}");

    // The printer exits on `AgentEvent::Done`; the timeout only guards against
    // an engine path that terminates without it.
    let _ = tokio::time::timeout(Duration::from_secs(5), printer).await;

    print_artifacts(&stack);
    println!("example finished");
    Ok(())
}
