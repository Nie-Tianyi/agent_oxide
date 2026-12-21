# Agent Oxide

[![crates.io](https://img.shields.io/crates/v/agent_oxide.svg)](https://crates.io/crates/agent_oxide)
[![docs.rs](https://docs.rs/agent_oxide/badge.svg)](https://docs.rs/agent_oxide)
[![CI](https://github.com/Nie-Tianyi/agent_oxide/actions/workflows/ci.yml/badge.svg)](https://github.com/Nie-Tianyi/agent_oxide/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

A modular agent framework for Rust — a ReAct loop engine, an LLM provider
abstraction, tools, lifecycle events, persistence and observability.
Extensions include sandbox, skills, compaction and subagents.

> **Architecture:** Agent Oxide realizes a four-layer design for the Agenty
> project — top to bottom: **(UI)** TUI / GUI / CLI / WebUI; **(Harness)**
> multi-agent orchestration, skills, plugins; **(Agent core)** memory &
> memory management, the `Tool` trait, the agent loop, hooks; **(LLM client)**
> the `LLMClient` trait and shared request and response types.
> This library implements the **bottom two layers**
> (Agent core and LLM client); you provide the **top two** — your own UI
> layer, and the Harness layer (multi-agent orchestration, skills, plugins)
> built on top of the core APIs. A DeepSeek reference client ships with the
> framework.

| Layer | Contents | Implemented by |
| ----- | -------- | -------------- |
| 1 — UI | TUI / GUI / CLI / WebUI | **You** |
| 2 — Harness | Multi-agent orchestration, SKILLs, plugins | **You** |
| 3 — Agent core | Memory & memory management, `Tool` trait, agent loop, hooks | **Agent Oxide** |
| 4 — LLM client | `LLMClient` trait and DeepSeek client | **Agent Oxide** |

```toml
[dependencies]
agent_oxide = "0.10.0"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

## Quick start

Upgrading from 0.9? Read the [migration guide](docs/migration-guide-0.9.0-to-0.10.0.md) before reopening saved sessions.

```rust,no_run
use agent_oxide::prelude::*;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = DeepSeekClient::new(std::env::var("DEEPSEEK_API")?);

    let agent = Agent::builder(client, "deepseek-chat")
        .system_prompt("You are a helpful assistant.")
        .reasoning_effort(ReasoningEffort::Low)
        .build()?;

    let answer = agent.run("What is 2+2?").await?;
    println!("{answer}");
    Ok(())
}
```

### Execution limits

Both builders and Agent Kit's `BuildConfig` accept `.reasoning_effort(ReasoningEffort::Low)`
or `.reasoning_effort(None)` for the provider default. If you also set a full
execution policy, call `.reasoning_effort(...)` last to override just that field.

Pass the same policy to `Agent::builder`, `EngineContext::builder` or Agent Kit's
`BuildConfig` with `.execution_policy(policy)`. Apply it separately to child
agents with `SubagentTool::with_execution_policy`.

```rust
use agent_oxide::ExecutionPolicy;
use std::{num::NonZeroUsize, time::Duration};

let policy = ExecutionPolicy {
    request_timeout: Some(Duration::from_secs(30)),
    model_step_timeout: Some(Duration::from_secs(90)),
    max_parallel_tools: NonZeroUsize::new(4),
    max_pending_prompts: NonZeroUsize::new(16),
    max_preview_events: Some(1_000),
    ..Default::default()
};
```

Defaults select maximum reasoning effort and a 120-second stream idle timeout.
Set `reasoning_effort` to `None` to use the provider's choice. Other limits are
opt-in. The request timer covers one reply or stream opening. The model step
timer covers retries, backoff and streaming. Durable writes finish even if the
deadline passes. Hooks and tools have no execution deadline under this policy.

Tool slots refill as calls finish. Cancellation drains started calls and skips
queued calls. Pending prompts keep their slot when transferred to the hint
queue. A full queue returns `UserCommandError::Hint(ContextError::PromptQueueFull)`
immediately. Cancellation and approval responses remain available.

The preview budget counts token, reasoning and tool progress events per run.
Zero suppresses previews. Keep draining the unbounded event channel for
approvals, lifecycle events and final results. The budget does not bound bytes.

## NOOA — NVIDIA OO Agents style (Agent Kit)

> **Flagship ergonomics.** NOOA (NVIDIA OO Agents) lets you program an agent
> as a plain Rust struct: **class doc = system prompt, sync methods = tools,
> async methods = LLM generations, Pydantic-style returns = structured
> output.** It compiles down to the core engine (`Tool` trait, `ToolRegistry`,
> `engine::Agent`) with zero changes to the core engine, and coexists freely
> with the imperative `Agent::builder(...)` API above.

The dependencies from Quick start also work for Agent Kit. Import the
derive macro and method attribute directly from `agent_oxide`.

```rust
use agent_oxide::schemars::JsonSchema;
use agent_oxide::serde::{Deserialize, Serialize};
use agent_oxide::{Agent, agent_impl};
use agent_oxide::DeepSeekClient;

/// You are an agent specializing in analyzing customer feedback.   // ← struct doc = system prompt
#[derive(Clone, Agent)]
struct FeedbackAgent {
    #[agent(client)]                          // ← marks the LLM client field
    client: DeepSeekClient,
}

#[agent_impl]
impl FeedbackAgent {
    /// Analyze the sentiment and key topics of customer feedback in one sentence.  // ← method doc = method prompt
    async fn analyze_feedback(&self, text: String) -> String {}  // empty body = LLM generation
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = FeedbackAgent {
        client: DeepSeekClient::new(std::env::var("DEEPSEEK_API")?),
    };

    // Generation method: one-shot call implemented by the LLM.
    let s = agent.analyze_feedback("Great product, but shipping was slow".into()).await?;
    println!("{s}");

    // Or promote to a full core-engine agent (ReAct loop + hook pipeline):
    let engine_agent = agent.into_agent("deepseek-v4-pro")?;
    Ok(())
}
```

Core concepts at a glance:

| Concept | Syntax | Meaning |
| ------- | ------- | ------- |
| System prompt | `/// struct doc comment` | The agent's system prompt |
| Tool | `fn method(&self, ...) { body }` | Sync method = tool; signature auto-derives the JSON Schema |
| Generation | `async fn method(&self, ...) {}` | Empty-body async fn = LLM generation |
| Structured output | `-> T where T: Deserialize + JsonSchema` | Pydantic-style typed returns (auto-retried on parse failure) |
| Generation strategy | `#[strategy(predict)]` / `#[strategy(code_act, max_iterations = 15)]` | Single LLM call vs full ReAct loop with tools |
| Context | `#[context(static)]` / `#[context(dynamic)]` | Snapshot at hook creation or refresh before each model call |
| Full agent | `.into_agent(model)` / `.into_agent_with(model, BuildConfig)` | Promote to `engine::Agent` — configure session, metrics and policy hooks |

Generated methods and full runs stop before sending a request if a context
field cannot be serialized. Use `try_agent_context_prompt()?` to apply the
same checks to a manually assembled prompt. The `agent_context_prompt()`
preview omits failed fields with a warning.

**Rule of thumb:** one-shot tasks that want type-safe returns → **generation
methods**; conversations, security, persistence → **`into_agent()`**. Full
reference: [docs/agent-kit-guide.md](docs/agent-kit-guide.md).

## Crates

Everything ships in **two crates**: `agent_oxide` (all framework code) and
`agent-oxide-macros` (the proc macros `#[derive(Agent)]`, `#[agent_impl]`,
`#[tool]`).

```toml
[dependencies]
agent_oxide = "0.10.0"
# The main crate re-exports all three macros.
```

Every feature is a module of `agent_oxide`:

| Module | Role |
| ------ | ---- |
| `provider` | `LLMClient` trait and shared types (`Message`, `ToolCall`, …) |
| `deepseek` | DeepSeek API client |
| `memory` | Shared reads, independent copies and validated edits |
| `tools` | `Tool` trait, `ToolRegistry`, `#[tool]` macro |
| `events` | Run identities, execution facts, observers and commit receipts |
| `in_ram` | Process-local session history and exclusive writers |
| `jsonl` | Durable per-session batch log |
| `engine` | Agent ReAct loop, `AgentHook`, `AgentEvent` |
| `util` | Shared utilities (`iso8601_now`) |
| `agent_kit` | NOOA — NVIDIA OO Agents-style ergonomics (`#[derive(Agent)]`) |
| `compact` | Compaction hooks (micro/macro) |
| `observability` | Full-chain tracing |
| `persistence` | Conversation save/load |
| `sandbox` | 5-layer security sandbox |
| `skills` | Skill discovery, registry, `SkillTool` + `SkillHook` |
| `subagent` | Spawn child agents as tools |

The [ReAct loop](src/core/engine/agent.rs) coordinates hooks and confirmed
state changes. Its [private modules](src/core/engine/agent/) handle model
dispatch, stream assembly, tool execution and session management.
The [event and error types](src/core/engine/agent/protocol.rs) remain
available through `agent_oxide::engine`.

## Lifecycle events

Both builders return `Result`. Use `.build()?` to propagate configuration
errors. Register observers with `.observer(Arc::new(observer))` and at most
one recorder with `.recorder(Arc::new(recorder))`. The default configuration
opens no storage and starts no event worker.

Each agent has a session UUID. Each invocation gets a fresh run UUID exposed
by `AgentEvent::RunStarted`. The recorder confirms run start, each logical
step start and run finish before synchronous observers receive them. Finish
hooks run before terminal confirmation. A failed commit returns
`AgentError::Record` and the UI receives `RunFailed` followed by `Done`.
Dropping a run future may skip cleanup. Resolve uncertain commits before
reusing the context.

Observers can now access original messages and tool results. Avoid logging
bodies or tool arguments. Streaming previews stay on the UI channel.
See the [baseline report](https://github.com/Nie-Tianyi/agent_oxide/blob/cf49f0c7122f8c75d98cdf0836d114d49c5e450f/docs/core-events-baseline.md) for measurements.

### In-memory sessions

Use this opt-in path for tests and evaluation with engine-managed messages.
The store keeps data for its own lifetime in this process. Retain the same
store across runs. No directory, file, title generation or network service
is needed for storage.

```rust,no_run
use agent_oxide::{Agent, LLMClient, Message, Role, in_ram::InRAMStore};
use agent_oxide::persistence::{Session, load_trajectory};
use std::sync::Arc;

async fn evaluate(client: impl LLMClient) -> Result<(), Box<dyn std::error::Error>> {
    let store = Arc::new(InRAMStore::new());
    let initial = vec![Message::new(Role::System, "Answer briefly.")];
    let session = Session::create_with_messages(store.clone(), initial).await?;
    let id = session.id();
    let agent = Agent::builder(client, "model").session(session).build()?;
    let outcome = agent.run("Hello").await;
    let shutdown = agent.close().await;
    if let Err(error) = &shutdown {
        eprintln!("Could not close session {id:?} — {error}");
    }
    let answer = outcome?;
    shutdown?;
    let history = load_trajectory(store.as_ref(), id.clone()).await?;
    let memory = history.restore_memory()?;
    assert_eq!(memory.messages().last().map(|m| &m.content), Some(&answer));
    let next = Session::open(store, id).await?;
    next.close().await?;
    Ok(())
}
```

Use `Session::create` for an empty context. For an advanced agent, pass
the session to `EngineContext::from_session(client, session, tools, model)`.
A session supplies both initial memory and its recorder. A second memory,
system prompt or recorder is a build error. Each session accepts one
active run. `agent.flush().await` waits for earlier commits without duplicating
messages. `agent.close().await` drains the writer and releases its lease.

`load_trajectory` reads up to a fixed sequence. Use `history.run(run_id)`
to inspect one invocation. Tool results arrive in completion order. A group
marker publishes the assistant and paired results in request order. Reopening
repairs a missing marker if every result exists. `StoreError::Pending`
identifies unresolved calls. Never retry tools automatically on recovery.

### Versioned context edits

The engine writes one live `Memory`. Choose a short read for status displays
or an explicit copy for work that spans an await.

```rust
let count = agent.memory().with_read(|memory| memory.len())?;
let copy: Memory = agent.memory().read()?;
```

`with_read` borrows the context under a read lock. Keep the closure short
and synchronous, and avoid re-entering the handle. `read` clones the whole
conversation. Changes to that copy stay local. Each entry in `messages()`
has a matching ID and revision in `references()` for edits and replay.

A shared handle may be attached to one engine. Give hooks and subagents
`session.shared_memory()` when assembling a session-backed agent.
After attachment, readers from either session follow the agent across
`switch_session` calls. Earlier copies remain independent.
A failed hint queue binding leaves fresh memory available for another build.
A successful build reserves its memory permanently, even after shutdown.

Return a patch from an editing callback such as `AgentHook::before_llm_call`. Async hooks share a working copy until a patch changes the context. Each hook sees the preceding
hook's confirmed changes. The engine validates the session ID, version,
references and complete tool groups before writing a delta. Failed writes
stop dispatch. Stale proposals return `ContextError::Stale`. A request records the version
actually used. An unchanged marked block produces no event.

```rust
use agent_oxide::{AgentError, AgentHook, HookContext, Memory, memory::ContextPatch};

struct WorkspacePrompt;

#[agent_oxide::async_trait]
impl AgentHook for WorkspacePrompt {
    async fn before_llm_call(&self, _: &str, snapshot: &Memory, _ctx: &mut HookContext<'_>)
        -> Result<Option<ContextPatch>, AgentError>
    {
        Ok(snapshot.system_patch(
            "workspace", "[WORKSPACE]", vec!["[WORKSPACE] Use Rust 2024.".into()],
        )?)
    }
}
```

For idle application actions use `agent.memory_mut().apply_patch(patch).await?`.
`agent.memory_mut().clear().await?` retires active references and keeps the
history. Creating a new session allocates a different UUID. Use
`handle.send(UserCommand::Run(text))?` during a run.
Agent Kit accepts a prepared session through `BuildConfig::session`. Seed
the blueprint prompt when creating it. Restored sessions own their prompt.

### JSONL sessions

To keep sessions across restarts, replace the store in the example above with
`Arc::new(agent_oxide::jsonl::JsonlStore::default())`. Each session has one
`.agent/sessions/<uuid>.jsonl` file. Use `JsonlStore::new(directory)` for
a custom directory. Save the UUID and use `Session::open` with a fresh store
after restart. Keep the directory private. Prompts and tool output are plaintext.

The filesystem must support hard links and file locks. A live writer owns an
exclusive OS lock. Read through a clone of its store to see confirmed batches.
An independent open can return `StoreError::Busy`. An append is acknowledged
after file sync. Unix also syncs directory entries. Windows provides no
portable directory flush guarantee. Each versioned batch has a CRC32 checksum
and a 16 MiB limit including the newline. `with_max_batch_bytes` can lower it.

If confirmation is lost, retry the identical batch with its original ID.
A writer reopening a valid prefix saves any unterminated final fragment to a
unique `.partial` file before truncation. A corrupt complete frame stops
recovery. Preserve the file for diagnosis.

Send `UserCommand::CancelGeneration` and await the run before reusing the
agent. The command cancels model waits, releases registered approvals and
allows dispatched tools to finish. Its state resets automatically. The older
`EngineContextBuilder::cancellation` signal still requires a caller reset.
Use `Agent::switch_session` only after draining old work. It replaces shared
memory, clears pending hints and awaits the previous writer's close.
A close error at that point leaves the new session installed.

### SQLite sessions

Enable `persistence-sqlite` to build the bundled SQLite driver. The default
build has no database dependency. Open a local file in an existing private
directory and share the store across sessions.

```rust
use agent_oxide::{persistence::Session, sqlite::SqliteStore};
use std::sync::Arc;

async fn resume() -> Result<(), Box<dyn std::error::Error>> {
    let store = Arc::new(SqliteStore::open("sessions.db").await?);
    let session = Session::create(store.clone()).await?;
    let id = session.id();
    session.close().await?;
    let reopened = Session::open(store, id).await?;
    reopened.close().await?;
    Ok(())
}
```

Each open starts one worker thread. A transaction commits records, the batch
ID and the session title and tail together. SQLite uses WAL with full sync
and waits up to 500 ms for a busy lock. Another writer for the same session
gets `StoreError::Busy`. Retry an uncertain commit with the original batch.

Keep the database, WAL, shared memory and adjacent `sessions.db.locks/`
directory private. Message bodies are plaintext. Use a single path per
database without hard-link aliases. Leave lock files in place across restarts.
Close agents before moving the database and use SQLite-aware backups.

### Session format and masked archives

Use `Session::open` for native sessions. Replay requires complete dispatch,
timing and tool execution records. Old JSON imports and histories containing
direct user tool requests are unsupported. Applications can run local commands
under their own policy and submit the results through a context patch.

Use `Session::create_with_policy(store, messages, BodyPolicy::Mask)` for a
metrics-only archive. The storage copy replaces message bodies, reasoning,
participant names, call arguments and titles. Live hooks, observers, model
requests and tools still receive original data. Model and tool names, IDs,
patch origins, finish metadata and timings remain visible. Keep metadata
free of secrets. This policy neither encrypts files nor covers external logs.
`load_trajectory` remains available. Both `Session::open` and
`restore_memory` reject masked archives. Normal sessions store full bodies by default.

## Defining tools

Annotate a struct with `#[tool]` — the macro generates the `Tool` trait
impl and lazily derives a JSON Schema from the args type:

```rust,ignore
use agent_oxide::prelude::*;
use agent_oxide::tools::{Progress, ProgressStream, ToolError};
use schemars::JsonSchema;
use serde::Deserialize;

#[derive(JsonSchema, Deserialize)]
#[serde(deny_unknown_fields)]
struct EchoArgs {
    /// The text to echo back.
    pub text: String,
}

#[tool(name = "echo", description = "Echo the input text back unchanged.", args = EchoArgs)]
pub struct EchoTool;

impl EchoTool {
    fn execute_stream(&self, args: EchoArgs, _ctx: &ToolContext) -> Result<ProgressStream, ToolError> {
        Ok(ProgressStream::done(args.text))
    }
}
```

> `#[tool]`, `#[derive(Agent)]` and `#[agent_impl]` expand to absolute paths
> rooted at `::agent_oxide`. Declare `agent_oxide` as a **direct** dependency
> under that name, even if a local module shares the name.

## Architecture

### Overview

- **Engine** — the ReAct loop runs in a dedicated Tokio task; hooks
  (`AgentHook`) observe or intercept every lifecycle event; streaming
  `AgentEvent`s power real-time UIs.
- **Sandbox** — 5-layer defense: path sandboxing (`WorkspaceFs`), command
  classification (`ShellFilter`), quota orchestration (`SandboxHook`),
  environment sanitization, and a process watchdog — the execution
  layers ship wired as the in-library `ShellTool` / `ShellRunner`.
- **Compaction** retains original tool outputs and summaries in session
  history while updating the active context through versioned patches.
- **Persistence** records confirmed batches through an attached session.
  Choose `InRAMStore`, `JsonlStore` or the optional `SqliteStore` when creating or reopening it.
- **Skills** — `.md` files with YAML frontmatter discovered at startup;
  `SkillTool` lets the LLM load one by name, `SkillHook` injects active
  skills as System messages.
- **Agent Kit** — NOOA (NVIDIA OO Agents-style) ergonomics: class-doc =
  system prompt, sync methods = tools, async methods = LLM generations.

Rust 2024 edition with Tokio. Use native RPITIT for generic providers. For dynamically dispatched hooks,
use `#[agent_oxide::async_trait]` when overriding async methods.

### Workspace structure

```text
agent_oxide/
├── Cargo.toml              # [package] agent_oxide + [workspace]
├── agent_oxide-macros/     # proc macros: #[derive(Agent)], #[agent_impl], #[tool]
├── src/
│   ├── lib.rs              # module tree + prelude; re-exports core/* and extensions/*
│   ├── core/               # engine layer (layer 3 of the four-layer architecture)
│   │   ├── provider/       # LLMClient trait + shared types
│   │   ├── deepseek/       # DeepSeekClient — implements LLMClient
│   │   ├── tools/          # Tool trait, ToolRegistry, ProgressStream
│   │   ├── memory/         # Memory buffer, PendingHints
│   │   ├── util/           # Shared utilities (iso8601_now)
│   │   ├── engine/         # Agent (ReAct loop), AgentHook trait, AgentEvent, ResponseRouter
│   │   ├── events/         # Session and run IDs, observers, recorder contracts
│   │   ├── persistence/    # Session, writer contracts and replay
│   │   ├── in_ram/         # InRAMStore, the process-local reference backend
│   │   ├── sqlite/         # Optional SQLite session store and worker thread
│   │   ├── jsonl/          # JsonlStore, locked append-only session files
│   │   └── observability/  # RunMetrics, RunSnapshot and TracingObserver
│   └── extensions/         # optional capabilities layered on the engine
│       ├── skills/         # SkillDef, SkillRegistry, SkillTool, SkillHook
│       ├── compact/        # MicroCompactHook + MacroCompactHook
│       ├── subagent/       # SubagentTool — spawn child agents as tools
│       ├── sandbox/        # Sandbox runtime — WorkspaceFs, ShellFilter, SandboxHook, ShellTool, ShellRunner
│       └── agent_kit/      # NOOA — NVIDIA OO Agents-style ergonomics
├── examples/               # NOOA examples (feedback / inventory / note-taking) + full_stack_agent (core API)
└── docs/
    ├── beginner-developer-guide.md
    ├── core-architecture.zh-CN.md
    ├── sandbox-architecture.md
    ├── agent-kit-guide.md
    ├── nooa-agent-guide.md
    ├── harness-ui-guide.md
    └── migration-guide-0.9.0-to-0.10.0.md
```

> The public API is flat: every module in `src/core/` and `src/extensions/`
> is re-exported at the crate root, so users write `agent_oxide::provider`,
> `agent_oxide::sandbox`, etc. — the `core/`/`extensions/` split is purely
> an internal organization.

### Module dependency graph

```text
provider (no internal deps)   util (no internal deps)   skills (no internal deps)
    ↑                            ↑
    ├── deepseek ────────────────┘
    ├── tools ─────── (uses provider)
    ├── memory ────── (uses provider)
    ↑
    └── engine ────── (uses provider + tools + memory + events)
            ↑
hooks ─────────────── (uses provider + memory + engine + util)
persistence ───────── (uses provider + engine + memory + deepseek + util)
observability ─────── (uses events + provider)
sandbox ───────────── (uses engine + memory + provider + util)
subagent ──────────── (uses provider + tools + engine + memory + observability + util)
agent_kit ─────────── (uses provider + tools + engine + memory)

proc macros (agent_oxide-macros) — generate code against `::agent_oxide::` paths
```

### Key patterns

#### `LLMClient` trait

Abstraction over LLM providers. Uses Rust 2024 native async fn (NOT
`#[async_trait]`). `DeepSeekClient` is the reference implementation.
Implement this trait to support a new provider.

#### `Tool` trait

The synchronous, object-safe `execute_stream()` returns `Err(ToolError)` if
the tool cannot start. Once started, emit zero or more `Progress::InProgress`
updates and finish cleanup before sending exactly one `Progress::Done(String)`
or `Progress::Failed(String)`. The engine stops at the first terminal event.
Closing early fails the call. Empty success output is valid. Failure text
reaches the model, UI and configured recorders, so omit sensitive details.
Shell reports normal exit codes (including nonzero codes) as observations.
Timeouts, signal termination and runner errors fail the call.

#### Protecting sensitive tool errors

By default the agent shares tool errors and caught panic messages with the
model, failure hooks, UI and configured recorders. Details can help the model
correct a request, but may expose credentials, connection strings or user data.
Remove secrets at the source or override `Tool::filter_error(&self, error: String) -> String`.
For a struct using `#[tool]`, set `error_filter` to a function path or use
`self.redact` for an inherent method that reads the tool's own configuration.

```rust
fn redact_billing_error(_error: String) -> String {
    "Billing lookup failed. Verify access before retrying.".into()
}

#[tool(name = "billing", description = "Look up a bill", args = BillingArgs,
       error_filter = redact_billing_error)]
struct BillingTool;
```

The engine applies the tool's filter once per execution failure before
delivery. It covers `ToolError`, `Progress::Failed` and caught tool panics.
A filter panic produces a fixed message. The policy follows the tool when
another agent reuses it. Protect arguments, approval messages, progress,
successful outputs and local panic logs separately. Direct registry calls
bypass the engine's filtering step.

Each call has its own `ToolContext`. The engine passes the same context to
`AgentHook::before_tool_call` and `Tool::execute_stream`. Use
`ctx.request_intervention(title, description, options, timeout).await` in
the approval hook or clone the context into an async progress stream.
The tool result records the request ID, elapsed time and outcome.
Under Tokio the engine runs synchronous tool startup on the blocking pool.
Keep stream polling nonblocking and finish all work before the terminal event.
For direct calls without a UI, pass a fresh `&ToolContext::default()` as
the last argument to `ToolRegistry::execute_stream`.

#### `#[tool]` proc macro

Annotate a struct with `#[tool(name = "...", description = "...", args = ArgsType)]`.
Generates `Tool` trait impl — the struct must define an inherent
`execute_stream(&self, args: ArgsType, ctx: &ToolContext) -> Result<ProgressStream, ToolError>`.
JSON Schema is lazily generated from `ArgsType` via `schemars`.

> Generated tool implementations use `::agent_oxide::tools` and
> `::agent_oxide::serde_json` from the direct dependency.

#### `AgentHook` trait — 10 lifecycle callbacks

All have default no-ops. Naming convention:

| Prefix | Meaning |
| ------ | ------- |
| `on_<event>` | Pure notification — cannot intervene |
| `before_<action>` | Can intervene — return `Err` to block |
| `after_<action>` | Observe a completed operation or propose an edit at a documented boundary |

Lifecycle notifications and tool callbacks receive a session ID.

- `on_run_start(&str, user_input: &str, memory: &SharedMemory, ctx: &mut HookContext<'_>)`
- `on_run_finish(&str, outcome: &RunOutcome, memory: &SharedMemory, ctx: &mut HookContext<'_>)`
- `on_step_start(&str, step: usize, max_steps: usize)`
- `before_llm_call(&str, &Memory, &mut HookContext<'_>)` runs once per step before request construction.
- `after_llm_call(&str, &Message, &Memory, &mut HookContext<'_>)` runs after a final or length-limited reply enters memory.
- `on_llm_retry(&str, attempt: usize)` runs after backoff, immediately before each retry (first retry is attempt 2).
- `on_llm_end(&str, response: &Message)`
- `on_llm_error(&str, error: &ProviderError, attempt: usize, will_retry: bool)`
- `async fn before_tool_call(&self, session_id: &str, tool_call: &ToolCall, ctx: &ToolContext) -> Result<(), AgentError>`
- `on_tool_finish(&str, tool_call: &ToolCall, outcome: ToolOutcome<'_>)`

Each hook that approves a call receives one synchronous finish notification
on normal completion, cooperative cancellation or recorder failure. A hook
that vetoes a call handles its own cleanup. Later hooks are skipped. Dropping
the run future can prevent cleanup, so use cooperative cancellation.

| Outcome | Meaning | Sandbox quota |
| --- | --- | --- |
| `Success(output)` | The tool returned a successful observation | Charge |
| `Failed(error)` | The tool entered `execute_stream` and failed or panicked | Charge |
| `Rejected(reason)` | A later hook denied approval | Refund |
| `Aborted(reason)` | The approved call never entered the tool | Refund |

An unknown tool counts as a request but contributes no execution time,
call count or execution error. Confirmed intents still receive paired
results. A pre-execution abort uses `ToolStatus::Failed` with no elapsed time.

The two editing callbacks above return `Result<Option<ContextPatch>, AgentError>`.
Return `Ok(None)` to skip an edit. The engine awaits each hook and confirms
its patch before the next hook reads memory. Errors stop the run. Editing
history leaves streamed tokens and the answer returned by `run` unchanged.
`on_llm_end` still observes every successful model response immediately.
Individual tool callbacks retain their approval and notification roles.
Run start and finish are also asynchronous. Release lock guards before awaiting I/O.

#### `AgentEvent` stream

Single `mpsc::unbounded_channel`. Variants:

| Event | When |
| ----- | ---- |
| `RunStarted { session_id, run_id, user_input }` | New task begins |
| `Token(String)` / `ReasoningToken(String)` | LLM output streaming |
| `ToolCallStart { id, name }` | Tool name known before args |
| `ToolCall { id, name, arguments, origin }` | Before tool execution |
| `ToolSuccessful { id, name, output }` | Tool completed |
| `ToolRejected { id, name, reason }` | Hook blocked tool |
| `ToolFailure { id, name, error }` | Tool execution failed |
| `ToolProgress { id, name, message }` | Real-time progress |
| `InterventionRequired(InterventionRequest)` | Hook needs user decision |
| `RunCompleted { answer }` | Success |
| `RunFailed { error }` | Error |
| `Cancelled` | User cancelled |
| `Done` | Sentinel — always last |

The engine emits `CallOrigin::Llm` for tool requests. A harness can use
`CallOrigin::User` to display its own local commands in the UI.

#### `AgentBuilder` vs `EngineContextBuilder`

- `Agent::builder(client, model)` — simple API: auto-creates Memory, seeds
  system prompt, collects tools into ToolRegistry.
- `EngineContext::builder(client, memory, tools, model)` — advanced API:
  supply Memory and ToolRegistry explicitly, configure hooks, max_steps,
  max_retries, streaming, pending_hints.

#### Two-tier compaction (compact crate)

1. **MicroCompact** replaces eligible old results with new placeholder
   revisions. Pass your tool names and retention count to `MicroCompactHook::new`.
   Use `.with_formatter(describe_tool_call)` to describe calls from the tool
   name and raw JSON arguments. A missing formatter or `None` result uses the
   generic placeholder.
2. **MacroCompact** summarizes older history above the token threshold.
   It expands the retained suffix to keep whole tool groups together.
   Empty or failed summaries leave the context intact. Replay uses saved
   summaries and never calls a model.

[micro_compact.rs](src/extensions/compact/micro_compact.rs) defines
`DEFAULT_KEEP_RECENT_TOOL_OUTPUTS`. [macro_compact.rs](src/extensions/compact/macro_compact.rs)
defines `DEFAULT_COMPACT_TOKEN_LIMIT`, `DEFAULT_COMPACT_CHAR_LIMIT` and
`DEFAULT_KEEP_LAST_N`. Import both hooks and their constants from `agent_oxide::compact`.

#### Sandbox (defense in depth)

| Layer | Component | Role |
| ----- | --------- | ---- |
| 1 | `WorkspaceFs` | Path sandbox — canonicalization, file-size caps, extension blocklist, hidden-file protection, binary detection, TOCTOU re-check; read-only roots are readable but never writable |
| 2 | `ShellFilter` | Command classification — auto-approve, deny patterns, prompt user for rest |
| 3 | `SandboxHook` | Orchestrator — checks quotas, classifies commands, prompts user via `InterventionRequired` + `ResponseRouter`, writes audit log |
| 4 | `EnvSanitizer` | Clears dangerous env vars before spawning child processes |
| 5 | Watchdog | Kills process tree on timeout (`taskkill /F /T` on Windows) |

Layers 4–5 plus bounded output capture and the second-pass policy check
are composed into the in-library `ShellTool` / `ShellRunner` — register
`ShellTool` to get the full chain without hand-wiring. Use
`ToolApprovalMode::DenyUnapproved` when `ShellTool` runs without
`SandboxHook` in the hook chain.

Config: `SandboxConfig::load(path)` — path provided by the caller; safe
defaults if the file is missing. Shell output is capped at **100 KB**
(enforced at read time). Default audit log path: `.agent/audit.jsonl`
(relative to workspace root). The sandbox logs decisions and status codes
without command text, tool arguments, results or denial reasons.

`SandboxHook` reserves one operation per approval, including calls in the
same batch. A shared `ResourceTracker` counts successful and failed calls
across runs by session ID in memory. Rejected and abandoned reservations
are refunded. Call `finish_session` on the tracker after retiring a session
if the tracker outlives it.

#### Run metrics and structured tracing

Register `Arc<RunMetrics>` through `.metrics(metrics.clone())` on either
builder or Agent Kit's `BuildConfig`. Read `metrics.snapshot()` from the UI.
Each confirmed run start resets the counters. To reproduce a completed run
from its trajectory, use the same reducer on that run's ordered events.

```rust
use agent_oxide::observability::RunSnapshot;
let snapshot = RunSnapshot::from_events(history.run(run_id).map(|(_, event)| event));
let tokens = snapshot.totals();
```

`steps` counts loop iterations. `llm_calls` counts first dispatches and
`attempts` includes actual retries. Cancelling a planned backoff adds no
retry. Model time includes trailing usage chunks. Tool time sums individual
executions, excludes policy approval, and can exceed wall time for parallel
tools. A declined request contributes only to requests and rejections.

`direct`, `auxiliary` and `children` separate main model, hook and child
usage. Each category tracks missing samples. A failed connection with no
response has no usage sample. Child summaries travel with the parent tool
result. Each run and model callback that supports generation receives its own `&mut HookContext<'_>`.
Call `ctx.generate(request).await` to use the registered client. The framework
measures each completed request, including provider errors, without consuming
a main-loop step. Await requests in sequence. Cancelling the callback discards
its unpublished records. Direct calls to an unrelated SDK bypass this tracking.

The request chooses the model. The registration chooses the client. For example,
both of these agents use Pro for the main dialogue and Flash for summaries.

```rust,ignore
use agent_oxide::{Agent, compact::MacroCompactHook};

let shared = Agent::builder(main_client, "deepseek-v4-pro")
    .hook(MacroCompactHook::new("deepseek-v4-flash", 100_000, 10))
    .build()?;

let separate = Agent::builder(another_main_client, "deepseek-v4-pro")
    .hook_with_client(
        MacroCompactHook::new("deepseek-v4-flash", 100_000, 10),
        summary_client,
    )
    .build()?;
```

Both builders and Agent Kit's `BuildConfig` support `hook_with_client`.
The override stays with that hook in registration order. Override
`AgentHook::name` for a stable purpose label such as `"compaction"`.
The default uses the Rust type name. For standalone hook tests, pass
`&mut HookContext::new(&client)` to supply a mock provider.

Add `.observer(Arc::new(TracingObserver))` separately for structured lifecycle
logs. The application installs the subscriber. The adapter omits message text,
arguments and results. Session files still contain the bodies needed for replay.

#### Markdown definition diagnostics

Use `SkillRegistry::discover_with_diagnostics` or
`SubagentRegistry::discover_with_diagnostics` to inspect file errors and
warnings alongside the registry. Both loaders first parse standard YAML.
If a plain description fails at an unquoted colon followed by a space,
they retry in memory with just that line quoted. An apparent Rust attribute
in a trailing YAML comment produces a warning and keeps YAML semantics.
Use `description: >-` and indent the text by two spaces to preserve literal
`#[tool]` and `diff: checks`. Invalid files are skipped independently.
The original `discover` methods log the same issues and return only the registry.

#### Skills system

`SkillRegistry` (src/extensions/skills) discovers and parses `.md` skill files
(YAML frontmatter + body) from user-configured skill directories. The
framework ships the full activation loop: `SkillTool` lets the LLM load a
skill by name (writing it into the shared `ActiveSkills` state), and
`SkillHook` injects active skills as System messages before each model call.
Give each agent its own `ActiveSkills` map and share it with its tool and hook.
`SkillHook::new` seeds the first fresh session from that map, restores saved
blocks on reopen and replaces the map on the first model call after a switch.
Use `SkillHook::global` when sessions should share the application's selection.

#### Subagent boundaries

`inherit_context_messages` is a hard upper bound. A tool exchange that would
be split at the boundary is omitted. The child receives allowed tools but
has its own hook chain. Install any required approval, quota and audit hooks
with `SubagentTool::with_child_hooks`. Child progress offers no reply channel,
so interactive requests return `InterventionError::Disconnected`. Treat this
as a denial when a tool needs approval.

#### Persistence

See [JSONL sessions](#jsonl-sessions) for storage and recovery. The
[full-stack example](examples/full_stack_agent.rs) seeds a session once,
registers compaction hooks and awaits writer shutdown.

#### Agent Kit (NVIDIA OO Agents style)

`#[derive(Agent)]` + `#[agent_impl]` macros map the NOOA (NVIDIA OO Agents)
paradigm onto the core API: class doc = system prompt, sync methods =
tools, async methods = LLM generations, Pydantic-style returns = structured
output. See the NOOA section above and `docs/agent-kit-guide.md`.

#### User commands

See the [two-turn example](examples/agent_handle.rs). Start a managed conversation with `agent.spawn()?`. Give a clone of the
handle to the UI. Every submitted prompt uses `Run`, even during generation.

```rust
let (handle, mut events) = agent.spawn()?;
handle.send(UserCommand::Run("Review the project".into()))?;
while let Some(event) = events.recv().await {
    match event {
        AgentEvent::Token(text) => print!("{text}"),
        AgentEvent::Done => break, // End of this turn only.
        _ => {}
    }
}
handle.shutdown().await?;
```

| Input | Effect |
| --- | --- |
| `UserCommand::Run(text)` | Start a turn when idle. During a turn, accept messages in order at the next safe request boundary. |
| `UserCommand::CancelGeneration` | Stop model waits, release approvals and drain dispatched tools. |
| `UserCommand::InterventionResponse { request_id, response }` | Answer one pending approval or question. |
| `UserCommand::ClearContext` | Stop the current turn and clear messages and pending input before later commands. |
| `UserCommand::Shutdown` | Stop accepting input and drain the worker. Await `handle.shutdown()` for the result or `handle.shutdown_detailed()` for typed primary and cleanup errors. |

Messages received during inference never interrupt the model or split tool groups.
After a final answer, the oldest pending prompt starts another turn automatically.
Other queued messages join it in FIFO order. A successful send acknowledges
submission. Read the event stream through successive `Done` markers for outcomes.
Dropping all handles also requests shutdown.

For an existing event channel, use `agent.spawn_with_events(tx)?`. Direct
`run` and `run_with_events` callers retain control of starting turns. Their
`agent.commands()` handle can queue text during a run but cannot start a
background worker, clear context or shut down a caller-owned agent.

The agent provides the event sender and reply router to each tool context.
Use `spawn`, `spawn_with_events` or `run_with_events` for interactive runs.
Awaiting a request leaves the runtime free to process UI commands on the same
thread. Enable Tokio timers for interactive calls. A missing or closed event
channel returns `InterventionError::Disconnected`. Dropping the request future
withdraws its route. Late or duplicate replies are rejected.
Use `.response_router(router)` only to supply a custom per-agent router.
See `examples/full_stack_agent.rs`.

#### `ResponseRouter`

Maps `request_id` → `tokio::sync::oneshot::Sender<InterventionResponse>`. Multiple components
can need user intervention simultaneously — each registers its own channel.
The consuming application routes responses back through the router.

### Build & Test

```bash
cargo build                        # debug build (umbrella crate)
cargo build --all                  # build all workspace crates
cargo build --release              # release build
cargo test --all                   # run all tests
cargo test -p agent_oxide          # one crate's tests
cargo test -p agent_oxide <name>   # single test by name substring
cargo clippy --all                 # lint all crates
```

Tests are **inline** (`#[cfg(test)] mod tests { ... }`) co-located with source
— no separate `tests/` directories.

## Environment

| Var | Purpose |
| --- | ------- |
| `DEEPSEEK_API` | DeepSeek API key (required by the `deepseek` client) |
| `BASE_URL` | API base URL (default `https://api.deepseek.com`) |

## Documentation

| Doc | For |
| --- | --- |
| [贡献者架构导读（中文）](docs/core-architecture.zh-CN.md) | Follow one offline test through the ReAct loop, parallel tools, event delivery and session recovery |
| [beginner-developer-guide.md](docs/beginner-developer-guide.md) | Build your first AI agent in 10 minutes — no prior agent experience needed |
| [Archived senior developer guide](https://github.com/Nie-Tianyi/agent_oxide/blob/cf49f0c7122f8c75d98cdf0836d114d49c5e450f/docs/senior-developer-guide.md) | In-depth reference for experienced Rust developers — internals, trait implementations, advanced patterns, design decisions |
| [sandbox-architecture.md](docs/sandbox-architecture.md) | Sandbox architecture — the full security check chain of an LLM tool call |
| [agent-kit-guide.md](docs/agent-kit-guide.md) | NOOA full reference — macros, strategies, structured output, `into_agent` |
| [nooa-agent-guide.md](docs/nooa-agent-guide.md) | Step-by-step tutorial — define your first NOOA agent, one concept at a time |
| [harness-ui-guide.md](docs/harness-ui-guide.md) | Build your own Harness (orchestration, SKILLs, plugins) and UI layers with the core APIs |
| [0.9 to 0.10 migration](docs/migration-guide-0.9.0-to-0.10.0.md) | Sessions, hook changes, tool failures and async approvals |
| [0.7 to 0.9 migration](https://github.com/Nie-Tianyi/agent_oxide/blob/cf49f0c7122f8c75d98cdf0836d114d49c5e450f/docs/migration-guide-0.7.0-to-0.9.0.md) | Async hooks, response validation, retries and cancellation |
| [migration-guide-0.5.1-to-0.6.0.md](https://github.com/Nie-Tianyi/agent_oxide/blob/cf49f0c7122f8c75d98cdf0836d114d49c5e450f/docs/migration-guide-0.5.1-to-0.6.0.md) | Upgrade downstream crates from 0.5.1 to 0.6.0 — every breaking change with before/after code |

## License

MIT OR Apache-2.0
