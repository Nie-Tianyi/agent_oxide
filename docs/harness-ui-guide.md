# Building the Harness and UI Layers

> **Goal:** build the two user-owned layers of the four-layer architecture —
> the **Harness** (multi-agent orchestration, SKILLs, plugins) and the **UI**
> (TUI / GUI / CLI / WebUI) — with the ordinary core APIs: `Agent::builder`,
> hooks, the `AgentEvent` stream, and `UserCommand`. No proc macros
> involved.

| Layer | Contents | Built here |
| ----- | -------- | ---------- |
| 1 — UI | TUI / GUI / CLI / WebUI | this guide, Part II |
| 2 — Harness | multi-agent orchestration, SKILLs, plugins | this guide, Part I |
| 3 — Agent core | memory, tools, agent loop, hooks | provided by `agent_oxide` |
| 4 — LLM client | `LLMClient` trait, DeepSeek client | provided by `agent_oxide` |

The core APIs you will use:

- `Agent::builder(client, model)` / `EngineContext::builder(...)` — assemble
  an agent with tools, memory, hooks, and loop limits.
- `AgentHook` — the 12-callback lifecycle interface.
- `AgentEvent` — the streaming event channel that drives any UI.
- `UserCommand` — cancel, queue a hint or answer a pending intervention through `agent.commands()`.
- `SkillRegistry` / `SubagentTool` / `SharedMemory` — harness building blocks.

## Part I — The Harness layer

The harness is the policy layer between the UI and the agent core: which
tools an agent gets, which plugins run, how skills are loaded, and how
multiple agents cooperate. Everything below is assembled with
`Agent::builder`.

### 1. Plugins: hooks are your plugin point

```rust,ignore
use agent_oxide::prelude::*;

let agent = Agent::builder(client, "deepseek-chat")
    .session(session) // already seeded with the system prompt
    .tool(ReadTool::new(workspace))
    .tool(ShellTool::new())
    .hook(SandboxHook::new(shell_filter, tracker, audit_logger))
    .max_steps(50)
    .build()?;
```

Session recording is installed by the builder. Hooks have default
implementations and can be registered independently.

| Callback | Can intervene? |
| -------- | -------------- |
| `on_run_start` / `on_run_finish` | observe |
| `on_step_start` | observe |
| `on_llm_retry` / `on_llm_end` / `on_llm_error` | observe |
| `before_llm_call`, `after_llm_call` | return a versioned edit or error |
| `before_tool_call` | Await approval and return `Err` to reject the call |
| `on_tool_finish` | Match `ToolOutcome::Success`, `Failed`, `Rejected` or `Aborted` for calls this hook approved |

Two rules to remember:

- Hooks run in **registration order** — order matters when hooks depend on
  each other (e.g. run cheap policy checks before sandbox approval).
- The engine awaits `on_run_start`, the two editing callbacks and `on_run_finish` one hook at a time.
- These four callbacks receive a final `&mut HookContext<'_>`. Use `ctx.generate(request).await` to include a model call in auxiliary usage without advancing the step counter. Use `.hook_with_client(hook, client)` for a dedicated provider.
  Use `.await` for model calls and release any lock guards first.

For run counters, register an `Arc<RunMetrics>` with `.metrics(metrics.clone())`.
An optional `.observer(Arc::new(TracingObserver))` emits structured lifecycle
logs. Read `metrics.snapshot()` on each frame. The event history for a run
can be checked with `RunSnapshot::from_events(history.run(id).map(|(_, event)| event))`.

### Provider error visibility

The harness decides how much detail each audience sees. For example, an
authorized developer console might show the provider's explanation for a
rate limit. A customer-facing app might offer a retry and a support reference
using the `run_id` from `RunStarted`.

[`ProviderError::Api`](../src/core/provider/error.rs) includes the response
body in its formatted text. A provider may echo user input or internal URLs.
Direct callers can match `AgentError::Provider(ProviderError::Api { status, .. })`
to choose a message by status. In `AgentEvent::RunFailed { error }`, the
error is already a string. Apply the display policy before forwarding it to a browser or API
client. Review hook logging separately. `on_llm_error` can see attempts
that will be retried, and `on_run_finish` can receive the formatted error.

**Subagents can pass errors to the parent model.** `SubagentTool` converts a
child failure to a tool result. By default the text can reach `ToolFailure`,
the next parent model request and full session history even if the parent
run succeeds. To limit these copies, supply a child `LLMClient` that removes
private details from generation, stream setup and stream item errors while
preserving error variants and status codes for retries. `BodyPolicy::Mask`
only changes the stored copy. [Tool error filters](runtime.md#protecting-sensitive-tool-errors)
apply to tool failures and leave direct model errors and progress untouched.

To test your policy, have a mock `LLMClient` return a unique, harmless marker
in an API error body. Run it both directly and as a child. Check the UI,
logs, next parent request and saved tool results for the marker.

### 2. SKILLs: SkillRegistry

Skills are `.md` files (YAML frontmatter + body) discovered at startup:

```rust,ignore
use agent_oxide::skills::SkillRegistry;

let registry = SkillRegistry::discover(&[project_skills_dir, user_skills_dir]);
for skill in registry.list() {
    println!("{} — {}", skill.name, skill.description);
}
```

Each `SkillDef` carries `name`, `description`, and `content` (the markdown
body). The framework ships the full activation loop — your harness only
wires the pieces together:

1. **`SkillTool`** — the LLM calls `skill(name)` to activate one; it writes
   the content into the shared `ActiveSkills` state, and
2. **`SkillHook`** proposes one versioned edit in `before_llm_call` when
   the active set changes. Restore its shared state from named skill blocks
   before starting the next turn.

```rust,ignore
use std::sync::Arc;
use agent_oxide::skills::{ActiveSkills, SkillHook, SkillRegistry, SkillTool};

let registry = Arc::new(SkillRegistry::discover(&[project_skills_dir, user_skills_dir]));
let active: ActiveSkills = Arc::new(std::sync::RwLock::new(HashMap::new()));

// Advertise available skills in the system prompt (None if none discovered).
if let Some(section) = registry.system_prompt_section() {
    system_prompt.push_str(&section);
}

let agent = Agent::builder(client, model)
    .tool(SkillTool::new(registry, active.clone()))
    .hook(SkillHook::new(active))
    .build()?;
```

`system_prompt_section()` renders the available-skill list (name +
description, sorted) — this is what the tool description's "available
skills listed in the system prompt" refers to.

### 3. Multi-agent orchestration: subagents and shared memory

**Delegation** — `SubagentTool` spawns an isolated child agent for complex
sub-tasks. Subagents are defined as Markdown files with YAML frontmatter
(`agents/*.md`, Claude Code style) and discovered at runtime; each
definition becomes its own tool named after the definition, with the
definition's `description` as the routing signal the parent LLM sees:

```rust,ignore
use agent_oxide::subagent::{SubagentRegistry, register_subagents};
use std::path::PathBuf;

let subagents = SubagentRegistry::discover(&[PathBuf::from("./agents")]);

let agent = register_subagents(
    Agent::builder(client.clone(), model),
    client,
    &subagents,
    &parent_registry, // parent tools WITHOUT subagent tools — recursion guard
    parent_memory.clone(),
    model,            // fallback model for defs without `model:`
)
.build()?;
```

A single definition can be wired directly via `SubagentTool::new(client,
def, &parent_registry, parent_memory, model)` — e.g. `registry.by_name("x")`.
See the [definition fields](../src/extensions/subagent/def.rs) for the current
format and the [archived subagent migration guide](https://github.com/Nie-Tianyi/agent_oxide/blob/cf49f0c7122f8c75d98cdf0836d114d49c5e450f/docs/subagent-migration-guide.md)
for the 0.6.2 → 0.7.0 migration steps.

**Collaboration** uses a single writer per session. To hand a conversation
to another agent, close the owner, reopen by UUID, and pass the restored
session to the next builder. For parallel child agents, use a read-only
parent handle. The subagent copies only the requested non-system messages.
For UI counters use `reader.with_read(|memory| memory.len())?`. Keep the
closure short and synchronous. Use `reader.read()?` to copy all messages
when the view must survive across awaits.

### 4. A recommended full harness

See the [full-stack example](../examples/full_stack_agent.rs) for session
creation, shared read handles, tools, compaction and shutdown. Queue user
actions against the originating session. Before switching, cooperatively
stop the run, release approvals and wait for tool results and writer
confirmation. Refresh the UI after the handoff succeeds.

### Recovery and migration

Keep startup and interactive switching separate. When a saved ID is supplied,
open it directly. Keep the workspace seed for a future new conversation.
Validate saved tool state before the handoff. Confirm the new ID to the UI
after the switch. A failed close must reach the caller even if the new
session is already installed.

Use `SessionMetadata::origin` to exclude masked archives from the resume picker.
Run local application commands in the harness and pass their results through
`before_llm_call` when the next request should include them.

On hard interruption, a UI may never receive `Done`. After the old writer
has exited, inspect `Trajectory::unfinished_runs()`. If `Session::open`
reports `StoreError::Pending`, surface each unresolved call and its intent flag.
An external effect may already have happened. Do not automatically execute
that call again. A missing group marker can be repaired when all results exist.

Full sessions persist sensitive data. For metrics-only collection select
`BodyPolicy::Mask` at creation. It covers stored message bodies, tool arguments
and titles. Protect routing metadata, UI previews, observers, logs and audit
files separately. See the [acceptance report](https://github.com/Nie-Tianyi/agent_oxide/blob/cf49f0c7122f8c75d98cdf0836d114d49c5e450f/docs/pr6-acceptance.md).

## Part II — The UI layer

The UI is a **pure consumer of `AgentEvent`**. It never touches memory,
tools, or hooks directly — that keeps TUI / GUI / CLI / WebUI
interchangeable against one harness.

### 5. The event stream

`Agent::run_with_events` emits every lifecycle event through a
`tokio::sync::mpsc::UnboundedSender<AgentEvent>`:

```rust,ignore
use tokio::sync::mpsc;

let (tx, mut rx) = mpsc::unbounded_channel::<AgentEvent>();
let handle = tokio::spawn(async move {
    while let Some(event) = rx.recv().await {
        // render the event…
    }
});

let answer = agent.run_with_events(user_input, tx).await?;
handle.await?;
```

The events you will render:

| Event | UI meaning |
| ----- | ---------- |
| `RunStarted { session_id, run_id, user_input }` | new turn begins |
| `Token(String)` / `ReasoningToken(String)` | streaming text |
| `ToolCallStart { id, name }` | tool name known |
| `ToolCall` / `ToolSuccessful` / `ToolFailure` | tool lifecycle |
| `ToolProgress { id, name, message }` | real-time progress lines |
| `InterventionRequired(InterventionRequest)` | **user decision needed** |
| `RunCompleted { answer }` / `RunFailed { error }` | Turn outcome. Check [provider error visibility](#provider-error-visibility) before forwarding failures. |
| `Done` | sentinel — always last |

### 6. A minimal CLI

```rust,ignore
use agent_oxide::{prelude::*, AgentEvent, InterventionResponse};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = DeepSeekClient::new(std::env::var("DEEPSEEK_API")?);

    let agent = Agent::builder(client, "deepseek-chat")
        .system_prompt("You are a helpful assistant.")
        .build()?;

    let (handle, mut rx) = agent.spawn()?;
    let commands = handle.clone();

    // UI task — consumes events, never touches the agent.

    let ui = tokio::spawn(async move {
        while let Some(event) = rx.recv().await {
            match event {
                AgentEvent::Token(text) => print!("{text}"),
                AgentEvent::ToolCallStart { name, .. } => println!("\n[tool] {name} …"),
                AgentEvent::ToolProgress { message, .. } => println!("        {message}"),
                AgentEvent::InterventionRequired(req) => {
                    println!("\n{0}: {1}", req.title, req.description);
                    for (i, option) in req.options.iter().enumerate() {
                        println!("  {i}. {}", option.label());
                    }
                    // Read the user's choice on stdin, then route it back
                    // (shown simplified; a real CLI validates the input).
                    let mut line = String::new();
                    std::io::stdin().read_line(&mut line).ok();
                    let chosen = line.trim().parse::<usize>().ok();
                    let custom_text = match chosen.and_then(|i| req.options.get(i)) {
                        Some(agent_oxide::InterventionOption::TextInput(_)) => {
                            line.clear();
                            std::io::stdin().read_line(&mut line).ok();
                            Some(line.trim_end().to_owned())
                        }
                        _ => None,
                    };
                    if let Err(error) = commands.send(UserCommand::InterventionResponse {
                        request_id: req.request_id.clone(),
                        response: InterventionResponse { chosen, custom_text },
                    }) {
                        eprintln!("Could not deliver reply: {error}");
                    }
                }
                AgentEvent::RunCompleted { .. } => println!("\n[completed]"),
                AgentEvent::Done => break,
                _ => {}
            }
        }
    });

    handle.send(UserCommand::Run("Draft a release checklist.".into()))?;
    ui.await?;
    handle.shutdown().await?;
    Ok(())
}
```

### 7. How interventions work end to end

The engine passes each call's `ToolContext` to its approval hooks and tool.
Use `agent.spawn()?` or supply an existing event channel with
`agent.spawn_with_events(tx)?`. Each context uses the agent's reply router.
The UI sends every prompt as `UserCommand::Run(text.into())`. The worker accepts
input before dispatch or buffers it while the model or tools are working.
After the final answer it starts a follow-up for any unconsumed input.
Keep receiving events after `Done` for multi-turn sessions. Send
`UserCommand::CancelGeneration` only for an explicit stop.
Await `handle.shutdown()` before exiting.

A hook or tool can ask for a decision through the context. The future
yields until the UI replies, the router cancels the request or the
timeout expires. A missing or closed channel fails immediately. The engine
includes the outcome in the tool result.

Display `option.label()` for each option. `InterventionOption::Choice` submits
its index directly. `InterventionOption::TextInput` also requests free-form
text for `custom_text`. Punctuation in a label has no effect.

```rust,ignore
// In an async approval hook or an async tool's execute method
let reply = ctx.request_intervention(
    "Continue?".into(), String::new(), vec!["Yes".into(), "No".into(), agent_oxide::InterventionOption::TextInput("Explain".into())],
    std::time::Duration::from_secs(60),
).await;
let approved = matches!(reply, Ok(response) if response.chosen == Some(0));

// In the UI handler for AgentEvent::InterventionRequired(request)
commands.send(UserCommand::InterventionResponse {
    request_id: request.request_id,
    response: InterventionResponse { chosen: Some(0), custom_text: None },
})?;
```

### 8. Rendering directions

- **CLI** — `println!` over the stream, stdin for interventions (this guide).
- **TUI** — render tokens into a text pane and tool progress into a status
  bar (ratatui-style); send choices through `UserCommand`.
- **WebUI** — forward events to the browser over WebSocket / SSE; the run
  task stays server-side, one event loop per session.
- **GUI** — same stream, any widget framework; keep rendering in the UI
  thread and route decisions back on it.

Whatever the frontend, the harness and the agent stay untouched — swap the
UI by replacing only the event consumer.

## Recap

- **Harness** = `Agent::builder` + hooks (plugins) + `SkillRegistry`
  (SKILLs) + `SubagentTool` / shared memory (multi-agent orchestration).
- **UI** = `run_with_events` + `UserCommand`, a pure
  consumer of `AgentEvent`.

Both layers are consumer code on top of the core APIs — see
[`agent-kit-guide.md`](agent-kit-guide.md) for the macro-based alternative,
and the `README.md` four-layer table for where everything fits.
