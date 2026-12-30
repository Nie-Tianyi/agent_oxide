# Agent runtime

The [ReAct loop](../src/core/engine/agent.rs) coordinates hooks and confirmed
state changes. Its [private modules](../src/core/engine/agent/) handle model
dispatch, stream assembly, tool execution and session management.
The [event and error types](../src/core/engine/agent/protocol.rs) remain
available through `agent_oxide::engine`.

[Execution limits](#execution-limits) · [Tools](#defining-tools) · [Hooks](#lifecycle-hooks) · [Events](#ui-events) · [Commands](#user-commands) · [Skills](#skills-system) · [Subagents](#subagent-boundaries) · [Sessions](sessions.md)

## Choosing a builder

Use `Agent::builder(client, model)` for a fresh agent. Use
`EngineContext::builder(client, memory, tools, model)` to supply memory
and a shared tool registry explicitly. Both return a builder whose
`.build()` validates settings before the agent starts.

`DeepSeekClient::new` reads `DEEPSEEK_BASE_URL`, then `BASE_URL`, and
defaults to `https://api.deepseek.com`. The [quick start](../README.md#quick-start)
reads the API key from `DEEPSEEK_API`.

## Execution limits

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

## Defining tools

The `#[tool]` macro implements `Tool` and derives a JSON Schema from the
argument type. This example also uses `schemars` and `serde` with their
derive features.

```rust
use agent_oxide::prelude::*;
use agent_oxide::tools::ToolError;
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
    fn execute(&self, args: EchoArgs, ctx: &ToolContext) -> Result<String, ToolError> {
        ctx.progress("Echoing input");
        Ok(args.text)
    }
}
```

> `#[tool]`, `#[derive(Agent)]` and `#[agent_impl]` expand to absolute paths
> rooted at `::agent_oxide`. Declare `agent_oxide` as a **direct** dependency
> under that name, even if a local module shares the name.

## `Tool` trait

Implement `Tool` for metadata and choose one execution trait. The struct
macro generates both implementations and validates typed arguments.
For a handwritten `impl AsyncTool`, add `#[agent_oxide::async_trait]`
above the impl block. You can store these tools as `Arc<dyn AsyncTool>`.

| Mode | Macro attribute | Method | Scheduling |
|---|---|---|---|
| `BlockingTool` | `mode = "blocking"` or omit | `fn execute` | Tokio blocking pool, inline outside Tokio |
| `AsyncTool` | `mode = "async"` | `async fn execute` | Polled on the caller's executor |

### Migrating an existing tool

1. Rename the typed method to `execute`. Keep its arguments and return
   `Result<String, ToolError>`. Handwritten implementations take `args: &str`
   and `ctx: &ToolContext` on the chosen execution trait.
2. Replace intermediate updates with `ctx.progress(message)`. Consume any
   upstream stream in the async method. Complete cleanup before returning
   `Ok(output)` or `Err(error)`. Use `ToolError::Observation(text)` for a
   complete failure message that needs no prefix.
3. Keep `.tool(tool)` or `registry.register(Arc::new(tool))`. For a type with
   both implementations specify `.tool::<agent_oxide::Async, _>(tool)` or
   `registry.register::<agent_oxide::Blocking, _>(Arc::new(tool))`.
   Bulk registration accepts `RegisteredTool` values. Import `Tool` for
   metadata methods on values returned by the registry.
4. Direct callers await `registry.execute(name, args, &ctx)`. An unknown tool
   returns `None`. Direct calls bypass approval, filtering and recording.
   Only agent execution binds call IDs for progress previews.

Empty success output is valid. Failure text
reaches the model, UI and configured recorders, so omit sensitive details.
Shell reports normal exit codes (including nonzero codes) as observations.
Timeouts, signal termination and runner errors fail the call.

## Protecting sensitive tool errors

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
delivery. It covers `ToolError` and caught tool panics.
A filter panic produces a fixed message. The policy follows the tool when
another agent reuses it. Protect arguments, approval messages, progress,
successful outputs and local panic logs separately. Direct registry calls
bypass the engine's filtering step.

Each call has its own `ToolContext`. The approval hook and tool share a
reply router and intervention history. Await `ctx.request_intervention(...)`
in an async hook or async tool. Progress shares the run's preview budget
and closes when execution ends. Dropping a future stops polling. A blocking
operation already running can continue, so keep resource limits in the tool.

## Lifecycle hooks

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
| `Failed(error)` | The tool entered `execute` and failed or panicked | Charge |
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

## UI events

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
| `RunFailed { error }` | Formatted error text can contain a provider response body. The [harness controls what to display](harness-ui-guide.md#provider-error-visibility). |
| `Cancelled` | User cancelled |
| `Done` | Last event of one turn. Dropping the run future can skip delivery. |

The engine emits `CallOrigin::Llm` for tool requests. A harness can use
`CallOrigin::User` to display its own local commands in the UI.

## User commands

See the [two-turn example](../examples/agent_handle.rs). Start a managed conversation with `agent.spawn()?`. Give a clone of the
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
| `UserCommand::Run(text.into())` | Start a turn when idle. During a turn, accept messages in order at the next safe request boundary. |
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

## `ResponseRouter`

Maps `request_id` → `tokio::sync::oneshot::Sender<InterventionResponse>`. Multiple components
can need user intervention simultaneously — each registers its own channel.
The consuming application routes responses back through the router.

## Markdown definition diagnostics

Use `SkillRegistry::discover_with_diagnostics` or
`SubagentRegistry::discover_with_diagnostics` to inspect file errors and
warnings alongside the registry. Both loaders first parse standard YAML.
If a plain description fails at an unquoted colon followed by a space,
they retry in memory with just that line quoted. An apparent Rust attribute
in a trailing YAML comment produces a warning and keeps YAML semantics.
Use `description: >-` and indent the text by two spaces to preserve literal
`#[tool]` and `diff: checks`. Invalid files are skipped independently.
The original `discover` methods log the same issues and return only the registry.

## Skills system

`SkillRegistry` (src/extensions/skills) discovers and parses `.md` skill files
(YAML frontmatter + body) from user-configured skill directories. The
framework ships the full activation loop: `SkillTool` lets the LLM load a
skill by name (writing it into the shared `ActiveSkills` state), and
`SkillHook` injects active skills as System messages before each model call.
Give each agent its own `ActiveSkills` map and share it with its tool and hook.
`SkillHook::new` seeds the first fresh session from that map, restores saved
blocks on reopen and replaces the map on the first model call after a switch.
Use `SkillHook::global` when sessions should share the application's selection.

## Subagent boundaries

`inherit_context_messages` is a hard upper bound. A tool exchange that would
be split at the boundary is omitted. The child receives allowed tools but
has its own hook chain. Install any required approval, quota and audit hooks
with `SubagentTool::with_child_hooks`. Child progress offers no reply channel,
so interactive requests return `InterventionError::Disconnected`. Treat this
as a denial when a tool needs approval.

A child provider error can become a tool result in the parent's conversation.
See [provider error visibility](harness-ui-guide.md#provider-error-visibility)
when deciding what the parent model, users and session readers may see.

A subagent timeout can leave a blocking tool running. Check whether the
operation took effect before retrying a write.
