# Migrating from 0.9 to 0.10

**Check saved sessions before upgrading.** Keep a backup and a 0.9 reader
for legacy JSON or Markdown snapshots, imported sessions and histories with
direct user tool requests. The 0.10 replay engine requires dispatch, timing
and failure records. Test a copy of each history you intend to resume.
Old sandbox audit files may still contain commands and output.

## Dependencies and construction

Set `agent_oxide = "0.10.0"` in Cargo.toml. If you depend directly on
`agent-oxide-macros`, update it to 0.10.0 too. Generated code needs a direct
dependency on `agent_oxide`. Rust 1.88 remains the minimum.

- Propagate errors from both builders with `.build()?`. Repeated
  `.system_prompt(...)` calls append messages. Remove any prompt you used
  to overwrite, especially if it contains private context.
- Rename `agent_kit::Strategy` to `GenerationStrategy`. Keep the
  `#[strategy(...)]` syntax. Check context serialization with
  `try_agent_context_prompt()` if you need diagnostics before generation.

## Tool approval and accounting

Replace `after_tool_call`, `on_tool_failed` and `on_tool_rejected` with
one synchronous callback. Only hooks that returned `Ok(())` during approval
receive it. A hook that declines a call must release its own reservation.

```rust
use agent_oxide::{AgentError, AgentHook, ToolCall, ToolContext, ToolOutcome};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Counts attempts across all sessions using this hook.
#[derive(Default)]
struct Attempts(AtomicUsize);

#[agent_oxide::async_trait]
impl AgentHook for Attempts {
    async fn before_tool_call(
        &self, _session: &str, _call: &ToolCall, _ctx: &ToolContext,
    ) -> Result<(), AgentError> {
        Ok(())
    }

    fn on_tool_finish(&self, _session: &str, _call: &ToolCall, outcome: ToolOutcome<'_>) {
        match outcome {
            ToolOutcome::Success(_) | ToolOutcome::Failed(_) => {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
            ToolOutcome::Rejected(_) | ToolOutcome::Aborted(_) => {}
        }
    }
}
```

For quotas, reserve during approval. Commit when execution started
(`Success` or `Failed`). Drop the reservation when a later hook vetoed
the call (`Rejected`) or dispatch stopped before execution (`Aborted`,
including missing tools). Rename `OperationSlot` and `ShellSlot` to
`QuotaReservation` and `ShellQuotaReservation`. Pair every successful
manual tracker `check` with `record` or `cancel`.

## Tools and user questions

1. Add a final `&ToolContext` to `execute_stream`, registry calls and typed
   tool methods. Under Tokio, synchronous startup runs on the blocking pool.
   Clone the context into the stream and await `ctx.request_intervention(...)`
   there. Enable Tokio timers. The standalone helper is also async and
   does not attach the exchange to a tool result.
2. Pass the router to the agent builder. Construct `SandboxHook` with the
   filter, tracker and audit logger. Remove `set_agent_tx`. If registering
   replies manually, pass a Tokio oneshot sender and check the registration
   boolean. Rendering uses `option.label()`. Collect text only for
   `InterventionOption::TextInput`. Sending the response stays synchronous.
3. Return startup errors as `ToolError`. Once streaming, emit
   `Progress::Failed(String)` for errors or `Progress::Done` for success.
   The first terminal item wins. Closing without one fails the call.
   For a single failure use `ProgressStream::failed(message)`.
4. By default the model, hooks, UI and storage can see execution errors
   and caught panic messages. Override `Tool::filter_error` or set
   `#[tool(error_filter = redact)]` on sensitive tools. Review progress,
   successful output and application panic logging separately.

## Hooks and context

- Move `on_llm_start` and `context_patch` into `before_llm_call`. Return
  `Ok(None)` for observation. Build edits from the supplied memory version.
  Stale edits fail the run. Tool requests skip `after_llm_call`.
- Append `&mut HookContext<'_>` to both LLM hooks, `on_run_start` and
  `on_run_finish`. Replace `events::generate_auxiliary` with sequential
  `ctx.generate(request).await` calls. Use `hook_with_client` for a dedicated
  client. Direct hook lists in the context and Agent Kit use `HookRegistration`.
- Remove the client, generic client parameter and `compaction_failed` access
  from `MacroCompactHook` usage. Pass your eligible tools to
  `MicroCompactHook::new` and use `with_formatter` for custom placeholders.
- `SharedMemory::read()` returns a copy. Prefer `with_read` for short queries.
  Use `Agent::apply_patch` while idle and include the session ID with hints.

## Sessions, events and UI

- Replace `PersistenceHook` with `Session` and `JsonlStore`. Storage adapters
  must support `SessionRecord::Seeded` and `SessionMetadata::origin`.
  Drain runs before switching sessions. Await `Agent::close` for direct use.
- Replace `ObservabilityHook`, `TraceStore` and `TraceEvent` with
  `RunMetrics`, `TracingObserver` and `RunSnapshot::from_events`. Remove
  `SubagentTool::with_trace_store`. Attempts start at one. Read
  `usage_totals` or the trajectory in place of `usage_history`.
- Match `EventKind` by reference and handle auxiliary, cancellation and
  context edit events. Avoid logging raw event bodies. Track the run ID
  from `RunStarted`. Tool results arrive in completion order while memory
  commits the group in request order.
- Move direct user commands out of `Agent::run_user_tool` into the application.
  For managed conversations, send `UserCommand::Run(text)` through an
  `AgentHandle`. Keep the receiver across turns, treat `Done` as the end
  of one run and await `handle.shutdown()` on exit.

Before rollout, test approval denial, cancellation before startup, a failed
stream, a follow-up turn and reopening a saved session. See the
[README](../README.md) for complete setup and the
[changelog](../CHANGELOG.md#0100---2026-12-21) for the full change list.
