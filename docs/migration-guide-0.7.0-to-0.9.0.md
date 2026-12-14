# Migrating Agent Oxide 0.7 to 0.9

Upgrade directly from 0.7.0 to 0.9.0. Set `agent_oxide = "0.9.0"` in
Cargo.toml. If you depend directly on `agent-oxide-macros`, update it
to 0.9.0 too. The minimum Rust version remains 1.88. The framework re-exports
`async_trait`, so hook authors need no additional dependency.

## Implementing hooks

Change `fn` to `async fn` on any overrides of `on_run_start`, `on_llm_start`
and `on_run_finish`. Keep the same parameters and return types. Annotate
the impl even if the method body does no asynchronous work.

```rust
use agent_oxide::{AgentHook, RunOutcome, SharedMemory};

struct Monitor;

#[agent_oxide::async_trait]
impl AgentHook for Monitor {
    async fn on_run_start(&self, _: &str, input: &str, _: &SharedMemory) {
        println!("Input length {}", input.len());
    }

    async fn on_llm_start(&self, _: &str, memory: &SharedMemory) {
        let count = memory.read().unwrap().len();
        println!("Message count {count}");
    }

    async fn on_run_finish(&self, _: &str, _: &RunOutcome, _: &SharedMemory) {
        println!("Run finished");
    }
}
```

The other seven existing callbacks stay synchronous. Implementations overriding
only those callbacks can remain unchanged. Builder registration and
`Vec<Box<dyn AgentHook>>` still work.

## Calling hooks

Replace `agent_oxide::engine::block_on(client.generate(request))` with
`client.generate(request).await` in the async methods. Both the root and
engine exports of `block_on` have been removed. Use `#[tokio::test]` and
await direct calls such as `hook.on_llm_start("s", &memory).await`.

The engine awaits each hook in registration order within each run. Take
snapshots under short locks, drop all guards before awaiting I/O, and
check for stale data before committing. The returned future must be Send.

## Custom providers and test fixtures

Return a choice with a finish reason in both response modes. A streaming
provider may send a final usage-only chunk after the terminal choice.
The engine waits for the stream to close before committing the response.

| Finish reason | Required response | Result |
| --- | --- | --- |
| `stop` | Non-blank text, no tool calls | Return the answer |
| `length` | No tool calls | Keep partial text and continue within the step budget |
| `tool_calls` | One or more calls with non-blank IDs and names, each with a JSON object encoded as its arguments string | Validate the entire batch before executing any call |

If you match `AgentError` exhaustively, handle `IncompleteStream`,
`MissingFinishReason`, `ContentFiltered`, `InvalidToolCall { index, reason }`
and `InvalidFinishReason(reason)`. A stream can fail after emitting previews.
Use `RunCompleted` for the final answer.

## Retries and metrics

The optional synchronous callback `on_llm_retry(&self, session_id: &str,
attempt: usize)` fires after backoff. The first retry is attempt 1.
An `on_llm_error` notification with `will_retry = true` can be followed by
cancellation before that retry starts. A stream read error ends the run
without replaying previously delivered tokens.

Use `llm_calls()` for logical calls and `llm_calls_total()` for attempts
including retries. `tool_calls()` includes completed successes and failures.
Read `tool_rejections()` separately for calls blocked by hooks.

## Completion and cancellation

`RunCompleted` and `RunFailed` report the result before finish hooks run.
Wait for `Done` or the agent future to return before starting the next
turn. Aborting the task can interrupt a pending hook and skip later ones.
Callers that abort the task own cancellation notification and cleanup.
