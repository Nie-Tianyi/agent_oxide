# Migrating Agent Oxide 0.7 to 0.8

Set `agent_oxide = "0.8"` in Cargo.toml. If you depend directly on
`agent-oxide-macros`, update it to 0.8 too. The framework re-exports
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

The other seven callbacks stay synchronous. Implementations overriding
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

## Completion and cancellation

`RunCompleted` and `RunFailed` report the result before finish hooks run.
Wait for `Done` or the agent future to return before starting the next
turn. Aborting the task can interrupt a pending hook and skip later ones.
Callers that abort the task own cancellation notification and cleanup.
