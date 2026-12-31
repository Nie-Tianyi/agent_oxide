# Migrating from 0.10 to 0.11

Use **Rust 1.100 or later** for development and CI. Set `agent_oxide = "0.11.0"`
in `Cargo.toml`. If you depend directly on `agent-oxide-macros`, update it to
`0.11.0` too. Generated code requires a direct dependency named `agent_oxide`.
The framework still uses edition 2024.

If your application only calls `agent.run("Hello").await?` with a built-in
provider, that call stays the same. For other integrations, start with the
APIs you use.

| Your 0.10 code | What to change |
| --- | --- |
| `UserCommand::Run(String)`, `Message.content` | [Convert text and handle ordered blocks](#messages-and-commands) |
| `AgentBuilder::memory`, `BuildConfig.memory`, backend imports | [Seed or reopen a session](#sessions-and-memory) |
| `Tool::execute_stream`, `ProgressStream`, `Arc<dyn Tool>` | [Choose an execution trait](#tools) |
| Custom providers, recorders or storage | [Update async implementations](#async-traits) |
| Agent Kit, queues, hooks or quotas | [Check runtime behavior](#runtime-checks) |

## Messages and commands

`Message.content` and `UserCommand::Run` now hold `MessageContent`. Use
`.into()` when passing a string to either. `Message::new`, `Agent::run`,
`run_with_events` and `PendingHints::push` still accept plain text.

```rust
use agent_oxide::{Message, Role, UserCommand};

let text = String::from("Describe the chart.");
let message = Message::new(Role::User, &text);
let command = UserCommand::Run(text.into());
assert_eq!(message.content.as_text(), Some("Describe the chart."));
assert!(matches!(command, UserCommand::Run(input) if input == message.content));
```

For [image input](image-input.md), build a nonempty sequence with
`MessageContent::blocks(blocks)?`. An empty vector returns `ContentError`.
`as_text()` returns `None` for a block sequence, even if every block contains
text. Providers should preserve the order from `as_blocks()`. For UI previews,
`text_preview()` replaces each image with `[Image]`. Keep the original
content for the next request and for replay.

## Sessions and memory

Valid 0.10 JSONL files and SQLite databases need no conversion. Import
stores from `agent_oxide::persistence::in_ram::InRAMStore`,
`agent_oxide::persistence::jsonl::JsonlStore` or
`agent_oxide::persistence::sqlite::SqliteStore`. SQLite still requires
`persistence-sqlite`. These backend modules have moved out of the crate
root, `core` and the prelude.

Remove `.memory(...)` from `AgentBuilder` and Agent Kit's `BuildConfig`.
For a fresh agent, omit it and read the current context with
`agent.memory().read()?`. To supply history, call `.session(session)` on
either builder. Include the system prompt in the seed. The session already owns
its recorder, and `AgentBuilder` rejects a separate prompt or recorder.

```rust,no_run
use agent_oxide::{Agent, LLMClient, Message, Role};
use agent_oxide::persistence::{Session, in_ram::InRAMStore};
use std::sync::Arc;

/// Seed a new conversation and reopen it using the same process-local store.
async fn reopen(client: impl LLMClient) -> Result<(), Box<dyn std::error::Error>> {
    let store = Arc::new(InRAMStore::new());
    let seed = vec![Message::new(Role::System, "Answer briefly.")];
    let session = Session::create_with_messages(store.clone(), seed).await?;
    let id = session.id();
    let agent = Agent::builder(client, "model").session(session).build()?;
    agent.close().await?;

    // Resume by ID after releasing the previous writer.
    let restored = Session::open(store, id).await?;
    restored.close().await?;
    Ok(())
}
```

For an existing conversation, start with `Session::open(store, id).await?`.
Advanced callers can still pass `SharedMemory` to `EngineContext::builder`
or use `EngineContext::from_session`. When importing history, keep each
assistant tool request with all its matching results. Replay now checks tool
pairing, message roles, completion reasons and model dispatch order. Test
custom archives with [session replay](sessions.md) before resuming them.

## Tools

Keep metadata and `filter_error` on `Tool`. Move execution to one of these
traits. Both take `&self, args: &str, ctx: &ToolContext` for handwritten
tools. The `#[tool]` macro still decodes arguments into your typed struct.

| Work | Handwritten implementation | Macro method |
| --- | --- | --- |
| Synchronous or blocking | `impl BlockingTool` | `fn execute` with the default mode |
| Asynchronous I/O | `#[agent_oxide::async_trait]` on `impl AsyncTool` | `async fn execute` with `mode = "async"` |

Replace `execute_stream` and its `ProgressStream` with a single
`Result<String, ToolError>`. Consume any upstream stream inside the method
and finish cleanup before returning.

| Old event | New operation |
| --- | --- |
| `Progress::InProgress(text)` | `ctx.progress(text)` |
| `Progress::Done(output)` | `Ok(output)` |
| `Progress::Failed(text)` | `Err(ToolError::Observation(text))` for a complete error message |

For example, a synchronous tool can report progress and reject empty input
without allocating a stream. This example uses the framework's re-exports.

```rust
use agent_oxide::{ToolContext, ToolError, tool};

/// Input for a whitespace-based word count.
#[derive(agent_oxide::serde::Deserialize, agent_oxide::schemars::JsonSchema)]
#[serde(crate = "agent_oxide::serde", deny_unknown_fields)]
#[schemars(crate = "agent_oxide::schemars")]
struct CountArgs {
    /// Text supplied by the caller.
    text: String,
}

/// Count words locally without sending the text to the progress channel.
#[tool(name = "count_words", description = "Count whitespace-separated words", args = CountArgs)]
struct CountWords;

impl CountWords {
    /// Return the count as text or reject a blank input.
    fn execute(&self, args: CountArgs, ctx: &ToolContext) -> Result<String, ToolError> {
        if args.text.trim().is_empty() {
            return Err(ToolError::InvalidArgs("Provide some text".into()));
        }
        ctx.progress("Counting words");
        Ok(args.text.split_whitespace().count().to_string())
    }
}
```

Keep `.tool(tool)` for individual tools. For bulk registration, replace
`Vec<Arc<dyn Tool>>` with `Vec<RegisteredTool>`. Import `IntoRegisteredTool`
and call `Arc::new(tool).into_registered_tool()` before erasing its execution
type. `registry.execute(name, args, &ctx).await` returns `None` for unknown
tools and `Some(result)` otherwise. Direct registry calls bypass agent
approval, error filtering and recording. See the [tool example](runtime.md#defining-tools).

## Async traits

Add `#[agent_oxide::async_trait]` to implementations of `LLMClient`,
`EventRecorder`, `SessionStore` and `SessionWriter`. Write each asynchronous
method as `async fn` returning its result directly. For example, replace
the boxed future in a forwarding recorder with an awaited commit.

```rust
use agent_oxide::events::{CommitReceipt, EventBatch, EventRecorder, RecordError};

/// Forward batches and preserve the underlying recorder's confirmation or error.
struct Forward<R>(R);

#[agent_oxide::async_trait]
impl<R: EventRecorder> EventRecorder for Forward<R> {
    async fn commit(&self, batch: EventBatch) -> Result<CommitReceipt, RecordError> {
        self.0.commit(batch).await
    }
}
```

`LLMClient::stream` still returns a result containing a boxed stream.
`HookContext::new` accepts `&dyn LLMClient`.

## Runtime checks

- Remove the `memory` field from `BuildConfig` literals and add `policy`
  or use `..Default::default()`. Generic callers of `run_generation` need
  a `'static` bound on the output type.
- Use `blueprint_field_tool_names()` for dispatch and authorization.
  Use `blueprint_field_tool_labels()` for display labels.
- Update exhaustive matches for `ToolError::Observation` and
  `ContextError::PromptQueueFull`. A full prompt queue rejects the input.
  Retry after a slot opens. Configure child [execution limits](runtime.md#execution-limits)
  separately with `SubagentTool::with_execution_policy`.
- `SkillHook::new` restores skills per session. Choose `SkillHook::global`
  for application-wide selection. Sandbox `max_steps_per_session` now spans
  runs. Each confirmed model response requesting tools counts as one step,
  even when approval denies the entire batch.
- Providers should return choice zero. A run joins consecutive length-limited
  answer segments in its result and keeps separate messages in history.
  Predict requires a complete answer with a stop reason.

## Removed helpers

| Removed API | Replacement |
| --- | --- |
| `MemoryBuilder`, `Memory::builder()` | `Memory::new()` or `Memory::from(messages)` |
| `util::insert_before_history` | `Memory::system_patch` for marked system instructions |
| `util::floor_char_boundary` | `text.floor_char_boundary(max_bytes)` clamps an oversized index to the string length |
| `compact::DEFAULT_COMPACT_CHAR_LIMIT` | `compact::DEFAULT_COMPACT_TOKEN_LIMIT` measures tokens. Revisit any character-based threshold. |
| `compact::CompactError` | Remove the unused import. |
