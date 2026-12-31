# Sessions and observability

Use `InRAMStore` for process-local replay, `JsonlStore` for files, or
`SqliteStore` for a database. To start with ordinary in-memory conversation
history, follow the [quick start](../README.md#quick-start).

[In-memory sessions](#in-memory-sessions) · [Context edits](#versioned-context-edits) · [JSONL](#jsonl-sessions) · [SQLite](#sqlite-sessions) · [Viewer](#local-session-viewer) · [Masked archives](#session-format-and-masked-archives) · [Metrics](#run-metrics-and-structured-tracing)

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

## In-memory sessions

Use this opt-in path for tests and evaluation with engine-managed messages.
The store keeps data for its own lifetime in this process. Retain the same
store across runs. No directory, file, title generation or network service
is needed for storage.

```rust,no_run
use agent_oxide::{Agent, LLMClient, Message, Role};
use agent_oxide::persistence::{Session, in_ram::InRAMStore, load_trajectory};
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
A session supplies both initial memory and its recorder. Use `.session(session)`
on `AgentBuilder` or `agent_kit::BuildConfig` to supply existing history.
Without a session, both create fresh memory. Combining a session with
`AgentBuilder::system_prompt` or a separate recorder fails at build time.
Each session accepts one
active run. `agent.flush().await` waits for earlier commits without duplicating
messages. `agent.close().await` drains the writer and releases its lease.

`load_trajectory` reads up to a fixed sequence. Use `history.run(run_id)`
to inspect one invocation. Tool results arrive in completion order. A group
marker publishes the assistant and paired results in request order. Reopening
repairs a missing marker if every result exists. `StoreError::Pending`
identifies unresolved calls. Never retry tools automatically on recovery.

## Versioned context edits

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

Use `Memory::new()` for an empty detached conversation, `Memory::with_capacity(n)`
to reserve space, or `Memory::from(messages)` to take ownership of a `Vec<Message>`.
Use `Session::create_with_messages` when the initial history needs to be recorded.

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
`handle.send(UserCommand::Run(text.into()))?` during a run.
Agent Kit accepts a prepared session through `BuildConfig::session`. Seed
the blueprint prompt when creating it. Restored sessions own their prompt.

## JSONL sessions

To keep sessions across restarts, replace the store in the example above with
`Arc::new(agent_oxide::persistence::jsonl::JsonlStore::default())`. Each session has one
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

## SQLite sessions

Enable `persistence-sqlite` to build the bundled SQLite driver. The default
build has no database dependency. Open a local file in an existing private
directory and share the store across sessions.

```rust
use agent_oxide::persistence::{Session, sqlite::SqliteStore};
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

## Local session viewer

Session Viewer is a standalone binary crate in [bin/session-viewer](../bin/session-viewer).
From the repository root, run one of these commands and open the printed
`http://127.0.0.1:<port>/` address. Each process exposes one local source.
The default directory is relative to the current working directory.

```bash
cargo run -p session-viewer
cargo run -p session-viewer -- ./archive
cargo run -p session-viewer -- ./archive/64a787b3-b3bf-4b35-b973-267c224d43b1.jsonl
cargo run -p session-viewer -- ./sessions.db
```

For repeated use, install with
`cargo install --path bin/session-viewer --locked`
and run `session-viewer [path]`. The binary includes the English and Chinese
web interface and the SQLite driver. No API key, model, Node.js or external
assets are required. Stop the server with Ctrl+C.

Use the controls in the upper right to choose **English** or **中文** and
**System**, **Light** or **Dark**. The viewer starts in Simplified Chinese
for Chinese browser locales and English otherwise. **System** follows the
operating system's color scheme. Switching languages keeps the current
session and open details in place and leaves recorded content unchanged.
The browser saves these preferences for the current address when local
storage is available. A new port after a restart gets its own preferences.

- Press `/` to search session titles and IDs. A JSONL file must keep its
  canonical lowercase UUID filename. A database must carry the Agent Oxide
  application ID and a supported schema. Missing explicit paths fail on startup.
- **Conversation** (对话) shows the original messages. Expand the initial context,
  reasoning, edits and tool rows on demand. Inline images require a click.
  Remote image URLs and provider file handles appear as placeholders.
- **Trace** (执行轨迹) groups each run by step and model attempt. Click a row for
  details or the run heading for usage split by main model, hooks and children.
  Conversation tools use request order. Trace results use completion order.
  Elapsed values belong to individual calls. A missing sample remains unknown.
- **View trace** (查看轨迹) and **View conversation** (查看对话) jump to the same
  run. Both tabs share a fixed snapshot of the selected session. **Refresh**
  (刷新) reloads it and the catalog.
  The viewer loads the full selected history into memory, including folded
  output. Masked archives retain their stored placeholders.

The server binds only to loopback and checks the host and browser origin.
It has no local user authentication. Run on a trusted machine, avoid port
forwarding and close the tab and server when finished. Message bodies,
tool arguments and outputs may contain sensitive data.

### Read-only inspection in Rust

`JsonlStore::open_read_only(directory)` validates complete frames under a
shared lock without syncing or repairing the file. A valid frame may have
survived an interrupted acknowledgement. Use normal session recovery for
durable resumption. `list_session_ids` lists filenames without reading their
bodies, so callers can handle an error for one file and continue with others.

```rust,no_run
use agent_oxide::persistence::{SessionQuery, SessionStore, StoreError, jsonl::JsonlStore};
use std::num::NonZeroUsize;

# async fn inspect() -> Result<(), StoreError> {
let store = JsonlStore::open_read_only(".agent/sessions");
let mut after = None;
loop {
    let (ids, next) = store.list_session_ids(SessionQuery {
        after, limit: NonZeroUsize::MIN,
    }).await?;
    for id in ids {
        match store.metadata(id.clone()).await {
            Ok(info) => println!("{} through {}", id.as_str(), info.last_sequence.0),
            Err(StoreError::Busy(_)) => eprintln!("{} is in use", id.as_str()),
            Err(error) => return Err(error),
        }
    }
    if next.is_none() { break; }
    after = next;
}
# Ok(())
# }
```

An independent JSONL reader must wait until the writer closes. Incomplete
tails and corrupt frames are reported without changing the file. For SQLite,
use `SqliteStore::open_read_only(path).await?` with `persistence-sqlite`.
It never creates a database, initializes a schema or changes journal mode.
Keep the WAL and shared-memory files beside the database. SQLite may need
to create or access those sidecars. Both read-only stores reject
`Session::create` and `Session::open`. Use `load_trajectory` to inspect them.

## Session format and masked archives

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

## Run metrics and structured tracing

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

## Two-tier compaction

1. **MicroCompact** replaces eligible old results with new placeholder
   revisions. Pass your tool names and retention count to `MicroCompactHook::new`.
   Use `.with_formatter(describe_tool_call)` to describe calls from the tool
   name and raw JSON arguments. A missing formatter or `None` result uses the
   generic placeholder.
2. **MacroCompact** summarizes older history above the token threshold.
   It expands the retained suffix to keep whole tool groups together.
   The new summary follows the consecutive system messages at the start
   of the retained history. Later instructions keep their relative order.
   Empty or failed summaries leave the context intact. Replay uses saved
   summaries and never calls a model.

[micro_compact.rs](../src/extensions/compact/micro_compact.rs) defines
`DEFAULT_KEEP_RECENT_TOOL_OUTPUTS`. [macro_compact.rs](../src/extensions/compact/macro_compact.rs)
defines `DEFAULT_COMPACT_TOKEN_LIMIT` and `DEFAULT_KEEP_LAST_N`. Import both
hooks and their constants from `agent_oxide::compact`.
