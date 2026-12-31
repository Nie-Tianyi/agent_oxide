# Agent Oxide

[![crates.io](https://img.shields.io/crates/v/agent_oxide.svg)](https://crates.io/crates/agent_oxide)
[![docs.rs](https://docs.rs/agent_oxide/badge.svg)](https://docs.rs/agent_oxide)
[![CI](https://github.com/Nie-Tianyi/agent_oxide/actions/workflows/ci.yml/badge.svg)](https://github.com/Nie-Tianyi/agent_oxide/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

Build Rust agents that call tools, stream answers, and resume conversations.
Agent Oxide runs the ReAct loop. You choose the model, register tools, and
decide which actions need approval.

## Quick start

Use Rust 1.100 or later. Add these dependencies to `Cargo.toml`.

```toml
[dependencies]
agent_oxide = "0.11.0"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

Set `DEEPSEEK_API` in your environment, save this as `src/main.rs`, and run
`cargo run`. The second question uses the first answer from the same agent's
conversation history.

```rust,no_run
use agent_oxide::prelude::*;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = DeepSeekClient::new(std::env::var("DEEPSEEK_API")?);
    let agent = Agent::builder(client, "deepseek-chat").build()?;

    let name = agent.run("Name a Rust CLI that searches logs.").await?;
    println!("{name}");
    println!("{}", agent.run("Why did you choose that name?").await?);
    Ok(())
}
```

**Try it without an API key.** In a checkout of this repository, leave
`DEEPSEEK_API` unset and run `cargo run --example feedback_agent` to check
tool registration, argument schemas, and tool execution offline.

## Image input

Set `DEEPSEEK_API` and run `cargo run --example deepseek_vision -- chart.png`
from this checkout. The [example](examples/deepseek_vision.rs) sends the
file to `deepseek-flash`. For remote images the provider fetches the URL.

```rust,no_run
use agent_oxide::prelude::*;

async fn describe() -> Result<String, Box<dyn std::error::Error>> {
    let client = DeepSeekClient::new(std::env::var("DEEPSEEK_API")?);
    let agent = Agent::builder(client, "deepseek-flash").build()?;
    let image = Image::from_url("https://example.org/chart.png")?
        .with_detail(ImageDetail::Low)?;
    let input = MessageContent::blocks(vec![
        ContentBlock::text("What changed between the two quarters?"),
        ContentBlock::image(image),
    ])?;
    Ok(agent.run(input).await?)
}
```

Use `run_with_events` or `UserCommand::Run` for event-driven
conversations. See [image input](docs/image-input.md) for file references
and persistence limits.

## Architecture

Your application owns the UI and orchestration. Agent Oxide connects an
[`LLMClient`](src/core/provider/client.rs) to the [agent loop](src/core/engine/agent.rs).
DeepSeek is included. Implement `LLMClient` with `#[agent_oxide::async_trait]`
to use another provider. Hooks can borrow a provider as `&dyn LLMClient`.

When a model requests tools, hooks can approve or reject each call.
Use [`BlockingTool` or `AsyncTool`](docs/runtime.md#tool-trait) for execution.
Both report previews with `ctx.progress()` and return one result.
Independent calls can run concurrently. The UI receives results as they
finish, while the next model request preserves the original call order.

History stays in memory by default. Attach a [session](docs/sessions.md) to
record and replay runs. Choose a backend under
[`agent_oxide::persistence`](src/core/persistence/mod.rs) for process-local
replay (`in_ram::InRAMStore`) or recovery across restarts (`jsonl::JsonlStore`
or `sqlite::SqliteStore`). SQLite requires the `persistence-sqlite` feature.

## Inspect saved sessions

Run [Session Viewer](docs/sessions.md#local-session-viewer) from the
workspace, then open the loopback address printed in the terminal.

```bash
cargo run -p session-viewer
cargo run -p session-viewer -- ./sessions.db
```

The first command reads `.agent/sessions`. You can also pass a directory or
one `<uuid>.jsonl` file. Switch between the conversation and its execution
trace to inspect retries, tool results and token usage.

The [session-viewer crate](bin/session-viewer/Cargo.toml) owns the HTTP
server, Markdown renderer and bundled web assets. It enables SQLite on
its local `agent_oxide` dependency. Use `cargo build -p agent_oxide` for
the default framework build or `cargo build --workspace` to include the viewer.

## Where to go next

| I want to… | Start here |
| --- | --- |
| Stream a conversation or handle cancellation | [Two-turn example](examples/agent_handle.rs) · [UI guide](docs/harness-ui-guide.md) |
| Turn Rust methods into tools and typed responses | [Agent Kit](docs/agent-kit-guide.md) · [Tutorial](docs/nooa-agent-guide.md) |
| Set timeouts, limit concurrency, or add hooks | [Runtime guide](docs/runtime.md) |
| Require approval for shell commands | [Sandbox guide](docs/sandbox-architecture.md) · [Full example](examples/full_stack_agent.rs) |
| Edit context, replay a session, or measure token usage | [Sessions and observability](docs/sessions.md) |
| Upgrade an existing application | [0.10 to 0.11](docs/migration-guide-0.10.0-to-0.11.0.md) · [0.9 to 0.10](docs/migration-guide-0.9.0-to-0.10.0.md) |
| Follow one run through the source | [贡献者架构导读（中文）](docs/core-architecture.zh-CN.md) |

[API reference](https://docs.rs/agent_oxide) · [Beginner guide](docs/beginner-developer-guide.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

Licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
