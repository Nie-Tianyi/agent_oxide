# AGENTS.md

This file provides guidance to Codex (claude.ai/code) when working with code in this repository.

## 代码修改前的沟通

**在用户没有完全搞懂之前不要动代码。**

## Git commit messages — 必须遵守

**不要在提交信息里加任何 co-author / 署名行。**

- ❌ 禁止：`Co-Authored-By: Codex <...>`、`Signed-off-by`、任何 `Co-authored-by` 变体
- ✅ 提交信息只包含变更内容本身（常规格式即可）
- 这条规则用户已经多次强调，优先级高于其他任何默认习惯

## Project overview

Agent Oxide — a modular agent framework for Rust: a ReAct loop engine, LLM
provider abstraction, tool system, events, persistence, observability, and
extensions (sandbox, skills, subagents). It implements the bottom two layers of a
four-layer design (LLM client + agent core); UI and Harness layers are
user-owned. Rust 2024 edition, Tokio async, MSRV 1.100.

## Commands

```bash
cargo build --all                # build the whole workspace
cargo test --all                 # run all tests
cargo test -p agent_oxide <name> # single test by name substring (main crate)
cargo fmt --all                  # format (CI runs --check)
cargo clippy --all --all-targets # lint (CI runs with -D warnings via RUSTFLAGS)
cargo bench --no-run             # verify benches compile
cargo deny check                 # license/advisory policy (cargo-deny)
```

Tests are **inline** (`#[cfg(test)] mod tests { ... }`) co-located with
source — no separate `tests/` directories. CI also runs an MSRV (1.100) build
with `--locked`, `cargo audit`, and coverage; run fmt/clippy/test locally
before pushing.

## Architecture

The workspace contains `agent_oxide` (all framework code), `agent-oxide-macros`
(`#[derive(Agent)]`, `#[agent_impl]`, `#[tool]`) and the local
[`session-viewer` binary](bin/session-viewer/Cargo.toml). The viewer enables
`persistence-sqlite` on its framework dependency and owns its web assets.

Source is split `src/core/` (engine layer) vs `src/extensions/` (optional
capabilities). **The split is purely internal organization**: every module
is re-exported at the crate root in [src/lib.rs](src/lib.rs), so the public
API is flat (`agent_oxide::provider`, `agent_oxide::sandbox`, …). Keep this
invariant when adding modules. The `prelude` module re-exports the most
common types.

Dependency direction: `provider` → (`deepseek`, `tools`, `memory`) →
`engine`; all extensions sit on top of `engine` and never modify core.
`agent_kit` (NOOA, NVIDIA OO Agents-style ergonomics) maps a plain struct —
class doc = system prompt, sync methods = tools, empty-body async methods =
LLM generations, typed returns = structured output — down to the core
`engine::Agent` via generated code, with zero changes to core.

### Key patterns

- **`LLMClient` trait** ([src/core/provider/client.rs](src/core/provider/client.rs)):
  provider abstraction. `DeepSeekClient` is the reference provider.
  Use `#[agent_oxide::async_trait]` on `LLMClient`, `EventRecorder`,
  `SessionStore` and `SessionWriter` implementations.
- **`Tool` trait** ([src/core/tools/tool.rs](src/core/tools/tool.rs)) supplies metadata.
  Implement `BlockingTool` for synchronous work or `AsyncTool` for nonblocking
  operations. Both return `Result<String, ToolError>` and use `ctx.progress()`
  for previews. `#[tool]` defaults to blocking and accepts `mode = "async"`.
  Use `#[agent_oxide::async_trait]` for handwritten `AsyncTool` implementations.
  The registry stores `RegisteredTool`. The macro derives JSON Schema via `schemars`.
- **`AgentHook`** ([src/core/engine/hooks.rs](src/core/engine/hooks.rs)): 12
  lifecycle callbacks, all default no-ops, run in registration order.
  Notifications use `on_<event>`. Tool approval uses `before_tool_call`.
  The engine awaits `on_run_start`, `before_llm_call`, `after_llm_call`
  and `on_run_finish`. Release lock guards before awaiting I/O.
- **`AgentEvent` stream**: `Done` ends one run. Use `Agent::spawn` and
  `AgentHandle::send(UserCommand::Run(text))` for managed conversations.
  Reuse the receiver across runs and await `handle.shutdown()` on exit.
  Direct callers can still use `run` and `run_with_events`.
  `CallOrigin::Llm` and `CallOrigin::User` distinguish tool call sources.
- **`ResponseRouter`**: maps `request_id` → `tokio::sync::oneshot::Sender<InterventionResponse>`
  so multiple hooks/components can each request user intervention; the
  consuming app routes responses back through the router.
- **Two builders**: `Agent::builder(client, model)` (simple) vs
  `EngineContext::builder(client, memory, tools, model)` (advanced — explicit
  Memory/ToolRegistry, hooks, max_steps, retries).
- **Proc-macro expansion paths**: macros expand to absolute `::agent_oxide::`
  paths (`::agent_oxide::tools::`, `::agent_oxide::serde_json::`), so
  consuming crates need `agent_oxide` as a **direct** dependency. Document
  this when adding macros.

### Core event delivery

- Both builders return Result. A context owns one session ID and each run
  gets a new run ID. Register synchronous observers and at most one async
  recorder. Finish hooks precede terminal confirmation and UI delivery.
- Core persistence manages sessions, confirmed batches and replay.
  Register RunMetrics via .metrics() and TracingObserver via .observer().
  Use RunSnapshot::from_events for replay. Attempts start at one per step.
  Child summaries attach to tool results. Keep direct and child costs separate.
  Explicit Session supports InRAMStore and JsonlStore. A JSONL writer holds
  an exclusive OS lock. Share its store for reads during a run. Drain runs
  before switching sessions and await shutdown before exiting.
  Seed initial messages via Session::create_with_messages and await Agent::close.
  SharedMemory::read returns a copy. Use with_read for short queries. Use Memory::patch or
  Memory::system_patch for edits. Use Agent::apply_patch at idle boundaries
  and return patches from before_llm_call or after_llm_call during runs. Keep tool groups intact.

### Extensions ([src/extensions/](src/extensions/))

- **sandbox** — 5-layer defense: `WorkspaceFs` (path sandbox) → `ShellFilter`
  (command classification) → `SandboxHook` (quota + user approval via
  `InterventionRequired`) → `EnvSanitizer` → watchdog (kills process tree on
  timeout). `ShellTool`/`ShellRunner` wire the full chain; shell output caps
  at 100 KB. Windows-specific quoting logic in `shell_runner.rs`
  (`cmd /S /C` quote-stripping — see CHANGELOG 0.6.1).
- **compact** — two-tier compaction: MicroCompact clears stale
  tool outputs via new revisions. MacroCompact summarises old messages via a cheap
  model over a token threshold (default 1M). Tuning constants live in
  `compact/micro_compact.rs` and `compact/macro_compact.rs`.
- **skills** — `.md` files with YAML frontmatter discovered at startup;
  the framework ships `SkillTool` (LLM loads a skill) and
  `SkillHook` (injects active skills as System messages); harness wires
  registry + system-prompt section.
- **subagent** — `SubagentTool` spawns child agents as tools.

## Conventions

- `#![deny(unsafe_code)]` in the umbrella crate — keep new code unsafe-free.
- Conventional-commit prefixes (`feat:`, `fix:`, `docs:`, `refactor:`,
  `test:`, `chore:`) — see CONTRIBUTING.md; never add co-author lines (see
  top of this file).
- User-visible changes require a `[Unreleased]` entry in CHANGELOG.md
  (Keep a Changelog format).
- Releases: bump `version` in `[workspace.package]` + move CHANGELOG entries,
  commit, then `git tag vX.Y.Z && git push origin vX.Y.Z` — CI publishes the
  macros crate first, then the umbrella crate, then creates a GitHub Release.
- Docs live in [docs/](docs/) — the [contributor walkthrough](docs/core-architecture.zh-CN.md) covers internals, the
  agent-kit/nooa guides cover macro ergonomics, sandbox-architecture.md
  covers the full security chain. README.md holds the canonical architecture
  writeup; update it alongside structural changes.

## Production-quality teaching code

Apply these rules to new and changed Rust, including private helpers, macro
templates, examples, tests and benchmarks. Improve older code as it is touched.

1. Name values by role, channel direction, scope and units. Prefer Duration
   for elapsed time and typed IDs, sequence numbers and attempt counters.
2. Use English module docs for ownership, data flow and failure boundaries.
   Document every type, field, variant, trait item, constant and function.
   Explain inputs, outputs, side effects, cancellation, errors and panics.
3. Explain local bindings near their use. Group related bindings and document
   branch rationale, ordering, lock lifetimes, limits and failure invariants.
4. Validate at construction. Propagate recoverable errors with operation,
   identity and source. Avoid unwrap, expect, silent loss and logging bodies
   or credentials. Release synchronous guards before awaiting work.
5. Name tests by scenario and outcome. Explain fixtures and fault injection.
   Show successful use and error handling for public features. Build private
   docs, run doctests and manually review names and comments with each PR.
