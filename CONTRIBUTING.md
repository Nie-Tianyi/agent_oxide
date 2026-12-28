# Contributing to Agent Oxide

Thanks for your interest! This document covers how to build, test, and
submit changes to this repository.

## Prerequisites

- **Rust 1.100 or newer** (the workspace targets `edition = "2024"`; the
  declared MSRV is `1.100`, enforced by CI).
- A working `cargo` toolchain with `rustfmt` and `clippy` components.

## Getting started

```bash
git clone https://github.com/Nie-Tianyi/agent_oxide.git
cd agent_oxide
```

New to the engine? The [contributor walkthrough in Chinese](docs/core-architecture.zh-CN.md)
traces one test from model dispatch to session recovery without an API key.

## Common commands

```bash
cargo build --all              # build the whole workspace
cargo test --all               # run all tests
cargo test -p agent_oxide <name>  # filter tests by name
cargo clippy --all --all-targets   # lint everything (CI runs this with -D warnings)
cargo fmt --all --check        # formatting check (CI runs this)
pwsh -File .github/check-links.ps1  # local Markdown links and images
cargo bench --no-run           # verify benches compile
cargo deny check               # license/advisory policy (requires cargo-deny)
```

CI runs the default and full feature sets on Linux and the full suite on
Windows. The main crate's examples compile with `cargo test --workspace --doc`.
Use `no_run` for network examples so a missing import still breaks the build.
To reproduce the documentation check, set `RUSTDOCFLAGS` to
`-D warnings -D missing-docs` and run
`cargo doc --workspace --all-features --locked --no-deps --document-private-items`.

CI runs `fmt`, `clippy`, `test`, an MSRV build, `cargo audit`, `cargo deny`,
and coverage on every push/PR — make sure these pass locally first.

## Code conventions

- **Rust 2024 edition**. Use `#[agent_oxide::async_trait]` on implementations of
  `LLMClient`, `EventRecorder`, `SessionStore`, `SessionWriter`, handwritten
  `AsyncTool` implementations and hooks that override asynchronous callbacks.
- **Inline tests** — tests live in `#[cfg(test)] mod tests { ... }`
  co-located with the source. No separate `tests/` directories.
- **No `unsafe`** — the umbrella crate is `#![deny(unsafe_code)]`; keep
  new code that way.
- **Doc comments** — public items should carry doc comments; they show up
  on docs.rs and in the crate-level documentation.
- **Proc-macro output paths** — macros expand to absolute paths against
  `agent_oxide` (e.g. `::agent_oxide::tools::`, `::agent_oxide::agent_kit::`).
  When adding a proc macro, document which dependencies consumers must add
  directly.

## Architecture map

The four-layer design (see README): this repository implements the **agent
core** (memory, tools, agent loop, hooks) and the **LLM client** layer
(`LLMClient` trait). The **UI** and **Harness** layers are user-owned, built
on top of these APIs.

- `src/core/` — engine, hooks, providers, tools, memory, events, persistence,
  storage backends and observability
- `src/extensions/` — skills, compact, subagent, sandbox and agent_kit
- `src/lib.rs` — declares `core`/`extensions` and re-exports every module at
  the crate root, so the public API stays flat (`agent_oxide::provider`,
  `agent_oxide::sandbox`, …) — keep that invariant when adding modules
- `agent_oxide-macros/` — the proc-macro crate (`#[derive(Agent)]`,
  `#[agent_impl]`, `#[tool]`)
- `docs/` — guides (beginner, senior, sandbox, agent-kit, nooa, harness-ui)

See `docs/` for details; `AGENT_OXIDE.md` is the archived agent-guidance
file (its content lives in the README appendix section).

## Branching and pull requests

- Push directly to `master` for small fixes, or open a pull request for
  anything substantial — either works while the project is early.
- PRs should be small and focused: one logical change per PR, with tests.
- Release notes: when your PR introduces a user-visible change, add a
  matching entry under `[Unreleased]` in `CHANGELOG.md`.

### Commit message style

The repository uses conventional-commit style prefixes:

- `feat:` — new capability
- `fix:` — bug fix
- `docs:` — documentation
- `refactor:` — code change that neither fixes nor adds features
- `test:` — test-only changes
- `chore:` — build, tooling, maintenance

## License

By contributing you agree that your contributions are licensed under the
[MIT](LICENSE-MIT) and [Apache-2.0](LICENSE-APACHE) licenses (the
project's dual license).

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
