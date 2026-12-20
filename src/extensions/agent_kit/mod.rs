//! # Agent Kit — NVIDIA OO Agents-style ergonomics on top of the Agent Oxide core
//!
//! This crate maps the NVIDIA OO Agents programming paradigm onto the
//! existing Agent Oxide `core/` API **without modifying core**.
//!
//! The `agent-oxide-macros` proc-macro crate generates the code; this crate
//! provides the runtime support:
//!
//! | Module | Role |
//! |--------|------|
//! | [`blueprint`] | [`AgentBlueprint`] trait — how a user-defined struct describes itself |
//! | [`generation`] | [`run_generation`] — call the LLM for a "generation method" (empty async fn body) |
//! | [`builder`] | [`BuildConfig`] + [`AgentAssembler`] — assemble a `core::engine::Agent` |
//! | [`context`] | [`ContextBlock`] / [`ContextBlockHook`] — dynamic context injection |
//!
//! # Example
//!
//! ```no_run
//! use agent_oxide::{Agent, DeepSeekClient, agent_impl};
//!
//! /// Analyze customer feedback.
//! #[derive(Agent)]
//! struct FeedbackAgent {
//!     #[agent(client)]
//!     client: DeepSeekClient,
//!     /// Included in both direct predictions and full runs.
//!     #[context(static)]
//!     language: String,
//! }
//!
//! #[agent_impl]
//! impl FeedbackAgent {
//!     /// Summarize the sentiment in one sentence.
//!     #[strategy(predict)]
//!     async fn analyze(&self, text: String) -> String {}
//! }
//!
//! # async fn example() -> Result<(), Box<dyn std::error::Error>> {
//! let agent = FeedbackAgent {
//!     client: DeepSeekClient::new(std::env::var("DEEPSEEK_API")?),
//!     language: "English".into(),
//! };
//! let summary = agent.analyze("Great product, slow shipping.".into()).await?;
//! assert!(!summary.is_empty());
//! # Ok(())
//! # }
//! ```
//!
//! # Compile-time diagnostics
//!
//! A blueprint requires a client field.
//!
//! ```compile_fail
//! #[derive(agent_oxide::Agent)]
//! struct MissingClient { topic: String }
//! ```
//!
//! A generation method declares the plain output type. The macro adds the
//! result wrapper and propagates rendering and model errors.
//!
//! ```compile_fail
//! struct Assistant;
//! #[agent_oxide::agent_impl]
//! impl Assistant {
//!     async fn answer(&self) -> Result<String, String> {}
//! }
//! ```
//!
//! A standalone tool needs an argument type for deserialization and schema generation.
//!
//! ```compile_fail
//! #[agent_oxide::tool(name = "echo", description = "Echo input")]
//! struct MissingArguments;
//! ```

pub mod blueprint;
pub mod builder;
pub mod context;
pub mod generation;

pub use blueprint::AgentBlueprint;
pub use builder::{AgentAssembler, BuildConfig};
pub use context::{ContextBlock, ContextBlockHook};
pub use generation::{GenerationError, GenerationStrategy, run_generation};

// ── Re-exports ────────────────────────────────────────────────────────────────
//
// The `agent-macros` generated code references everything through
// `agent_kit::...` paths, so consuming crates need no direct dependencies
// on core crates, serde, or schemars. The `serde`/`schemars` re-exports
// also let users write `#[derive(agent_kit::serde::Deserialize, ...)]`
// (pair with `#[serde(crate = "agent_kit::serde")]` /
// `#[schemars(crate = "agent_kit::schemars")]` when deriving in a crate
// that doesn't depend on those crates directly).

pub use crate::engine;
pub use crate::memory;
pub use crate::provider;
pub use crate::tools;
pub use schemars;
pub use serde;
pub use serde_json;

/// Default model used by generation methods when no `#[agent(model)]`
/// field is present.
///
/// Re-exported from [`crate::deepseek::DEFAULT_MODEL`] — vendor-specific
/// defaults live in the vendor module, not in the generic agent_kit
/// layer.  Downstream applications should override it via
/// a `String` field marked `#[agent(model)]` or their own configuration.
pub use crate::deepseek::DEFAULT_MODEL;
