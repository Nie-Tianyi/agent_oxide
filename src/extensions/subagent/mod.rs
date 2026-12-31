//! # Subagent — Spawn child agents as tools
//!
//! Provides [`SubagentTool`] — a [`Tool`](crate::tools::Tool) that spawns a fresh
//! [`Agent`](crate::engine::Agent) to complete complex sub-tasks.  When the parent
//! LLM calls the tool, a child agent is created with its own memory and a
//! filtered tool set, runs to completion, and streams progress back.
//!
//! Subagents are defined as Markdown files with YAML frontmatter (Claude
//! Code `agents/*.md` style): drop definitions into an `agents/` directory,
//! and each one becomes its own tool named after the definition, with the
//! definition's `description` as the routing signal the parent LLM sees.
//!
//! # Quick start
//!
//! ```no_run
//! # use agent_oxide::prelude::*;
//! # async fn demo(client: DeepSeekClient) -> Result<(), Box<dyn std::error::Error>> {
//! use agent_oxide::subagent::{SubagentRegistry, register_subagents};
//! let model = "deepseek-chat";
//! use agent_oxide::persistence::{Session, in_ram::InRAMStore};
//! let session = Session::create(std::sync::Arc::new(InRAMStore::new())).await?;
//! let memory = session.shared_memory();
//! let registry = SubagentRegistry::discover(&["./agents".into()]);
//! let parent_tools = ToolRegistry::new();
//! let agent = register_subagents(
//!     Agent::builder(client.clone(), model).session(session),
//!     client, &registry, &parent_tools, memory, model,
//! ).build()?;
//! agent.close().await?;
//! # Ok(())
//! # }
//! ```
//!
//! A single definition can also be wired directly:
//!
//! ```no_run
//! # use agent_oxide::prelude::*;
//! # async fn demo(client: DeepSeekClient, definition: agent_oxide::subagent::SubagentDef) -> Result<(), Box<dyn std::error::Error>> {
//! use agent_oxide::subagent::SubagentTool;
//! let tool = SubagentTool::new(
//!     client, definition, &ToolRegistry::new(), SharedMemory::default(), "deepseek-chat",
//! );
//! # Ok(())
//! # }
//! ```
//!
//! See [`SubagentDef`] for the fields read from each definition.

mod config;
mod def;
mod filter;
mod registry;
mod tool;

pub use def::{SubagentDef, SubagentError};
pub use registry::{SubagentRegistry, register_subagents};
pub use tool::SubagentTool;
