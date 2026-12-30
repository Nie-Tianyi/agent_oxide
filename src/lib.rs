//! # Agent Oxide
//!
//! A modular agent framework for Rust — ReAct loop engine, LLM provider
//! abstraction, tool system, lifecycle events, persistence and observability.
//! Extensions include sandbox, skills, compaction and subagents.
//!
//! The main crate re-exports `#[derive(Agent)]`, `#[agent_impl]` and `#[tool]`.
//! Add these dependencies and set `DEEPSEEK_API` before running the example.
//!
//! ```toml
//! [dependencies]
//! agent_oxide = "0.10.0"
//! tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
//! ```
//!
//! # Quick start
//!
//! ```no_run
//! use agent_oxide::prelude::*;
//!
//! #[tokio::main]
//! async fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let client = DeepSeekClient::new(std::env::var("DEEPSEEK_API")?);
//!
//!     let agent = Agent::builder(client, "deepseek-chat")
//!         .system_prompt("You are a helpful assistant.")
//!         .build()?;
//!
//!     let answer = agent.run("What is 2+2?").await?;
//!     println!("{answer}");
//!     Ok(())
//! }
//! ```
//!
//! # Module layout
//!
//! The source is organized as [`core`] (engine layer) and [`extensions`]
//! (optional capabilities); every module is re-exported at the crate root,
//! so the public API is flat — `agent_oxide::provider`, `agent_oxide::sandbox`, …
//!
//! | Module | Role |
//! |--------|------|
//! | [`provider`] | `LLMClient` trait and shared types (`Message`, `ToolCall`, …) |
//! | [`deepseek`] | DeepSeek API client |
//! | [`memory`] | Conversation memory buffer |
//! | [`tools`] | `Tool` trait, `ToolRegistry`, `#[tool]` macro |
//! | [`events`] | Execution facts, observers and recorders |
//! | [`jsonl`] | Append-only session files |
//! | `sqlite` | Transactional sessions with `persistence-sqlite` |
//! | [`in_ram`] | Process-local session storage |
//! | [`engine`] | Agent ReAct loop, `AgentHook`, `AgentEvent` |
//! | [`util`] | Shared utilities (`iso8601_now`) |
//! | [`agent_kit`] | NVIDIA OO Agents-style ergonomics |
//! | [`compact`] | Compaction hooks (micro/macro) |
//! | [`observability`] | Full-chain tracing |
//! | [`persistence`] | Conversation save/load |
//! | [`sandbox`] | 5-layer security sandbox |
//! | [`skills`] | Skill discovery, registry, `SkillTool` + `SkillHook` |
//! | [`subagent`] | Spawn child agents as tools |

#![deny(unsafe_code)]

// In-crate tests expand the same absolute paths as downstream macro users.
#[cfg(test)]
extern crate self as agent_oxide;

// ── Core modules (engine layer, src/core/) ─────────────────────────────────────

pub mod core;
/// Typed engine lifecycle events and delivery contracts.
pub use core::events;
/// Explicitly selected process-local session storage.
pub use core::in_ram;
/// Explicitly selected file-backed session storage.
pub use core::jsonl;
/// Confirmed run statistics and opt-in tracing.
pub use core::observability;
/// Conversation persistence — save/load threads.
pub use core::persistence;
#[cfg(feature = "persistence-sqlite")]
pub use core::sqlite;

/// LLM provider abstraction — `LLMClient` trait and shared types.
pub use core::provider;
pub use provider::{
    Choice, ChoiceMessage, ChunkChoice, CompletionRequest, CompletionResponse, ContentBlock,
    ContentError, Delta, FinishReason, FunctionDef, Image, ImageDetail, ImageSource, LLMClient,
    Message, MessageBlocks, MessageContent, ProviderError, ReasoningEffort, Role, StreamChunk,
    ToolCall, ToolCallFunction, ToolCallKind, ToolChoice, ToolChoiceFunction, ToolDef, ToolDefKind,
    Usage,
};

/// DeepSeek API client — implements `provider::LLMClient`.
pub use core::deepseek;
pub use deepseek::{DeepSeekClient, DeepSeekError, DeepSeekRequest, DeepSeekStream};

/// Conversation memory management.
pub use core::memory;
pub use memory::{Memory, MemoryEditor, PendingHints, SharedMemory};

/// Tool abstraction — `Tool` trait, `ToolRegistry`, and JSON Schema generation.
pub use core::tools;
pub use tools::{
    Async, AsyncTool, Blocking, BlockingTool, IntoRegisteredTool, RegisteredTool, Tool,
    ToolContext, ToolError, ToolRegistry, tool_to_def,
};

/// Use on implementations of asynchronous framework traits, including [LLMClient],
/// [AsyncTool], [AgentHook], [events::EventRecorder], [persistence::SessionStore]
/// and [persistence::SessionWriter].
pub use async_trait::async_trait;

/// Agent engine — ReAct loop, `AgentHook` lifecycle, `AgentEvent` streaming.
pub use core::engine;
pub use engine::{
    Agent, AgentBuilder, AgentError, AgentEvent, AgentHandle, AgentHook, CallOrigin, EngineContext,
    EngineContextBuilder, ExecutionPolicy, HookContext, InterventionOption, InterventionRequest,
    InterventionResponse, ResponseRouter, RunOutcome, ToolOutcome, UserCommand, UserCommandError,
    UserCommandSender, WorkerFailure, next_request_id,
};

/// Shared workspace utilities.
pub use core::util;
pub use util::iso8601_now;

// ── Extension modules (src/extensions/) ────────────────────────────────────────

pub mod extensions;

pub use agent_kit::{AgentAssembler, AgentBlueprint, BuildConfig, ContextBlock, ContextBlockHook};
/// NVIDIA OO Agents-style ergonomics on top of the core API.
pub use extensions::agent_kit;

/// Compaction hooks — micro (tool-output clearing) / macro (LLM summarisation).
pub use extensions::compact;
/// 5-layer security sandbox — `WorkspaceFs`, `ShellFilter`, `SandboxHook`, …
pub use extensions::sandbox;
/// Skill definitions, discovery, registry, `SkillTool` + `SkillHook`.
pub use extensions::skills;
/// Subagent as Tool — spawn autonomous sub-agents.
pub use extensions::subagent;

// ── Proc macros and their support crates ──────────────────────────────────────

/// The `#[derive(Agent)]` / `#[agent_impl]` / `#[tool]` proc macros.
pub use agent_oxide_macros::{Agent, agent_impl, tool};

/// Re-exported for macro-generated code and ergonomic derives.
pub use schemars;
pub use serde;
pub use serde_json;

// ── Prelude ─────────────────────────────────────────────────────────────────────

/// Convenience prelude — the most commonly used types and macros.
pub mod prelude {
    #[cfg(feature = "persistence-sqlite")]
    pub use crate::sqlite::{self, SqliteStore};
    pub use crate::{
        Agent, AgentBuilder, AgentHandle, AgentHook, AsyncTool, BlockingTool, ContentBlock,
        DeepSeekClient, HookContext, Image, ImageDetail, IntoRegisteredTool, LLMClient, Memory,
        Message, MessageContent, ReasoningEffort, RegisteredTool, Role, SharedMemory, Tool,
        ToolContext, ToolOutcome, ToolRegistry, UserCommand, UserCommandError, UserCommandSender,
        agent_impl, agent_kit, compact, deepseek, engine, events, in_ram, jsonl, memory,
        observability, persistence, provider, sandbox, skills, subagent, tool, tools, util,
    };
}
