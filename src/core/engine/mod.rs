//! # Engine — Agent ReAct Loop
//!
//! Core agent loop with [`AgentHook`] lifecycle and streaming [`AgentEvent`]s.
//!
//! # Quick start
//!
//! ```no_run
//! # use agent_oxide::prelude::*;
//! # async fn demo(client: DeepSeekClient) -> Result<(), Box<dyn std::error::Error>> {
//! let agent = Agent::builder(client, "deepseek-chat").build()?;
//! match agent.run("Hello").await {
//!     Ok(answer) => println!("{answer}"),
//!     Err(error) => return Err(error.into()),
//! }
//! # Ok(())
//! # }
//! ```
//!
//! # Key types
//!
//! | Type | Role |
//! |------|------|
//! | [`Agent`] | The ReAct loop — call [`run`](Agent::run) or [`run_with_events`](Agent::run_with_events) |
//! | [`AgentBuilder`] | Fluent constructor — the primary entry point for most users |
//! | [`EngineContext`] | Configuration bag — use [`EngineContext::builder`] for the advanced API |
//! | [`EngineContextBuilder`] | Builder for `EngineContext` — advanced users only |
//! | [`AgentHook`] | Lifecycle callbacks — implement to observe or intercept agent actions |
//! | [`AgentEvent`] | Streaming events — Token, ToolCallStart, ToolCall, ToolSuccessful, ToolFailure, Done, ... |
//! | [`AgentError`] | Error type — Provider, Tool, MaxStepsReached, ... |

mod agent;
mod builder;
mod commands;
mod context;
mod event_sender;
mod hooks;
pub mod intervention;
mod panic;
mod policy;
mod response_router;

pub(in crate::core) use agent::valid_recorded_completion;
pub use agent::{
    Agent, AgentError, AgentEvent, CallOrigin, InterventionOption, InterventionRequest,
    InterventionResponse, RunOutcome, ToolOutcome,
};
pub use builder::AgentBuilder;
pub use commands::{AgentHandle, UserCommand, UserCommandError, UserCommandSender, WorkerFailure};
pub use context::{EngineContext, EngineContextBuilder};
pub use hooks::{AgentHook, HookContext, HookRegistration};
pub use panic::panic_message;
pub use policy::ExecutionPolicy;
pub use response_router::{ResponseRouter, next_request_id};

pub(crate) const DEFAULT_MAX_STEPS: usize = 50;
pub(crate) const DEFAULT_MAX_RETRIES: usize = 3;
pub(crate) const DEFAULT_STREAMING: bool = true;
