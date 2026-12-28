//! # Tools — abstraction layer
//!
//! Defines the [`Tool`] trait, [`ToolRegistry`] container, and JSON Schema
//! generation helpers.
//!
//! Concrete tool implementations live in downstream crates (e.g. your binary).

mod dispatch;
mod error;
mod registry;
mod schema;
mod tool;

pub use crate::engine::intervention::ToolContext;
pub use agent_oxide_macros::tool;
pub use dispatch::{Async, Blocking, IntoRegisteredTool, RegisteredTool};
pub use error::ToolError;
pub use registry::{ToolRegistry, tool_to_def};
pub use schema::generate_schema;
pub use tool::{AsyncTool, BlockingTool, Tool};
