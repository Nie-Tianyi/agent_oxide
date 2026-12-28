//! Error types for the tools system.

use thiserror::Error;

/// Error produced during tool execution.
///
/// The engine shares the displayed text with the model, UI, failure hooks
/// and configured recorders by default. Omit secrets and private inputs.
/// See [`Tool::filter_error`](crate::tools::Tool::filter_error).
#[derive(Debug, Clone, PartialEq, Error)]
pub enum ToolError {
    /// A complete failure observation, including any safe partial output.
    #[error("{0}")]
    Observation(String),
    /// Tool runtime error (division by zero, invalid expression, etc.).
    #[error("tool execution error: {0}")]
    Execution(String),
    /// Invalid arguments — JSON parse failure, missing required field, wrong type.
    #[error("invalid tool arguments: {0}")]
    InvalidArgs(String),
}
