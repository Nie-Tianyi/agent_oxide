//! [`Tool`] trait — the core abstraction for LLM-callable tools.
//!
//! Implement one execution trait per tool. The registry selects scheduling
//! before user code runs. Both paths report previews through ToolContext.

use serde_json::Value;

use super::ToolError;

/// A tool that can be called by an LLM.
///
/// # Sensitive data
///
/// The engine forwards tool errors and caught panic messages by default.
/// The model, UI, hooks and recorders may see credentials, private paths or
/// input values embedded in those messages. Remove sensitive details at the
/// source or override [`Tool::filter_error`].
/// Keep progress and successful output safe independently.
///
/// # Required methods
///
/// | Method | Purpose |
/// |--------|---------|
/// | [`name`](Tool::name) | Tool name, maps to `function.name` in API requests |
/// | [`description`](Tool::description) | Human-readable description for the model |
/// | [`parameter_schema`](Tool::parameter_schema) | JSON Schema for the tool's arguments |
pub trait Tool: Send + Sync {
    /// Tool name — used as `function.name` in API requests.
    fn name(&self) -> &str;

    /// Human-readable description shown to the model.
    fn description(&self) -> &str;

    /// JSON Schema describing the tool's expected arguments.
    fn parameter_schema(&self) -> Value;

    /// Convert an execution failure to a shareable observation. By default the
    /// engine preserves the original text so the model can correct its request.
    ///
    /// The engine calls this once for a failed execution, including startup
    /// errors and caught panics, before notifying hooks or publishing results.
    /// Keep the filter nonblocking. A caught filter panic yields a fixed message.
    /// Direct calls to `execute` bypass this step. Protect arguments,
    /// approval decisions, progress, successful output and panic logs separately.
    ///
    /// ```
    /// use agent_oxide::tools::{tool, Tool, ToolContext, ToolError};
    ///
    /// fn redact(_error: String) -> String {
    ///     "Lookup failed. Verify access before retrying.".into()
    /// }
    ///
    /// #[tool(name = "lookup", description = "Look up a record", args = String,
    ///        error_filter = redact)]
    /// struct Lookup;
    ///
    /// impl Lookup {
    ///     fn execute(&self, _: String, _: &ToolContext) -> Result<String, ToolError> {
    ///         Err(ToolError::Execution("private detail".into()))
    ///     }
    /// }
    /// assert_eq!(Lookup.filter_error("private detail".into()),
    ///            "Lookup failed. Verify access before retrying.");
    /// ```
    fn filter_error(&self, error: String) -> String {
        error
    }

    /// Convert to a [`crate::provider::ToolDef`] for API requests.
    fn to_def(&self) -> crate::provider::ToolDef {
        crate::provider::ToolDef {
            kind: crate::provider::ToolDefKind::Function,
            function: crate::provider::FunctionDef {
                name: self.name().to_owned(),
                description: Some(self.description().to_owned()),
                parameters: Some(self.parameter_schema()),
            },
        }
    }
}

/// A synchronous operation run on the blocking pool when Tokio is available.
pub trait BlockingTool: Tool {
    /// Decode JSON arguments and return one observation or a tool error.
    /// Report previews via the invocation context and join workers before returning.
    /// Once started, blocking work cannot be forcibly cancelled by the executor.
    fn execute(&self, args: &str, ctx: &crate::ToolContext) -> Result<String, ToolError>;
}

/// A nonblocking operation polled by the caller's executor.
/// Apply `#[agent_oxide::async_trait]` to handwritten implementations.
/// The `#[tool(..., mode = "async")]` macro adds it automatically.
#[crate::async_trait]
pub trait AsyncTool: Tool {
    /// Decode JSON arguments and return one observation or a tool error.
    /// Implement with `async fn execute`. Dropping the future cancels polling.
    /// Keep blocking work off the executor and finish cleanup before returning.
    async fn execute(&self, args: &str, ctx: &crate::ToolContext) -> Result<String, ToolError>;
}
