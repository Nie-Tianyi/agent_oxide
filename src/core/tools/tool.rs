//! [`Tool`] trait — the core abstraction for LLM-callable tools.
//!
//! ## Why sync?
//!
//! The trait methods are synchronous (`fn execute`, not `async fn execute`).
//! This is intentional:
//!
//! - **Object-safe** — sync traits naturally support `dyn Tool` without `async_trait`.
//! - **All current tools are CPU-bound** (expression eval, string ops, file I/O).
//! - **Extensible** — if async tools are needed later, wrap in `spawn_blocking`
//!   or add an `AsyncTool` sub-trait.

use serde_json::Value;

use super::ToolError;
use super::progress::ProgressStream;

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
/// | [`execute_stream`](Tool::execute_stream) | Execute and return a [`ProgressStream`] |
///
/// # Progress streaming
///
/// Every tool returns a [`ProgressStream`] — a boxed, `Send`-able
/// [`Stream`](futures_core::Stream) of [`crate::tools::Progress`] events.  Short-lived
/// tools (calculator, file ops) emit a single [`crate::tools::Progress::Done`] event.
/// Long-running tools (shell) emit [`crate::tools::Progress::InProgress`] updates
/// followed by [`crate::tools::Progress::Done`] or [`crate::tools::Progress::Failed`].
pub trait Tool: Send + Sync {
    /// Tool name — used as `function.name` in API requests.
    fn name(&self) -> &str;

    /// Human-readable description shown to the model.
    fn description(&self) -> &str;

    /// JSON Schema describing the tool's expected arguments.
    fn parameter_schema(&self) -> Value;

    /// Execute using the same [`crate::ToolContext`] as the approval hooks.
    /// Clone the context into asynchronous streams and join workers before completion.
    /// Await `ctx.request_intervention(...)` inside the stream. Tokio runs
    /// this synchronous entry point on its blocking pool. Keep stream polls
    /// nonblocking and finish cleanup before emitting the terminal event.
    /// Return a tool error if the operation cannot start.
    ///
    /// Emit exactly one terminal event after cleanup. The engine stops polling
    /// at the first [`crate::tools::Progress::Done`] or [`crate::tools::Progress::Failed`].
    /// Ending the stream without either event fails this call.
    fn execute_stream(
        &self,
        args: &str,
        ctx: &crate::ToolContext,
    ) -> Result<ProgressStream, ToolError>;

    /// Convert an execution failure to a shareable observation. By default the
    /// engine preserves the original text so the model can correct its request.
    ///
    /// The engine calls this once for a failed execution, including startup
    /// errors and caught panics, before notifying hooks or publishing results.
    /// Keep the filter nonblocking. A caught filter panic yields a fixed message.
    /// Direct calls to `execute_stream` bypass this step. Protect arguments,
    /// approval decisions, progress, successful output and panic logs separately.
    ///
    /// ```
    /// use agent_oxide::tools::{tool, ProgressStream, Tool, ToolContext, ToolError};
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
    ///     fn execute_stream(&self, _: String, _: &ToolContext) -> Result<ProgressStream, ToolError> {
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
