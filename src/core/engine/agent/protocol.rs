//! Public errors, hook outcomes and UI events delivered by the agent.
//! A terminal event precedes Done on normal return. Dropping a run can interrupt delivery.

use crate::events::{RecordError, RunId};
use crate::provider::{FinishReason, ProviderError};
use crate::tools::ToolError;
use thiserror::Error;

/// Offer recovery guidance only for a known size failure. Arbitrary recorder
/// errors can contain private data and must stay out of user-facing messages.
fn recording_hint(record: &RecordError) -> &'static str {
    match record
        .source
        .downcast_ref::<crate::persistence::StoreError>()
    {
        Some(crate::persistence::StoreError::TooLarge { .. }) => {
            " (recording limit exceeded. For inline images use a URL or file_id)"
        }
        _ => "",
    }
}

/// Errors produced during an agent run.
///
/// Source chains are preserved (`Provider(#[source] ProviderError)` →
/// `ProviderError::Http(#[source] …)` → `reqwest::Error`), so callers can
/// trace to the root cause via [`std::error::Error::source`].
#[derive(Debug, Error)]
pub enum AgentError {
    /// The managed conversation could not start, continue or close cleanly.
    #[error("agent worker: {0}")]
    Worker(String),
    /// A proposed edit or an ownership check failed.
    #[error(transparent)]
    Context(#[from] crate::memory::ContextError),
    /// An application requested a cooperative stop.
    #[error("run cancelled")]
    Cancelled,
    /// Session acquisition, configuration or shutdown failed.
    #[error(transparent)]
    Session(#[from] crate::persistence::StoreError),
    /// A context must have at most one reliable recorder.
    #[error("multiple event recorders configured")]
    DuplicateRecorder,
    /// Execution stopped at an unconfirmed lifecycle transition.
    #[error("{0}{hint}", hint=recording_hint(.0))]
    Record(#[from] RecordError),
    /// The LLM provider call failed.
    #[error("provider error: {0}")]
    Provider(#[from] ProviderError),
    /// A tool returned an error.
    #[error("tool '{name}' error: {error}")]
    Tool {
        /// Registered tool name.
        name: String,
        #[source]
        /// Original error returned by the tool.
        error: ToolError,
    },
    /// The ReAct loop hit the configured step cap.
    #[error("max steps ({0}) reached")]
    MaxStepsReached(usize),
    /// The model returned an empty final answer.
    #[error("model returned empty output")]
    NoOutput,
    /// The provider response contained no choices.
    #[error("response has no choices")]
    NoChoices,
    /// The provider ended a stream without a terminal choice.
    #[error("stream ended before receiving finish_reason")]
    IncompleteStream,
    /// A non-streaming response omitted its terminal reason.
    #[error("response missing finish_reason")]
    MissingFinishReason,
    /// The provider filtered the response.
    #[error("response filtered by provider")]
    ContentFiltered,
    /// A tool call was incomplete or malformed.
    #[error("invalid tool call at index {index}: {reason}")]
    InvalidToolCall {
        /// Position of the invalid call in the response.
        index: usize,
        /// Protocol constraint the call violated.
        reason: &'static str,
    },
    /// The reason is unsupported or inconsistent with the accumulated calls.
    #[error("invalid finish reason: {0:?}")]
    InvalidFinishReason(FinishReason),
    /// Conversation memory could not be accessed (e.g. lock poisoned).
    #[error("memory error: {0}")]
    Memory(String),
    /// A hook rejected a tool call before execution.
    #[error("tool '{name}' rejected: {reason}")]
    ToolRejected {
        /// Registered tool name.
        name: String,
        /// Explanation supplied by the rejecting hook.
        reason: String,
    },
    /// The SSE stream produced no chunk within the timeout window.
    #[error("stream timed out — no data received from provider")]
    StreamTimeout,
}

// ── CallOrigin ────────────────────────────────────────────────────────────────

/// Distinguishes who initiated a tool or command invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CallOrigin {
    /// The LLM decided to invoke a tool.
    Llm,
    /// Reserved for harness-generated UI events such as local shell commands.
    User,
}

// ── Intervene ─────────────────────────────────────────────────────────────────

/// How a client should collect a response. Labels are display text only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InterventionOption {
    /// Submit the selected index immediately.
    Choice(String),
    /// Collect free-form text and submit it with the selected index.
    TextInput(String),
}

impl InterventionOption {
    /// Return the display label without changing its punctuation.
    pub fn label(&self) -> &str {
        match self {
            Self::Choice(label) | Self::TextInput(label) => label,
        }
    }
}

impl From<&str> for InterventionOption {
    /// A plain label always represents a fixed choice.
    fn from(label: &str) -> Self {
        Self::Choice(label.to_owned())
    }
}

/// A hook or tool asks the user to select an option.
#[derive(Debug, Clone)]
pub struct InterventionRequest {
    /// Opaque id generated by the requester — echoed back in the response
    /// so the requester can correlate when multiple requests are in flight.
    pub request_id: String,
    /// Short question displayed prominently.
    /// e.g. `"Approve shell command?"`, `"Choose build system"`
    pub title: String,
    /// Detailed context — the shell command, a diff, conflicting paths, etc.
    pub description: String,
    /// Ordered options indexed by [`InterventionResponse::chosen`].
    pub options: Vec<InterventionOption>,
}

/// The user's answer to an [`InterventionRequest`].
#[derive(Debug, Clone)]
pub struct InterventionResponse {
    /// Index into [`InterventionRequest::options`] that the user selected,
    /// or `None` if the user dismissed the prompt (Esc / cancel).
    pub chosen: Option<usize>,
    /// Text supplied for [`InterventionOption::TextInput`].
    pub custom_text: Option<String>,
}

/// Final disposition of an approved tool call, borrowed for the duration of
/// [`AgentHook::on_tool_finish`](crate::AgentHook::on_tool_finish).
/// Treat all payloads as potentially sensitive. Only started calls consume quota.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolOutcome<'a> {
    /// Execution finished successfully with this model-visible observation.
    Success(&'a str),
    /// Execution started and failed. The tool's error filter has already run.
    Failed(&'a str),
    /// A later approval hook vetoed the call with this reason.
    Rejected(&'a str),
    /// The engine stopped the call before entering the tool, e.g. on cancellation,
    /// missing registration or a failed dispatch confirmation.
    Aborted(&'a str),
}

// ── RunOutcome ────────────────────────────────────────────────────────────────

/// Describes how an agent run terminated.
///
/// Passed to [`crate::engine::AgentHook::on_run_finish`] so
/// hooks can distinguish success, error, and cancellation.
#[derive(Debug, Clone)]
pub enum RunOutcome {
    /// Agent completed successfully with the final answer text.
    Success {
        /// The final assistant text returned to the caller.
        answer: String,
    },
    /// Agent terminated with an error (provider, tool, max-steps, etc.).
    Error {
        /// Human-readable error message formatted from [`AgentError`].
        error: String,
    },
    /// The user cancelled the run (e.g. Ctrl+C in the TUI).
    Cancelled,
}

impl RunOutcome {
    /// Snapshot the execution result before any finish hook can encounter a recording error.
    pub(super) fn from_result(result: &Result<String, AgentError>) -> Self {
        match result {
            Ok(answer) => Self::Success {
                answer: answer.clone(),
            },
            Err(AgentError::Cancelled) => Self::Cancelled,
            Err(error) => Self::Error {
                error: error.to_string(),
            },
        }
    }
}

// ── AgentEvent ────────────────────────────────────────────────────────────────

/// Streaming events produced during an agent run.
///
/// Events flow from the agent loop to the application (e.g. a TUI) over a
/// single [`tokio::sync::mpsc::unbounded_channel`].  Every event type the
/// framework can produce is a variant of this enum — applications never
/// need to define their own custom event type.
#[derive(Debug, Clone)]
pub enum AgentEvent {
    /// An agent run has started — the TUI should enter "streaming" mode.
    RunStarted {
        /// Identity of this invocation.
        run_id: RunId,
        /// Stable session identifier shared with hooks.
        session_id: String,
        /// The user input that triggered this run.
        user_input: String,
    },
    /// A text token from the LLM response stream.
    Token(String),
    /// A reasoning / chain-of-thought token.
    ReasoningToken(String),
    /// A tool call has started streaming — emitted as soon as the tool name
    /// is known from the SSE stream, before arguments are fully accumulated.
    /// This gives the UI immediate feedback rather than waiting for the full
    /// streaming response to finish.
    ToolCallStart {
        /// Identifier shared by progress and terminal events.
        id: String,
        /// Registered tool name.
        name: String,
    },
    /// A tool or user-command invocation, emitted before execution begins.
    /// Use [`origin`](CallOrigin) to distinguish LLM tool calls from
    /// user-initiated commands (e.g. `!git status`).
    ToolCall {
        /// Identifier shared by progress and terminal events.
        id: String,
        /// Registered tool name.
        name: String,
        /// Complete serialized argument text before execution.
        arguments: String,
        /// Who initiated this call — the LLM or the user.
        origin: CallOrigin,
    },
    /// Tool execution completed successfully.
    ToolSuccessful {
        /// Identifier shared by progress and terminal events.
        id: String,
        /// Registered tool name.
        name: String,
        /// Final observation delivered to the conversation.
        output: String,
    },
    /// A hook rejected the tool before it could execute (e.g. sandbox policy).
    ToolRejected {
        /// Identifier shared by progress and terminal events.
        id: String,
        /// Registered tool name.
        name: String,
        /// Policy explanation for skipping execution.
        reason: String,
    },
    /// Tool execution failed — the tool returned an error or was not found.
    ToolFailure {
        /// Identifier shared by progress and terminal events.
        id: String,
        /// Registered tool name.
        name: String,
        /// Failure description for the caller.
        error: String,
    },
    /// Real-time progress update from a running tool.
    ToolProgress {
        /// Identifier shared by progress and terminal events.
        id: String,
        /// Registered tool name.
        name: String,
        /// Transient update that does not complete the call.
        message: String,
    },
    /// A hook is requesting user intervention before proceeding.
    /// The application should render the request, collect an answer, and
    /// send back an [`InterventionResponse`] via the intervention channel.
    InterventionRequired(InterventionRequest),
    /// The agent completed the run successfully — carries the final answer.
    /// Emitted before [`Done`](AgentEvent::Done).
    RunCompleted {
        /// The final assistant text returned by the model.
        answer: String,
    },
    /// The agent run terminated with an error.
    /// Emitted before [`Done`](AgentEvent::Done).
    RunFailed {
        /// Human-readable error message.
        error: String,
    },
    /// The user cancelled the agent run (e.g. Ctrl+C).
    /// Emitted before [`Done`](AgentEvent::Done).
    Cancelled,
    /// The agent has finished the current run — reset streaming state.
    /// Final event on normal return. Dropping the run future can skip delivery.
    Done,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_agent_error_display() {
        assert!(AgentError::MaxStepsReached(10).to_string().contains("10"));
        assert!(AgentError::NoOutput.to_string().contains("empty"));
    }

    #[test]
    fn test_provider_error_source_chain() {
        // The source chain must survive the provider → agent boundary:
        // AgentError::Provider → ProviderError::Http → the transport
        // error (a boxed io::Error stands in for reqwest::Error here —
        // reqwest 0.13 does not allow constructing Error values outside
        // the crate, but the boxing path is identical).
        let io = std::io::Error::new(std::io::ErrorKind::ConnectionRefused, "refused");
        let provider_err = ProviderError::Http(Box::new(io));
        let agent_err = AgentError::from(provider_err);

        let transport = std::error::Error::source(&agent_err)
            .and_then(std::error::Error::source)
            .expect("chain: AgentError → ProviderError → transport error");
        assert!(
            transport.to_string().contains("refused"),
            "transport error must survive the chain, got: {transport}"
        );
    }
}
