//! Shared v1 record projection. Each backend owns its framing and verifies
//! the version and session identity before decoding any facts.

use super::{HistoryOrigin, SessionRecord};
use crate::events::*;
use serde::{Deserialize, Serialize};
use std::{num::NonZeroUsize, sync::Arc};

/// Explicitly enumerate supported event variants so adding a new runtime
/// transition forces a decision about wire compatibility.
#[derive(Serialize, Deserialize)]
#[serde(
    remote = "EventKind",
    tag = "event",
    content = "data",
    rename_all = "snake_case",
    deny_unknown_fields
)]
enum FactV1 {
    /// Invocation entry.
    RunStarted,
    /// Logical model step.
    StepStarted(NonZeroUsize),
    /// Confirmed input.
    Input {
        /// Whether this input is a queued hint.
        hint: bool,
        /// Immutable recorded message and revision.
        message: RecordedMessage,
    },
    /// Model request descriptor.
    LlmRequested {
        /// Legacy requests did not expose retries.
        #[serde(default = "first_attempt")]
        attempt: NonZeroUsize,
        /// Number of tools advertised to the model.
        #[serde(default)]
        tool_count: usize,
        /// Requested output token cap.
        max_tokens: Option<u32>,
        /// Requested reasoning effort, if specified.
        reasoning_effort: Option<crate::provider::ReasoningEffort>,
        /// Committed context at dispatch. Absent in early v1 recordings.
        #[serde(default)]
        context_version: Option<u64>,
        /// Logical step for this dispatch.
        step: usize,
        /// Provider model identifier.
        model: String,
        /// Number of messages submitted.
        context_len: usize,
        /// Whether deltas were requested.
        streaming: bool,
    },
    /// Failed generation.
    LlmFailed {
        /// Logical step for this dispatch.
        step: usize,
        /// Failure classification when recorded.
        failure: Option<crate::events::AttemptFailure>,
    },
    /// Hook-owned model usage.
    Auxiliary(crate::events::AuxiliaryCall),
    /// Accepted assistant response.
    LlmCompleted {
        /// Time spent awaiting the model.
        elapsed: Option<std::time::Duration>,
        /// Logical step for this dispatch.
        step: usize,
        /// Provider stop reason.
        reason: crate::FinishReason,
        /// Reported token counts when available.
        usage: Option<crate::Usage>,
        /// Immutable recorded message and revision.
        message: RecordedMessage,
    },
    /// Confirmed approval.
    ToolIntent {
        /// Assistant message containing the approved request.
        request: MessageId,
        /// Provider identifier within that message.
        call_id: String,
    },
    /// One attempted or rejected result.
    ToolResult {
        /// Execution details when available.
        execution: Option<crate::events::ToolExecution>,
        /// Parent assistant or user tool request.
        request: MessageId,
        /// Disposition of this call.
        status: ToolStatus,
        /// Immutable recorded message and revision.
        message: RecordedMessage,
    },
    /// Publication marker.
    ToolGroupCommitted(MessageId),
    /// Confirmed cooperative cancellation.
    RunCancelled,
    /// Ordered context delta confirmed before publication.
    ContextEdited(Arc<crate::memory::ContextPatch>),
    /// A direct application invocation, paired with the usual intent and result.
    UserToolRequested(RecordedMessage),
    /// Run terminal.
    RunFinished {
        /// Whether the invocation returned successfully.
        succeeded: bool,
    },
}

/// Session identity appears once in the batch header.
#[derive(Serialize, Deserialize)]
#[serde(
    tag = "type",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub(crate) enum RecordV1 {
    /// Original preloaded context.
    Created(Arc<[RecordedMessage]>),
    /// Imported or masked seed with explicit recovery limitations.
    Seeded(HistoryOrigin, Arc<[RecordedMessage]>),
    /// New display title.
    Renamed(String),
    /// Ordered engine transition.
    Execution {
        /// Invocation association.
        run_id: RunId,
        /// Frozen wire representation.
        #[serde(with = "FactV1")]
        fact: EventKind,
    },
}

impl From<&SessionRecord> for RecordV1 {
    fn from(record: &SessionRecord) -> Self {
        match record {
            SessionRecord::SessionCreated(initial) => RecordV1::Created(initial.clone()),
            SessionRecord::Seeded(origin, initial) => {
                RecordV1::Seeded(origin.clone(), initial.clone())
            }
            SessionRecord::Renamed(title) => RecordV1::Renamed(title.clone()),
            SessionRecord::Execution(event) => RecordV1::Execution {
                run_id: event.run_id,
                fact: event.kind.clone(),
            },
        }
    }
}
impl RecordV1 {
    /// Restore the identity stored by the containing batch.
    pub(crate) fn into_record(self, id: &SessionId) -> SessionRecord {
        match self {
            RecordV1::Created(initial) => SessionRecord::SessionCreated(initial),
            RecordV1::Seeded(origin, initial) => SessionRecord::Seeded(origin, initial),
            RecordV1::Renamed(title) => SessionRecord::Renamed(title),
            RecordV1::Execution { run_id, fact } => SessionRecord::Execution(EngineEvent {
                session_id: id.clone(),
                run_id,
                kind: fact,
            }),
        }
    }
}
/// Earlier v1 requests correspond to one logical dispatch.
fn first_attempt() -> NonZeroUsize {
    NonZeroUsize::MIN
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Decode an early v1 request without guessing extra dispatches. Zero
    /// attempts are never valid even in a hand-edited record.
    #[test]
    fn legacy_requests_default_to_one_and_zero_is_invalid() -> Result<(), serde_json::Error> {
        let mut record = serde_json::json!({"event":"llm_requested","data":{
            "step":1,"model":"test","context_len":4,"streaming":true
        }});
        let request = FactV1::deserialize(record.clone())?;
        assert!(matches!(
            request,
            EventKind::LlmRequested {
                attempt: NonZeroUsize::MIN,
                context_version: None,
                ..
            }
        ));
        record["data"]["attempt"] = serde_json::json!(0);
        assert!(FactV1::deserialize(record).is_err());
        Ok(())
    }
}
