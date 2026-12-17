//! Version-one JSONL codec. A checksum covers exact batch bytes, including
//! identity and predecessor. A newline delimits a complete frame. Only sync confirms it.
//! The wire projection is separate from the engine's evolving event enum.

use super::*;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use std::num::NonZeroUsize;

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
        hint: bool,
        message: RecordedMessage,
    },
    /// Model request descriptor.
    LlmRequested {
        /// Legacy requests did not expose retries.
        #[serde(default = "first_attempt")]
        attempt: NonZeroUsize,
        #[serde(default)]
        tool_count: usize,
        max_tokens: Option<u32>,
        reasoning_effort: Option<crate::provider::ReasoningEffort>,
        /// Committed context at dispatch. Absent in early v1 recordings.
        #[serde(default)]
        context_version: Option<u64>,
        step: usize,
        model: String,
        context_len: usize,
        streaming: bool,
    },
    /// Failed generation.
    LlmFailed {
        step: usize,
        failure: Option<crate::events::AttemptFailure>,
    },
    /// Hook-owned model usage.
    Auxiliary(crate::events::AuxiliaryCall),
    /// Accepted assistant response.
    LlmCompleted {
        elapsed: Option<std::time::Duration>,
        step: usize,
        reason: crate::FinishReason,
        usage: Option<crate::Usage>,
        message: RecordedMessage,
    },
    /// Confirmed approval.
    ToolIntent { request: MessageId, call_id: String },
    /// One attempted or rejected result.
    ToolResult {
        execution: Option<crate::events::ToolExecution>,
        request: MessageId,
        status: ToolStatus,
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
    RunFinished { succeeded: bool },
}

/// Session identity appears once in the batch header.
#[derive(Serialize, Deserialize)]
#[serde(
    tag = "type",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
enum RecordV1 {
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

/// Serialized content protected by the checksum.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Payload {
    /// Version checked before interpreting the records.
    schema_version: u32,
    /// Must match the canonical filename.
    session_id: String,
    /// Stable retry key.
    batch_id: BatchId,
    /// Expected previous committed tail.
    expected_last_sequence: u64,
    /// Nonempty ordered transitions.
    records: Vec<RecordV1>,
}

/// Read the exact payload slice without copying or reformatting.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Frame<'a> {
    /// IEEE CRC32 for accidental corruption detection.
    crc32: u32,
    /// Raw input bytes used in verification.
    #[serde(borrow)]
    batch: &'a RawValue,
}

/// Read only the schema discriminator before choosing the payload decoder.
#[derive(Deserialize)]
struct Version {
    schema_version: u32,
}

/// Bounded encoder. Stop serialization as soon as a frame cannot fit.
struct Buffer {
    /// In-progress payload.
    bytes: Vec<u8>,
    /// Upper bound before adding the envelope.
    limit: usize,
}
impl Write for Buffer {
    fn write(&mut self, input: &[u8]) -> io::Result<usize> {
        if input.len() > self.limit - self.bytes.len() {
            return Err(io::Error::other("frame limit exceeded"));
        }
        self.bytes.extend_from_slice(input);
        Ok(input.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Encode before touching the destination. The limit includes framing and LF.
pub(super) fn encode(batch: &RecordBatch, limit: usize) -> Result<Vec<u8>, StoreError> {
    let records = batch
        .records()
        .iter()
        .map(|record| match record {
            SessionRecord::SessionCreated(initial) => RecordV1::Created(initial.clone()),
            SessionRecord::Seeded(origin, initial) => {
                RecordV1::Seeded(origin.clone(), initial.clone())
            }
            SessionRecord::Renamed(title) => RecordV1::Renamed(title.clone()),
            SessionRecord::Execution(event) => RecordV1::Execution {
                run_id: event.run_id,
                fact: event.kind.clone(),
            },
        })
        .collect();
    let payload = Payload {
        schema_version: batch.schema_version(),
        session_id: batch.session_id().as_str().into(),
        batch_id: batch.receipt().batch_id,
        expected_last_sequence: batch.expected_last_sequence(),
        records,
    };
    let too_large = || StoreError::TooLarge {
        session: batch.session_id().clone(),
        limit,
    };
    let mut buffer = Buffer {
        bytes: Vec::new(),
        limit,
    };
    serde_json::to_writer(&mut buffer, &payload).map_err(|_| too_large())?;
    let checksum = crc32fast::hash(&buffer.bytes);
    let mut line = format!(r#"{{"crc32":{checksum},"batch":"#).into_bytes();
    if line.len() + buffer.bytes.len() + 2 > limit {
        return Err(too_large());
    }
    line.extend_from_slice(&buffer.bytes);
    line.extend_from_slice(b"}\n");
    Ok(line)
}

/// Validate a complete frame without returning user content in errors.
pub(super) fn decode(
    id: &SessionId,
    previous: u64,
    line: &[u8],
) -> Result<RecordBatch, StoreError> {
    let position = previous.saturating_add(1);
    let corrupt = || StoreError::Corrupt(id.clone(), position);
    if !line.ends_with(b"\n") {
        return Err(corrupt());
    }
    let frame: Frame = serde_json::from_slice(line).map_err(|_| corrupt())?;
    let bytes = frame.batch.get().as_bytes();
    if crc32fast::hash(bytes) != frame.crc32 {
        return Err(corrupt());
    }
    let version: Version = serde_json::from_slice(bytes).map_err(|_| corrupt())?;
    if version.schema_version != SCHEMA_VERSION {
        return Err(StoreError::UnsupportedVersion(
            id.clone(),
            position,
            version.schema_version,
        ));
    }
    let payload: Payload = serde_json::from_slice(bytes).map_err(|_| corrupt())?;
    if payload.session_id != id.as_str() || payload.expected_last_sequence != previous {
        return Err(corrupt());
    }
    let records = payload
        .records
        .into_iter()
        .map(|record| match record {
            RecordV1::Created(initial) => SessionRecord::SessionCreated(initial),
            RecordV1::Seeded(origin, initial) => SessionRecord::Seeded(origin, initial),
            RecordV1::Renamed(title) => SessionRecord::Renamed(title),
            RecordV1::Execution { run_id, fact } => SessionRecord::Execution(EngineEvent {
                session_id: id.clone(),
                run_id,
                kind: fact,
            }),
        })
        .collect();
    RecordBatch::new(id.clone(), payload.batch_id, previous, records).map_err(|_| corrupt())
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
