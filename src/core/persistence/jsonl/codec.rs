//! Version-one JSONL codec. A checksum covers exact batch bytes, including
//! identity and predecessor. A newline delimits a complete frame. Only sync confirms it.
//! The wire projection is separate from the engine's evolving event enum.

use super::*;
use crate::persistence::wire::RecordV1;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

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
struct BoundedWriteBuffer {
    /// In-progress payload.
    bytes: Vec<u8>,
    /// Upper bound before adding the envelope.
    limit: usize,
}
impl Write for BoundedWriteBuffer {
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
    let records = batch.records().iter().map(RecordV1::from).collect();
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
    let mut payload_buffer = BoundedWriteBuffer {
        bytes: Vec::new(),
        limit,
    };
    serde_json::to_writer(&mut payload_buffer, &payload).map_err(|_| too_large())?;
    let checksum = crc32fast::hash(&payload_buffer.bytes);
    let mut line = format!(r#"{{"crc32":{checksum},"batch":"#).into_bytes();
    if line.len() + payload_buffer.bytes.len() + 2 > limit {
        return Err(too_large());
    }
    line.extend_from_slice(&payload_buffer.bytes);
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
        .map(|record| record.into_record(id))
        .collect();
    RecordBatch::new(id.clone(), payload.batch_id, previous, records).map_err(|_| corrupt())
}
