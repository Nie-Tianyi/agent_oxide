//! Rebuildable offsets for fixed-window reads and exact duplicate checks.
//! Scans validate bounded frames in order and retain no message bodies.

use super::*;
use std::io::{BufRead, BufReader};

/// Complete frame location with its original acknowledgement.
#[derive(Clone, Copy)]
struct FrameIndexEntry {
    /// Start of the frame.
    offset: u64,
    /// Encoded bytes including LF.
    length: usize,
    /// Stable identity and range.
    receipt: CommitReceipt,
}

/// Rebuilt on lease acquisition, then extended only after synchronization.
#[derive(Default)]
pub(super) struct FrameIndex {
    /// Ordered frame offsets.
    entries: Vec<FrameIndexEntry>,
    /// Constant-time retry lookup.
    keys: HashMap<BatchId, usize>,
    /// Last confirmed display title.
    title: Option<String>,
    /// Fixed by the creation frame.
    origin: HistoryOrigin,
    /// End of the confirmed prefix in bytes.
    pub(super) end: u64,
}
impl FrameIndex {
    /// Last committed position. Zero is internal to initial scanning.
    pub(super) fn tail(&self) -> u64 {
        self.entries
            .last()
            .map_or(0, |entry| entry.receipt.last.0.get())
    }
    /// Index one validated frame after its bytes are durable.
    pub(super) fn push(&mut self, batch: &RecordBatch, length: usize) {
        if self.entries.is_empty() {
            self.origin = HistoryOrigin::from_creation(batch);
        }
        let receipt = batch.receipt();
        for record in batch.records() {
            if let SessionRecord::Renamed(title) = record {
                self.title = Some(title.clone())
            }
        }
        self.keys.insert(receipt.batch_id, self.entries.len());
        self.entries.push(FrameIndexEntry {
            offset: self.end,
            length,
            receipt,
        });
        self.end += length as u64;
    }
    /// Scan in bounded memory. Only a writer may quarantine a missing-LF suffix.
    pub(super) fn scan(
        file: &mut File,
        path: &Path,
        id: &SessionId,
        access: Access,
    ) -> Result<Self, StoreError> {
        file.rewind().map_err(io_error("rewind", path))?;
        let mut reader = BufReader::new(file);
        let mut index = Self::default();
        let mut line = Vec::new();
        loop {
            line.clear();
            let size = reader
                .by_ref()
                .take(MAX_FRAME as u64 + 1)
                .read_until(b'\n', &mut line)
                .map_err(io_error("scan", path))?;
            if size == 0 {
                break;
            }
            if size > MAX_FRAME {
                return Err(StoreError::TooLarge {
                    session: id.clone(),
                    limit: MAX_FRAME,
                });
            }
            if !line.ends_with(b"\n") {
                // Never rewrite a malformed complete line or remove the sole creation record.
                if access != Access::Write || index.end == 0 {
                    return Err(StoreError::IncompleteTail(id.clone(), index.end));
                }
                let backup = path.with_extension(format!("{}.partial", uuid::Uuid::new_v4()));
                tracing::warn!(session=id.as_str(),offset=index.end,bytes=size,backup=?backup,"quarantining incomplete JSONL tail");
                let mut diagnostic = open_new(&backup)?;
                diagnostic
                    .write_all(&line)
                    .and_then(|()| diagnostic.sync_all())
                    .map_err(io_error("preserve incomplete tail", &backup))?;
                sync_parent(path)?;
                reader
                    .get_mut()
                    .set_len(index.end)
                    .map_err(io_error("truncate incomplete tail", path))?;
                break;
            }
            let batch = codec::decode(id, index.tail(), &line)?;
            if index.keys.contains_key(&batch.receipt().batch_id) {
                return Err(StoreError::Corrupt(
                    id.clone(),
                    index.tail().saturating_add(1),
                ));
            }
            index.push(&batch, size);
        }
        if index.entries.is_empty() {
            return Err(StoreError::Corrupt(id.clone(), 1));
        }
        // Diagnostic readers have no write access and make no durability claim.
        if access == Access::Inspect {
            return Ok(index);
        }
        // A complete frame may have survived an interrupted acknowledgement.
        // Reconfirm before exposing the newly discovered tail.
        reader
            .get_ref()
            .sync_all()
            .map_err(io_error("confirm recovered prefix", path))?;
        sync_parent(path)?;
        Ok(index)
    }
    /// Access metadata without inspecting new unconfirmed bytes.
    pub(super) fn metadata(&self, id: &SessionId) -> Result<SessionMetadata, StoreError> {
        let entry = self
            .entries
            .last()
            .ok_or_else(|| StoreError::Corrupt(id.clone(), 1))?;
        Ok(SessionMetadata {
            id: id.clone(),
            title: self.title.clone(),
            origin: self.origin.clone(),
            last_sequence: entry.receipt.last,
        })
    }
    /// Recheck the indexed identity and range whenever a frame is fetched.
    fn read(
        file: &mut File,
        path: &Path,
        id: &SessionId,
        entry: FrameIndexEntry,
    ) -> Result<RecordBatch, StoreError> {
        let mut bytes = vec![0; entry.length];
        file.seek(SeekFrom::Start(entry.offset))
            .and_then(|_| file.read_exact(&mut bytes))
            .map_err(io_error("read frame", path))?;
        let batch = codec::decode(id, entry.receipt.first.0.get() - 1, &bytes)?;
        if batch.receipt() != entry.receipt {
            return Err(StoreError::Corrupt(id.clone(), entry.receipt.first.0.get()));
        }
        Ok(batch)
    }
    /// Check the original batch before testing a new predecessor.
    pub(super) fn duplicate(
        &self,
        file: &mut File,
        path: &Path,
        batch: &RecordBatch,
    ) -> Result<Option<CommitReceipt>, StoreError> {
        let key = batch.receipt().batch_id;
        let Some(position) = self.keys.get(&key) else {
            return Ok(None);
        };
        let original = Self::read(file, path, batch.session_id(), self.entries[*position])?;
        if original != *batch {
            return Err(StoreError::BatchConflict(key));
        }
        Ok(Some(original.receipt()))
    }
    /// Binary search the two batch boundaries, then load only the requested page.
    pub(super) fn page(
        &self,
        file: &mut File,
        path: &Path,
        window: &ReadWindow,
    ) -> Result<RecordPage, StoreError> {
        let boundary = |sequence: u64| {
            if sequence == 0 {
                return Ok(0);
            }
            self.entries
                .binary_search_by_key(&sequence, |entry| entry.receipt.last.0.get())
                .map(|position| position + 1)
                .map_err(|_| StoreError::Invalid("invalid JSONL batch boundary"))
        };
        let start = boundary(window.after_exclusive)?;
        let end = boundary(window.through_inclusive.0.get())?
            .min(start.saturating_add(window.max_batches.get()));
        let range = self
            .entries
            .get(start..end)
            .ok_or(StoreError::Invalid("reversed read window"))?;
        let batches = range
            .iter()
            .map(|entry| Self::read(file, path, &window.session_id, *entry))
            .collect::<Result<_, _>>()?;
        Ok(RecordPage { batches })
    }
}
