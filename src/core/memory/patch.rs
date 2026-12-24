//! Versioned edits to the active provider context. The engine validates a
//! candidate before recording the delta. Replay runs the same validation.

use super::Memory;
use crate::{
    Message, Role,
    events::{MessageId, RecordedMessage, SessionId},
};
use serde::{Deserialize, Serialize};
use std::{borrow::Borrow, collections::HashSet, sync::Arc};

/// Stable identity and current body revision. Original bodies have revision zero.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct MessageRef {
    /// Logical message across replacements.
    pub id: MessageId,
    /// Incremented once per replacement.
    pub revision: u64,
}

impl MessageRef {
    /// Reference the first body of a message.
    pub(super) fn original(id: MessageId) -> Self {
        Self { id, revision: 0 }
    }
}

/// Indexes refer to the state after preceding operations in this patch.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ContextOperation {
    /// Insert at a zero-based position. The proposal ID is local to this
    /// patch. Read the confirmed snapshot for the permanent ID.
    Insert(usize, RecordedMessage),
    /// Publish the next revision of an active body.
    Replace(MessageRef, Arc<Message>),
    /// Remove the active reference while preserving its recorded history.
    Remove(MessageRef),
    /// Retire a set of active references in a single linear pass.
    RemoveMany(Vec<MessageRef>),
    /// Move an active reference to its final position.
    Move(MessageRef, usize),
    /// Retire all active references, preserving usage and history.
    Clear,
}

impl ContextOperation {
    /// Insert a body with a freshly allocated identity.
    pub fn insert(index: usize, message: Message) -> Self {
        Self::Insert(index, RecordedMessage::new(message))
    }
}

/// Immutable proposal bound to a single context and predecessor version.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextPatch {
    /// Context which supplied the original snapshot.
    context_id: String,
    /// Version before this change.
    expected_version: u64,
    /// Human-readable policy or command name.
    origin: String,
    /// Ordered delta. Unchanged message bodies never enter the log.
    operations: Vec<ContextOperation>,
}

impl ContextPatch {
    /// Visit only owned delta bodies when preparing a masked storage copy.
    pub(crate) fn map_bodies(&mut self, project: fn(&mut Arc<Message>)) {
        for operation in &mut self.operations {
            match operation {
                ContextOperation::Insert(_, message) => project(&mut message.body),
                ContextOperation::Replace(_, body) => project(body),
                _ => {}
            }
        }
    }

    /// Policy or command responsible for this edit.
    pub fn origin(&self) -> &str {
        &self.origin
    }
    /// Version of the source snapshot.
    pub fn expected_version(&self) -> u64 {
        self.expected_version
    }
    /// Operations in application order.
    pub fn operations(&self) -> &[ContextOperation] {
        &self.operations
    }
}

/// Rejected edits never change live memory or enter the session log.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ContextError {
    /// No prompt was accepted. Retry after queued input drains.
    #[error("pending prompt queue is full")]
    PromptQueueFull,
    /// A different context or newer state superseded this proposal.
    #[error("stale context patch")]
    Stale,
    /// Invalid target, version overflow, empty edit or broken tool group.
    #[error("invalid context patch: {0}")]
    Invalid(&'static str),
}
use ContextError::Invalid;

impl Memory {
    /// Monotonic active-context version within this session.
    pub fn version(&self) -> u64 {
        self.version
    }
    /// Stable references in provider order, aligned with [Memory::messages].
    pub fn references(&self) -> &[MessageRef] {
        &self.references
    }
    /// Identity used to reject proposals from other sessions.
    pub fn context_id(&self) -> &SessionId {
        &self.context_id
    }

    /// Bind a delta to this snapshot and check the complete candidate.
    pub fn patch(
        &self,
        origin: impl Into<String>,
        operations: Vec<ContextOperation>,
    ) -> Result<ContextPatch, ContextError> {
        let patch = ContextPatch {
            context_id: self.context_id.as_str().into(),
            expected_version: self.version,
            origin: origin.into(),
            operations,
        };
        self.project(&patch)?;
        Ok(patch)
    }

    /// Refresh one family of marked System messages without moving unchanged
    /// blocks or matching user-provided text. New blocks precede the history.
    pub fn system_patch(
        &self,
        origin: &str,
        marker: &str,
        contents: Vec<String>,
    ) -> Result<Option<ContextPatch>, ContextError> {
        if marker.is_empty() || contents.iter().any(|s| !s.starts_with(marker)) {
            return Err(Invalid("invalid system marker"));
        }
        let mut ops = Vec::new();
        let mut desired = contents.into_iter();
        let mut insertion = self
            .messages()
            .iter()
            .take_while(|m| m.role == Role::System)
            .count();
        for (index, msg) in self.messages().iter().enumerate() {
            if msg.role != Role::System || !msg.content.starts_with(marker) {
                continue;
            }
            if let Some(content) = desired.next() {
                if msg.content != content {
                    ops.push(ContextOperation::Replace(
                        self.references[index],
                        Arc::new(Message::new(Role::System, content)),
                    ));
                }
            } else {
                ops.push(ContextOperation::Remove(self.references[index]));
                if index < insertion {
                    insertion -= 1;
                }
            }
        }
        for (offset, content) in desired.enumerate() {
            ops.push(ContextOperation::insert(
                insertion + offset,
                Message::new(Role::System, content),
            ));
        }
        if ops.is_empty() {
            Ok(None)
        } else {
            self.patch(origin, ops).map(Some)
        }
    }

    /// Reject stale or malformed proposals before allocating or changing any state.
    fn check_patch(&self, patch: &ContextPatch) -> Result<(), ContextError> {
        if self.context_id.as_str() != patch.context_id || self.version != patch.expected_version {
            return Err(ContextError::Stale);
        }
        if patch.origin.trim().is_empty() || patch.operations.is_empty() || self.version == u64::MAX
        {
            return Err(Invalid("missing origin, operations or next version"));
        }
        Ok(())
    }

    /// Preview a live edit on temporary vectors without cloning message bodies.
    fn project<'a>(
        &'a self,
        patch: &'a ContextPatch,
    ) -> Result<(Vec<MessageRef>, Vec<&'a Message>), ContextError> {
        self.check_patch(patch)?;
        let mut refs = self.references.clone();
        let mut messages = self.messages.iter().collect();
        let mut ids = self.references.iter().map(|r| r.id).collect();
        Self::edit(
            patch,
            &mut refs,
            &mut messages,
            &mut ids,
            std::convert::identity,
        )?;
        Ok((refs, messages))
    }

    /// Replay a confirmed edit in place, preserving IDs and unchanged allocations.
    /// The caller supplies all IDs seen in this history, including retired ones.
    /// On corruption the entire replay must stop. Consuming self prevents a
    /// partially applied edit from escaping, and the caller discards the ID set.
    pub(in crate::core) fn replay_patch(
        mut self,
        patch: &ContextPatch,
        ids: &mut HashSet<MessageId>,
    ) -> Result<Self, ContextError> {
        self.check_patch(patch)?;
        Self::edit(
            patch,
            &mut self.references,
            &mut self.messages,
            ids,
            Message::clone,
        )?;
        self.version += 1;
        Ok(self)
    }

    /// Apply the same operations to borrowed previews and owned replay buffers.
    /// Both vectors start aligned and change together. Only insert and replace
    /// need a body from the patch. Discard all working state on error.
    fn edit<'a, T: Borrow<Message>>(
        patch: &'a ContextPatch,
        refs: &mut Vec<MessageRef>,
        messages: &mut Vec<T>,
        ids: &mut HashSet<MessageId>,
        body_from_patch: fn(&'a Message) -> T,
    ) -> Result<(), ContextError> {
        for op in &patch.operations {
            use ContextOperation::*;
            let find = |r: &MessageRef| {
                refs.iter()
                    .position(|key| key == r)
                    .ok_or(Invalid("missing message revision"))
            };
            match op {
                Insert(i, msg) if *i <= refs.len() && ids.insert(msg.id) => {
                    refs.insert(*i, MessageRef::original(msg.id));
                    messages.insert(*i, body_from_patch(&msg.body));
                }
                Replace(r, body) => {
                    let index = find(r)?;
                    refs[index].revision = r
                        .revision
                        .checked_add(1)
                        .ok_or(Invalid("revision exhausted"))?;
                    messages[index] = body_from_patch(body);
                }
                RemoveMany(keys) => {
                    let removed: HashSet<_> = keys.iter().copied().collect();
                    let count = refs.len();
                    // Retain visits each original body once, in reference order.
                    let mut index = 0;
                    messages.retain(|_| {
                        let keep = !removed.contains(&refs[index]);
                        index += 1;
                        keep
                    });
                    refs.retain(|r| !removed.contains(r));
                    if keys.is_empty() || count - refs.len() != keys.len() {
                        return Err(Invalid("duplicate or missing removal"));
                    }
                }
                Remove(r) => {
                    let index = find(r)?;
                    refs.remove(index);
                    messages.remove(index);
                }
                Move(r, i) if *i < refs.len() => {
                    let index = find(r)?;
                    let value = refs.remove(index);
                    refs.insert(*i, value);
                    let body = messages.remove(index);
                    messages.insert(*i, body);
                }
                Clear if !refs.is_empty() => {
                    refs.clear();
                    messages.clear();
                }
                _ => return Err(Invalid("duplicate identity or invalid position")),
            }
        }
        validate_pairs(messages.iter().map(Borrow::borrow))
    }

    /// Allocate permanent identities only for live edits. Callers can reuse
    /// an operation after clearing history, so its proposed ID could already
    /// belong to a retired message. Replay keeps the recorded IDs verbatim.
    pub(crate) fn prepare_edit(
        &self,
        mut patch: ContextPatch,
    ) -> Result<(ContextPatch, Self), ContextError> {
        use ContextOperation::*;
        // Validate the caller's targets before remapping any of them.
        let mut candidate = self.patched(&patch)?;
        let mut issued = std::collections::HashMap::new();
        for op in &mut patch.operations {
            let targets = match op {
                Insert(_, message) => {
                    let permanent = MessageId::fresh();
                    issued.insert(message.id, permanent);
                    message.id = permanent;
                    continue;
                }
                Replace(key, _) | Remove(key) | Move(key, _) => std::slice::from_mut(key),
                RemoveMany(keys) => keys.as_mut_slice(),
                Clear => continue,
            };
            // Later operations may refer to an earlier insertion.
            for key in targets {
                if let Some(id) = issued.get(&key.id) {
                    key.id = *id;
                }
            }
        }
        if !issued.is_empty() {
            for key in &mut candidate.references {
                if let Some(id) = issued.get(&key.id) {
                    key.id = *id;
                }
            }
        }
        Ok((patch, candidate))
    }

    /// Produce an independent candidate. The caller publishes it only after confirmation.
    pub fn patched(&self, patch: &ContextPatch) -> Result<Self, ContextError> {
        // Clone only retained bodies, never the full pre-compaction prefix.
        let (references, bodies) = self.project(patch)?;
        let messages = bodies.into_iter().cloned().collect();
        Ok(Self {
            messages,
            references,
            context_id: self.context_id.clone(),
            version: self.version + 1,
            last_usage: self.last_usage.clone(),
            usage_totals: self.usage_totals,
        })
    }
}

/// Ensure an assistant and its complete result set form a contiguous group.
pub(crate) fn validate_pairs<'a>(
    messages: impl IntoIterator<Item = &'a Message>,
) -> Result<(), ContextError> {
    let mut pending = HashSet::new();
    let error = || Invalid("invalid tool pairing");
    for body in messages {
        if body.role == Role::Tool {
            if !body
                .tool_call_id
                .as_ref()
                .is_some_and(|id| pending.remove(id))
            {
                return Err(error());
            }
        } else if !pending.is_empty() || body.tool_call_id.is_some() {
            return Err(error());
        }
        for call in body.tool_calls.iter().flatten() {
            if body.role != Role::Assistant || call.id.is_empty() || !pending.insert(&call.id) {
                return Err(error());
            }
        }
    }
    if !pending.is_empty() {
        return Err(error());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ContextOperation::*;

    /// A long retained body must keep its allocation even when its index changes.
    #[test]
    fn replay_reuses_retained_bodies_and_preserves_revision_order() -> Result<(), ContextError> {
        let mut memory = Memory::from(vec![
            Message::new(Role::User, "remove"),
            Message::new(Role::Assistant, "x".repeat(65_536)),
            Message::new(Role::User, "replace"),
            Message::new(Role::Assistant, "old"),
            Message::new(Role::User, "old"),
        ]);
        memory.accept_usage(None);
        let mut ids = memory.references().iter().map(|key| key.id).collect();
        let retained = memory.messages()[1].content.as_text().map(str::as_ptr);
        let keys = memory.references();
        let patch = memory.patch(
            "compact",
            vec![
                Move(keys[1], 0),
                Remove(keys[0]),
                RemoveMany(vec![keys[3], keys[4]]),
                Replace(keys[2], Message::new(Role::User, "new").into()),
                ContextOperation::insert(0, Message::new(Role::System, "summary")),
            ],
        )?;
        let expected = memory.patched(&patch)?;
        let replayed = memory.replay_patch(&patch, &mut ids)?;
        assert_eq!(
            replayed.messages()[1].content.as_text().map(str::as_ptr),
            retained
        );
        assert_eq!(replayed.messages(), expected.messages());
        assert_eq!(replayed.references(), expected.references());
        assert_eq!(replayed.version(), expected.version());
        assert_eq!(replayed.usage_totals, expected.usage_totals);
        assert!(matches!(
            replayed.replay_patch(&patch, &mut ids),
            Err(ContextError::Stale)
        ));
        Ok(())
    }

    /// Corrupt records must not resurrect cleared identities or publish orphan results.
    #[test]
    fn replay_rejects_retired_ids_and_incomplete_tool_groups() -> Result<(), ContextError> {
        let memory = Memory::new();
        let mut ids = HashSet::new();
        let insert = ContextOperation::insert(0, Message::new(Role::User, "first"));
        let first = memory.patch("first", vec![insert.clone()])?;
        let memory = memory.replay_patch(&first, &mut ids)?;
        let clear = memory.patch("clear", vec![Clear])?;
        let empty = memory.replay_patch(&clear, &mut ids)?;
        assert!(empty.is_empty());
        let duplicate = empty.patch("duplicate", vec![insert])?;
        assert!(matches!(
            empty.clone().replay_patch(&duplicate, &mut ids),
            Err(ContextError::Invalid(_))
        ));

        // Simulate an invalid operation read from disk after a valid insertion.
        let mut broken = empty.patch(
            "broken",
            vec![ContextOperation::insert(
                0,
                Message::new(Role::User, "next"),
            )],
        )?;
        broken.operations.push(ContextOperation::insert(
            1,
            Message::tool_result("missing", "bad"),
        ));
        assert!(matches!(
            empty.replay_patch(&broken, &mut ids),
            Err(ContextError::Invalid("invalid tool pairing"))
        ));
        Ok(())
    }

    /// Reusing a proposal after clear must not resurrect a retired identity.
    #[test]
    fn reused_insertion_gets_distinct_replayable_identities() -> Result<(), ContextError> {
        let message = RecordedMessage::new(Message::new(Role::System, "initial"));
        let key = MessageRef::original(message.id);
        let ops = vec![
            Insert(0, message),
            Replace(key, Message::new(Role::System, "updated").into()),
        ];
        let original = Memory::new();
        let (_, first) = original.prepare_edit(original.patch("first", ops.clone())?)?;
        let empty = first.patched(&first.patch("clear", vec![Clear])?)?;
        let (recorded, second) = empty.prepare_edit(empty.patch("second", ops)?)?;
        assert_ne!(first.references()[0].id, second.references()[0].id);
        assert_eq!(empty.patched(&recorded)?.references(), second.references());
        assert_eq!(second.messages()[0].content, "updated");
        Ok(())
    }

    /// A replacement retains the identity but consumes the predecessor.
    #[test]
    fn revisions_reorder_and_clear_are_atomic() {
        let original = Memory::from(vec![
            Message::new(Role::User, "a"),
            Message::new(Role::User, "b"),
        ]);
        let key = original.references()[1];
        let patch = original
            .patch(
                "edit",
                vec![
                    Move(key, 0),
                    Replace(key, Message::new(Role::User, "updated").into()),
                ],
            )
            .unwrap();
        let next = original.patched(&patch).unwrap();
        assert_eq!(
            next.references()[0],
            MessageRef {
                id: key.id,
                revision: 1
            }
        );
        assert_eq!(next.messages()[0].content, "updated");
        assert_eq!(original.messages()[1].content, "b");
        assert!(matches!(next.patched(&patch), Err(ContextError::Stale)));
        assert!(matches!(
            Memory::new().patched(&patch),
            Err(ContextError::Stale)
        ));
        assert!(next.patch("dangling", vec![Remove(key)]).is_err());
        let clear = next.patch("clear", vec![Clear]).unwrap();
        let empty = next.patched(&clear).unwrap();
        assert!(empty.is_empty() && empty.references().is_empty());
        assert_eq!(empty.version(), 2);
    }

    /// Invalid final views must fail before any recorder sees them.
    #[test]
    fn rejects_empty_duplicate_dangling_and_unpaired_edits() {
        let memory = Memory::new();
        let first = ContextOperation::insert(0, Message::new(Role::User, "test"));
        for operations in [
            vec![],
            vec![first.clone(), first],
            vec![Remove(MessageRef::original(MessageId::fresh()))],
            vec![ContextOperation::insert(
                0,
                Message::tool_result("missing", "bad"),
            )],
        ] {
            assert!(matches!(
                memory.patch("invalid", operations),
                Err(ContextError::Invalid(_))
            ));
        }
        assert!(memory.is_empty());
    }
}
