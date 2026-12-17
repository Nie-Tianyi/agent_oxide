//! Versioned edits to the active provider context. The engine validates a
//! candidate before recording the delta. Replay runs the same validation.

use super::Memory;
use crate::{
    Message, Role,
    events::{MessageId, RecordedMessage, SessionId},
};
use serde::{Deserialize, Serialize};
use std::{collections::HashSet, sync::Arc};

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
                if content != msg.content {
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

    /// Check identity, revisions and final pairings using borrowed bodies.
    fn project<'a>(
        &'a self,
        patch: &'a ContextPatch,
    ) -> Result<Vec<(MessageRef, &'a Message)>, ContextError> {
        if self.context_id.as_str() != patch.context_id || self.version != patch.expected_version {
            return Err(ContextError::Stale);
        }
        if patch.origin.trim().is_empty() || patch.operations.is_empty() || self.version == u64::MAX
        {
            return Err(Invalid("missing origin, operations or next version"));
        }
        let mut refs: Vec<_> = self
            .references
            .iter()
            .copied()
            .zip(self.messages())
            .collect();
        let mut ids: HashSet<_> = self.references.iter().map(|r| r.id).collect();
        for op in &patch.operations {
            use ContextOperation::*;
            let find = |r: &MessageRef| {
                refs.iter()
                    .position(|(key, _)| key == r)
                    .ok_or(Invalid("missing message revision"))
            };
            match op {
                Insert(i, msg) if *i <= refs.len() && ids.insert(msg.id) => {
                    refs.insert(*i, (MessageRef::original(msg.id), &msg.body))
                }
                Replace(r, body) => {
                    let index = find(r)?;
                    refs[index] = (
                        MessageRef {
                            id: r.id,
                            revision: r
                                .revision
                                .checked_add(1)
                                .ok_or(Invalid("revision exhausted"))?,
                        },
                        body,
                    );
                }
                RemoveMany(keys) => {
                    let removed: HashSet<_> = keys.iter().copied().collect();
                    let count = refs.len();
                    refs.retain(|(r, _)| !removed.contains(r));
                    if keys.is_empty() || count - refs.len() != keys.len() {
                        return Err(Invalid("duplicate or missing removal"));
                    }
                }
                Remove(r) => {
                    let index = find(r)?;
                    refs.remove(index);
                }
                Move(r, i) if *i < refs.len() => {
                    let index = find(r)?;
                    let value = refs.remove(index);
                    refs.insert(*i, value);
                }
                Clear if !refs.is_empty() => refs.clear(),
                _ => return Err(Invalid("duplicate identity or invalid position")),
            }
        }
        validate_pairs(refs.iter().map(|(_, body)| *body))?;
        Ok(refs)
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
        let (references, messages) = self
            .project(patch)?
            .into_iter()
            .map(|(key, msg)| (key, msg.clone()))
            .unzip();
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
