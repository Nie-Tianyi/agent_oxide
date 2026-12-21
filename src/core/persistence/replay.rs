//! Read a stable range without acquiring append rights. Replay applies accepted
//! facts only. Pending groups stay outside Memory and never invoke tools.

use super::{ReadWindow, RecordBatch, SessionRecord, SessionStore, StoreError};
use crate::{Memory, Message, events::*};
use std::{
    collections::{HashMap, HashSet},
    num::NonZeroUsize,
};

/// An unpaired tool request. Execution is uncertain when intent was acknowledged.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PendingCall {
    /// Invocation containing the request.
    pub run_id: RunId,
    /// Original tool identifier.
    pub call_id: String,
    /// Whether execution was authorized before interruption.
    pub has_intent: bool,
}

/// Exactly one model dispatch can be outstanding per run. An interruption
/// may leave any phase at the tail, but cannot manufacture a response.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DispatchPhase {
    /// The next step number allowed by the engine.
    BetweenSteps(usize),
    /// The next request must match this logical step and attempt.
    Ready {
        /// One-based step.
        step: usize,
        /// One-based request number within the step.
        attempt: usize,
    },
    /// Only a matching completion or failure may settle this request.
    Waiting {
        /// Step that issued the request.
        step: usize,
        /// Attempt whose failure may authorize a retry.
        attempt: usize,
    },
    /// No additional request may follow a non-retryable failure.
    Failed,
}

impl DispatchPhase {
    /// Consume one execution fact. None indicates an impossible transition.
    /// Idle edits can follow an interrupted turn before the next RunStarted.
    fn advance(self, event: &EventKind) -> Option<Self> {
        use DispatchPhase::*;
        match (self, event) {
            (_, EventKind::RunStarted) => Some(BetweenSteps(1)),
            (BetweenSteps(expected), EventKind::StepStarted(step)) if expected == step.get() => {
                Some(Ready {
                    step: expected,
                    attempt: 1,
                })
            }
            (
                Ready { step, attempt },
                EventKind::LlmRequested {
                    step: actual,
                    attempt: number,
                    ..
                },
            ) if *actual == step && number.get() == attempt => Some(Waiting { step, attempt }),
            (Waiting { step, .. }, EventKind::LlmCompleted { step: actual, .. })
                if *actual == step =>
            {
                Some(BetweenSteps(step.checked_add(1)?))
            }
            (
                Waiting { step, attempt },
                EventKind::LlmFailed {
                    step: actual,
                    failure,
                },
            ) if *actual == step => {
                if failure.backoff.is_some() {
                    Some(Ready {
                        step,
                        attempt: attempt.checked_add(1)?,
                    })
                } else {
                    Some(Failed)
                }
            }
            (
                _,
                EventKind::StepStarted(_)
                | EventKind::LlmRequested { .. }
                | EventKind::LlmCompleted { .. }
                | EventKind::LlmFailed { .. },
            ) => None,
            (
                Waiting { .. },
                EventKind::RunFinished { .. } | EventKind::RunCancelled | EventKind::Input { .. },
            ) => None,
            _ => Some(self),
        }
    }
}

/// Ordered facts for one fixed tail. Readers can inspect interrupted runs.
pub struct Trajectory {
    /// Last sequence included in this read.
    pub through: SequenceNumber,
    /// Whole batches including session administration.
    pub batches: Vec<RecordBatch>,
}
impl Trajectory {
    /// Iterate execution facts with their absolute session positions.
    pub fn events(&self) -> impl Iterator<Item = (u64, &EngineEvent)> {
        self.batches.iter().flat_map(|batch| {
            batch
                .records()
                .iter()
                .enumerate()
                .filter_map(move |(index, record)| {
                    if let SessionRecord::Execution(event) = record {
                        Some((batch.receipt().first.0.get() + index as u64, event))
                    } else {
                        None
                    }
                })
        })
    }
    /// Select an invocation without including adjacent turns.
    pub fn run(&self, id: RunId) -> impl Iterator<Item = (u64, &EngineEvent)> {
        self.events().filter(move |(_, event)| event.run_id == id)
    }
    /// Runs without a terminal record. While a writer is live the last may still be active.
    pub fn unfinished_runs(&self) -> Vec<RunId> {
        let mut unfinished = Vec::new();
        for (_, event) in self.events() {
            match event.kind {
                EventKind::RunStarted => unfinished.push(event.run_id),
                EventKind::RunCancelled | EventKind::RunFinished { .. } => {
                    unfinished.retain(|id| *id != event.run_id)
                }
                _ => {}
            }
        }
        unfinished
    }
    /// Rebuild this exact window. Never publish a partial tool group.
    ///
    /// # Errors
    /// Reports masked bodies, missing results or malformed history.
    pub fn restore_memory(&self) -> Result<Memory, StoreError> {
        if self.batches.first().is_some_and(|batch| {
            super::HistoryOrigin::from_creation(batch) == super::HistoryOrigin::Masked
        }) {
            return Err(StoreError::Invalid("masked archives have no exact context"));
        }
        let replay = self.replay()?;
        if let Some(tool_group) = replay.tool_group {
            let missing = tool_group.missing();
            return Err(if missing.is_empty() {
                StoreError::RepairRequired
            } else {
                StoreError::Pending(missing)
            });
        }
        Ok(replay.memory)
    }

    /// Validate transitions in order. Only a writer may repair a missing group marker.
    pub(super) fn replay(&self) -> Result<Replay, StoreError> {
        let mut memory = Memory::new();
        let mut tool_group: Option<ReplayToolGroup> = None;
        let mut active = None;
        let mut dispatch = DispatchPhase::BetweenSteps(1);
        let mut ids = HashSet::new();
        for batch in &self.batches {
            for (offset, record) in batch.records().iter().enumerate() {
                let corrupt = || {
                    StoreError::Corrupt(
                        batch.session_id().clone(),
                        batch.receipt().first.0.get() + offset as u64,
                    )
                };
                let event = match record {
                    SessionRecord::SessionCreated(initial) | SessionRecord::Seeded(_, initial) => {
                        for message in initial.iter() {
                            if !ids.insert(message.id) {
                                return Err(corrupt());
                            }
                        }
                        memory = Memory::seed(batch.session_id().clone(), initial);
                        continue;
                    }
                    SessionRecord::Renamed(_) => continue,
                    SessionRecord::Execution(event) => event,
                };
                dispatch = dispatch.advance(&event.kind).ok_or_else(corrupt)?;
                if let EventKind::RunStarted = event.kind {
                    if tool_group.is_some() {
                        return Err(corrupt());
                    }
                    active = Some(event.run_id);
                    continue;
                }
                if active != Some(event.run_id)
                    && !matches!(event.kind, EventKind::ContextEdited(_))
                {
                    return Err(corrupt());
                }
                match &event.kind {
                    EventKind::Input { message, .. } if tool_group.is_none() => {
                        if message.body.role != crate::Role::User
                            || message.body.tool_call_id.is_some()
                            || message.body.tool_calls.is_some()
                            || !ids.insert(message.id)
                        {
                            return Err(corrupt());
                        }
                        memory.push_with_id(message.id, (*message.body).clone());
                    }
                    EventKind::LlmCompleted {
                        message,
                        usage,
                        reason,
                        ..
                    } if tool_group.is_none() => {
                        if !crate::engine::valid_recorded_completion(reason, &message.body)
                            || !ids.insert(message.id)
                        {
                            return Err(corrupt());
                        }
                        memory.accept_usage(usage.clone());
                        if *reason == crate::FinishReason::ToolCalls {
                            tool_group = Some(
                                ReplayToolGroup::new(event.run_id, message).ok_or_else(corrupt)?,
                            );
                        } else {
                            memory.push_with_id(message.id, (*message.body).clone());
                        }
                    }
                    EventKind::ToolIntent { request, call_id } => {
                        let pending = tool_group.as_mut().ok_or_else(corrupt)?;
                        if *request != pending.assistant.id
                            || !pending.requested.contains(call_id)
                            || pending.results.contains_key(call_id)
                            || !pending.intents.insert(call_id.clone())
                        {
                            return Err(corrupt());
                        }
                    }
                    EventKind::ToolResult {
                        request,
                        status,
                        message,
                        ..
                    } => {
                        let pending = tool_group.as_mut().ok_or_else(corrupt)?;
                        let call_id = message.body.tool_call_id.as_ref().ok_or_else(corrupt)?;
                        if message.body.role != crate::Role::Tool
                            || message.body.tool_calls.is_some()
                            || *request != pending.assistant.id
                            || !ids.insert(message.id)
                            || !pending.requested.contains(call_id)
                            || pending.intents.contains(call_id)
                                == (*status == ToolStatus::Rejected)
                            || pending
                                .results
                                .insert(call_id.clone(), (message.id, (*message.body).clone()))
                                .is_some()
                        {
                            return Err(corrupt());
                        }
                    }
                    EventKind::ToolGroupCommitted(request) => {
                        let pending = tool_group.take().ok_or_else(corrupt)?;
                        if *request != pending.assistant.id {
                            return Err(corrupt());
                        }
                        pending.apply(&mut memory).ok_or_else(corrupt)?;
                    }
                    EventKind::ContextEdited(patch) if tool_group.is_none() => {
                        memory = memory
                            .replay_patch(patch, &mut ids)
                            .map_err(|_| corrupt())?;
                    }
                    EventKind::LlmRequested {
                        context_len,
                        context_version,
                        ..
                    } if tool_group.is_none()
                        && *context_len == memory.len()
                        && *context_version == memory.version() => {}
                    EventKind::StepStarted(_)
                    | EventKind::LlmFailed { .. }
                    | EventKind::Auxiliary(_)
                        if tool_group.is_none() => {}
                    EventKind::RunCancelled | EventKind::RunFinished { .. }
                        if tool_group.is_none() =>
                    {
                        active = None
                    }
                    _ => return Err(corrupt()),
                }
            }
        }
        Ok(Replay { memory, tool_group })
    }
}

/// Replay state held only during recovery.
pub(super) struct Replay {
    /// Last committed provider context.
    pub memory: Memory,
    /// Tool results awaiting their publication marker.
    pub tool_group: Option<ReplayToolGroup>,
}
/// Tool calls and results held during replay until the group commit is confirmed.
pub(super) struct ReplayToolGroup {
    /// Owning run.
    pub run: RunId,
    /// Ordered tool requests.
    pub assistant: RecordedMessage,
    /// Valid result keys.
    requested: HashSet<String>,
    /// Calls authorized to execute.
    intents: HashSet<String>,
    /// Bodies available for deterministic assembly.
    results: HashMap<String, (MessageId, Message)>,
}
impl ReplayToolGroup {
    /// Open one validated request without publishing its assistant body.
    fn new(run: RunId, message: &RecordedMessage) -> Option<Self> {
        if message.body.role != crate::Role::Assistant {
            return None;
        }
        let calls = message.body.tool_calls.as_deref()?;
        let requested: HashSet<_> = calls.iter().map(|call| call.id.clone()).collect();
        if requested.is_empty() || requested.len() != calls.len() {
            return None;
        }
        Some(Self {
            run,
            assistant: message.clone(),
            requested,
            intents: HashSet::new(),
            results: HashMap::new(),
        })
    }

    /// List unresolved calls in provider order.
    pub fn missing(&self) -> Vec<PendingCall> {
        self.assistant
            .body
            .tool_calls
            .iter()
            .flatten()
            .filter(|call| !self.results.contains_key(&call.id))
            .map(|call| PendingCall {
                run_id: self.run,
                call_id: call.id.clone(),
                has_intent: self.intents.contains(&call.id),
            })
            .collect()
    }
    /// Move the complete group into the candidate memory in one ordered operation.
    pub fn apply(mut self, memory: &mut Memory) -> Option<()> {
        let calls = self.assistant.body.tool_calls.as_ref()?;
        let messages = calls
            .iter()
            .map(|call| self.results.remove(&call.id))
            .collect::<Option<Vec<_>>>()?;
        memory.append_tool_group(
            (self.assistant.id, (*self.assistant.body).clone()),
            messages,
        );
        Some(())
    }
}

/// Capture the tail once and load complete pages without blocking the writer.
///
/// # Errors
/// Missing sessions, invalid pages and sequence gaps stop the read.
pub async fn load_trajectory<S: SessionStore>(
    store: &S,
    id: SessionId,
) -> Result<Trajectory, StoreError> {
    let through = store.metadata(id.clone()).await?.last_sequence;
    let mut batches = Vec::new();
    let mut cursor = 0;
    while cursor < through.0.get() {
        let window = ReadWindow {
            session_id: id.clone(),
            after_exclusive: cursor,
            through_inclusive: through,
            max_batches: NonZeroUsize::new(128).unwrap_or(NonZeroUsize::MIN),
        };
        let page = store.read_page(window).await?;
        if page.batches.is_empty() {
            return Err(StoreError::Corrupt(id, cursor + 1));
        }
        for batch in page.batches {
            if batch.session_id() != &id
                || batch.expected_last_sequence() != cursor
                || batch.receipt().last > through
            {
                return Err(StoreError::Corrupt(id, cursor.saturating_add(1)));
            }
            cursor = batch.receipt().last.0.get();
            batches.push(batch);
        }
    }
    Ok(Trajectory { through, batches })
}

/// Restore an independent memory from one consistent read. Propagates replay failures.
pub async fn restore_memory<S: SessionStore>(
    store: &S,
    id: SessionId,
) -> Result<Memory, StoreError> {
    load_trajectory(store, id).await?.restore_memory()
}
