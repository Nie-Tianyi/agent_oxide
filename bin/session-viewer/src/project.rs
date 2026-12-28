//! Project one fixed history into shared conversation and trace rows. No
//! memory restoration is attempted: interrupted runs and masked archives
//! remain inspectable. Only filtered Markdown leaves this module as HTML.
use super::source::ViewerError;
use agent_oxide::{
    ContentBlock, ImageSource, Message, MessageContent, Role,
    events::{EngineEvent, EventKind, MessageId, RunId},
    memory::{ContextOperation, ContextPatch},
    observability::{RunSnapshot, RunState},
    persistence::{HistoryOrigin, SessionRecord, StoreError, Trajectory},
};
use pulldown_cmark::{Event, Options, Parser, Tag, TagEnd, html};
use serde_json::{Value, json};
use std::collections::HashMap;

/// Keep structural Markdown while rendering HTML literally and discarding link
/// destinations. No stored markup can initiate navigation or image requests.
fn markdown(text: &str) -> String {
    let options = Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH;
    let events = Parser::new_ext(text, options).filter_map(|event| match event {
        Event::Html(raw) | Event::InlineHtml(raw) => Some(Event::Text(raw)),
        Event::Start(Tag::Link { .. } | Tag::Image { .. })
        | Event::End(TagEnd::Link | TagEnd::Image) => None,
        // Alignments would otherwise require style attributes under our CSP.
        Event::Start(Tag::Table(mut columns)) => {
            columns.fill(pulldown_cmark::Alignment::None);
            Some(Event::Start(Tag::Table(columns)))
        }
        other => Some(other),
    });
    let mut rendered = String::new();
    html::push_html(&mut rendered, events);
    rendered
}

/// Keep original text for copying. Tool output is always literal, including
/// large JSON and untrusted output that happens to look like Markdown.
fn message(body: &Message) -> Value {
    let text_block = |text: &str| {
        if matches!(body.role, Role::User | Role::Assistant) {
            json!({"text":text,"html":markdown(text)})
        } else {
            json!({"text":text})
        }
    };
    let blocks = match &body.content {
        MessageContent::Text(text) => vec![text_block(text)],
        MessageContent::Blocks(blocks) => blocks
            .iter()
            .map(|block| match block {
                ContentBlock::Text(text) => text_block(text),
                ContentBlock::Image(image) => match image.source() {
                    ImageSource::DataUrl(data) | ImageSource::FileData { data_url: data, .. } => {
                        json!({"image": "inline", "data":data})
                    }
                    ImageSource::Url(_) => json!({"image":"remote"}),
                    ImageSource::FileId(_) => json!({"image":"file"}),
                },
            })
            .collect(),
    };
    let mut result = json!({"role":body.role, "blocks":blocks, "reasoning":body.reasoning_content,
        "name":body.name, "call_id":body.tool_call_id});
    // Preloaded messages and edited bodies can carry calls outside a run.
    if let Some(calls) = &body.tool_calls {
        result["calls"] = json!(calls);
    }
    result
}

/// Explain each edit in patch order without reconstructing historical prompts
/// or serializing image credentials from inserted and replaced messages.
fn edit(seq: u64, patch: &ContextPatch) -> Value {
    let changes = patch
        .operations()
        .iter()
        .map(|operation| match operation {
            ContextOperation::Insert(index, entry) => {
                json!({"op":"insert","index":index,"id":entry.id,"message":message(&entry.body)})
            }
            ContextOperation::Replace(reference, body) => {
                json!({"op":"replace","target":reference,"message":message(body)})
            }
            ContextOperation::Remove(reference) => json!({"op":"remove","target":reference}),
            ContextOperation::RemoveMany(targets) => json!({"op":"remove_many","targets":targets}),
            ContextOperation::Move(reference, index) => {
                json!({"op":"move","target":reference,"index":index})
            }
            ContextOperation::Clear => json!({"op":"clear"}),
        })
        .collect::<Vec<_>>();
    json!({"kind":"edit","seq":seq,"origin":patch.origin(),"version":patch.expected_version(),"changes":changes})
}

/// A run borrows its original ordered events until the reducer has consumed them.
type Positioned<'a> = (u64, &'a EngineEvent);

/// Project a single invocation. The engine dispatches one model request at a
/// time but tool results may arrive in any order. Index calls by BOTH IDs so
/// a reused provider identifier cannot silently overwrite an older result.
fn invocation(first: Positioned<'_>, events: &[Positioned<'_>]) -> Result<Value, ViewerError> {
    let (start, run) = first;
    let snapshot = RunSnapshot::from_events(events.iter().map(|(_, event)| *event));
    let status = match snapshot.state {
        RunState::Succeeded => "succeeded",
        RunState::Failed => "failed",
        RunState::Cancelled => "cancelled",
        RunState::Idle | RunState::Running => "unfinished",
    };
    let mut nodes = Vec::<Value>::new();
    let mut pending = None;
    let mut calls = HashMap::<(MessageId, &str), (usize, usize)>::new();
    let mut groups = HashMap::<MessageId, usize>::new();
    for &(seq, event) in events {
        let corrupt = || StoreError::Corrupt(event.session_id.clone(), seq);
        match &event.kind {
            EventKind::RunStarted | EventKind::RunFinished { .. } | EventKind::RunCancelled => {}
            EventKind::Input {
                hint,
                message: entry,
            } => nodes.push(json!({
                "kind":"input","seq":seq,"hint":hint,"message":message(&entry.body)
            })),
            EventKind::StepStarted(step) => {
                nodes.push(json!({"kind":"step","seq":seq,"step":step}))
            }
            EventKind::ContextEdited(patch) => nodes.push(edit(seq, patch)),
            EventKind::Auxiliary(call) => nodes.push(json!({"kind":"aux","seq":seq,"call":call})),
            EventKind::LlmRequested {
                step,
                attempt,
                model,
                context_version,
                context_len,
                max_tokens,
                tool_count,
                reasoning_effort,
                streaming,
            } => {
                if pending.replace((nodes.len(), *step)).is_some() {
                    return Err(corrupt().into());
                }
                nodes.push(json!({
                    "kind":"model","seq":seq,"model":model,"step":step,"attempt":attempt,
                    "context_version":context_version,"context_len":context_len,"limit":max_tokens,
                    "tool_count":tool_count,"effort":reasoning_effort,"streaming":streaming,
                    "tools":[]
                }));
            }
            EventKind::LlmFailed { step, failure } => {
                let (index, _) = pending
                    .take()
                    .filter(|(_, number)| number == step)
                    .ok_or_else(corrupt)?;
                nodes[index]["failure"] = json!(failure);
                nodes[index]["end"] = json!(seq);
            }
            EventKind::LlmCompleted {
                step,
                message: entry,
                elapsed,
                usage,
                reason,
            } => {
                let (index, _) = pending
                    .take()
                    .filter(|(_, number)| number == step)
                    .ok_or_else(corrupt)?;
                let mut response = message(&entry.body);
                // Transfer calls into paired rows; keep only one copy of the arguments.
                let mut tools = Vec::new();
                if let Some(requests) = &entry.body.tool_calls {
                    response
                        .as_object_mut()
                        .ok_or_else(corrupt)?
                        .remove("calls");
                    groups.insert(entry.id, index);
                    for call in requests {
                        if calls
                            .insert((entry.id, &call.id), (index, tools.len()))
                            .is_some()
                        {
                            return Err(corrupt().into());
                        }
                        tools.push(json!({"id":call.id, "name":call.function.name, "args":call.function.arguments}));
                    }
                }
                let node = &mut nodes[index];
                node["tools"] = Value::Array(tools);
                node["end"] = json!(seq);
                node["response"] = response;
                node["usage"] = json!(usage);
                node["elapsed"] = json!(elapsed);
                node["reason"] = json!(reason);
            }
            EventKind::ToolIntent { request, call_id } => {
                let &(index, offset) = calls
                    .get(&(*request, call_id.as_str()))
                    .ok_or_else(corrupt)?;
                nodes[index]["tools"][offset]["intent"] = json!(seq);
            }
            EventKind::ToolResult {
                request,
                status,
                message: entry,
                execution,
            } => {
                let id = entry.body.tool_call_id.as_deref().ok_or_else(corrupt)?;
                let (index, offset) = calls.remove(&(*request, id)).ok_or_else(corrupt)?;
                let call = &mut nodes[index]["tools"][offset];
                call["seq"] = json!(seq);
                call["status"] = json!(status);
                call["execution"] = json!(execution);
                call["result"] = message(&entry.body);
            }
            EventKind::ToolGroupCommitted(request) => {
                let index = groups.remove(request).ok_or_else(corrupt)?;
                nodes[index]["committed"] = json!(seq);
            }
        }
    }
    let mut result = json!({
        "kind":"run","seq":start,"id":run.run_id,"status":status,
        "steps":snapshot.steps,"attempts":snapshot.attempts,"retries":snapshot.retries,
        "tool_calls":snapshot.tool_calls,"requests":snapshot.tool_requests,"rejected":snapshot.tool_rejections,
        "model_time":snapshot.llm_elapsed,"tool_time":snapshot.tool_elapsed,
        "tokens":snapshot.totals(),"direct":snapshot.direct,"auxiliary":snapshot.auxiliary,"children":snapshot.children
    });
    result["nodes"] = Value::Array(nodes);
    Ok(result)
}

/// Keep initial messages and idle edits in sequence. A context-only edit with
/// its own identifier is not an invocation. Session metadata comes from this
/// same fixed window, even when another process has since renamed the session.
pub(super) fn view(history: &Trajectory, selected: Option<RunId>) -> Result<Value, ViewerError> {
    let mut initial = Vec::new();
    let mut title = None;
    let mut origin = HistoryOrigin::Native;
    let mut entries = Vec::new();
    if selected.is_none() {
        for record in history.batches.iter().flat_map(|batch| batch.records()) {
            match record {
                SessionRecord::SessionCreated(seed) | SessionRecord::Seeded(_, seed) => {
                    if let SessionRecord::Seeded(policy, _) = record {
                        origin = policy.clone();
                    }
                    initial.extend(seed.iter().map(|entry| message(&entry.body)));
                }
                SessionRecord::Renamed(label) => title = Some(label),
                SessionRecord::Execution(_) => {}
            }
        }
    }
    // Partition by contiguous ID, avoiding a full-history scan per turn.
    let positioned: Vec<_> = history.events().collect();
    for group in positioned.chunk_by(|a, b| a.1.run_id == b.1.run_id) {
        let Some(&first) = group.first() else {
            continue;
        };
        if matches!(first.1.kind, EventKind::RunStarted) {
            if selected == Some(first.1.run_id) {
                return invocation(first, group);
            }
            if selected.is_none() {
                entries.push(invocation(first, group)?);
            }
        } else if selected.is_none() {
            for &(seq, event) in group {
                let EventKind::ContextEdited(patch) = &event.kind else {
                    return Err(StoreError::Corrupt(event.session_id.clone(), seq).into());
                };
                entries.push(edit(seq, patch));
            }
        }
    }
    if selected.is_some() {
        return Err(ViewerError::Missing);
    }
    let mut result = json!({"title":title, "origin":origin, "through":history.through.0});
    result["initial"] = Value::Array(initial);
    result["entries"] = Value::Array(entries);
    Ok(result)
}
