//! Confirm tool intents before execution and collect results in completion order.
//! Publish the group to memory in provider order only after its marker is confirmed.

use super::{Agent, AgentError, AgentEvent, CallOrigin};
use crate::engine::intervention::DECISIONS;
use crate::events::{EventKind, MessageId, RecordedMessage, RunId, ToolExecution, ToolStatus};
use crate::provider::{LLMClient, Message, ToolCall};
use crate::tools::{Progress, ToolRegistry};
use futures_util::StreamExt;
use tokio::sync::mpsc;
use tokio::time::Instant;

impl<C: LLMClient> Agent<C> {
    /// Save each result as soon as it is available. The caller retains the
    /// provider message until all requested IDs have a confirmed result.
    async fn save_result(
        &self,
        run_id: RunId,
        request: Option<MessageId>,
        status: ToolStatus,
        execution: ToolExecution,
        message: &Message,
    ) -> Result<MessageId, AgentError> {
        let id = MessageId::fresh();
        if let Some(request) = request {
            self.ctx
                .delivery
                .publish(
                    self.session_id(),
                    run_id,
                    EventKind::ToolResult {
                        execution: Some(execution),
                        request,
                        status,
                        message: RecordedMessage {
                            id,
                            body: std::sync::Arc::new(message.clone()),
                        },
                    },
                )
                .await?;
        }
        Ok(id)
    }

    /// Record a user-authorized application tool at an idle boundary.
    /// The caller performs policy checks before calling. The operation is polled
    /// only after its intent is confirmed. An interrupted operation requires
    /// recovery, so the caller must drain this future before switching sessions.
    pub async fn run_user_tool(
        &mut self,
        call: crate::provider::ToolCall,
        operation: impl std::future::Future<Output = Result<String, String>> + Send,
        events: &mpsc::UnboundedSender<AgentEvent>,
    ) -> Result<(), AgentError> {
        if call.id.is_empty() || call.function.name.is_empty() {
            return Err(crate::memory::ContextError::Invalid("missing tool identity").into());
        }
        if let Some(session) = &self.ctx.session {
            session.enter()?;
        }
        let run = RunId::fresh();
        let delivery = &self.ctx.delivery;
        let session = self.session_id();
        let id = call.id.clone();
        let name = call.function.name.clone();
        let arguments = call.function.arguments.clone();
        let request = RecordedMessage::new(Message::assistant_with_tools("", vec![call]));
        if delivery.enabled() {
            delivery
                .publish(session, run, EventKind::RunStarted)
                .await?;
            delivery
                .publish(session, run, EventKind::UserToolRequested(request.clone()))
                .await?;
            delivery
                .publish(
                    session,
                    run,
                    EventKind::ToolIntent {
                        request: request.id,
                        call_id: id.clone(),
                    },
                )
                .await?;
        }
        let _ = events.send(AgentEvent::ToolCall {
            id: id.clone(),
            name: name.clone(),
            arguments,
            origin: CallOrigin::User,
        });
        let started = Instant::now();
        let result = operation.await;
        let execution = ToolExecution {
            origin: CallOrigin::User,
            elapsed: Some(started.elapsed()),
            child: None,
            interventions: Vec::new(),
        };
        let (status, output) = match &result {
            Ok(output) => (ToolStatus::Succeeded, output),
            Err(error) => (ToolStatus::Failed, error),
        };
        let body = Message::tool_result(&id, output);
        let key = self
            .save_result(
                run,
                delivery.enabled().then_some(request.id),
                status,
                execution,
                &body,
            )
            .await?;
        let confirmed = if delivery.enabled() {
            Some(
                delivery
                    .confirm(session, run, EventKind::ToolGroupCommitted(request.id))
                    .await?,
            )
        } else {
            None
        };
        self.lock_memory()?
            .append_tool_group((request.id, (*request.body).clone()), vec![(key, body)]);
        if let Some(event) = confirmed {
            delivery.observe(&event);
            delivery
                .publish(
                    session,
                    run,
                    EventKind::RunFinished {
                        succeeded: result.is_ok(),
                    },
                )
                .await?;
        }
        if let Some(session) = &self.ctx.session {
            session.leave();
        }
        let _ = events.send(match result {
            Ok(output) => AgentEvent::ToolSuccessful { id, name, output },
            Err(error) => AgentEvent::ToolFailure { id, name, error },
        });
        Ok(())
    }

    /// Sequential approvals precede dispatch. No approved tool starts before
    /// its intent is confirmed. Completed results can arrive in any order.
    /// On a write failure, drain dispatched work and release all reservations.
    pub(super) async fn execute_tool_calls(
        &self,
        run_id: RunId,
        request: Option<MessageId>,
        assistant: &Message,
        tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Result<(), AgentError> {
        let calls = assistant.tool_calls.as_deref().unwrap_or_default();
        let session = self.session_id().as_str();
        let skipped = ToolExecution {
            origin: CallOrigin::Llm,
            elapsed: None,
            child: None,
            interventions: Vec::new(),
        };
        // Each slot belongs to one provider call even if tools finish out of order.
        let mut approvals = vec![Vec::new(); calls.len()];
        let mut ready = Vec::new();
        let mut ordered = vec![None; calls.len()];
        if let Some(sender) = tx {
            for call in calls {
                let _ = sender.send(AgentEvent::ToolCall {
                    id: call.id.clone(),
                    name: call.function.name.clone(),
                    arguments: call.function.arguments.clone(),
                    origin: CallOrigin::Llm,
                });
            }
        }
        // Track approvals until dispatch so an intent failure releases even earlier slots.
        let preflight: Result<(), AgentError> = async {
            'approval: for (index, call) in calls.iter().enumerate() {
                if self.stopping() {
                    let message = Message::tool_result(&call.id, "Cancelled before approval");
                    let id = self
                        .save_result(
                            run_id,
                            request,
                            ToolStatus::Rejected,
                            skipped.clone(),
                            &message,
                        )
                        .await?;
                    ordered[index] = Some((id, message));
                    if let Some(sender) = tx {
                        let _ = sender.send(AgentEvent::ToolRejected {
                            id: call.id.clone(),
                            name: call.function.name.clone(),
                            reason: "cancelled".into(),
                        });
                    }
                    continue;
                }
                for (position, hook) in self.ctx.hooks.iter().enumerate() {
                    let decision = DECISIONS.sync_scope(Default::default(), || {
                        let decision = hook.before_tool_call(session, call);
                        DECISIONS.with(|items| approvals[index].append(&mut items.borrow_mut()));
                        decision
                    });
                    if let Err(error) = decision {
                        let reason = error.to_string();
                        for previous in &self.ctx.hooks[..position] {
                            previous.on_tool_rejected(session, call, &reason)
                        }
                        let message =
                            Message::tool_result(&call.id, format!("Tool rejected: {reason}"));
                        let id = self
                            .save_result(
                                run_id,
                                request,
                                ToolStatus::Rejected,
                                ToolExecution {
                                    interventions: std::mem::take(&mut approvals[index]),
                                    ..skipped.clone()
                                },
                                &message,
                            )
                            .await?;
                        ordered[index] = Some((id, message));
                        if let Some(sender) = tx {
                            let _ = sender.send(AgentEvent::ToolRejected {
                                id: call.id.clone(),
                                name: call.function.name.clone(),
                                reason,
                            });
                        }
                        continue 'approval;
                    }
                }
                ready.push(index);
            }
            if let Some(request) = request {
                for &index in &ready {
                    self.ctx
                        .delivery
                        .publish(
                            self.session_id(),
                            run_id,
                            EventKind::ToolIntent {
                                request,
                                call_id: calls[index].id.clone(),
                            },
                        )
                        .await?;
                }
            }
            Ok(())
        }
        .await;
        if let Err(error) = preflight {
            for index in ready {
                for hook in &self.ctx.hooks {
                    hook.on_tool_failed(
                        session,
                        &calls[index],
                        "dispatch cancelled before execution",
                    )
                }
            }
            return Err(error);
        }
        // JoinSet yields in completion order. Catch tool panics inside each task
        // so the original request position remains available for pairing.
        let mut tasks = tokio::task::JoinSet::new();
        let mut positions = std::collections::HashMap::new();
        let mut single = None;
        // Approved calls may be cancelled while waiting for the intent receipt.
        // Give every reserved hook a terminal callback and keep all pairs complete.
        if self.stopping() {
            for &index in &ready {
                for hook in &self.ctx.hooks {
                    hook.on_tool_failed(session, &calls[index], "cancelled before dispatch")
                }
            }
            for index in ready.drain(..) {
                let call = &calls[index];
                let message = Message::tool_result(&call.id, "Cancelled before dispatch");
                let id = self
                    .save_result(
                        run_id,
                        request,
                        ToolStatus::Failed,
                        ToolExecution {
                            interventions: std::mem::take(&mut approvals[index]),
                            ..skipped.clone()
                        },
                        &message,
                    )
                    .await?;
                ordered[index] = Some((id, message));
                if let Some(sender) = tx {
                    let _ = sender.send(AgentEvent::ToolFailure {
                        id: call.id.clone(),
                        name: call.function.name.clone(),
                        error: "cancelled before dispatch".into(),
                    });
                }
            }
        }
        if let [index] = ready.as_slice() {
            single = Some((
                *index,
                execute_guarded(&self.ctx.tools, &calls[*index], tx).await,
            ));
        } else {
            for index in ready {
                let tools = self.ctx.tools.clone();
                let call = calls[index].clone();
                let sender = tx.clone();
                let task =
                    tasks.spawn(async move { execute_guarded(&tools, &call, &sender).await });
                positions.insert(task.id(), index);
            }
        }
        let mut failure = None;
        loop {
            let (index, (result, mut execution)) = match single.take() {
                Some(result) => result,
                None => {
                    let Some(joined) = tasks.join_next_with_id().await else {
                        break;
                    };
                    let (task_id, output) = match joined {
                        Ok(completed) => completed,
                        Err(error) => (
                            error.id(),
                            (Err("Tool task cancelled".into()), skipped.clone()),
                        ),
                    };
                    let index = positions
                        .remove(&task_id)
                        .ok_or_else(|| AgentError::Memory("untracked tool task".into()))?;
                    (index, output)
                }
            };
            let call = &calls[index];
            if !approvals[index].is_empty() {
                approvals[index].append(&mut execution.interventions);
                execution.interventions = std::mem::take(&mut approvals[index]);
            }
            for hook in &self.ctx.hooks {
                match &result {
                    Ok(output) => hook.after_tool_call(session, call, output),
                    Err(error) => hook.on_tool_failed(session, call, error),
                }
            }
            if failure.is_some() {
                continue;
            }
            let (status, content) = match &result {
                Ok(output) => (ToolStatus::Succeeded, output),
                Err(error) => (ToolStatus::Failed, error),
            };
            let message = Message::tool_result(&call.id, content);
            match self
                .save_result(run_id, request, status, execution, &message)
                .await
            {
                Ok(id) => ordered[index] = Some((id, message)),
                Err(error) => {
                    failure = Some(error);
                    continue;
                }
            }
            if let Some(sender) = tx {
                let id = call.id.clone();
                let name = call.function.name.clone();
                let _ = sender.send(match result {
                    Ok(output) => AgentEvent::ToolSuccessful { id, name, output },
                    Err(error) => AgentEvent::ToolFailure { id, name, error },
                });
            }
        }
        if let Some(error) = failure {
            return Err(error);
        }
        // Only the marker publishes these already recorded bodies. One write
        // lock prevents a reader from seeing an incomplete group.
        let messages = ordered
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| AgentError::Memory("missing tool result".into()))?;
        let confirmed = if let Some(request) = request {
            Some(
                self.ctx
                    .delivery
                    .confirm(
                        self.session_id(),
                        run_id,
                        EventKind::ToolGroupCommitted(request),
                    )
                    .await?,
            )
        } else {
            None
        };
        self.lock_memory()?.append_tool_group(
            (request.unwrap_or_else(MessageId::fresh), assistant.clone()),
            messages,
        );
        if let Some(event) = confirmed {
            self.ctx.delivery.observe(&event)
        }
        Ok(())
    }
}

/// Drive a single tool's [`ProgressStream`](crate::tools::ProgressStream) to completion, emitting
/// [`AgentEvent::ToolProgress`] events in real-time.
///
/// Called from spawned tasks (parallel path) or inline (fast path).
async fn execute_one_tool(
    tools: &ToolRegistry,
    tc: &ToolCall,
    tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
    execution: &mut ToolExecution,
) -> Result<String, String> {
    let mut stream = tools
        .execute_stream(&tc.function.name, &tc.function.arguments)
        .ok_or_else(|| format!("Tool not found: {}", tc.function.name))?
        .map_err(|err| err.to_string())?;
    let mut final_output = String::new();
    while let Some(progress) = stream.next().await {
        match progress {
            Progress::InProgress(msg) => {
                if let Some(tx) = tx {
                    let _ = tx.send(AgentEvent::ToolProgress {
                        id: tc.id.clone(),
                        name: tc.function.name.clone(),
                        message: msg,
                    });
                }
            }
            Progress::Done(output) => final_output = output,
        }
    }
    execution.child = stream.child_summary();
    Ok(final_output)
}

/// Keep the original call identity when either a synchronous tool or its stream panics.
async fn execute_guarded(
    tools: &ToolRegistry,
    call: &ToolCall,
    sender: &Option<mpsc::UnboundedSender<AgentEvent>>,
) -> (Result<String, String>, ToolExecution) {
    use futures_util::FutureExt;
    // Time inside the task, excluding approval, queueing and join order.
    let started = Instant::now();
    let mut execution = ToolExecution {
        origin: CallOrigin::Llm,
        elapsed: None,
        child: None,
        interventions: Vec::new(),
    };
    let result = DECISIONS
        .scope(Default::default(), async {
            let output =
                std::panic::AssertUnwindSafe(execute_one_tool(tools, call, sender, &mut execution))
                    .catch_unwind()
                    .await
                    .unwrap_or_else(|payload| {
                        Err(format!(
                            "Tool task panicked: {}",
                            crate::engine::panic_message(&*payload)
                        ))
                    });
            execution.interventions = DECISIONS.with(std::cell::RefCell::take);
            output
        })
        .await;
    execution.elapsed = Some(started.elapsed());
    (result, execution)
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{ScriptedClient, plain_response};
    use super::*;
    use crate::engine::AgentHook;
    use crate::provider::{
        Choice, ChoiceMessage, CompletionResponse, FinishReason, Role, ToolCallFunction,
        ToolCallKind,
    };
    use crate::tools::ToolError;
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    /// Records every `on_tool_rejected` notification it receives.
    struct RecordingHook {
        rejections: Arc<Mutex<Vec<(String, String)>>>,
    }

    impl AgentHook for RecordingHook {
        fn on_tool_rejected(&self, _session_id: &str, tool_call: &ToolCall, error: &str) {
            self.rejections
                .lock()
                .unwrap()
                .push((tool_call.id.clone(), error.to_string()));
        }
    }

    /// Rejects every tool call it sees.
    struct RejectAllHook;

    impl AgentHook for RejectAllHook {
        fn before_tool_call(
            &self,
            _session_id: &str,
            tool_call: &ToolCall,
        ) -> Result<(), AgentError> {
            Err(AgentError::ToolRejected {
                name: tool_call.function.name.clone(),
                reason: "blocked by test hook".into(),
            })
        }
    }

    /// Return a single tool request to exercise the approval chain.
    fn assistant_with_tool_calls(tc: ToolCall) -> CompletionResponse {
        CompletionResponse {
            id: "1".into(),
            object: "chat.completion".into(),
            created: 0,
            model: "test".into(),
            choices: vec![Choice {
                index: 0,
                message: ChoiceMessage {
                    role: Role::Assistant,
                    content: None,
                    reasoning_content: None,
                    tool_calls: Some(vec![tc]),
                },
                finish_reason: Some(FinishReason::ToolCalls),
            }],
            usage: None,
        }
    }

    /// End-to-end: a tool call rejected by a later hook must deliver
    /// `on_tool_rejected` to every hook that approved it beforehand —
    /// the terminal-callback pairing guarantee that keeps hook side
    /// effects (quota slots, timing records) from leaking.
    #[test]
    fn test_hooks_before_rejector_get_on_tool_rejected() {
        let tc = ToolCall {
            index: 0,
            id: "call_1".into(),
            kind: ToolCallKind::Function,
            function: ToolCallFunction {
                name: "shell".into(),
                arguments: "{}".into(),
            },
        };
        let client = ScriptedClient {
            responses: Mutex::new(VecDeque::from([
                assistant_with_tool_calls(tc),
                plain_response("done"),
            ])),
        };
        let rejections = Arc::new(Mutex::new(Vec::new()));

        let agent = Agent::builder(client, "test-model")
            .streaming(false)
            .hook(RecordingHook {
                rejections: Arc::clone(&rejections),
            })
            .hook(RejectAllHook)
            .build()
            .unwrap();

        let answer = futures_executor::block_on(agent.run("hi")).unwrap();
        assert_eq!(answer, "done", "run must complete after the rejection");

        // The recording hook approved the call (its before_tool_call is
        // a no-op Ok) and must therefore receive the terminal callback.
        let got = rejections.lock().unwrap().clone();
        assert_eq!(
            got,
            vec![(
                "call_1".to_string(),
                "tool 'shell' rejected: blocked by test hook".to_string()
            )],
            "hooks before the rejector must receive on_tool_rejected with the full error"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn parallel_results_follow_completion_but_memory_keeps_request_order() {
        use crate::tools::{ProgressStream, Tool};
        use crate::{
            in_ram::InRAMStore,
            persistence::{
                OpenWriterRequest, Session, SessionStore, SessionWriter, StoreError,
                load_trajectory,
            },
        };
        struct Batch(Arc<tokio::sync::Notify>);
        impl Tool for Batch {
            fn name(&self) -> &str {
                "batch"
            }
            fn description(&self) -> &str {
                "batch"
            }
            fn parameter_schema(&self) -> serde_json::Value {
                serde_json::json!({})
            }
            fn execute_stream(&self, args: &str) -> Result<ProgressStream, ToolError> {
                let arguments: serde_json::Value = serde_json::from_str(args).unwrap();
                match arguments["case"].as_str().unwrap() {
                    "slow" => {
                        let gate = self.0.clone();
                        Ok(ProgressStream::new(Box::pin(futures_util::stream::once(
                            async move {
                                gate.notified().await;
                                tokio::time::sleep(Duration::from_millis(80)).await;
                                Progress::Done("first".into())
                            },
                        ))))
                    }
                    "fast" => {
                        self.0.notify_one();
                        Ok(ProgressStream::done("second".into()))
                    }
                    "panic" => panic!("batch panic"),
                    "fail" => Err(ToolError::Execution("expected".into())),
                    _ => unreachable!(),
                }
            }
        }
        struct Reject;
        impl AgentHook for Reject {
            fn before_tool_call(&self, s: &str, tc: &ToolCall) -> Result<(), AgentError> {
                if tc.id == "reject" {
                    // An unanswered policy prompt must be associated only with this call.
                    let (sender, _receiver) = mpsc::unbounded_channel();
                    let decision = crate::engine::intervention::request_intervention(
                        &Arc::new(crate::engine::ResponseRouter::new()),
                        &sender,
                        "policy".into(),
                        "sensitive".into(),
                        vec!["Yes".into()],
                        Duration::from_millis(1),
                    );
                    assert!(decision.is_err());
                    RejectAllHook.before_tool_call(s, tc)
                } else {
                    Ok(())
                }
            }
        }
        let calls = ["slow", "panic", "fast", "reject", "fail", "missing"]
            .into_iter()
            .map(|id| ToolCall {
                index: 0,
                id: id.into(),
                kind: ToolCallKind::Function,
                function: ToolCallFunction {
                    name: if id == "missing" { "absent" } else { "batch" }.into(),
                    arguments: serde_json::json!({"case":id}).to_string(),
                },
            })
            .collect();
        let mut response = plain_response("");
        response.choices[0].finish_reason = Some(FinishReason::ToolCalls);
        response.choices[0].message.tool_calls = Some(calls);
        let client = ScriptedClient {
            responses: Mutex::new(VecDeque::from([response, plain_response("done")])),
        };
        let store = Arc::new(InRAMStore::new());
        let session = Session::create(store.clone()).await.unwrap();
        let id = session.id();
        let metrics = Arc::new(crate::observability::RunMetrics::new());
        let agent = Agent::builder(client, "model")
            .metrics(metrics.clone())
            .streaming(false)
            .session(session)
            .hook(Reject)
            .tool(Batch(Default::default()))
            .build()
            .unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel();
        tokio::time::timeout(Duration::from_secs(3), agent.run_with_events("input", tx))
            .await
            .unwrap()
            .unwrap();
        let mut terminal = Vec::new();
        while let Ok(event) = rx.try_recv() {
            match event {
                AgentEvent::ToolRejected { id, .. } => terminal.push((id, "reject")),
                AgentEvent::ToolSuccessful { id, .. } => terminal.push((id, "ok")),
                AgentEvent::ToolFailure { id, .. } => terminal.push((id, "error")),
                _ => {}
            }
        }
        // The fast tool unblocks the slow one. Results are displayed as
        // available while provider messages always follow request order.
        assert_eq!(terminal[0].0, "reject");
        assert!(
            terminal.iter().position(|item| item.0 == "fast")
                < terminal.iter().position(|item| item.0 == "slow")
        );
        terminal.sort();
        assert_eq!(
            terminal,
            [
                ("fail", "error"),
                ("fast", "ok"),
                ("missing", "error"),
                ("panic", "error"),
                ("reject", "reject"),
                ("slow", "ok")
            ]
            .map(|(id, status)| (id.to_owned(), status))
        );
        let memory = agent.memory().read().unwrap().clone();
        let results = &memory.messages()[2..8];
        assert_eq!(
            results
                .iter()
                .map(|message| message.tool_call_id.as_deref().unwrap())
                .collect::<Vec<_>>(),
            ["slow", "panic", "fast", "reject", "fail", "missing"]
        );
        assert!(results[1].content.contains("batch panic"));
        assert_eq!(results[5].content, "Tool not found: absent");

        agent.close().await.unwrap();
        let history = load_trajectory(store.as_ref(), id.clone()).await.unwrap();
        assert_eq!(
            history.restore_memory().unwrap().messages(),
            memory.messages()
        );
        let live = metrics.snapshot();
        assert_eq!(
            (
                live.tool_requests,
                live.tool_calls,
                live.tool_rejections,
                live.tool_errors
            ),
            (6, 5, 1, 3)
        );
        assert_eq!(live.tool_elapsed, Duration::from_millis(80));
        assert_eq!(live.interventions, 1);
        assert!(history.events().any(|(_, event)| matches!(&event.kind,
            EventKind::ToolResult {status:ToolStatus::Rejected,execution:Some(report),..}
            if report.elapsed.is_none() && report.interventions.len()==1 &&
            report.interventions[0].outcome==crate::events::InterventionOutcome::TimedOut)));
        assert_eq!(
            live,
            crate::observability::RunSnapshot::from_events(
                history.events().map(|(_, event)| event)
            )
        );
        let result_ids = history
            .events()
            .filter_map(|(_, event)| match &event.kind {
                EventKind::ToolResult { message, .. } => message.body.tool_call_id.as_deref(),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(result_ids.len(), 6);
        assert_eq!(result_ids[0], "reject");
        assert!(
            result_ids.iter().position(|id| *id == "fast")
                < result_ids.iter().position(|id| *id == "slow")
        );
        assert_eq!(
            history
                .events()
                .filter(|(_, event)| matches!(event.kind, EventKind::ToolIntent { .. }))
                .count(),
            5
        );
        // Rebuild the exact log prefixes immediately before the last result
        // and immediately before the marker. Recovery may only repair the latter.
        let marker=history.batches.iter().position(|batch|matches!(&batch.records()[0],
            crate::persistence::SessionRecord::Execution(event) if matches!(event.kind,EventKind::ToolGroupCommitted(_)))).unwrap();
        for cutoff in [marker - 1, marker] {
            let interrupted = Arc::new(InRAMStore::new());
            let mut writer = interrupted
                .open_writer(OpenWriterRequest::CreateNew(history.batches[0].clone()))
                .await
                .unwrap();
            for batch in &history.batches[1..cutoff] {
                writer.append_batch(batch).await.unwrap();
            }
            writer.close().await.unwrap();
            for _ in 0..2 {
                let reopened = Session::open(interrupted.clone(), id.clone()).await;
                if cutoff < marker {
                    assert!(
                        matches!(reopened,Err(StoreError::Pending(calls)) if calls.len()==1 && calls[0].has_intent)
                    );
                } else {
                    let session = reopened.unwrap();
                    assert_eq!(session.memory().messages(), &memory.messages()[..8]);
                    session.close().await.unwrap();
                    let repaired = load_trajectory(interrupted.as_ref(), id.clone())
                        .await
                        .unwrap();
                    assert_eq!(repaired.batches, history.batches[..=marker]);
                    assert_eq!(repaired.unfinished_runs().len(), 1);
                }
            }
        }
    }
}
