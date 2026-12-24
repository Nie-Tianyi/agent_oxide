//! Approve and confirm the entire batch before starting any tool.
//! Record results as they arrive, then commit the complete group in request order.

use super::{Agent, AgentError, EventSender, ToolOutcome};
use crate::ToolContext;
use crate::events::{EventKind, MessageId, RecordedMessage, RunId, ToolExecution, ToolStatus};
use crate::provider::{LLMClient, Message, ToolCall};
use crate::tools::{Progress, ToolRegistry};
use futures_util::StreamExt;
use tokio::time::Instant;

/// An approved call either stopped before startup or ran for a measured
/// duration. Even an immediate error after startup consumes one operation.
enum ToolAttempt {
    /// Lookup or scheduling failed before entering the tool.
    Aborted(String),
    /// The tool started. Failures retain their duration and any child usage.
    Ran {
        /// Observation shared by hooks, the next model request and the UI.
        result: Result<String, String>,
        /// Time since entering execute_stream, excluding queueing.
        elapsed: std::time::Duration,
        /// Summary attached by a delegating tool, if any.
        child: Option<crate::events::ChildRun>,
    },
}

impl ToolAttempt {
    /// Classify the hook outcome without inspecting serialized timing metadata.
    fn outcome(&self) -> ToolOutcome<'_> {
        match self {
            Self::Aborted(reason) => ToolOutcome::Aborted(reason),
            Self::Ran {
                result: Ok(text), ..
            } => ToolOutcome::Success(text),
            Self::Ran {
                result: Err(error), ..
            } => ToolOutcome::Failed(error),
        }
    }

    /// Project into the existing event schema only at the recording boundary.
    fn into_record(self) -> (Result<String, String>, ToolExecution) {
        match self {
            Self::Aborted(reason) => (Err(reason), unstarted_execution()),
            Self::Ran {
                result,
                elapsed,
                child,
            } => (
                result,
                ToolExecution {
                    elapsed: Some(elapsed),
                    child,
                    interventions: Vec::new(),
                },
            ),
        }
    }
}

/// State of one call from approval through result confirmation.
enum ToolExecutionState {
    /// No decision has been made yet.
    Pending,
    /// Hooks approved the call, but its result has not been confirmed.
    Approved,
    /// A confirmed result, including a rejection or cancellation.
    Completed {
        /// Identity used when committing the tool group.
        id: MessageId,
        /// Provider message in the original assistant request order.
        message: Message,
    },
}

/// One position in the assistant's original list, independent of completion order.
struct ToolExecutionSlot<'a> {
    /// Borrow the request until the whole group commits.
    call: &'a ToolCall,
    /// Shared by approval hooks and the tool, isolated from other calls.
    context: ToolContext,
    /// Approval and completion share a single source of truth.
    state: ToolExecutionState,
}

impl ToolExecutionSlot<'_> {
    /// Only approved calls can be dispatched or cancelled before execution.
    fn is_approved(&self) -> bool {
        matches!(self.state, ToolExecutionState::Approved)
    }
}

/// State shared by calls from a single assistant response.
struct ToolExecutionBatch<'a, C: LLMClient> {
    /// Supplies hooks, tools, cancellation and event delivery.
    agent: &'a Agent<C>,
    /// Run that owns every intent and result in this batch.
    run_id: RunId,
    /// Assistant message ID when recording is enabled.
    request: Option<MessageId>,
    /// Optional UI channel. Disconnecting does not cancel tools.
    events: &'a EventSender,
    /// Slots never move while tasks refer to them by index.
    execution_slots: Vec<ToolExecutionSlot<'a>>,
}

impl<C: LLMClient> Agent<C> {
    /// Confirm all intents before dispatch and publish only a complete group to memory.
    pub(super) async fn execute_tool_calls(
        &self,
        run_id: RunId,
        request: Option<MessageId>,
        assistant: &Message,
        events: &EventSender,
    ) -> Result<(), AgentError> {
        let calls = assistant.tool_calls.as_deref().unwrap_or_default();
        let mut execution_batch = ToolExecutionBatch::new(self, run_id, request, calls, events);
        execution_batch.notify_calls();
        if let Err(error) = execution_batch.prepare().await {
            execution_batch.abort_approved("tool preparation failed before dispatch");
            return Err(error);
        }

        // Cancellation may arrive while the recorder is confirming intents.
        if self.stopping() {
            execution_batch.cancel_approved().await?;
        } else {
            execution_batch.execute_approved().await?;
        }

        let messages = execution_batch.into_results()?;
        self.ctx
            .manager()
            .commit_tool_group(run_id, request, assistant, messages)
            .await
    }
}

impl<'a, C: LLMClient> ToolExecutionBatch<'a, C> {
    /// Allocate one result slot per request without cloning tool arguments.
    fn new(
        agent: &'a Agent<C>,
        run_id: RunId,
        request: Option<MessageId>,
        calls: &'a [ToolCall],
        events: &'a EventSender,
    ) -> Self {
        let execution_slots = calls
            .iter()
            .map(|call| ToolExecutionSlot {
                call,
                context: ToolContext::for_run(agent.ctx.router.clone(), events.clone()),
                state: ToolExecutionState::Pending,
            })
            .collect();
        Self {
            agent,
            run_id,
            request,
            events,
            execution_slots,
        }
    }

    /// Announce all calls before any approval can block or reject a call.
    fn notify_calls(&self) {
        for execution_slot in &self.execution_slots {
            self.events.tool_call(execution_slot.call);
        }
    }

    /// Approve sequentially. Keep every reservation visible to the caller on write failure.
    async fn prepare(&mut self) -> Result<(), AgentError> {
        for index in 0..self.execution_slots.len() {
            // Each cancelled call still needs a result to complete the group.
            if self.agent.stopping() {
                self.reject(index, "Cancelled before approval", "cancelled".into())
                    .await?;
                continue;
            }

            match self.approve(index).await {
                Ok(()) => self.execution_slots[index].state = ToolExecutionState::Approved,
                Err(reason) => {
                    let message = format!("Tool rejected: {reason}");
                    self.reject(index, &message, reason).await?;
                }
            }
        }

        // No intent is written until all rejections have been confirmed.
        if let Some(request) = self.request {
            for index in self.approved_indices() {
                let intent = EventKind::ToolIntent {
                    request,
                    call_id: self.execution_slots[index].call.id.clone(),
                };
                self.agent
                    .ctx
                    .delivery
                    .publish(self.agent.session_id(), self.run_id, intent)
                    .await?;
            }
        }
        Ok(())
    }

    /// Collect each hook's decisions, including those of the rejecting hook.
    /// Only earlier hooks have reservations to release on rejection.
    async fn approve(&self, index: usize) -> Result<(), String> {
        let execution_slot = &self.execution_slots[index];
        let session = self.agent.session_id().as_str();
        let hooks = &self.agent.ctx.hooks;
        for (position, registration) in hooks.iter().enumerate() {
            if let Err(error) = registration
                .hook
                .before_tool_call(session, execution_slot.call, &execution_slot.context)
                .await
            {
                let reason = error.to_string();
                for previous in &hooks[..position] {
                    previous.hook.on_tool_finish(
                        session,
                        execution_slot.call,
                        ToolOutcome::Rejected(&reason),
                    );
                }
                return Err(reason);
            }
        }
        Ok(())
    }

    /// Confirm a rejection before notifying the UI. The model receives the full explanation.
    async fn reject(
        &mut self,
        index: usize,
        content: &str,
        reason: String,
    ) -> Result<(), AgentError> {
        self.save_result(index, ToolStatus::Rejected, unstarted_execution(), content)
            .await?;
        self.events
            .tool_rejected(self.execution_slots[index].call, reason);
        Ok(())
    }

    /// Release all reservations before a cancellation write can fail.
    fn abort_approved(&self, reason: &str) {
        for index in self.approved_indices() {
            let execution_slot = &self.execution_slots[index];
            for registration in &self.agent.ctx.hooks {
                registration.hook.on_tool_finish(
                    self.agent.session_id().as_str(),
                    execution_slot.call,
                    ToolOutcome::Aborted(reason),
                );
            }
        }
    }

    /// Confirmed intents require failure results even when no tool has started.
    async fn cancel_approved(&mut self) -> Result<(), AgentError> {
        self.abort_approved("cancelled before dispatch");
        for index in 0..self.execution_slots.len() {
            if !self.execution_slots[index].is_approved() {
                continue;
            }
            self.save_result(
                index,
                ToolStatus::Failed,
                unstarted_execution(),
                "Cancelled before dispatch",
            )
            .await?;
            self.events.tool_finished(
                self.execution_slots[index].call,
                Err("cancelled before dispatch".into()),
            );
        }
        Ok(())
    }

    /// Resolve positions from current slot state without maintaining a second list.
    fn approved_indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.execution_slots
            .iter()
            .enumerate()
            .filter_map(|(index, execution_slot)| execution_slot.is_approved().then_some(index))
    }

    /// Run a single call inline. Parallel tasks own their arguments and UI sender.
    async fn execute_approved(&mut self) -> Result<(), AgentError> {
        let tools = &self.agent.ctx.tools;
        // Inspect at most two approved calls before choosing the execution path.
        let (first, second) = {
            let mut approved = self.approved_indices();
            (approved.next(), approved.next())
        };
        let Some(index) = first else { return Ok(()) };
        if second.is_none() {
            let execution_slot = &self.execution_slots[index];
            let attempt =
                execute_guarded(tools, execution_slot.call, &execution_slot.context).await;
            let filtered = self.notify_hooks(index, attempt);
            return self.finish_tool(index, filtered).await;
        }

        // A cancelled task returns only its task ID. Keep the request position outside it.
        let mut tasks = tokio::task::JoinSet::new();
        let mut positions = std::collections::HashMap::new();
        let limit = self
            .agent
            .ctx
            .policy
            .max_parallel_tools
            .map_or(usize::MAX, |n| n.get());
        let mut cursor = 0;
        let mut saved = Ok(());
        loop {
            // Spawn only when capacity is free. A semaphore inside a task
            // would still allocate every task and clone every argument.
            while tasks.len() < limit
                && cursor < self.execution_slots.len()
                && saved.is_ok()
                && !self.agent.stopping()
            {
                let index = cursor;
                cursor += 1;
                let slot = &self.execution_slots[index];
                if !slot.is_approved() {
                    continue;
                }
                let tools = tools.clone();
                let call = slot.call.clone();
                let context = slot.context.clone();
                let task =
                    tasks.spawn(async move { execute_guarded(&tools, &call, &context).await });
                positions.insert(task.id(), index);
            }
            // Drain everything already dispatched, including after cancellation
            // or an uncertain write. Never publish after a recorder failure.
            let Some(joined) = tasks.join_next_with_id().await else {
                break;
            };
            let (task_id, attempt) = match joined {
                Ok(completed) => completed,
                Err(error) => (
                    error.id(),
                    ToolAttempt::Aborted("Tool task cancelled".into()),
                ),
            };
            let index = positions
                .remove(&task_id)
                .ok_or_else(|| AgentError::Memory("untracked tool task".into()))?;
            let filtered = self.notify_hooks(index, attempt);
            if saved.is_ok() {
                saved = self.finish_tool(index, filtered).await;
            }
        }
        if let Err(error) = saved {
            // Earlier slots already received callbacks even when their save
            // failed. Only the unscheduled suffix still owns reservations.
            for index in self.approved_indices().filter(|&index| index >= cursor) {
                self.notify_hooks(
                    index,
                    ToolAttempt::Aborted("recorder failed before dispatch".into()),
                );
            }
            return Err(error);
        }
        if cursor < self.execution_slots.len() {
            self.cancel_approved().await?;
        }
        Ok(())
    }

    /// Filter failures once before notifying hooks. Return the same observation
    /// for persistence, UI delivery and the next model request.
    fn notify_hooks(&self, index: usize, mut attempt: ToolAttempt) -> ToolAttempt {
        let session = self.agent.session_id().as_str();
        let call = self.execution_slots[index].call;
        let filter = |error: String| {
            let Some(tool) = self.agent.ctx.tools.get(&call.function.name) else {
                return error;
            };
            // A broken filter must never expose the original error or its own panic.
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tool.filter_error(error)))
                .unwrap_or_else(|_| "Tool execution failed. Error details withheld.".into())
        };
        match &mut attempt {
            ToolAttempt::Aborted(error)
            | ToolAttempt::Ran {
                result: Err(error), ..
            } => {
                *error = filter(std::mem::take(error));
            }
            ToolAttempt::Ran { result: Ok(_), .. } => {}
        }
        let outcome = attempt.outcome();
        for registration in &self.agent.ctx.hooks {
            registration.hook.on_tool_finish(session, call, outcome);
        }
        attempt
    }

    /// Confirm the result before reporting success or failure to the UI.
    async fn finish_tool(&mut self, index: usize, attempt: ToolAttempt) -> Result<(), AgentError> {
        let (result, execution) = attempt.into_record();
        let (status, content) = match &result {
            Ok(output) => (ToolStatus::Succeeded, output),
            Err(error) => (ToolStatus::Failed, error),
        };
        self.save_result(index, status, execution, content).await?;
        self.events
            .tool_finished(self.execution_slots[index].call, result);
        Ok(())
    }

    /// Store the provider message in its original slot only after successful publication.
    async fn save_result(
        &mut self,
        index: usize,
        status: ToolStatus,
        mut execution: ToolExecution,
        content: &str,
    ) -> Result<(), AgentError> {
        let execution_slot = &mut self.execution_slots[index];
        let id = MessageId::fresh();
        let message = Message::tool_result(&execution_slot.call.id, content);
        if let Some(request) = self.request {
            execution.interventions = execution_slot.context.take_interventions();
            let event = EventKind::ToolResult {
                execution,
                request,
                status,
                message: RecordedMessage {
                    id,
                    body: std::sync::Arc::new(message.clone()),
                },
            };
            self.agent
                .ctx
                .delivery
                .publish(self.agent.session_id(), self.run_id, event)
                .await?;
        }
        execution_slot.state = ToolExecutionState::Completed { id, message };
        Ok(())
    }

    /// Refuse to commit an incomplete group, even if all dispatched tasks returned.
    fn into_results(self) -> Result<Vec<(MessageId, Message)>, AgentError> {
        self.execution_slots
            .into_iter()
            .map(|execution_slot| match execution_slot.state {
                ToolExecutionState::Completed { id, message } => Ok((id, message)),
                ToolExecutionState::Pending | ToolExecutionState::Approved => {
                    Err(AgentError::Memory(format!(
                        "missing result for tool call {}",
                        execution_slot.call.id
                    )))
                }
            })
            .collect()
    }
}

/// Initialize metadata without attributing runtime or child work to a skipped call.
fn unstarted_execution() -> ToolExecution {
    ToolExecution {
        elapsed: None,
        child: None,
        interventions: Vec::new(),
    }
}

/// Keep startup off Tokio workers. Missing tools and cancelled queue entries
/// never enter execution, so only those paths can refund reservations.
async fn execute_guarded(
    tools: &ToolRegistry,
    call: &ToolCall,
    context: &ToolContext,
) -> ToolAttempt {
    use futures_util::FutureExt;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let Some(tool) = tools.get(&call.function.name).cloned() else {
        return ToolAttempt::Aborted(format!("Tool not found: {}", call.function.name));
    };
    let arguments = call.function.arguments.clone();
    let startup_context = context.clone();
    let start = move || {
        let entered = Instant::now();
        let stream = catch_unwind(AssertUnwindSafe(|| {
            tool.execute_stream(&arguments, &startup_context)
        }));
        (entered, stream)
    };
    let (entered, startup) = match tokio::runtime::Handle::try_current() {
        Ok(runtime) => match runtime.spawn_blocking(start).await {
            Ok(attempt) => attempt,
            Err(_) => return ToolAttempt::Aborted("Tool startup cancelled".into()),
        },
        // Standalone executors can drive synchronous tools directly.
        Err(_) => start(),
    };

    // Both startup and polling panics are charged. The caller applies the
    // tool's error filter before exposing any diagnostic to the model.
    let mut child = None;
    let drive = async {
        let mut stream = startup
            .unwrap_or_else(|payload| std::panic::resume_unwind(payload))
            .map_err(|err| err.to_string())?;
        // Stop at the first terminal event even if a sender outlives the tool.
        let result = loop {
            match stream.next().await {
                Some(Progress::InProgress(msg)) => context.events.tool_progress(call, msg),
                Some(Progress::Done(output)) => break Ok(output),
                Some(Progress::Failed(message)) => break Err(message),
                None => break Err("Tool stream ended without a terminal event".into()),
            }
        };
        child = stream.child_summary();
        result
    };
    let result = AssertUnwindSafe(drive)
        .catch_unwind()
        .await
        .unwrap_or_else(|payload| {
            Err(format!(
                "Tool task panicked: {}",
                crate::engine::panic_message(&*payload)
            ))
        });
    ToolAttempt::Ran {
        result,
        elapsed: entered.elapsed(),
        child,
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{ScriptedClient, plain_response};
    use super::*;
    use crate::AgentEvent;
    use crate::engine::AgentHook;
    use crate::provider::{
        Choice, ChoiceMessage, CompletionResponse, FinishReason, Role, ToolCallFunction,
        ToolCallKind,
    };
    use crate::tools::ToolError;
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;
    use tokio::sync::mpsc;

    /// Emit a scripted sequence, including malformed streams from third-party tools.
    struct ScriptedProgress {
        /// Events in producer order, with optional updates after a terminal.
        events: Vec<Progress>,
    }

    impl crate::tools::Tool for ScriptedProgress {
        fn name(&self) -> &str {
            "script"
        }
        fn description(&self) -> &str {
            "Replay tool progress"
        }
        fn parameter_schema(&self) -> serde_json::Value {
            serde_json::json!({"type":"object"})
        }
        fn execute_stream(
            &self,
            _: &str,
            _: &ToolContext,
        ) -> Result<crate::ProgressStream, ToolError> {
            let updates = futures_util::stream::iter(self.events.clone());
            Ok(crate::ProgressStream::new(Box::pin(updates)))
        }
    }

    /// The first terminal wins. A missing terminal fails only the tool, so the
    /// scripted second model response must still complete the run.
    #[tokio::test]
    async fn terminal_or_premature_close_controls_ui_memory_and_metrics()
    -> Result<(), Box<dyn std::error::Error>> {
        let premature = "Tool stream ended without a terminal event";
        let update = Progress::InProgress("working".into());
        let failure = Progress::Failed("custom failure".into());
        let empty = Progress::Done(String::new());
        for (events, expected) in [
            (vec![], Err(premature)),
            (vec![update.clone()], Err(premature)),
            (
                vec![update, failure.clone(), empty.clone()],
                Err("custom failure"),
            ),
            (vec![empty, failure], Ok("")),
        ] {
            let call = ToolCall {
                index: 0,
                id: "call".into(),
                kind: ToolCallKind::Function,
                function: ToolCallFunction {
                    name: "script".into(),
                    arguments: "{}".into(),
                },
            };
            let client = ScriptedClient {
                responses: Mutex::new(VecDeque::from([
                    assistant_with_tool_calls(call),
                    plain_response("done"),
                ])),
            };
            let metrics = Arc::new(crate::observability::RunMetrics::new());
            let agent = Agent::builder(client, "model")
                .streaming(false)
                .metrics(metrics.clone())
                .tool(ScriptedProgress { events })
                .build()?;
            let (sender, mut receiver) = mpsc::unbounded_channel();
            assert_eq!(agent.run_with_events("input", sender).await?, "done");
            let mut outcomes = Vec::new();
            while let Ok(event) = receiver.try_recv() {
                match event {
                    AgentEvent::ToolSuccessful { output, .. } => outcomes.push(Ok(output)),
                    AgentEvent::ToolFailure { error, .. } => outcomes.push(Err(error)),
                    _ => {}
                }
            }
            assert_eq!(outcomes, [expected.map(String::from).map_err(String::from)]);
            assert_eq!(
                metrics.snapshot().tool_errors,
                usize::from(expected.is_err())
            );
            let memory = agent.memory().read()?;
            let observation = memory
                .messages()
                .iter()
                .find(|message| message.role == Role::Tool);
            assert_eq!(
                observation.and_then(|message| message.content.as_text()),
                Some(expected.unwrap_or_else(|error| error))
            );
        }
        Ok(())
    }

    /// A macro-defined tool whose filter uses per-instance configuration.
    #[crate::tools::tool(name = "script", description = "Lookup", args = serde_json::Value, error_filter = self.redact)]
    struct SensitiveLookup {
        /// Inject a filter panic to exercise the fallback observation.
        fail_filter: bool,
    }

    impl SensitiveLookup {
        /// Simulate a private upstream failure after startup.
        fn execute_stream(
            &self,
            _: serde_json::Value,
            _: &ToolContext,
        ) -> Result<crate::ProgressStream, ToolError> {
            Ok(crate::ProgressStream::failed("private detail".into()))
        }

        /// Only the expected raw error can produce the public recovery hint.
        fn redact(&self, error: String) -> String {
            if self.fail_filter {
                panic!("simulated redactor failure");
            }
            if error == "private detail" {
                "Verify access before retrying".into()
            } else {
                "Unexpected failure".into()
            }
        }
    }

    /// Verify the terminal hook sees the same public text as the UI and model.
    struct CheckFailure {
        /// Only this explanation may leave the filter.
        expected: &'static str,
    }

    impl AgentHook for CheckFailure {
        fn on_tool_finish(&self, _: &str, _: &ToolCall, outcome: ToolOutcome<'_>) {
            assert_eq!(outcome, ToolOutcome::Failed(self.expected));
        }
    }

    /// A failing redactor must never fall back to the original observation.
    #[tokio::test]
    async fn filtered_stream_failure_reaches_hooks_ui_and_replay_without_private_details()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::{
            in_ram::InRAMStore,
            persistence::{Session, load_trajectory},
        };
        for (fail_filter, expected) in [
            (false, "Verify access before retrying"),
            (true, "Tool execution failed. Error details withheld."),
        ] {
            let call = ToolCall {
                index: 0,
                id: "lookup".into(),
                kind: ToolCallKind::Function,
                function: ToolCallFunction {
                    name: "script".into(),
                    arguments: "{}".into(),
                },
            };
            let client = ScriptedClient {
                responses: Mutex::new(VecDeque::from([
                    assistant_with_tool_calls(call),
                    plain_response("done"),
                ])),
            };
            let store = Arc::new(InRAMStore::new());
            let session = Session::create(store.clone()).await?;
            let id = session.id();
            let agent = Agent::builder(client, "model")
                .session(session)
                .streaming(false)
                .hook(CheckFailure { expected })
                .tool(SensitiveLookup { fail_filter })
                .build()?;
            let (sender, mut receiver) = mpsc::unbounded_channel();
            assert_eq!(agent.run_with_events("go", sender).await?, "done");
            let mut failures = Vec::new();
            while let Ok(event) = receiver.try_recv() {
                if let AgentEvent::ToolFailure { error, .. } = event {
                    failures.push(error);
                }
            }
            assert_eq!(failures, [expected]);
            assert_eq!(agent.memory().read()?.messages()[2].content, expected);
            agent.close().await?;
            let history = load_trajectory(store.as_ref(), id).await?;
            assert_eq!(history.restore_memory()?.messages()[2].content, expected);
        }
        Ok(())
    }

    /// Records every `ToolOutcome::Rejected` notification it receives.
    struct RecordingHook {
        rejections: Arc<Mutex<Vec<(String, String)>>>,
    }

    impl AgentHook for RecordingHook {
        fn on_tool_finish(
            &self,
            _session_id: &str,
            tool_call: &ToolCall,
            outcome: ToolOutcome<'_>,
        ) {
            let ToolOutcome::Rejected(error) = outcome else {
                panic!("expected rejection by a later hook");
            };
            self.rejections
                .lock()
                .unwrap()
                .push((tool_call.id.clone(), error.to_string()));
        }
    }

    /// Rejects every tool call it sees.
    struct RejectAllHook;

    #[crate::async_trait]
    impl AgentHook for RejectAllHook {
        async fn before_tool_call(
            &self,
            _session_id: &str,
            tool_call: &ToolCall,
            _ctx: &ToolContext,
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
    /// `ToolOutcome::Rejected` to every hook that approved it beforehand —
    /// the terminal-callback pairing guarantee that keeps hook side
    /// effects (quota slots, timing records) from leaking.
    #[test]
    fn earlier_hooks_receive_rejection_reason_once() {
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
            "hooks before the rejector must receive Rejected with the full error"
        );
    }

    /// Cancel after approval. The hook must receive one abort and the model
    /// history must still pair the confirmed intent with a tool result.
    #[tokio::test]
    async fn cancellation_after_approval_aborts_without_starting_the_tool()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        /// Signal cancellation just before the approval chain returns.
        struct Stop {
            /// Run cancellation observed before dispatch.
            signal: tokio::sync::watch::Sender<bool>,
            /// Detect missing or duplicate callbacks.
            aborts: Arc<AtomicUsize>,
        }
        #[crate::async_trait]
        impl AgentHook for Stop {
            async fn before_tool_call(
                &self,
                _: &str,
                _: &ToolCall,
                _: &ToolContext,
            ) -> Result<(), AgentError> {
                self.signal.send_replace(true);
                Ok(())
            }
            fn on_tool_finish(&self, _: &str, _: &ToolCall, outcome: ToolOutcome<'_>) {
                assert!(matches!(outcome, ToolOutcome::Aborted(_)));
                self.aborts.fetch_add(1, Ordering::SeqCst);
            }
        }
        let (signal, cancellation) = tokio::sync::watch::channel(false);
        let aborts = Arc::new(AtomicUsize::new(0));
        let started = Arc::new(AtomicBool::new(false));
        let mut tools = ToolRegistry::new();
        tools.register(Arc::new(super::super::test_support::RecordingTool(
            started.clone(),
        )));
        let metrics = Arc::new(crate::observability::RunMetrics::new());
        let client = super::super::test_support::ScriptedStreamClient::new([vec![Ok(
            super::super::test_support::tool_chunk(Some("tool_calls")),
        )]]);
        let agent = Agent::new(
            crate::EngineContext::builder(client, Default::default(), Arc::new(tools), "test")
                .hook(Stop {
                    signal,
                    aborts: aborts.clone(),
                })
                .cancellation(cancellation)
                .metrics(metrics.clone())
                .build()?,
        );
        assert!(matches!(
            agent.run("stop").await,
            Err(AgentError::Cancelled)
        ));
        assert!(!started.load(Ordering::SeqCst));
        assert_eq!(aborts.load(Ordering::SeqCst), 1);
        let snapshot = metrics.snapshot();
        assert_eq!(
            (
                snapshot.tool_requests,
                snapshot.tool_calls,
                snapshot.tool_errors
            ),
            (1, 0, 0)
        );
        assert_eq!(agent.memory().read()?.messages()[2].role, Role::Tool);
        Ok(())
    }

    /// Give four calls two slots. Hold both slots until cancellation to prove
    /// that queued calls cannot enter the tool or consume execution metrics.
    #[tokio::test]
    async fn cancellation_drains_running_tools_and_aborts_the_queue()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::sync::Barrier;

        /// Each invocation remains active until the controller joins the barrier.
        struct GatedTool {
            /// Count actual dispatches, including any unexpected oversubscription.
            starts: Arc<AtomicUsize>,
            /// Wait for the controller to observe both started tools.
            entered: Arc<Barrier>,
            /// Release both tools only after cancellation.
            release: Arc<Barrier>,
        }

        impl crate::Tool for GatedTool {
            fn name(&self) -> &str {
                "gated"
            }
            fn description(&self) -> &str {
                "Wait for the test controller"
            }
            fn parameter_schema(&self) -> serde_json::Value {
                serde_json::json!({"type":"object"})
            }
            fn execute_stream(
                &self,
                _: &str,
                _: &ToolContext,
            ) -> Result<crate::ProgressStream, ToolError> {
                if self.starts.fetch_add(1, Ordering::SeqCst) >= 2 {
                    return Err(ToolError::Execution("extra tool dispatched".into()));
                }
                let entered = self.entered.clone();
                let release = self.release.clone();
                Ok(crate::ProgressStream::new(Box::pin(
                    futures_util::stream::once(async move {
                        entered.wait().await;
                        release.wait().await;
                        Progress::Done("finished".into())
                    }),
                )))
            }
        }

        let starts = Arc::new(AtomicUsize::new(0));
        let entered = Arc::new(Barrier::new(3));
        let release = Arc::new(Barrier::new(3));
        let mut batch = plain_response("");
        batch.choices[0].finish_reason = Some(FinishReason::ToolCalls);
        batch.choices[0].message.tool_calls = Some(
            (0..4)
                .map(|index| ToolCall {
                    index,
                    id: index.to_string(),
                    kind: ToolCallKind::Function,
                    function: ToolCallFunction {
                        name: "gated".into(),
                        arguments: "{}".into(),
                    },
                })
                .collect(),
        );
        let client = ScriptedClient {
            responses: Mutex::new(VecDeque::from([batch])),
        };
        let metrics = Arc::new(crate::observability::RunMetrics::new());
        let agent = Agent::builder(client, "test")
            .streaming(false)
            .metrics(metrics.clone())
            .execution_policy(crate::ExecutionPolicy {
                max_parallel_tools: std::num::NonZeroUsize::new(2),
                ..Default::default()
            })
            .tool(GatedTool {
                starts: starts.clone(),
                entered: entered.clone(),
                release: release.clone(),
            })
            .build()?;
        let control = agent.commands();
        let (result, cancelled) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(agent.run("go"), async {
                entered.wait().await;
                let cancelled = control.send(crate::UserCommand::CancelGeneration);
                release.wait().await;
                cancelled
            })
        })
        .await?;
        cancelled?;
        assert!(matches!(result, Err(AgentError::Cancelled)));
        assert_eq!(starts.load(Ordering::SeqCst), 2);
        assert_eq!(metrics.snapshot().tool_calls, 2);
        let memory = agent.memory().read()?;
        crate::memory::validate_pairs(memory.messages())?;
        let observations: Vec<_> = memory
            .messages()
            .iter()
            .filter(|m| m.role == Role::Tool)
            .filter_map(|m| m.content.as_text())
            .collect();
        assert_eq!(
            observations,
            [
                "finished",
                "finished",
                "Cancelled before dispatch",
                "Cancelled before dispatch"
            ]
        );
        Ok(())
    }

    /// A zero duration is a valid started attempt, distinct from never running.
    #[test]
    fn zero_duration_failure_is_charged_and_aborted_attempt_is_not() {
        let ran = ToolAttempt::Ran {
            result: Err("failed".into()),
            elapsed: Duration::ZERO,
            child: None,
        };
        assert!(matches!(ran.outcome(), ToolOutcome::Failed("failed")));
        assert_eq!(ran.into_record().1.elapsed, Some(Duration::ZERO));
        let skipped = ToolAttempt::Aborted("skipped".into());
        assert!(matches!(skipped.outcome(), ToolOutcome::Aborted("skipped")));
        assert_eq!(skipped.into_record().1.elapsed, None);
    }

    #[tokio::test(start_paused = true)]
    async fn parallel_results_follow_completion_but_memory_keeps_request_order()
    -> Result<(), Box<dyn std::error::Error>> {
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
            /// Keep ordinary startup errors intact and redact this fixture's panic.
            fn filter_error(&self, error: String) -> String {
                if error.contains("batch panic") {
                    "Batch interrupted".into()
                } else {
                    error
                }
            }
            fn name(&self) -> &str {
                "batch"
            }
            fn description(&self) -> &str {
                "batch"
            }
            fn parameter_schema(&self) -> serde_json::Value {
                serde_json::json!({})
            }
            fn execute_stream(
                &self,
                args: &str,
                ctx: &ToolContext,
            ) -> Result<ProgressStream, ToolError> {
                let arguments: serde_json::Value = serde_json::from_str(args).unwrap();
                match arguments["case"].as_str().unwrap() {
                    "slow" => {
                        let gate = self.0.clone();
                        // Move a clone into a separate task to exercise explicit propagation.
                        let context = ctx.clone();
                        Ok(ProgressStream::new(Box::pin(futures_util::stream::once(
                            async move {
                                gate.notified().await;
                                let worker = tokio::spawn(async move {
                                    context
                                        .request_intervention(
                                            "execution".into(),
                                            String::new(),
                                            vec![],
                                            Duration::ZERO,
                                        )
                                        .await
                                });
                                assert!(matches!(
                                    worker.await,
                                    Ok(Err(
                                        crate::engine::intervention::InterventionError::Timeout
                                    ))
                                ));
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
        #[crate::async_trait]
        impl AgentHook for Reject {
            fn on_tool_finish(&self, _: &str, call: &ToolCall, outcome: ToolOutcome<'_>) {
                // This hook rejects "reject" itself, so it must receive no callback for it.
                match call.id.as_str() {
                    "missing" => assert!(matches!(outcome, ToolOutcome::Aborted(_))),
                    "fail" | "panic" => assert!(matches!(outcome, ToolOutcome::Failed(_))),
                    "fast" | "slow" => assert!(matches!(outcome, ToolOutcome::Success(_))),
                    _ => panic!("unexpected terminal callback"),
                }
            }

            async fn before_tool_call(
                &self,
                s: &str,
                tc: &ToolCall,
                ctx: &ToolContext,
            ) -> Result<(), AgentError> {
                // An optional prompt times out before the slow tool starts.
                if tc.id == "slow" {
                    assert!(
                        ctx.request_intervention(
                            "approval".into(),
                            String::new(),
                            vec![],
                            Duration::ZERO
                        )
                        .await
                        .is_err()
                    );
                }
                if tc.id == "reject" {
                    let decision = ctx
                        .request_intervention(
                            "policy".into(),
                            "sensitive".into(),
                            vec!["Yes".into()],
                            Duration::from_millis(1),
                        )
                        .await;
                    assert!(decision.is_err());
                    RejectAllHook.before_tool_call(s, tc, ctx).await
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
            .execution_policy(crate::ExecutionPolicy {
                max_parallel_tools: std::num::NonZeroUsize::new(2),
                ..Default::default()
            })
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
        let mut slow_prompts = Vec::new();
        while let Ok(event) = rx.try_recv() {
            match event {
                AgentEvent::InterventionRequired(request) if request.title != "policy" => {
                    slow_prompts.push(request.request_id);
                }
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
        let memory = agent.memory().read().unwrap();
        let results = &memory.messages()[2..8];
        assert_eq!(
            results
                .iter()
                .map(|message| message.tool_call_id.as_deref().unwrap())
                .collect::<Vec<_>>(),
            ["slow", "panic", "fast", "reject", "fail", "missing"]
        );
        assert_eq!(results[1].content, "Batch interrupted");
        assert_eq!(results[4].content, "tool execution error: expected");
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
            (6, 4, 1, 2)
        );
        assert_eq!(live.tool_elapsed, Duration::from_millis(80));
        assert_eq!(live.interventions, 3);
        // Only the slow call owns these two prompts, in approval then execution order.
        assert_eq!(slow_prompts.len(), 2);
        let slow_history = history.events().find_map(|(_, event)| match &event.kind {
            EventKind::ToolResult {
                message, execution, ..
            } if message.body.tool_call_id.as_deref() == Some("slow") => Some(
                execution
                    .interventions
                    .iter()
                    .map(|record| record.request_id.clone())
                    .collect::<Vec<_>>(),
            ),
            _ => None,
        });
        assert_eq!(slow_history, Some(slow_prompts));
        assert!(history.events().any(|(_, event)| matches!(&event.kind,
            EventKind::ToolResult {status:ToolStatus::Rejected,execution:report,..}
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
        // Verify the next provider input after reopening, including failed
        // calls. A duplicated result would shift the final user message.
        let reopened = Session::open(store.clone(), id.clone()).await?;
        let provider = super::super::test_support::client();
        let requests = provider.requests.clone();
        let resumed = Agent::builder(provider, "model")
            .session(reopened)
            .build()?;
        resumed.run("continue").await?;
        resumed.close().await?;
        {
            let requests = requests.lock().map_err(|_| "request log poisoned")?;
            let [input] = requests.as_slice() else {
                return Err("expected one request".into());
            };
            let (last, previous) = input.split_last().ok_or("missing user message")?;
            assert_eq!(previous, memory.messages());
            assert_eq!(last, &Message::new(Role::User, "continue"));
        }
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
        Ok(())
    }
}
