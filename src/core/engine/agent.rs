//! Drive the ReAct loop and sequence hooks, model steps and terminal delivery.
//! The run owns mutable access until its final event is confirmed. A dropped
//! persistent run requires recovery before the session can accept new work.

mod dispatch;
mod handle;
mod protocol;
mod session;
mod stream;
mod tools;

#[cfg(test)]
mod delivery_tests;
#[cfg(test)]
mod replay_tests;
#[cfg(test)]
mod test_support;

use super::event_sender::EventSender;
#[cfg(test)]
use crate::Role;
use crate::engine::{AgentBuilder, EngineContext};
use crate::events::{EventKind, MessageId, RunId, SessionId};
use crate::memory::SharedMemory;
use crate::provider::{CompletionRequest, LLMClient, Message};
pub(in crate::core) use dispatch::valid_recorded_completion;
use dispatch::{AcceptedCompletion, CompletionAction};
pub use protocol::{
    AgentError, AgentEvent, CallOrigin, InterventionOption, InterventionRequest,
    InterventionResponse, RunOutcome, ToolOutcome,
};
use tokio::sync::mpsc;

/// Owns a validated engine context and serializes runs on that context.
pub struct Agent<C: LLMClient> {
    /// Model, memory, tools and event delivery for the active session.
    ctx: EngineContext<C>,
    /// A single owner sequences context changes, including non-persistent runs.
    commands: super::AgentHandle,
}

impl<C: LLMClient> Agent<C> {
    /// Create a new [`Agent`] from a fully-configured [`EngineContext`].
    ///
    /// This is the **advanced** entry point.  Most users should prefer
    /// [`Agent::builder`] which provides a fluent API with sensible defaults.
    pub fn new(ctx: EngineContext<C>) -> Self {
        Self {
            commands: super::AgentHandle::new(
                ctx.memory.clone(),
                ctx.pending_hints.clone(),
                ctx.router.clone(),
            ),
            ctx,
        }
    }

    /// Create an [`AgentBuilder`] with the two **required** dependencies.
    ///
    /// All other settings have sensible defaults:
    ///
    /// | Field | Default |
    /// |-------|---------|
    /// | `memory` | Auto-created empty [`Memory`](crate::memory::Memory) |
    /// | `tools` | Empty registry |
    /// | `hooks` | Empty |
    /// | `system_prompt` | `None` |
    /// | `max_steps` | `50` |
    /// | `max_retries` | `3` |
    /// | `streaming` | `true` |
    /// | Compaction | Off — register compaction hooks explicitly |
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use agent_oxide::prelude::*;
    /// # async fn demo(client: DeepSeekClient) -> Result<(), Box<dyn std::error::Error>> {
    /// let agent = Agent::builder(client, "deepseek-chat")
    ///     .system_prompt("You are a helpful assistant.")
    ///     .build()?;
    /// let answer = agent.run("What is 2+2?").await?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn builder(llm: C, model: impl Into<String>) -> AgentBuilder<C> {
        AgentBuilder::new(llm, model.into())
    }

    /// Run the agent with plain text or ordered [`crate::MessageContent`] blocks.
    ///
    /// Executes the ReAct loop: sends the input to the LLM, collects any
    /// tool calls, executes them, and repeats until the model produces a
    /// final text response (no more tool calls).
    ///
    /// This is the simplest entry point.  Use [`run_with_events`](Self::run_with_events)
    /// if you need real-time streaming events (e.g. for a TUI).
    ///
    /// Returns the complete final text from choice zero. Consecutive
    /// length-limited segments are joined until a tool call starts a new
    /// answer. Each provider response remains a separate memory entry.
    pub async fn run(
        &self,
        user_input: impl Into<crate::MessageContent>,
    ) -> Result<String, AgentError> {
        self.run_inner(user_input.into(), EventSender::default())
            .await
    }

    /// Run the same ReAct loop as [`run`](Self::run), forwarding events to `tx`.
    ///
    /// Streaming tokens are previews.  A later chunk can still invalidate
    /// the response, so use [`AgentEvent::RunCompleted`] for the final answer.
    /// On success or failure, [`AgentEvent::Done`] follows all finish hooks.
    ///
    /// # Cancellation
    ///
    /// Dropping the receiver stops delivery but leaves the run in progress.
    /// If the caller drops the run future (e.g. in `tokio::select!`), the
    /// engine cannot finish its hooks or send the remaining terminal events.
    pub async fn run_with_events(
        &self,
        user_input: impl Into<crate::MessageContent>,
        tx: mpsc::UnboundedSender<AgentEvent>,
    ) -> Result<String, AgentError> {
        self.run_inner(user_input.into(), EventSender::new(Some(tx)))
            .await
    }

    /// Finalize only after the loop has returned and dropped all lock guards.
    async fn run_inner(
        &self,
        user_input: crate::MessageContent,
        events: EventSender,
    ) -> Result<String, AgentError> {
        let Some(_active) = self.commands.begin(self.session_id()) else {
            let error = AgentError::Session(crate::persistence::StoreError::Busy(
                self.session_id().clone(),
            ));
            events.finish(Err(&error));
            return Err(error);
        };
        self.run_reserved(user_input, events).await
    }

    /// Execute one turn while the direct caller or managed driver holds the run guard.
    async fn run_reserved(
        &self,
        user_input: crate::MessageContent,
        events: EventSender,
    ) -> Result<String, AgentError> {
        let events = events.for_run(self.ctx.policy.max_preview_events);
        let run_id = RunId::fresh();
        if let Some(session) = &self.ctx.session
            && let Err(error) = session.enter()
        {
            let error = AgentError::from(error);
            events.finish(Err(&error));
            return Err(error);
        }
        let result = match self.begin_run(run_id, user_input, &events).await {
            Err(err) => Err(err),
            Ok(()) => self.run_loop(run_id, &events).await,
        };
        let confirmed = self.finish_run(run_id, result, &events).await;
        if let Some(session) = &self.ctx.session
            && !matches!(confirmed, Err(AgentError::Record(_)))
        {
            session.leave();
        }
        confirmed
    }

    /// Obtain a cloneable input handle before moving the agent into a task.
    /// The handle accepts commands during run and run_with_events.
    pub fn commands(&self) -> super::AgentHandle {
        self.commands.clone()
    }

    /// Listen for either a user command or a legacy application stop signal.
    /// Closing a legacy channel without requesting cancellation leaves commands active.
    async fn cancelled(&self) {
        if let Some(mut legacy) = self.ctx.cancellation.clone() {
            tokio::select! {
                () = self.commands.cancelled() => {},
                Ok(_) = legacy.wait_for(|flag| *flag) => {},
            }
        } else {
            self.commands.cancelled().await;
        }
    }

    /// Test the application stop flag without holding its watch guard across I/O.
    fn stopping(&self) -> bool {
        self.commands.stopping()
            || self
                .ctx
                .cancellation
                .as_ref()
                .is_some_and(|signal| *signal.borrow())
    }

    /// Borrow the stable session identity used for all lifecycle callbacks.
    pub fn session_id(&self) -> &SessionId {
        &self.ctx.session_id
    }

    /// Whether model responses are consumed as a stream.
    pub fn streaming(&self) -> bool {
        self.ctx.streaming
    }

    /// Provider model selected for this agent.
    pub fn model(&self) -> &str {
        &self.ctx.model
    }

    /// Effective execution limits, including builder defaults.
    pub fn execution_policy(&self) -> crate::ExecutionPolicy {
        self.ctx.policy
    }

    /// Maximum number of model steps in a single run.
    pub fn max_steps(&self) -> usize {
        self.ctx.max_steps
    }

    /// Read the active context without taking ownership of its writer.
    pub fn memory(&self) -> &SharedMemory {
        &self.ctx.memory
    }

    /// Record hook work independently from the model step it prepared.
    async fn publish_auxiliary(
        &self,
        run: RunId,
        samples: Vec<crate::events::AuxiliaryCall>,
    ) -> Result<(), AgentError> {
        if self.ctx.delivery.enabled() {
            for sample in samples {
                self.ctx
                    .delivery
                    .publish(self.session_id(), run, EventKind::Auxiliary(sample))
                    .await?;
            }
        }
        Ok(())
    }

    /// Begin a run: notify hooks, emit RunStarted, push user message.
    async fn begin_run(
        &self,
        run_id: RunId,
        user_input: crate::MessageContent,
        events: &EventSender,
    ) -> Result<(), AgentError> {
        let preview = user_input.text_preview();
        // Buffer start-hook measurements until RunStarted has been confirmed.
        let mut initial_calls = Vec::new();
        for registration in &self.ctx.hooks {
            let mut context = registration.context(&self.ctx.llm);
            registration
                .hook
                .on_run_start(
                    self.session_id().as_str(),
                    &preview,
                    &self.ctx.memory,
                    &mut context,
                )
                .await;
            initial_calls.extend(context.calls);
        }
        // Pair start and finish hooks even when initial confirmation fails.
        if self.ctx.delivery.enabled() {
            self.ctx
                .delivery
                .publish(self.session_id(), run_id, EventKind::RunStarted)
                .await?;
            self.publish_auxiliary(run_id, initial_calls).await?;
        }
        events.send(|| AgentEvent::RunStarted {
            session_id: self.session_id().as_str().into(),
            run_id,
            user_input: preview.into_owned(),
        });
        self.ctx
            .manager()
            .append_input(run_id, Message::user(user_input), false)
            .await?;
        Ok(())
    }

    /// Run step-level hooks (on_step_start + before_llm_call) and return the
    /// context vector for the LLM call.
    async fn prepare_llm_call(
        &self,
        run_id: RunId,
        steps: usize,
    ) -> Result<Vec<Message>, AgentError> {
        for registration in &self.ctx.hooks {
            registration
                .hook
                .on_step_start(self.session_id().as_str(), steps, self.ctx.max_steps);
        }
        let prepared = self.run_edit_hooks(run_id, None).await?;
        // Async hooks may have taken time. Accept text up to this request boundary
        // without rerunning hooks or sending a stale working copy.
        if self.ctx.manager().drain_pending_hints(run_id).await? {
            return self.ctx.manager().request_messages();
        }
        match prepared {
            Some(memory) => Ok(memory.into_messages()),
            None => self.ctx.manager().request_messages(),
        }
    }

    /// Run pre-request hooks or, given a committed reply, post-response hooks.
    /// Only this run can write. Reuse one detached copy until a patch invalidates it.
    /// Return the still-current copy if available, avoiding a second request clone.
    async fn run_edit_hooks(
        &self,
        run_id: RunId,
        reply: Option<&Message>,
    ) -> Result<Option<crate::Memory>, AgentError> {
        let mut working = None;
        for registration in &self.ctx.hooks {
            // Copy on demand, never carrying a synchronous guard into hook code.
            let memory = match working.take() {
                Some(current) => current,
                None => self.memory().read()?,
            };
            let session = self.session_id().as_str();
            let mut context = registration.context(&self.ctx.llm);
            let proposal = match reply {
                Some(response) => {
                    registration
                        .hook
                        .after_llm_call(session, response, &memory, &mut context)
                }
                None => registration
                    .hook
                    .before_llm_call(session, &memory, &mut context),
            };
            // Cancellation can interrupt a proposal but never a submitted commit.
            let edit = tokio::select! {
                biased;
                () = self.cancelled() => return Err(AgentError::Cancelled),
                result = proposal => result,
            };
            self.publish_auxiliary(run_id, context.calls).await?;
            if let Some(patch) = edit? {
                drop(memory);
                self.ctx.manager().apply_patch(run_id, patch).await?;
            } else {
                working = Some(memory);
            }
        }
        Ok(working)
    }

    /// Await finish hooks before confirming the terminal fact and reporting to UI.
    /// A failed commit forbids further writes. Dropping this future may skip Done.
    async fn finish_run(
        &self,
        run_id: RunId,
        mut result: Result<String, AgentError>,
        events: &EventSender,
    ) -> Result<String, AgentError> {
        self.notify_finish_hooks(run_id, &mut result).await;
        let confirmed = self.confirm_run_result(run_id, result).await;
        events.finish(confirmed.as_deref());
        confirmed
    }

    /// Give every hook the original outcome. A recording failure replaces the
    /// caller's result and stops further writes, but remaining hooks still run.
    async fn notify_finish_hooks(&self, run_id: RunId, result: &mut Result<String, AgentError>) {
        if self.ctx.hooks.is_empty() {
            return;
        }
        let outcome = RunOutcome::from_result(result);
        for registration in &self.ctx.hooks {
            let mut context = registration.context(&self.ctx.llm);
            registration
                .hook
                .on_run_finish(
                    self.session_id().as_str(),
                    &outcome,
                    &self.ctx.memory,
                    &mut context,
                )
                .await;
            if !matches!(result, Err(AgentError::Record(_)))
                && let Err(error) = self.publish_auxiliary(run_id, context.calls).await
            {
                *result = Err(error);
            }
        }
    }

    /// Publish the terminal event unless a prior commit failed. If confirmation
    /// fails, propagate that error so the session cannot be reused.
    async fn confirm_run_result(
        &self,
        run_id: RunId,
        result: Result<String, AgentError>,
    ) -> Result<String, AgentError> {
        if !self.ctx.delivery.enabled() || matches!(result, Err(AgentError::Record(_))) {
            return result;
        }
        let event = match &result {
            Err(AgentError::Cancelled) => EventKind::RunCancelled,
            _ => EventKind::RunFinished {
                succeeded: result.is_ok(),
            },
        };
        self.ctx
            .delivery
            .publish(self.session_id(), run_id, event)
            .await?;
        result
    }

    /// Drive the ReAct loop shared by streaming and non-streaming runs.
    ///
    /// # High-level flow
    ///
    /// ```text
    /// begin_run
    ///     │
    ///     ▼
    /// ┌─► drain_pending_hints
    /// │   prepare_llm_call       ← run hooks, then build request messages
    /// │       │
    /// │       ├─ streaming ─────► stream_completion   ──┐
    /// │       └─ non-streaming ─► generate_completion ─┤
    /// │                                                │
    /// │   handle_completion ◄── message, reason, usage ┘
    /// │       │
    /// ├───────┤ ToolCalls → execute the validated batch
    /// └───────┤ Length    → keep partial text for continuation
    ///         └ Stop      → return the final answer
    ///                           │
    ///                           ▼
    ///                       finish_run (also called on error)
    /// ```
    ///
    /// # Step budget
    ///
    /// Each logical LLM call consumes one step.  Provider retries, individual
    /// tools and a subagent's own steps do not advance the parent's counter.
    /// The last allowed step may still return a final answer.  If it calls
    /// tools, their results are committed before the loop reports
    /// [`AgentError::MaxStepsReached`].  A zero budget skips the first call.
    async fn run_loop(&self, run_id: RunId, events: &EventSender) -> Result<String, AgentError> {
        // Only consecutive length-limited segments belong to the final reply.
        // Keep the original messages separate for replay and provider context.
        let mut partial_answer = String::new();
        for step in (1..=self.ctx.max_steps).filter_map(std::num::NonZeroUsize::new) {
            if self.stopping() {
                return Err(AgentError::Cancelled);
            }
            if self.ctx.delivery.enabled() {
                self.ctx
                    .delivery
                    .publish(self.session_id(), run_id, EventKind::StepStarted(step))
                    .await?;
            }
            self.ctx.manager().drain_pending_hints(run_id).await?;
            let messages = self.prepare_llm_call(run_id, step.get()).await?;
            let mut request =
                CompletionRequest::new(&self.ctx.model, messages).with_stream(self.ctx.streaming);
            request.reasoning_effort = self.ctx.policy.reasoning_effort;
            if !self.ctx.tools.is_empty() {
                request = request.with_tools(self.ctx.tools.to_tool_defs());
            }
            let AcceptedCompletion {
                message,
                usage,
                action,
                elapsed,
            } = self
                .dispatch_model(run_id, step.get(), request, events)
                .await?;
            let request_id = self
                .ctx
                .manager()
                .accept_completion(
                    run_id,
                    step.get(),
                    &message,
                    action.reason(),
                    usage,
                    elapsed,
                )
                .await?;
            if let Some(answer) = self
                .handle_completion(
                    run_id,
                    request_id,
                    message,
                    action,
                    events,
                    &mut partial_answer,
                )
                .await?
            {
                return Ok(answer);
            }
        }
        if self.stopping() {
            return Err(AgentError::Cancelled);
        }
        Err(AgentError::MaxStepsReached(self.ctx.max_steps))
    }

    /// Notify hooks after confirmation, then edit ordinary replies or execute pending tools.
    async fn handle_completion(
        &self,
        run_id: RunId,
        request_id: Option<MessageId>,
        msg: Message,
        action: CompletionAction,
        events: &EventSender,
        partial_answer: &mut String,
    ) -> Result<Option<String>, AgentError> {
        for registration in &self.ctx.hooks {
            registration
                .hook
                .on_llm_end(self.session_id().as_str(), &msg);
        }

        if !matches!(action, CompletionAction::ExecuteTools) {
            self.run_edit_hooks(run_id, Some(&msg)).await?;
        }

        // Streaming already emitted previews while accumulating deltas.
        if !self.ctx.streaming {
            events.completion(&msg);
        }
        match action {
            CompletionAction::ExecuteTools => {
                // A tool exchange ends the preceding narration.
                partial_answer.clear();
                self.execute_tool_calls(run_id, request_id, &msg, events)
                    .await?
            }
            CompletionAction::ContinueGeneration => {
                partial_answer.push_str(&msg.content.text_preview())
            }
            CompletionAction::FinalAnswer if partial_answer.is_empty() => {
                return Ok(Some(msg.content.into_preview()));
            }
            CompletionAction::FinalAnswer => {
                partial_answer.push_str(&msg.content.text_preview());
                return Ok(Some(std::mem::take(partial_answer)));
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{
        RecordingTool, ScriptedClient, ScriptedStreamClient, delta, final_answer_chunks,
        plain_response, tool_chunk,
    };
    use super::*;
    use crate::engine::AgentHook;
    use crate::provider::ToolCall;
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    /// Records whether memory was write-locked while `on_run_finish`
    /// hooks were notified.
    ///
    /// Application hooks may take
    /// `memory.read()` in `on_run_finish` — if the engine still holds
    /// its write guard when calling `finish_run`, that read blocks the
    /// agent task forever (self-deadlock) and every save path behind
    /// the hook stalls.  `try_read` turns the deadlock into a
    /// deterministic test failure instead of a hung test.
    struct WriteLockFreeHook {
        write_locked: Arc<AtomicBool>,
    }

    #[crate::async_trait]
    impl AgentHook for WriteLockFreeHook {
        async fn on_run_finish(
            &self,
            _session_id: &str,
            _outcome: &RunOutcome,
            memory: &SharedMemory,
            _ctx: &mut crate::HookContext<'_>,
        ) {
            if memory.read().is_err() {
                self.write_locked.store(true, Ordering::SeqCst);
            }
        }
    }

    /// Regression: the final-answer branch must release its memory
    /// write guard before `finish_run` notifies hooks — 0.6.1 held it
    /// across the call, self-deadlocking any hook that reads memory
    /// (observability, persistence) and killing auto-save.
    #[tokio::test]
    async fn finish_run_releases_memory_lock() {
        for streaming in [false, true] {
            let locked = Arc::new(AtomicBool::new(false));
            let agent = Agent::builder(
                ScriptedStreamClient::new([vec![Ok(delta(
                    serde_json::json!({"content":"done"}),
                    Some("stop"),
                ))]]),
                "m",
            )
            .streaming(streaming)
            .hook(WriteLockFreeHook {
                write_locked: locked.clone(),
            })
            .build()
            .unwrap();
            assert_eq!(agent.run("hi").await.unwrap(), "done");
            assert!(!locked.load(Ordering::SeqCst), "streaming={streaming}");
        }
    }

    struct OrderedHook {
        first: bool,
        log: Arc<Mutex<Vec<&'static str>>>,
    }

    #[crate::async_trait]
    impl AgentHook for OrderedHook {
        async fn on_run_start(
            &self,
            _: &str,
            _: &str,
            memory: &SharedMemory,
            _ctx: &mut crate::HookContext<'_>,
        ) {
            if self.first {
                tokio::task::yield_now().await;
                memory
                    .write()
                    .unwrap()
                    .push(Message::new(Role::System, "seed"));
            }
            assert_eq!(memory.read().unwrap().messages().len(), 1);
            self.log
                .lock()
                .unwrap()
                .push(if self.first { "a-start" } else { "b-start" });
        }

        async fn before_llm_call(
            &self,
            _: &str,
            memory: &crate::Memory,
            _ctx: &mut crate::HookContext<'_>,
        ) -> Result<Option<crate::memory::ContextPatch>, AgentError> {
            assert_eq!(memory.messages().len(), 2);
            if self.first {
                tokio::task::yield_now().await;
            }
            self.log
                .lock()
                .unwrap()
                .push(if self.first { "a-llm" } else { "b-llm" });
            Ok(None)
        }

        async fn on_run_finish(
            &self,
            _: &str,
            outcome: &RunOutcome,
            memory: &SharedMemory,
            _ctx: &mut crate::HookContext<'_>,
        ) {
            assert!(memory.read().is_ok());
            if self.first {
                tokio::task::yield_now().await;
            }
            self.log.lock().unwrap().push(match (self.first, outcome) {
                (true, RunOutcome::Success { .. }) => "a-ok",
                (false, RunOutcome::Success { .. }) => "b-ok",
                (true, RunOutcome::Error { .. }) => "a-error",
                (false, RunOutcome::Error { .. }) => "b-error",
                _ => panic!("unexpected cancellation"),
            });
        }
    }

    /// Pause the finish hook so the UI queue can be inspected deterministically.
    #[tokio::test]
    async fn result_and_done_wait_for_finish_hooks() {
        /// Signal entry and wait for the test to release the hook.
        struct FinishGate {
            /// Notified when the hook starts.
            entered: Arc<tokio::sync::Notify>,
            /// Notified after checking the event queue.
            release: Arc<tokio::sync::Notify>,
        }
        #[async_trait::async_trait]
        impl AgentHook for FinishGate {
            async fn on_run_finish(
                &self,
                _session: &str,
                _outcome: &RunOutcome,
                _memory: &SharedMemory,
                _ctx: &mut crate::HookContext<'_>,
            ) {
                self.entered.notify_one();
                self.release.notified().await;
            }
        }
        // Exercise both outcomes without relying on wall-clock delays.
        for fail in [false, true] {
            let entered = Arc::new(tokio::sync::Notify::new());
            let release = Arc::new(tokio::sync::Notify::new());
            let agent = Agent::builder(
                ScriptedStreamClient::new([final_answer_chunks("ok")]),
                "model",
            )
            .max_steps(if fail { 0 } else { 1 })
            .hook(FinishGate {
                entered: entered.clone(),
                release: release.clone(),
            })
            .build()
            .unwrap();
            // The run owns the only sender, so closure proves Done was last.
            let (sender, mut receiver) = mpsc::unbounded_channel();
            let task = tokio::spawn(async move { agent.run_with_events("input", sender).await });
            entered.notified().await;
            let mut outcomes = Vec::new();
            while let Ok(event) = receiver.try_recv() {
                match event {
                    AgentEvent::RunCompleted { .. } => outcomes.push(false),
                    AgentEvent::RunFailed { .. } => outcomes.push(true),
                    AgentEvent::Done => panic!("early Done"),
                    _ => {}
                }
            }
            assert!(outcomes.is_empty());
            release.notify_one();
            assert_eq!(task.await.unwrap().is_err(), fail);
            assert!(matches!(
                (fail, receiver.recv().await),
                (true, Some(AgentEvent::RunFailed { .. }))
                    | (false, Some(AgentEvent::RunCompleted { .. }))
            ));
            assert!(matches!(receiver.recv().await, Some(AgentEvent::Done)));
            assert!(receiver.recv().await.is_none());
        }
    }

    async fn check_order<C: LLMClient + 'static>(client: C, streaming: bool, fail: bool) {
        let log = Arc::new(Mutex::new(Vec::new()));
        let hook = |first| OrderedHook {
            first,
            log: log.clone(),
        };
        let agent = Agent::builder(client, "test")
            .streaming(streaming)
            .max_steps(if fail { 0 } else { 1 })
            .hook(hook(true))
            .hook(hook(false))
            .build()
            .unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel();
        let task = tokio::spawn(async move { agent.run_with_events("test", tx).await });
        let mut events = Vec::new();
        while let Some(event) = rx.recv().await {
            match event {
                AgentEvent::RunStarted { .. } => events.push("start"),
                AgentEvent::RunCompleted { .. } => events.push("ok"),
                AgentEvent::RunFailed { .. } => events.push("error"),
                AgentEvent::Done => {
                    assert!(matches!(
                        log.lock().unwrap().last(),
                        Some(&"b-ok" | &"b-error")
                    ));
                    events.push("done");
                }
                _ => {}
            }
        }
        assert_eq!(task.await.unwrap().is_err(), fail);
        assert_eq!(events, ["start", if fail { "error" } else { "ok" }, "done"]);
        let expected = if fail {
            vec!["a-start", "b-start", "a-error", "b-error"]
        } else {
            vec!["a-start", "b-start", "a-llm", "b-llm", "a-ok", "b-ok"]
        };
        assert_eq!(*log.lock().unwrap(), expected);
    }

    #[tokio::test]
    async fn ordered_hooks_current_thread() {
        for fail in [false, true] {
            check_order(
                ScriptedClient {
                    responses: Mutex::new(VecDeque::from([plain_response("done")])),
                },
                false,
                fail,
            )
            .await;
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ordered_hooks_streaming_multi_thread() {
        for fail in [false, true] {
            check_order(
                ScriptedStreamClient::new([final_answer_chunks("done")]),
                true,
                fail,
            )
            .await;
        }
    }

    #[test]
    fn builder_defaults_and_overrides_match() {
        let client = || ScriptedStreamClient::new([]);
        let ctx = || EngineContext::builder(client(), Default::default(), Default::default(), "m");
        let settings =
            |c: &EngineContext<ScriptedStreamClient>| (c.max_steps, c.max_retries, c.streaming);
        let kit = crate::agent_kit::BuildConfig::default();
        let defaults = (kit.max_steps, kit.max_retries, kit.streaming);
        assert_eq!(defaults, (50, 3, true));
        assert_eq!(settings(&ctx().build().unwrap()), defaults);
        assert_eq!(
            settings(&Agent::builder(client(), "m").build().unwrap().ctx),
            defaults
        );
        let custom = (4, 0, false);
        let assembled = crate::agent_kit::AgentAssembler::new(client(), "m")
            .config(kit.max_steps(4).max_retries(0).streaming(false))
            .build()
            .unwrap();
        assert_eq!(settings(&assembled.ctx), custom);
        assert_eq!(
            settings(
                &ctx()
                    .max_steps(4)
                    .max_retries(0)
                    .streaming(false)
                    .build()
                    .unwrap()
            ),
            custom
        );
        assert_eq!(
            settings(
                &Agent::builder(client(), "m")
                    .max_steps(4)
                    .max_retries(0)
                    .streaming(false)
                    .build()
                    .unwrap()
                    .ctx
            ),
            custom
        );
    }

    #[tokio::test]
    async fn hints_follow_all_tool_results_and_step_limit_is_inclusive() {
        struct Hints(crate::AgentHandle);
        impl AgentHook for Hints {
            fn on_tool_finish(&self, _: &str, _: &ToolCall, outcome: ToolOutcome<'_>) {
                assert!(matches!(outcome, ToolOutcome::Success(_)));
                for text in ["first", "second"] {
                    assert!(self.0.send(crate::UserCommand::Run(text.into())).is_ok());
                }
            }
        }
        let mut reference = None;
        for streaming in [true, false] {
            for limit in 0..=2 {
                let client = ScriptedStreamClient::new([
                    vec![Ok(tool_chunk(Some("tool_calls")))],
                    vec![Ok(delta(
                        serde_json::json!({"content":"done"}),
                        Some("stop"),
                    ))],
                ]);
                let executed = Arc::new(AtomicBool::new(false));
                let store = Arc::new(crate::persistence::in_ram::InRAMStore::new());
                let session = crate::persistence::Session::create(store.clone())
                    .await
                    .unwrap();
                let id = session.id();
                let mut agent = Agent::builder(client, "m")
                    .session(session)
                    .streaming(streaming)
                    .max_steps(limit)
                    .tool(RecordingTool(executed.clone()))
                    .build()
                    .unwrap();
                agent
                    .ctx
                    .hooks
                    .push(crate::engine::HookRegistration::new(Hints(
                        agent.commands(),
                    )));
                let result = agent.run("hi").await;
                let restored = crate::persistence::restore_memory(store.as_ref(), id)
                    .await
                    .unwrap();
                let mem = agent.memory().read().unwrap();
                assert_eq!(restored.messages(), mem.messages());
                assert_eq!(executed.load(Ordering::SeqCst), limit > 0);
                assert_eq!(agent.ctx.llm.steps.lock().unwrap().len(), 2 - limit);
                if limit == 2 {
                    assert!(agent.ctx.pending_hints.snapshot().unwrap().is_empty());
                }
                agent.close().await.unwrap();
                if limit < 2 {
                    assert!(matches!(result,Err(AgentError::MaxStepsReached(n)) if n==limit));
                    assert_eq!(mem.len(), if limit == 0 { 1 } else { 3 });
                    continue;
                }
                assert_eq!(result.unwrap(), "done");
                assert_eq!(
                    mem.messages()
                        .iter()
                        .map(|m| m.content.text_preview())
                        .collect::<Vec<_>>(),
                    ["hi", "", "ok", "first", "second", "done"]
                );
                assert_eq!(mem.messages()[2].role, Role::Tool);

                if let Some(previous) = reference.as_ref() {
                    assert_eq!(previous, mem.messages());
                }
                reference = Some(mem.messages().to_vec());
            }
        }
    }
}
