//! Drive the ReAct loop and sequence hooks, model steps and terminal delivery.
//! The run owns mutable access until its final event is confirmed. A dropped
//! persistent run requires recovery before the session can accept new work.

mod dispatch;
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

use crate::engine::{AgentBuilder, EngineContext};
use crate::events::{EventKind, MessageId, RecordedMessage, RunId, SessionId, collect_auxiliary};
use crate::memory::SharedMemory;
use crate::provider::{CompletionRequest, LLMClient, Message, ReasoningEffort, Role, Usage};
use dispatch::{AcceptedResponse, CompletionAction};
pub use protocol::{
    AgentError, AgentEvent, CallOrigin, InterventionRequest, InterventionResponse, RunOutcome,
};
use tokio::sync::mpsc;

/// Owns a validated engine context and serializes runs on that context.
pub struct Agent<C: LLMClient> {
    /// Model, memory, tools and event delivery for the active session.
    ctx: EngineContext<C>,
    /// A single owner sequences context changes, including non-persistent runs.
    active: tokio::sync::Mutex<()>,
}

impl<C: LLMClient> Agent<C> {
    /// Create a new [`Agent`] from a fully-configured [`EngineContext`].
    ///
    /// This is the **advanced** entry point.  Most users should prefer
    /// [`Agent::builder`] which provides a fluent API with sensible defaults.
    pub fn new(ctx: EngineContext<C>) -> Self {
        Self {
            ctx,
            active: Default::default(),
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
    /// ```ignore
    /// let agent = Agent::builder(client, "deepseek-v4")
    ///     .system_prompt("You are a helpful assistant.")
    ///     .tool(calculator_tool)
    ///     .build()?;
    ///
    /// let answer = agent.run("2+2=?").await?;
    /// ```
    pub fn builder(llm: C, model: impl Into<String>) -> AgentBuilder<C> {
        AgentBuilder::new(llm, model.into())
    }

    /// Run the agent with the given user input.
    ///
    /// Executes the ReAct loop: sends the input to the LLM, collects any
    /// tool calls, executes them, and repeats until the model produces a
    /// final text response (no more tool calls).
    ///
    /// This is the simplest entry point.  Use [`run_with_events`](Self::run_with_events)
    /// if you need real-time streaming events (e.g. for a TUI).
    ///
    /// Returns the final assistant text on success.
    pub async fn run(&self, user_input: &str) -> Result<String, AgentError> {
        self.run_inner(user_input, None).await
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
        user_input: &str,
        tx: mpsc::UnboundedSender<AgentEvent>,
    ) -> Result<String, AgentError> {
        self.run_inner(user_input, Some(tx)).await
    }

    /// Finalize only after the loop has returned and dropped all lock guards.
    async fn run_inner(
        &self,
        user_input: &str,
        tx: Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Result<String, AgentError> {
        let Ok(_active) = self.active.try_lock() else {
            let error = AgentError::Session(crate::persistence::StoreError::Busy(
                self.session_id().clone(),
            ));
            if let Some(tx) = tx {
                let _ = tx.send(AgentEvent::RunFailed {
                    error: error.to_string(),
                });
                let _ = tx.send(AgentEvent::Done);
            }
            return Err(error);
        };
        // Keep identity local to the invocation even if futures interleave.
        let run_id = RunId::fresh();
        if let Some(session) = &self.ctx.session
            && let Err(error) = session.enter()
        {
            if let Some(sender) = &tx {
                let _ = sender.send(AgentEvent::RunFailed {
                    error: error.to_string(),
                });
                let _ = sender.send(AgentEvent::Done);
            }
            return Err(error.into());
        }
        let result = match self.begin_run(run_id, user_input, &tx).await {
            Err(err) => Err(err),
            Ok(()) => self.run_loop(run_id, &tx).await,
        };
        let confirmed = self.finish_run(run_id, result, &tx).await;
        if let Some(session) = &self.ctx.session
            && !matches!(confirmed, Err(AgentError::Record(_)))
        {
            session.leave();
        }
        confirmed
    }

    /// Test the application stop flag without holding its watch guard across I/O.
    fn stopping(&self) -> bool {
        self.ctx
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

    /// Maximum number of model steps in a single run.
    pub fn max_steps(&self) -> usize {
        self.ctx.max_steps
    }

    /// Read the active context without taking ownership of its writer.
    pub fn memory(&self) -> &SharedMemory {
        &self.ctx.memory
    }

    /// Obtain the internal writer, reporting a poisoned publication slot.
    fn lock_memory(&self) -> Result<crate::memory::Publication<'_>, AgentError> {
        Ok(self.ctx.memory.write()?)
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
        user_input: &str,
        tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Result<(), AgentError> {
        let mut initial_samples = Vec::new();
        for hook in &self.ctx.hooks {
            let ((), samples) = collect_auxiliary(hook.on_run_start(
                self.session_id().as_str(),
                user_input,
                &self.ctx.memory,
            ))
            .await;
            initial_samples.extend(samples);
        }
        // Pair start and finish hooks even when initial confirmation fails.
        if self.ctx.delivery.enabled() {
            self.ctx
                .delivery
                .publish(self.session_id(), run_id, EventKind::RunStarted)
                .await?;
            self.publish_auxiliary(run_id, initial_samples).await?;
        }
        if let Some(tx) = tx {
            let _ = tx.send(AgentEvent::RunStarted {
                session_id: self.session_id().as_str().into(),
                run_id,
                user_input: user_input.to_string(),
            });
        }
        self.accept_input(run_id, Message::new(Role::User, user_input), false)
            .await?;
        Ok(())
    }

    /// Run step-level hooks (on_step_start + on_llm_start) and return the
    /// context vector for the LLM call.
    async fn prepare_llm_call(
        &self,
        run_id: RunId,
        steps: usize,
    ) -> Result<Vec<Message>, AgentError> {
        for hook in &self.ctx.hooks {
            hook.on_step_start(self.session_id().as_str(), steps, self.ctx.max_steps);
        }
        for hook in &self.ctx.hooks {
            let ((), samples) =
                collect_auxiliary(hook.on_llm_start(self.session_id().as_str(), &self.ctx.memory))
                    .await;
            self.publish_auxiliary(run_id, samples).await?;
            let snapshot = self.memory().read()?;
            // A proposal may wait on a summary model. Cancellation can drop
            // that work safely until the first submission to the recorder.
            let proposal = collect_auxiliary(hook.context_patch(&snapshot));
            let (edit, samples) = if let Some(mut stop) = self.ctx.cancellation.clone() {
                tokio::select! {
                    biased;
                    Ok(_) = stop.wait_for(|requested|*requested)=>return Err(AgentError::Cancelled),
                    result=proposal=>result,
                }
            } else {
                proposal.await
            };
            self.publish_auxiliary(run_id, samples).await?;
            if let Some(patch) = edit? {
                match self.commit_patch(run_id, patch).await {
                    Err(AgentError::Context(crate::memory::ContextError::Stale)) => {
                        tracing::warn!("discarded stale context edit")
                    }
                    result => result?,
                }
            }
        }
        Ok(self.memory().read()?.to_context_vec())
    }

    /// Await finish hooks before confirming the terminal fact and reporting to UI.
    /// A failed commit forbids further writes. Dropping this future may skip Done.
    async fn finish_run(
        &self,
        run_id: RunId,
        result: Result<String, AgentError>,
        tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Result<String, AgentError> {
        let mut result = result;
        // Hooks observe the execution outcome before any terminal storage error.
        if !self.ctx.hooks.is_empty() {
            let outcome = match &result {
                Ok(answer) => RunOutcome::Success {
                    answer: answer.clone(),
                },
                Err(AgentError::Cancelled) => RunOutcome::Cancelled,
                Err(error) => RunOutcome::Error {
                    error: error.to_string(),
                },
            };
            for hook in &self.ctx.hooks {
                let ((), samples) = collect_auxiliary(hook.on_run_finish(
                    self.session_id().as_str(),
                    &outcome,
                    &self.ctx.memory,
                ))
                .await;
                if !matches!(result, Err(AgentError::Record(_)))
                    && let Err(error) = self.publish_auxiliary(run_id, samples).await
                {
                    result = Err(error);
                }
            }
        }
        // Never submit a second batch after an uncertain or failed commit.
        let confirmed =
            if !self.ctx.delivery.enabled() || matches!(result, Err(AgentError::Record(_))) {
                result
            } else {
                self.ctx
                    .delivery
                    .publish(
                        self.session_id(),
                        run_id,
                        if matches!(result, Err(AgentError::Cancelled)) {
                            EventKind::RunCancelled
                        } else {
                            EventKind::RunFinished {
                                succeeded: result.is_ok(),
                            }
                        },
                    )
                    .await
                    .map_err(AgentError::from)
                    .and(result)
            };
        if let Some(sender) = tx {
            // A disconnected UI cannot revoke a confirmed run.
            let terminal = match &confirmed {
                Ok(answer) => AgentEvent::RunCompleted {
                    answer: answer.clone(),
                },
                Err(AgentError::Cancelled) => AgentEvent::Cancelled,
                Err(error) => AgentEvent::RunFailed {
                    error: error.to_string(),
                },
            };
            if sender.send(terminal).is_err() || sender.send(AgentEvent::Done).is_err() {
                tracing::debug!(%run_id,"run event receiver disconnected");
            }
        }
        confirmed
    }

    /// Record one input before making it visible to the next provider request.
    async fn accept_input(
        &self,
        run_id: RunId,
        message: Message,
        hint: bool,
    ) -> Result<(), AgentError> {
        let confirmed = if self.ctx.delivery.enabled() {
            Some(
                self.ctx
                    .delivery
                    .confirm(
                        self.session_id(),
                        run_id,
                        EventKind::Input {
                            hint,
                            message: RecordedMessage::new(message.clone()),
                        },
                    )
                    .await?,
            )
        } else {
            None
        };
        if let Some(crate::events::EngineEvent {
            kind: EventKind::Input {
                message: recorded, ..
            },
            ..
        }) = &confirmed
        {
            self.lock_memory()?.push_with_id(recorded.id, message);
        } else {
            self.lock_memory()?.push(message);
        }
        if let Some(event) = confirmed {
            self.ctx.delivery.observe(&event)
        }
        Ok(())
    }

    /// Move hints out of the queue before awaiting a commit. Preserve arrival order.
    async fn drain_pending_hints(&self, run_id: RunId) -> Result<(), AgentError> {
        let pending = self.ctx.pending_hints.drain(self.session_id())?;
        for message in pending {
            self.accept_input(run_id, message, true).await?;
        }
        Ok(())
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
    /// │   prepare_llm_call       ← run hooks, then snapshot memory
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
    async fn run_loop(
        &self,
        run_id: RunId,
        tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Result<String, AgentError> {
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
            self.drain_pending_hints(run_id).await?;
            let messages = self.prepare_llm_call(run_id, step.get()).await?;
            let request = CompletionRequest::new(&self.ctx.model, messages)
                .with_stream(self.ctx.streaming)
                .with_tools(self.ctx.tools.to_tool_defs())
                .with_reasoning_effort(ReasoningEffort::Max);
            let AcceptedResponse {
                message,
                reason,
                usage,
                action,
                elapsed,
            } = self.dispatch_model(run_id, step.get(), request, tx).await?;
            let confirmed = if self.ctx.delivery.enabled() {
                let recorded = RecordedMessage::new(message.clone());
                let id = recorded.id;
                let event = self
                    .ctx
                    .delivery
                    .confirm(
                        self.session_id(),
                        run_id,
                        EventKind::LlmCompleted {
                            elapsed: Some(elapsed),
                            step: step.get(),
                            reason,
                            usage: usage.clone(),
                            message: recorded,
                        },
                    )
                    .await?;
                Some((id, event))
            } else {
                None
            };
            if let Some(answer) = self
                .handle_completion(run_id, confirmed, message, action, usage, tx)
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

    /// Commit a validated step. Only a final answer ends the run.
    async fn handle_completion(
        &self,
        run_id: RunId,
        confirmed: Option<(MessageId, crate::events::EngineEvent)>,
        msg: Message,
        action: CompletionAction,
        usage: Option<Usage>,
        tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Result<Option<String>, AgentError> {
        {
            let mut memory = self.lock_memory()?;
            memory.accept_usage(usage);
            if !matches!(action, CompletionAction::ExecuteTools) {
                if let Some((id, _)) = &confirmed {
                    memory.push_with_id(*id, msg.clone())
                } else {
                    memory.push(msg.clone())
                }
            }
        }
        let request_id = confirmed.map(|(id, event)| {
            self.ctx.delivery.observe(&event);
            id
        });
        for hook in &self.ctx.hooks {
            hook.on_llm_end(self.session_id().as_str(), &msg);
        }

        // Streaming already emitted previews while accumulating deltas.
        if !self.ctx.streaming
            && let Some(tx) = tx
        {
            if let Some(r) = &msg.reasoning_content
                && !r.is_empty()
            {
                let _ = tx.send(AgentEvent::ReasoningToken(r.clone()));
            }
            let _ = tx.send(AgentEvent::Token(msg.content.clone()));
        }
        match action {
            CompletionAction::ExecuteTools => {
                self.execute_tool_calls(run_id, request_id, &msg, tx)
                    .await?
            }
            CompletionAction::ContinueGeneration => {}
            CompletionAction::FinalAnswer => return Ok(Some(msg.content)),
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
        async fn on_run_start(&self, _: &str, _: &str, memory: &SharedMemory) {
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

        async fn on_llm_start(&self, _: &str, memory: &SharedMemory) {
            assert_eq!(memory.read().unwrap().messages().len(), 2);
            if self.first {
                tokio::task::yield_now().await;
            }
            self.log
                .lock()
                .unwrap()
                .push(if self.first { "a-llm" } else { "b-llm" });
        }

        async fn on_run_finish(&self, _: &str, outcome: &RunOutcome, memory: &SharedMemory) {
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
        struct Hints(crate::memory::PendingHints);
        impl AgentHook for Hints {
            fn after_tool_call(&self, session: &str, _: &ToolCall, _: &str) {
                for text in ["first", "second"] {
                    self.0.push(&session.parse().unwrap(), text).unwrap();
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
                let store = Arc::new(crate::in_ram::InRAMStore::new());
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
                    .push(Box::new(Hints(agent.ctx.pending_hints.clone())));
                let result = agent.run("hi").await;
                let restored = crate::persistence::restore_memory(store.as_ref(), id)
                    .await
                    .unwrap();
                let mem = agent.memory().read().unwrap().clone();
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
                        .map(|m| m.content.as_str())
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
