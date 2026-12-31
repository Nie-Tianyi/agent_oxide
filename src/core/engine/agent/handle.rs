//! Long-lived conversation driver. The worker owns the agent between turns.
//! Each turn runs as an async task so a pending approval leaves both
//! the command loop and the blocking pool available.

use super::EventSender;
use super::{Agent, AgentError, AgentEvent};
#[cfg(test)]
use crate::UserCommand;
use crate::engine::{
    AgentHandle, WorkerFailure,
    commands::{AgentWorkerHandle, WorkerCommand},
};
use crate::provider::LLMClient;
use tokio::{
    runtime::Handle,
    sync::{mpsc, watch},
};

/// Action the worker takes once the current run has drained.
enum PostRunAction {
    /// Check for another prompt before waiting for a command.
    Continue,
    /// Clear messages and discard pending prompts at the idle boundary.
    ClearContext,
    /// Stop after draining a turn whose input queue failed.
    Abort(AgentError),
    /// Stop accepting commands and close storage.
    Shutdown,
}

impl<C: LLMClient + 'static> Agent<C> {
    /// Start a managed conversation on the current Tokio runtime.
    /// Each Run submits one prompt. Done ends one turn and leaves the receiver
    /// available for later turns. Dropping all handles requests graceful shutdown.
    /// Returns an error outside a Tokio runtime.
    ///
    /// ```no_run
    /// # async fn example(agent: agent_oxide::Agent<agent_oxide::DeepSeekClient>)
    /// # -> Result<(), Box<dyn std::error::Error>> {
    /// use agent_oxide::{AgentEvent,UserCommand};
    /// let (handle,mut events)=agent.spawn()?;
    /// handle.send(UserCommand::Run("Hello".into()))?;
    /// while let Some(event)=events.recv().await {
    ///     if matches!(event,AgentEvent::Done) {break;}
    /// }
    /// handle.shutdown().await?;
    /// # Ok(()) }
    /// ```
    pub fn spawn(self) -> Result<(AgentHandle, mpsc::UnboundedReceiver<AgentEvent>), AgentError> {
        let (events, receiver) = mpsc::unbounded_channel();
        Ok((self.spawn_with_events(events)?, receiver))
    }

    /// Use an existing event channel shared with tools and approval hooks.
    /// Fails if there is no Tokio runtime. Await handle shutdown before exiting.
    pub fn spawn_with_events(
        self,
        events: mpsc::UnboundedSender<AgentEvent>,
    ) -> Result<AgentHandle, AgentError> {
        let runtime =
            Handle::try_current().map_err(|error| AgentError::Worker(error.to_string()))?;
        let (input, commands) = mpsc::unbounded_channel();
        let (finish, finished) = watch::channel(None);
        let mut handle = self.commands();
        handle.worker_handle = Some(AgentWorkerHandle {
            input: std::sync::Arc::new(std::sync::Mutex::new(Some(input))),
            finished,
        });
        runtime.spawn(async move {
            let result = self.drive_conversation(commands, events).await;
            finish.send_replace(Some(result.map_err(std::sync::Arc::new)));
        });
        Ok(handle)
    }

    /// Serialize idle operations. A prompt left over after a final reply starts
    /// the next turn without asking the user to submit it again.
    async fn drive_conversation(
        mut self,
        mut commands: mpsc::UnboundedReceiver<WorkerCommand>,
        events: mpsc::UnboundedSender<AgentEvent>,
    ) -> Result<(), WorkerFailure> {
        let events = EventSender::new(Some(events));
        let mut next = None;
        loop {
            let input = match next.take() {
                Some(prompt) => prompt,
                None => match commands.recv().await {
                    Some(WorkerCommand::Run(prompt)) => prompt.content,
                    Some(WorkerCommand::ClearContext) => {
                        self.clear_context().await?;
                        continue;
                    }
                    None => break,
                    Some(WorkerCommand::CancelGeneration) => continue,
                },
            };
            let control = self.commands();
            let session = self.session_id().clone();
            // Reserve before dispatch so a cancellation right behind Run is observable.
            let active = control
                .begin(&session)
                .ok_or_else(|| AgentError::Worker("agent already running".into()))?;
            let output = events.clone();
            let mut task = tokio::spawn(async move {
                let result = self.run_reserved(input, output).await;
                (self, result)
            });
            let mut post_run_action = PostRunAction::Continue;
            let result = loop {
                let command = tokio::select! {
                    biased;
                    completed = &mut task => break completed,
                    command = commands.recv() => command,
                };
                match command {
                    Some(WorkerCommand::Run(prompt)) => {
                        // A cancelling turn still owns the agent until tools finish.
                        if let Err(error) = control.enqueue(&session, prompt) {
                            control.cancel();
                            post_run_action = PostRunAction::Abort(error.into());
                            break task.await;
                        }
                    }
                    Some(WorkerCommand::CancelGeneration) => control.cancel(),
                    Some(WorkerCommand::ClearContext) => {
                        control.cancel();
                        post_run_action = PostRunAction::ClearContext;
                        break task.await;
                    }
                    None => {
                        commands.close();
                        control.cancel();
                        post_run_action = PostRunAction::Shutdown;
                        break task.await;
                    }
                }
            };
            drop(active);
            let outcome;
            (self, outcome) = match result {
                Ok(completed) => completed,
                Err(_) => {
                    // Never forward a panic payload containing application data.
                    let error =
                        AgentError::Worker("run task interrupted; reopen the session".into());
                    events.finish(Err(&error));
                    return Err(error.into());
                }
            };
            // Ordinary failures have already emitted their terminal events. An
            // uncertain recorder or session must never be reused by another turn.
            if let Err(error @ (AgentError::Record(_) | AgentError::Session(_))) = outcome {
                commands.close();
                return Err(self.close_after_failure(error).await);
            }
            match post_run_action {
                PostRunAction::Shutdown => break,
                PostRunAction::Abort(error) => {
                    return Err(self.close_after_failure(error).await);
                }
                PostRunAction::ClearContext => self.clear_context().await?,
                PostRunAction::Continue => {
                    next = self
                        .ctx
                        .pending_hints
                        .next_prompt(&session)
                        .map_err(AgentError::from)?
                }
            }
        }
        self.close().await.map_err(WorkerFailure::from)
    }

    /// Drain a failed worker while retaining the original error for every waiter.
    async fn close_after_failure(self, primary: AgentError) -> WorkerFailure {
        let cleanup = self.close().await.err().map(Box::new);
        WorkerFailure { primary, cleanup }
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{
        RecordingTool, ScriptedStreamClient, client, final_answer_chunks, tool_chunk,
    };
    use super::*;
    use crate::{
        PendingHints,
        engine::AgentHook,
        provider::{Message, Role},
    };
    use std::{sync::Arc, time::Duration};
    use tokio::sync::Notify;

    /// Propagate setup and timeout failures without losing their cause.
    type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

    /// Wait for the terminal marker without consuming the next turn's events.
    async fn turn(events: &mut mpsc::UnboundedReceiver<AgentEvent>) -> TestResult<Vec<AgentEvent>> {
        let mut received = Vec::new();
        while let Some(event) = tokio::time::timeout(Duration::from_secs(5), events.recv()).await? {
            if matches!(event, AgentEvent::Done) {
                return Ok(received);
            }
            received.push(event);
        }
        Err("worker closed before Done".into())
    }

    /// Generic inputs must accept an existing String by reference and by value.
    #[tokio::test]
    async fn borrowed_and_owned_prompts_reach_the_same_text_path() -> TestResult {
        let agent = Agent::builder(client(), "test").build()?;
        let prompt = String::from("question");
        assert_eq!(agent.run(&prompt).await?, "ok");
        let (tx, mut events) = mpsc::unbounded_channel();
        assert_eq!(agent.run_with_events(prompt, tx).await?, "ok");
        let delivered = turn(&mut events).await?;
        assert!(
            matches!(delivered.first(), Some(AgentEvent::RunStarted { user_input, .. }) if user_input == "question")
        );
        let memory = agent.memory().read()?;
        assert_eq!(memory.messages()[0].content, "question");
        assert_eq!(memory.messages()[2].content, "question");
        agent.close().await?;
        Ok(())
    }

    /// Drive the identical response through all public run entry points.
    /// Closing the managed worker lets us check for events after Done.
    #[tokio::test]
    async fn run_entry_points_agree_on_answers_errors_and_terminal_order() -> TestResult {
        for succeeds in [true, false] {
            let build = || {
                let script = if succeeds {
                    final_answer_chunks("complete")
                } else {
                    vec![Err(crate::ProviderError::Parse("bad frame".into()))]
                };
                Agent::builder(ScriptedStreamClient::new([script]), "test").build()
            };
            let direct = build()?
                .run("question")
                .await
                .map_err(|error| error.to_string());
            assert_eq!(direct.is_ok(), succeeds);
            let (sender, mut events) = mpsc::unbounded_channel();
            let observed = build()?
                .run_with_events("question", sender)
                .await
                .map_err(|error| error.to_string());
            assert_eq!(observed, direct);

            let (worker, mut managed) = build()?.spawn()?;
            worker.send(UserCommand::Run("question".into()))?;
            // turn consumes exactly one Done. Anything left after shutdown,
            // including another Done, indicates a duplicate delivery.
            let managed_events = turn(&mut managed).await?;
            worker.shutdown().await?;
            let observed_events = turn(&mut events).await?;
            assert!(managed.try_recv().is_err() && events.try_recv().is_err());
            for delivered in [managed_events, observed_events] {
                let (terminal, previews) = delivered.split_last().ok_or("missing outcome")?;
                assert!(!previews.iter().any(|event| matches!(
                    event,
                    AgentEvent::RunCompleted { .. }
                        | AgentEvent::RunFailed { .. }
                        | AgentEvent::Cancelled
                )));
                match (terminal, &direct) {
                    (AgentEvent::RunCompleted { answer }, Ok(expected)) => {
                        assert_eq!(answer, expected)
                    }
                    (AgentEvent::RunFailed { error }, Err(expected)) => assert_eq!(error, expected),
                    _ => return Err("entry points disagree on the terminal outcome".into()),
                }
            }
        }
        Ok(())
    }

    /// A slow UI receives one preview per run but always receives full answers.
    #[tokio::test]
    async fn preview_limit_resets_without_losing_terminal_events() -> TestResult {
        let script = || {
            vec![
                Ok(super::super::test_support::delta(
                    serde_json::json!({"content":"a"}),
                    None,
                )),
                Ok(super::super::test_support::delta(
                    serde_json::json!({"content":"b"}),
                    Some("stop"),
                )),
            ]
        };
        let model = ScriptedStreamClient::new([script(), script()]);
        let agent = Agent::builder(model, "test")
            .execution_policy(crate::ExecutionPolicy {
                max_preview_events: Some(1),
                ..Default::default()
            })
            .build()?;
        let (handle, mut events) = agent.spawn()?;
        for _ in 0..2 {
            handle.send(UserCommand::Run("go".into()))?;
            let received = turn(&mut events).await?;
            let tokens: Vec<_> = received
                .iter()
                .filter_map(|event| match event {
                    AgentEvent::Token(text) => Some(text.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(tokens, ["a"]);
            assert!(
                matches!(received.last(), Some(AgentEvent::RunCompleted { answer }) if answer == "ab")
            );
        }
        handle.shutdown().await?;
        Ok(())
    }

    /// An oversized input fails after RunStarted. The writer then reports
    /// Closed, which must not replace the original confirmed position or cause.
    #[tokio::test]
    async fn shutdown_clones_share_the_first_record_failure() -> TestResult {
        use crate::persistence::{Session, jsonl::JsonlStore};

        let dir = tempfile::tempdir()?;
        let limit = std::num::NonZeroUsize::new(1200).ok_or("invalid test limit")?;
        let store = Arc::new(JsonlStore::new(dir.path()).with_max_batch_bytes(limit));
        let session = Session::create(store).await?;
        let (handle, mut events) = Agent::builder(client(), "test")
            .session(session)
            .build()?
            .spawn()?;
        // Use a small configured frame limit to exercise the same admission failure as a large photo.
        let mut bytes = vec![0; 2048];
        bytes[..6].copy_from_slice(b"GIF89a");
        let image = crate::Image::from_bytes(&bytes)?;
        handle.send(UserCommand::Run(crate::MessageContent::blocks(vec![
            crate::ContentBlock::image(image),
        ])?))?;
        let terminal = turn(&mut events).await?;
        let other = handle.clone();
        let (a, b) = tokio::join!(handle.shutdown_detailed(), other.shutdown_detailed());
        let failure = a.err().ok_or("expected record failure")?;
        assert!(Arc::ptr_eq(&failure, &b.err().ok_or("lost receipt")?));
        let AgentError::Record(record) = &failure.primary else {
            return Err("lost record error".into());
        };
        assert_eq!(record.last_confirmed.map(|seq| seq.0.get()), Some(2));
        assert!(matches!(
            record
                .source
                .downcast_ref::<crate::persistence::StoreError>(),
            Some(crate::persistence::StoreError::TooLarge { limit: 1200, .. })
        ));
        assert!(matches!(
            failure.cleanup.as_deref(),
            Some(AgentError::Session(crate::persistence::StoreError::Closed))
        ));
        let batch = record.batch_id.to_string();
        assert!(terminal.iter().any(
            |event| matches!(event, AgentEvent::RunFailed { error } if error.contains(&batch) && error.contains("file_id"))
        ));
        assert!(
            handle
                .shutdown()
                .await
                .is_err_and(|error| error.to_string().contains(&batch))
        );
        Ok(())
    }

    /// Pause the first reply after publication so input cannot join its request.
    struct PauseReply(Arc<Notify>);
    #[crate::async_trait]
    impl AgentHook for PauseReply {
        async fn after_llm_call(
            &self,
            _: &str,
            response: &Message,
            _: &crate::Memory,
            _ctx: &mut crate::HookContext<'_>,
        ) -> Result<Option<crate::memory::ContextPatch>, AgentError> {
            if response.content == "first answer" {
                self.0.notified().await;
            }
            Ok(None)
        }
    }

    /// Wait for mailbox delivery, without relying on relative thread speed.
    async fn buffered(hints: &PendingHints, count: usize) -> TestResult {
        tokio::time::timeout(Duration::from_secs(5), async {
            while hints.snapshot()?.len() < count {
                tokio::task::yield_now().await;
            }
            Ok::<(), crate::memory::ContextError>(())
        })
        .await??;
        Ok(())
    }

    /// Pause the first reply to exercise both idle submission and late image promotion.
    #[tokio::test]
    async fn queued_image_turns_retain_sources_and_redact_previews() -> TestResult {
        use crate::{ContentBlock, Image, MessageContent};
        let gate = Arc::new(Notify::new());
        let model = ScriptedStreamClient::new([
            final_answer_chunks("first answer"),
            final_answer_chunks("second answer"),
        ]);
        let agent = Agent::builder(model, "test")
            .hook(PauseReply(gate.clone()))
            .build()?;
        let hints = agent.ctx.pending_hints.clone();
        let (handle, mut events) = agent.spawn()?;
        let first = MessageContent::blocks(vec![ContentBlock::image(Image::from_file_id(
            "file-api-one",
        )?)])?;
        let second = MessageContent::blocks(vec![
            ContentBlock::text("compare"),
            ContentBlock::image(Image::from_bytes(b"GIF89a")?),
        ])?;
        handle.send(UserCommand::Run(first.clone()))?;
        loop {
            match tokio::time::timeout(Duration::from_secs(5), events.recv()).await? {
                Some(AgentEvent::Token(_)) => break,
                None | Some(AgentEvent::Done) => return Err("missing first preview".into()),
                _ => {}
            }
        }
        handle.send(UserCommand::Run(second.clone()))?;
        buffered(&hints, 1).await?;
        assert_eq!(hints.snapshot()?[0].content, second);
        gate.notify_one();
        turn(&mut events).await?;
        let follow = turn(&mut events).await?;
        assert!(
            matches!(follow.first(),Some(AgentEvent::RunStarted{user_input,..}) if user_input=="compare[Image]")
        );
        let memory = handle.memory().read()?;
        assert_eq!(memory.messages()[0].content, first);
        assert_eq!(memory.messages()[2].content, second);
        handle.shutdown().await?;
        Ok(())
    }

    /// Messages submitted during the final reply must start a follow-up without
    /// cancellation, extra Enter presses or duplicated user records.
    #[tokio::test]
    async fn late_prompts_start_one_follow_up_in_fifo_order() -> TestResult {
        let gate = Arc::new(Notify::new());
        let model = ScriptedStreamClient::new([
            final_answer_chunks("first answer"),
            final_answer_chunks("second answer"),
        ]);
        let agent = Agent::builder(model, "test")
            .execution_policy(crate::ExecutionPolicy {
                max_pending_prompts: std::num::NonZeroUsize::new(2),
                ..Default::default()
            })
            .hook(PauseReply(gate.clone()))
            .build()?;
        let hints = agent.ctx.pending_hints.clone();
        let (handle, mut events) = agent.spawn()?;
        handle.send(UserCommand::Run("first".into()))?;
        // A streaming preview proves that dispatch has already started.
        loop {
            match tokio::time::timeout(Duration::from_secs(5), events.recv()).await? {
                Some(AgentEvent::Token(_)) => break,
                None | Some(AgentEvent::Done) => return Err("missing preview".into()),
                _ => {}
            }
        }
        for text in ["second", "third"] {
            handle.send(UserCommand::Run(text.into()))?;
        }
        // The same limit applies before and after mailbox delivery.
        let full = || {
            matches!(
                handle.send(UserCommand::Run("extra".into())),
                Err(crate::UserCommandError::Hint(
                    crate::memory::ContextError::PromptQueueFull
                ))
            )
        };
        assert!(full());
        buffered(&hints, 2).await?;
        assert!(full());
        gate.notify_one();
        assert!(matches!(
            turn(&mut events).await?.last(),
            Some(AgentEvent::RunCompleted { .. })
        ));
        let follow = turn(&mut events).await?;
        assert!(
            matches!(follow.first(),Some(AgentEvent::RunStarted{user_input,..}) if user_input=="second")
        );
        assert!(matches!(
            follow.last(),
            Some(AgentEvent::RunCompleted { .. })
        ));
        let copy = handle.memory().read()?;
        assert_eq!(
            copy.messages()
                .iter()
                .map(|m| m.content.text_preview())
                .collect::<Vec<_>>(),
            ["first", "first answer", "second", "third", "second answer"]
        );
        handle.send(UserCommand::Shutdown)?;
        assert!(matches!(
            handle.send(UserCommand::Run("late".into())),
            Err(crate::UserCommandError::Closed)
        ));
        handle.shutdown().await?;
        assert!(events.recv().await.is_none());
        Ok(())
    }

    /// Suspend approval until the UI answers or cancels.
    struct Approval;
    #[crate::async_trait]
    impl AgentHook for Approval {
        async fn before_tool_call(
            &self,
            _: &str,
            _: &crate::ToolCall,
            ctx: &crate::ToolContext,
        ) -> Result<(), AgentError> {
            ctx.request_intervention(
                "Approve?".into(),
                String::new(),
                vec!["Yes".into()],
                Duration::from_secs(5),
            )
            .await
            .map_err(|_| AgentError::Cancelled)?;
            Ok(())
        }
    }

    /// Limit the blocking pool to one thread so the probe cannot run if the
    /// conversation holds a blocking thread while awaiting the UI.
    #[test]
    fn commands_during_approval_preserve_tool_pairs_and_allow_reuse() -> TestResult {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()?
            .block_on(exercise_pending_approval())
    }

    /// Exercise both a routed reply and cancellation on a single async worker.
    async fn exercise_pending_approval() -> TestResult {
        for cancel in [false, true] {
            let model = ScriptedStreamClient::new([
                vec![Ok(tool_chunk(Some("tool_calls")))],
                final_answer_chunks("done"),
            ]);
            let agent = Agent::builder(model, "test")
                .execution_policy(crate::ExecutionPolicy {
                    max_pending_prompts: Some(std::num::NonZeroUsize::MIN),
                    max_preview_events: Some(0),
                    ..Default::default()
                })
                .hook(Approval)
                .tool(RecordingTool(Default::default()))
                .build()?;
            let hints = agent.ctx.pending_hints.clone();
            let (handle, mut events) = agent.spawn()?;
            handle.send(UserCommand::Run("first".into()))?;
            // Wait for the real prompt so replies and cancellation exercise the agent router.
            let request_id = loop {
                match tokio::time::timeout(Duration::from_secs(5), events.recv()).await? {
                    Some(AgentEvent::InterventionRequired(request)) => break request.request_id,
                    Some(AgentEvent::Done) | None => {
                        return Err("worker ended before approval".into());
                    }
                    _ => continue,
                }
            };
            // A queued image must remain behind the observation for this tool call.
            let extra = crate::MessageContent::blocks(vec![crate::ContentBlock::image(
                crate::Image::from_file_id("file-api-extra")?,
            )])?;
            // The only blocking thread must be available before we reply.
            tokio::time::timeout(Duration::from_secs(2), tokio::task::spawn_blocking(|| ()))
                .await??;
            if cancel {
                handle.send(UserCommand::CancelGeneration)?;
                assert!(matches!(
                    turn(&mut events).await?.last(),
                    Some(AgentEvent::Cancelled)
                ));
                handle.send(UserCommand::ClearContext)?;
                handle.send(UserCommand::Run("fresh".into()))?;
            } else {
                handle.send(UserCommand::Run(extra.clone()))?;
                buffered(&hints, 1).await?;
                assert_eq!(handle.memory().with_read(crate::Memory::len)?, 1);
                handle.send(UserCommand::InterventionResponse {
                    request_id,
                    response: crate::InterventionResponse {
                        chosen: Some(0),
                        custom_text: None,
                    },
                })?;
            }
            assert!(matches!(
                turn(&mut events).await?.last(),
                Some(AgentEvent::RunCompleted { .. })
            ));
            let copy = handle.memory().read()?;
            if cancel {
                assert_eq!(copy.len(), 2);
                assert_eq!(copy.messages()[0].content, "fresh");
            } else {
                assert_eq!(copy.messages()[2].role, Role::Tool);
                assert_eq!(copy.messages()[3].content, extra);
            }
            handle.shutdown().await?;
            handle.shutdown().await?;
        }
        Ok(())
    }

    /// Hold request preparation open to exercise the last safe input boundary.
    struct Preparing {
        /// Signal that the initial user input is committed.
        entered: Arc<Notify>,
        /// Allow the test to release the hook or cancel it through the handle.
        resume: Arc<Notify>,
    }

    #[crate::async_trait]
    impl AgentHook for Preparing {
        async fn before_llm_call(
            &self,
            _: &str,
            _: &crate::Memory,
            _ctx: &mut crate::HookContext<'_>,
        ) -> Result<Option<crate::memory::ContextPatch>, AgentError> {
            self.entered.notify_one();
            self.resume.notified().await;
            Ok(None)
        }
    }

    /// A prompt received during preparation belongs in this request. Shutdown
    /// during the same wait must cancel promptly and release the session writer.
    #[tokio::test]
    async fn prepared_input_and_shutdown_replay_at_confirmed_boundaries() -> TestResult {
        use crate::persistence::{Session, in_ram::InRAMStore};
        for close in [false, true] {
            let store = Arc::new(InRAMStore::new());
            let session = Session::create(store.clone()).await?;
            let id = session.id();
            let entered = Arc::new(Notify::new());
            let resume = Arc::new(Notify::new());
            let model = client();
            let requests = model.requests.clone();
            let agent = Agent::builder(model, "m")
                .session(session)
                .hook(Preparing {
                    entered: entered.clone(),
                    resume: resume.clone(),
                })
                .build()?;
            let hints = agent.ctx.pending_hints.clone();
            let (tx, mut events) = mpsc::unbounded_channel();
            let handle = agent.spawn_with_events(tx)?;
            handle.send(UserCommand::Run("first".into()))?;
            tokio::time::timeout(Duration::from_secs(5), entered.notified()).await?;
            if close {
                tokio::time::timeout(Duration::from_secs(5), handle.shutdown()).await??;
                assert!(matches!(
                    turn(&mut events).await?.last(),
                    Some(AgentEvent::Cancelled)
                ));
                assert!(requests.lock().map_err(|_| "requests poisoned")?.is_empty());
            } else {
                handle.send(UserCommand::Run("second".into()))?;
                buffered(&hints, 1).await?;
                resume.notify_one();
                assert!(matches!(
                    turn(&mut events).await?.last(),
                    Some(AgentEvent::RunCompleted { .. })
                ));
                handle.shutdown().await?;
                let sent = requests.lock().map_err(|_| "requests poisoned")?;
                assert_eq!(sent.len(), 1);
                assert_eq!(
                    sent[0]
                        .iter()
                        .map(|m| m.content.text_preview())
                        .collect::<Vec<_>>(),
                    ["first", "second"]
                );
            }
            let restored = Session::open(store, id).await?;
            assert_eq!(
                restored.memory().messages(),
                handle.memory().read()?.messages()
            );
            restored.close().await?;
        }
        Ok(())
    }

    /// A worker must never hold its own mailbox open through an internal clone.
    #[tokio::test]
    async fn dropping_last_handle_closes_idle_worker() -> TestResult {
        let (handle, mut events) = Agent::builder(client(), "test").build()?.spawn()?;
        drop(handle);
        assert!(
            tokio::time::timeout(Duration::from_secs(5), events.recv())
                .await?
                .is_none()
        );
        Ok(())
    }
}
