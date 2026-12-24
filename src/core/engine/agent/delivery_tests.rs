//! Inject failures at the recorder boundary and verify hook, memory and UI ordering.

use super::test_support::{RecordingTool, ScriptedStreamClient, client, delta};
use super::{Agent, AgentError, AgentEvent};
use crate::engine::{AgentHook, EngineContext};
use crate::events::{EventKind, RecordError};
use crate::memory::SharedMemory;
use crate::provider::{Message, Role, ToolCall};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;

use crate::events::{
    CommitReceipt, EngineEvent, EventBatch, EventObserver, EventRecorder, SequenceNumber,
};
use std::num::NonZeroU64;

/// One log records both acceptance and observation in wall-clock order.
type Log = Arc<Mutex<Vec<(&'static str, EngineEvent)>>>;

/// Synchronous consumer labeled by registration position.
struct Observer {
    /// Name placed beside each observed fact.
    name: &'static str,
    /// Shared timeline used to verify recorder precedence.
    log: Log,
}
impl EventObserver for Observer {
    fn on_event(&self, event: &EngineEvent) {
        self.log.lock().unwrap().push((self.name, event.clone()));
    }
}

/// A recorder that can reject a selected batch before confirmation.
#[derive(Default)]
struct Writer {
    /// Ordered submissions including the failed attempt.
    log: Log,
    /// One-based rejection position, zero disables injection.
    fail_at: usize,
}
impl EventRecorder for Writer {
    fn commit(
        &self,
        batch: EventBatch,
    ) -> futures_util::future::BoxFuture<'_, Result<CommitReceipt, RecordError>> {
        Box::pin(async move {
            // Yield before acknowledgement to exercise the asynchronous boundary.
            tokio::task::yield_now().await;
            assert_eq!(batch.events().len(), 1);
            let mut timeline = self.log.lock().unwrap();
            timeline.push(("commit", batch.events()[0].clone()));
            let position = timeline.iter().filter(|entry| entry.0 == "commit").count();
            if position == self.fail_at {
                return Err(RecordError {
                    batch_id: batch.id,
                    last_confirmed: NonZeroU64::new(position as u64 - 1).map(SequenceNumber),
                    source: std::io::Error::other("injected failure").into(),
                });
            }
            let sequence = SequenceNumber(NonZeroU64::new(position as u64).unwrap());
            Ok(CommitReceipt {
                batch_id: batch.id,
                first: sequence,
                last: sequence,
            })
        })
    }
}

/// Fault injection on the edit itself must prevent provider dispatch,
/// observer publication and replacement of the accepted user input.
#[tokio::test]
async fn unconfirmed_patch_is_invisible_to_memory_observers_and_provider() {
    struct Inject;
    #[crate::async_trait]
    impl AgentHook for Inject {
        async fn before_llm_call(
            &self,
            _session_id: &str,
            snapshot: &crate::Memory,
            _ctx: &mut crate::HookContext<'_>,
        ) -> Result<Option<crate::memory::ContextPatch>, AgentError> {
            Ok(snapshot.system_patch("test", "[test]", vec!["[test] seed".into()])?)
        }
    }
    let log = Log::default();
    let model = client();
    let requests = model.requests.clone();
    let agent = Agent::builder(model, "m")
        .hook(Inject)
        .recorder(Arc::new(Writer {
            log: log.clone(),
            fail_at: 4,
        }))
        .observer(Arc::new(Observer {
            name: "observer",
            log: log.clone(),
        }))
        .build()
        .unwrap();
    assert!(matches!(
        agent.run("input").await,
        Err(AgentError::Record(_))
    ));
    assert_eq!(
        agent.memory().read().unwrap().messages(),
        [Message::new(Role::User, "input")]
    );
    assert!(requests.lock().unwrap().is_empty());
    assert!(
        !log.lock()
            .unwrap()
            .iter()
            .any(|(name, event)| *name == "observer"
                && matches!(event.kind, EventKind::ContextEdited(_)))
    );
}

/// Compare both APIs and all observer/recorder combinations.
#[tokio::test]
async fn runs_share_session_and_confirm_before_ordered_observers() {
    for observe in [false, true] {
        for record in [false, true] {
            // The recorder and two observers write distinguishable timeline entries.
            let log = Log::default();
            let mut builder = Agent::builder(client(), "model");
            let mut labels = Vec::new();
            if record {
                builder = builder.recorder(Arc::new(Writer {
                    log: log.clone(),
                    fail_at: 0,
                }));
                labels.push("commit");
            }
            if observe {
                for name in ["first", "second"] {
                    builder = builder.observer(Arc::new(Observer {
                        name,
                        log: log.clone(),
                    }));
                    labels.push(name);
                }
            }
            let agent = builder.build().unwrap();
            let other = Agent::builder(client(), "model").build().unwrap();
            assert_ne!(agent.session_id(), other.session_id());
            assert_eq!(agent.run("first").await.unwrap(), "ok");
            let (sender, mut receiver) = mpsc::unbounded_channel();
            assert_eq!(agent.run_with_events("second", sender).await.unwrap(), "ok");
            let Some(AgentEvent::RunStarted {
                run_id, session_id, ..
            }) = receiver.recv().await
            else {
                panic!("missing UI identity")
            };
            assert_eq!(session_id, agent.session_id().as_str());
            let timeline = log.lock().unwrap();
            assert_eq!(timeline.len(), labels.len() * 12);
            if labels.is_empty() {
                continue;
            }
            // Each turn has six confirmed transitions.
            let first_id = timeline[0].1.run_id;
            assert_ne!(first_id, run_id);
            for (index, group) in timeline.chunks_exact(labels.len()).enumerate() {
                let expected_kind = &group[0].1.kind;
                assert!(matches!(
                    (index % 6, expected_kind),
                    (0, EventKind::RunStarted)
                        | (1, EventKind::Input { hint: false, .. })
                        | (2, EventKind::StepStarted(_))
                        | (3, EventKind::LlmRequested { .. })
                        | (4, EventKind::LlmCompleted { .. })
                        | (5, EventKind::RunFinished { succeeded: true })
                ));
                for ((name, event), label) in group.iter().zip(&labels) {
                    assert_eq!(name, label);
                    assert_eq!(&event.session_id, agent.session_id());
                    assert_eq!(event.run_id, if index < 6 { first_id } else { run_id });
                    assert_eq!(&event.kind, expected_kind);
                }
            }
        }
    }
}

/// Fail the first finish-hook write. Both hooks still see success and run their
/// model calls, but neither the second measurement nor a terminal write follows.
#[tokio::test]
async fn finish_record_error_preserves_hook_outcome_and_stops_writes()
-> Result<(), Box<dyn std::error::Error>> {
    /// Each instance consumes one response from the two-step scripted client.
    struct Finish;
    #[crate::async_trait]
    impl AgentHook for Finish {
        async fn on_run_finish(
            &self,
            _: &str,
            outcome: &crate::engine::RunOutcome,
            _: &SharedMemory,
            ctx: &mut crate::HookContext<'_>,
        ) {
            assert!(
                matches!(outcome, crate::engine::RunOutcome::Success { answer } if answer == "ok")
            );
            assert!(
                ctx.generate(crate::provider::CompletionRequest::new("small", Vec::new()))
                    .await
                    .is_ok()
            );
        }
    }

    let log = Log::default();
    // Non-streaming calls return a single response per hook.
    let model = ScriptedStreamClient::new([
        vec![Ok(super::test_support::usage_only())],
        vec![Ok(super::test_support::usage_only())],
    ]);
    let agent = Agent::builder(model, "main")
        .hook(Finish)
        .hook(Finish)
        .recorder(Arc::new(Writer {
            log: log.clone(),
            fail_at: 1,
        }))
        .build()?;
    let result = agent
        .finish_run(
            crate::events::RunId::fresh(),
            Ok("ok".into()),
            &super::EventSender::default(),
        )
        .await;
    assert!(matches!(result, Err(AgentError::Record(_))));
    assert_eq!(
        agent
            .ctx
            .llm
            .requests
            .lock()
            .map_err(|_| "requests poisoned")?
            .len(),
        2
    );
    let attempts = log.lock().map_err(|_| "log poisoned")?;
    assert_eq!(attempts.len(), 1);
    assert!(matches!(attempts[0].1.kind, EventKind::Auxiliary(_)));
    Ok(())
}

/// Inject errors at start, step and terminal commit using the advanced builder.
#[tokio::test]
async fn failed_commit_stops_delivery_and_sends_one_failure_before_done() {
    for fail_at in 1..=6 {
        let log = Log::default();
        let context =
            EngineContext::builder(client(), Default::default(), Default::default(), "model")
                .recorder(Arc::new(Writer {
                    log: log.clone(),
                    fail_at,
                }))
                .observer(Arc::new(Observer {
                    name: "observe",
                    log: log.clone(),
                }))
                .build()
                .unwrap();
        let agent = Agent::new(context);
        let (sender, mut receiver) = mpsc::unbounded_channel();
        let Err(AgentError::Record(error)) = agent.run_with_events("input", sender).await else {
            panic!("missing recorder error")
        };
        assert_eq!(error.source.to_string(), "injected failure");
        assert_eq!(log.lock().unwrap().len(), fail_at * 2 - 1);
        // Only completion and terminal commits follow an actual model call.
        assert_eq!(
            agent.ctx.llm.steps.lock().unwrap().len(),
            if fail_at >= 5 { 1 } else { 2 }
        );
        let mut terminal = Vec::new();
        while let Some(event) = receiver.recv().await {
            match event {
                AgentEvent::RunCompleted { .. } => panic!("premature success"),
                AgentEvent::RunFailed { .. } => terminal.push("failed"),
                AgentEvent::Done => terminal.push("done"),
                _ => assert!(terminal.is_empty()),
            }
        }
        assert_eq!(terminal, ["failed", "done"]);
    }
}

/// A failure before dispatch must release approvals without running
/// the tool. Later failures leave no half-paired messages in memory.
#[tokio::test]
async fn failed_tool_commits_release_hooks_and_never_publish_half_a_group() -> Result<(), AgentError>
{
    use std::sync::atomic::AtomicUsize;
    /// Count terminal callbacks across both inline and parallel execution.
    struct Terminal {
        /// Every approval must be released even if the first write fails.
        callbacks: Arc<AtomicUsize>,
        /// Only failed intent writes prevent the tool body from starting.
        expect_abort: bool,
    }
    impl AgentHook for Terminal {
        fn on_tool_finish(&self, _: &str, _: &ToolCall, outcome: crate::ToolOutcome<'_>) {
            if self.expect_abort {
                assert!(matches!(outcome, crate::ToolOutcome::Aborted(_)));
            } else {
                assert_eq!(outcome, crate::ToolOutcome::Success("ok"));
            }
            self.callbacks.fetch_add(1, Ordering::SeqCst);
        }
    }
    for call_count in [1, 2] {
        let calls: Vec<_> = (0..call_count)
            .map(|index| {
                serde_json::json!({
                    "index": index, "id": format!("call_{index}"), "type": "function",
                    "function": {"name": "echo", "arguments": "{}"}
                })
            })
            .collect();
        let request = delta(serde_json::json!({"tool_calls": calls}), Some("tool_calls"));
        // Five initial events precede the intents, results and final group marker.
        let last_intent = 5 + call_count;
        let marker = last_intent + call_count + 1;
        for fail_at in 1..=marker {
            let log = Log::default();
            let executed = Arc::new(AtomicBool::new(false));
            let terminals = Arc::new(AtomicUsize::new(0));
            let client = ScriptedStreamClient::new([vec![Ok(request.clone())]]);
            let agent = Agent::builder(client, "model")
                .tool(RecordingTool(executed.clone()))
                .hook(Terminal {
                    callbacks: terminals.clone(),
                    expect_abort: fail_at <= last_intent,
                })
                .recorder(Arc::new(Writer {
                    log: log.clone(),
                    fail_at,
                }))
                .build()?;
            let Err(AgentError::Record(error)) = agent.run("input").await else {
                panic!("expected recorder failure at write {fail_at}");
            };
            assert_eq!(error.source.to_string(), "injected failure");
            assert_eq!(
                error.last_confirmed,
                NonZeroU64::new((fail_at - 1) as u64).map(SequenceNumber)
            );
            // Drain outstanding tasks without submitting any later results.
            assert_eq!(
                log.lock()
                    .map_err(|_| AgentError::Memory("test log poisoned".into()))?
                    .len(),
                fail_at
            );
            // Only approved calls hold reservations. The fifth write confirms
            // the model response before any tool enters approval.
            let approved = if fail_at <= 5 { 0 } else { call_count };
            assert_eq!(
                terminals.load(Ordering::SeqCst),
                approved,
                "write {fail_at}"
            );
            assert_eq!(executed.load(Ordering::SeqCst), fail_at > last_intent);
            let memory = agent.memory().read()?;
            if fail_at <= 2 {
                assert!(memory.is_empty(), "write {fail_at}");
            } else {
                assert_eq!(
                    memory.messages(),
                    [Message::new(Role::User, "input")],
                    "write {fail_at}"
                );
            }
        }
    }
    Ok(())
}

/// A dropped run cannot allow a later request to bypass an unresolved write.
#[tokio::test]
async fn overlapping_and_abandoned_session_runs_require_reopen() {
    use crate::{
        in_ram::InRAMStore,
        persistence::{Session, StoreError},
    };
    let store = Arc::new(InRAMStore::new());
    let session = Session::create(store.clone()).await.unwrap();
    let id = session.id();
    let agent = Agent::builder(client(), "model")
        .session(session)
        .build()
        .unwrap();
    {
        // The queued start cannot be confirmed in the first poll on a current-thread runtime.
        let mut first = Box::pin(agent.run("first"));
        assert!(futures_util::poll!(&mut first).is_pending());
        assert!(matches!(
            agent.run("competing").await,
            Err(AgentError::Session(StoreError::Busy(_)))
        ));
    }
    assert!(matches!(
        agent.run("abandoned").await,
        Err(AgentError::Session(StoreError::Busy(_)))
    ));
    agent.close().await.unwrap();
    let history = crate::persistence::load_trajectory(store.as_ref(), id.clone())
        .await
        .unwrap();
    assert_eq!(history.unfinished_runs().len(), 1);
    let session = Session::open(store, id).await.unwrap();
    assert!(session.memory().is_empty());
    session.close().await.unwrap();
}

/// A session exclusively supplies the initial context and recorder.
#[tokio::test]
async fn session_rejects_conflicting_memory_prompt_or_recorder() {
    use crate::{in_ram::InRAMStore, persistence::Session};
    let store = Arc::new(InRAMStore::new());
    let session = Session::create(store.clone()).await.unwrap();
    assert!(matches!(
        Agent::builder(client(), "model")
            .session(session)
            .memory(SharedMemory::default())
            .build(),
        Err(AgentError::Session(_))
    ));
    let session = Session::create(store.clone()).await.unwrap();
    assert!(matches!(
        Agent::builder(client(), "model")
            .session(session)
            .system_prompt("duplicate")
            .build(),
        Err(AgentError::Session(_))
    ));
    let session = Session::create(store).await.unwrap();
    assert!(matches!(
        EngineContext::from_session(client(), session, Default::default(), "model")
            .recorder(Arc::new(Writer::default()))
            .build(),
        Err(AgentError::DuplicateRecorder)
    ));
}

/// Session ownership must survive delegation regardless of setter order.
#[tokio::test]
async fn simple_builder_rejects_duplicate_sessions_and_session_recorders()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::{in_ram::InRAMStore, persistence::Session};
    let store = Arc::new(InRAMStore::new());
    let first = Session::create(store.clone()).await?;
    let second = Session::create(store.clone()).await?;
    assert!(matches!(
        Agent::builder(client(), "model")
            .session(first)
            .session(second)
            .build(),
        Err(AgentError::Session(_))
    ));

    let session = Session::create(store).await?;
    assert!(matches!(
        Agent::builder(client(), "model")
            .recorder(Arc::new(Writer::default()))
            .session(session)
            .build(),
        Err(AgentError::DuplicateRecorder)
    ));
    Ok(())
}

/// The first model request keeps each builder prompt ahead of the user input.
#[tokio::test]
async fn repeated_system_prompts_reach_the_model_in_order() -> Result<(), Box<dyn std::error::Error>>
{
    // The scripted client captures the messages at the provider boundary.
    let model = client();
    let requests = model.requests.clone();
    let agent = Agent::builder(model, "pro")
        .system_prompt("You are a helpful assistant.")
        .system_prompt("Keep your answers concise.")
        .build()?;
    agent.run("Hello").await?;

    let sent = requests.lock().map_err(|_| "request log poisoned")?;
    assert_eq!(
        sent.as_slice(),
        &[vec![
            Message::new(Role::System, "You are a helpful assistant."),
            Message::new(Role::System, "Keep your answers concise."),
            Message::new(Role::User, "Hello"),
        ]]
    );
    Ok(())
}

/// Validation must leave externally owned memory untouched on failure.
#[test]
fn duplicate_writers_and_poisoned_memory_fail_before_prompt_insertion() {
    let memory = SharedMemory::default();
    let writer = Arc::new(Writer::default());
    let result = Agent::builder(client(), "model")
        .memory(memory.clone())
        .system_prompt("seed")
        .recorder(writer.clone())
        .recorder(writer)
        .build();
    assert!(matches!(result, Err(AgentError::DuplicateRecorder)));
    assert!(memory.read().unwrap().is_empty());
    // Panic under a write guard to simulate an earlier failed owner.
    let poisoned = memory.clone();
    assert!(
        std::thread::spawn(move || {
            let _guard = poisoned.write().unwrap();
            panic!("inject poisoning")
        })
        .join()
        .is_err()
    );
    assert!(matches!(
        EngineContext::builder(client(), memory, Default::default(), "model").build(),
        Err(AgentError::Memory(_))
    ));
}

/// Simulate a hook that saved an old proposal and submits it after a final answer.
#[tokio::test]
async fn stale_reply_edit_fails_run_without_losing_confirmed_answer()
-> Result<(), Box<dyn std::error::Error>> {
    /// A detached proposal from the same context before the run began.
    struct LateEdit(crate::memory::ContextPatch);

    #[crate::async_trait]
    impl AgentHook for LateEdit {
        async fn after_llm_call(
            &self,
            _: &str,
            _: &Message,
            _: &crate::Memory,
            _ctx: &mut crate::HookContext<'_>,
        ) -> Result<Option<crate::memory::ContextPatch>, AgentError> {
            Ok(Some(self.0.clone()))
        }
    }

    let memory = SharedMemory::from(crate::Memory::from(vec![Message::new(
        Role::System,
        "seed",
    )]));
    let stale = memory
        .read()?
        .patch("late", vec![crate::memory::ContextOperation::Clear])?;
    let model = ScriptedStreamClient::new([super::test_support::final_answer_chunks("saved")]);
    let agent = Agent::builder(model, "m")
        .memory(memory)
        .hook(LateEdit(stale))
        .build()?;
    let (sender, mut events) = mpsc::unbounded_channel();
    assert!(matches!(
        agent.run_with_events("hi", sender).await,
        Err(AgentError::Context(crate::memory::ContextError::Stale))
    ));
    assert_eq!(
        agent
            .memory()
            .read()?
            .messages()
            .last()
            .and_then(|m| m.content.as_text()),
        Some("saved")
    );
    let mut failed = false;
    while let Some(event) = events.recv().await {
        match event {
            AgentEvent::RunFailed { .. } => failed = true,
            AgentEvent::RunCompleted { .. } => return Err("stale edit reported success".into()),
            AgentEvent::Done => {
                assert!(failed);
                assert!(events.recv().await.is_none());
                return Ok(());
            }
            _ => {}
        }
    }
    Err("missing Done".into())
}
