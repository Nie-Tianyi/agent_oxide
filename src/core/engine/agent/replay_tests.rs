//! Exercise interrupted runs, compaction and cold recovery across session stores.

use super::test_support::{
    RecordingTool, ScriptedClient, ScriptedStreamClient, delta, final_answer_chunks,
    plain_response, tool_chunk, usage_only,
};
use super::{Agent, AgentEvent, RunOutcome};
use crate::engine::{AgentHook, EngineContext};
use crate::events::EventKind;
use crate::memory::SharedMemory;
use crate::provider::{
    CompletionRequest, CompletionResponse, LLMClient, Message, ProviderError, Role, StreamChunk,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;

/// Exercise both registration paths together. The two scripts have different
/// provider types and replies, so a leaked override cannot pass unnoticed.
#[tokio::test]
async fn dedicated_hook_client_does_not_replace_the_default_client()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::{HookContext, ToolRegistry, observability::RunMetrics};

    /// Check the provider reply from a post-response callback.
    struct Probe {
        /// Expected answer identifies the client that handled the request.
        expected: &'static str,
    }
    #[crate::async_trait]
    impl AgentHook for Probe {
        async fn after_llm_call(
            &self,
            _: &str,
            _: &Message,
            _: &crate::Memory,
            ctx: &mut HookContext<'_>,
        ) -> Result<Option<crate::memory::ContextPatch>, crate::AgentError> {
            let reply = ctx
                .generate(CompletionRequest::new("flash", Vec::new()))
                .await?;
            let text = reply
                .choices
                .first()
                .and_then(|choice| choice.message.content.as_deref());
            assert_eq!(text, Some(self.expected));
            Ok(None)
        }
    }

    let main = ScriptedStreamClient::new([
        final_answer_chunks("answer"),
        vec![Ok(delta(
            serde_json::json!({"content":"shared"}),
            Some("stop"),
        ))],
    ]);
    let dedicated = ScriptedClient {
        responses: Mutex::new([plain_response("dedicated")].into()),
    };
    let metrics = Arc::new(RunMetrics::new());
    let context = EngineContext::builder(
        main,
        SharedMemory::default(),
        Arc::new(ToolRegistry::new()),
        "pro",
    )
    .hook_with_client(
        Probe {
            expected: "dedicated",
        },
        dedicated,
    )
    .hook(Probe { expected: "shared" })
    .metrics(metrics.clone())
    .streaming(true)
    .build()?;
    let agent = Agent::new(context);
    assert_eq!(agent.run("input").await?, "answer");
    assert_eq!(metrics.snapshot().auxiliary_calls, 2);
    agent.close().await?;
    Ok(())
}

/// Measure setup and teardown independently of the single allowed model step.
/// A failed auxiliary request is still observable when the hook handles it.
#[tokio::test]
async fn auxiliary_calls_preserve_order_usage_and_failure_on_replay()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::{
        HookContext,
        in_ram::InRAMStore,
        observability::{RunMetrics, RunSnapshot},
        persistence::{Session, load_trajectory},
    };

    /// Complete two startup requests and one failed profile request.
    struct BackgroundCalls;
    #[crate::async_trait]
    impl AgentHook for BackgroundCalls {
        async fn on_run_start(
            &self,
            _: &str,
            _: &str,
            _: &SharedMemory,
            ctx: &mut HookContext<'_>,
        ) {
            for model in ["first", "second"] {
                let request = CompletionRequest::new(model, Vec::new());
                assert!(ctx.generate(request).await.is_ok());
            }
        }

        async fn on_run_finish(
            &self,
            _: &str,
            _: &RunOutcome,
            _: &SharedMemory,
            ctx: &mut HookContext<'_>,
        ) {
            let request = CompletionRequest::new("small", Vec::new());
            assert!(matches!(
                ctx.generate(request).await,
                Err(ProviderError::InsufficientSystemResource)
            ));
        }
    }

    // Each successful auxiliary response reports three tokens.
    let auxiliary = ScriptedStreamClient::new([
        vec![Ok(usage_only())],
        vec![Ok(usage_only())],
        vec![Err(ProviderError::InsufficientSystemResource)],
    ]);
    let store = Arc::new(InRAMStore::new());
    let session = Session::create(store.clone()).await?;
    let session_id = session.id();
    let metrics = Arc::new(RunMetrics::new());
    let client = ScriptedStreamClient::new([final_answer_chunks("done")]);
    let agent = Agent::builder(client, "main")
        .streaming(true)
        .max_steps(1)
        .session(session)
        .metrics(metrics.clone())
        .hook_with_client(BackgroundCalls, auxiliary)
        .build()?;
    assert_eq!(agent.run("input").await?, "done");
    agent.close().await?;

    let history = load_trajectory(store.as_ref(), session_id).await?;
    let calls: Vec<_> = history
        .events()
        .filter_map(|(_, event)| match &event.kind {
            EventKind::Auxiliary(call) => {
                assert_eq!(call.purpose, std::any::type_name::<BackgroundCalls>());
                Some((call.model.as_str(), call.failed))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        calls,
        [("first", false), ("second", false), ("small", true)]
    );
    let live = metrics.snapshot();
    assert_eq!(
        (live.steps, live.llm_calls, live.auxiliary_calls),
        (1, 1, 3)
    );
    assert_eq!(
        (live.direct.total, live.auxiliary.total, live.totals().total),
        (0, 6, 6)
    );
    assert_eq!(
        live,
        RunSnapshot::from_events(history.events().map(|(_, event)| event))
    );
    Ok(())
}

/// Drop the run at two safe boundaries without giving the engine a
/// cancellation signal. Neither a summary nor a terminal may be invented.
#[tokio::test]
async fn interrupted_summary_and_finish_reopen_at_confirmed_context()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::{
        compact::MacroCompactHook,
        jsonl::JsonlStore,
        persistence::{Session, load_trajectory},
    };
    /// Both gates signal before waiting indefinitely.
    struct Gate(Arc<tokio::sync::Notify>);
    #[crate::async_trait]
    impl LLMClient for Gate {
        async fn generate(
            &self,
            _: CompletionRequest,
        ) -> Result<CompletionResponse, ProviderError> {
            self.0.notify_one();
            std::future::pending().await
        }
        async fn stream(
            &self,
            _: CompletionRequest,
        ) -> Result<
            futures_util::stream::BoxStream<'static, Result<StreamChunk, ProviderError>>,
            ProviderError,
        > {
            unreachable!()
        }
    }
    #[crate::async_trait]
    impl AgentHook for Gate {
        async fn on_run_finish(
            &self,
            _: &str,
            _: &RunOutcome,
            _: &SharedMemory,
            _ctx: &mut crate::HookContext<'_>,
        ) {
            self.0.notify_one();
            std::future::pending().await
        }
    }
    for summary in [true, false] {
        let root = tempfile::tempdir()?;
        let session = Session::create(Arc::new(JsonlStore::new(root.path()))).await?;
        let id = session.id();
        let entered = Arc::new(tokio::sync::Notify::new());
        let reason = if summary { "length" } else { "stop" };
        let client = ScriptedStreamClient::new([vec![
            Ok(delta(serde_json::json!({"content":"kept"}), Some(reason))),
            Ok(usage_only()),
        ]]);
        let builder = Agent::builder(client, "test")
            .session(session)
            .streaming(true);
        let gate = Gate(entered.clone());
        let agent = if summary {
            builder.hook_with_client(MacroCompactHook::new("summary", 1, 1), gate)
        } else {
            builder.hook(gate)
        }
        .build()?;
        let (sender, mut receiver) = mpsc::unbounded_channel();
        tokio::select! {
            ()=entered.notified()=>{},
            _=agent.run_with_events("input",sender)=>return Err("unexpected run result".into()),
        }
        let before = agent.memory().read()?;
        agent.close().await?;
        while let Ok(event) = receiver.try_recv() {
            assert!(!matches!(
                event,
                AgentEvent::Done | AgentEvent::RunCompleted { .. }
            ));
        }
        let store = Arc::new(JsonlStore::new(root.path()));
        let history = load_trajectory(store.as_ref(), id.clone()).await?;
        assert_eq!(history.unfinished_runs().len(), 1);
        assert!(
            !history
                .events()
                .any(|(_, event)| matches!(event.kind, EventKind::Auxiliary(_)))
        );
        assert_eq!(before.messages().len(), 2);
        for _ in 0..2 {
            let restored = Session::open(store.clone(), id.clone()).await?;
            assert_eq!(restored.memory().messages(), before.messages());
            assert_eq!(restored.memory().version(), before.version());
            restored.close().await?;
        }
    }
    Ok(())
}

/// Both provider modes restore system input, length continuations and usage.
/// Three tool steps in one run exercise repeated summary replacement.
/// Compare provider inputs against the replay prefix at every request.
#[tokio::test]
async fn cold_replay_preserves_original_tools_and_every_compacted_request()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::{
        compact::{MacroCompactHook, MicroCompactHook},
        jsonl::JsonlStore,
        persistence::{Session, load_trajectory},
    };
    for compact in [true, false] {
        let directory = tempfile::tempdir()?;
        let store = || Arc::new(JsonlStore::new(directory.path()));
        let session =
            Session::create_with_messages(store(), vec![Message::new(Role::System, "seed")])
                .await
                .unwrap();
        let id = session.id();
        let tool_step = || vec![Ok(tool_chunk(Some("tool_calls"))), Ok(usage_only())];
        let client = ScriptedStreamClient::new([
            tool_step(),
            tool_step(),
            tool_step(),
            final_answer_chunks("done"),
        ]);
        let requests = client.requests.clone();
        let metrics = Arc::new(crate::observability::RunMetrics::new());
        let mut builder = Agent::builder(client, "m")
            .metrics(metrics.clone())
            .session(session)
            .tool(RecordingTool(Default::default()));
        if compact {
            let summaries = ScriptedClient {
                responses: Mutex::new(["first", "second", "third"].map(plain_response).into()),
            };
            builder = builder
                .hook(MicroCompactHook::new(0, ["echo".to_owned()].into()))
                .hook_with_client(MacroCompactHook::new("cheap", 1, 1), summaries);
        }
        let agent = builder.build().unwrap();
        assert_eq!(agent.run("input").await.unwrap(), "done");
        let before = agent.memory().read().unwrap();
        agent.close().await.unwrap();
        let history = load_trajectory(store().as_ref(), id.clone()).await.unwrap();
        #[cfg(feature = "persistence-sqlite")]
        let history = crate::sqlite::tests::reopen_copy(&history).await?;
        let live = metrics.snapshot();
        assert_eq!(live.auxiliary_calls, if compact { 3 } else { 0 });
        assert_eq!(
            live,
            crate::observability::RunSnapshot::from_events(
                history.events().map(|(_, event)| event)
            )
        );
        let mut original = 0;
        let mut edits = Vec::new();
        let mut dispatch = 0;
        for (seq, event) in history.events() {
            match &event.kind {
                EventKind::Auxiliary(call) => {
                    assert_eq!(call.purpose, "compaction");
                    assert_eq!(call.model, "cheap");
                }
                EventKind::ToolResult { message, .. } => {
                    assert_eq!(message.body.content, "ok");
                    original += 1;
                }
                EventKind::ContextEdited(patch) => edits.push(patch.origin()),
                EventKind::LlmRequested {
                    context_version, ..
                } => {
                    let batches = history
                        .batches
                        .iter()
                        .take_while(|batch| batch.receipt().last.0.get() < seq)
                        .cloned()
                        .collect::<Vec<_>>();
                    let through = batches.last().unwrap().receipt().last;
                    let prefix = crate::persistence::Trajectory { through, batches }
                        .restore_memory()
                        .unwrap();
                    assert_eq!(prefix.version(), *context_version);
                    assert_eq!(prefix.messages(), requests.lock().unwrap()[dispatch]);
                    dispatch += 1;
                }
                _ => {}
            }
        }
        assert_eq!((original, dispatch), (3, 4));
        if compact {
            assert_eq!(edits, ["micro_compact", "macro_compact"].repeat(3));
            assert!(
                before
                    .messages()
                    .iter()
                    .any(|msg| msg.content.text_preview().contains("third"))
            );
        } else {
            assert!(edits.is_empty());
        }
        let session = Session::open(store(), id).await.unwrap();
        assert_eq!(before.references(), session.memory().references());
        assert_eq!(before.version(), session.memory().version());
        let client = ScriptedStreamClient::new([final_answer_chunks("again")]);
        let next = client.requests.clone();
        let resumed = Agent::builder(client, "m")
            .session(session)
            .build()
            .unwrap();
        resumed.run("next").await.unwrap();
        let mut expected = before.to_context_vec();
        expected.push(Message::new(Role::User, "next"));
        assert_eq!(next.lock().unwrap()[0], expected);
        resumed.close().await.unwrap();
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
    }
    Ok(())
}

#[tokio::test]
async fn jsonl_replays_a_tool_group_after_cold_open() {
    use crate::{jsonl::JsonlStore, persistence::Session};
    let directory = tempfile::tempdir().unwrap();
    let store = || Arc::new(JsonlStore::new(directory.path()));
    let session = Session::create(store()).await.unwrap();
    let id = session.id();
    let executed = Arc::new(AtomicBool::new(false));
    let client = ScriptedStreamClient::new([
        vec![Ok(tool_chunk(Some("tool_calls")))],
        final_answer_chunks("done"),
    ]);
    let agent = Agent::builder(client, "m")
        .session(session)
        .tool(RecordingTool(executed.clone()))
        .build()
        .unwrap();
    assert_eq!(agent.run("hi").await.unwrap(), "done");
    assert!(executed.load(Ordering::SeqCst));
    let before = agent.memory().read().unwrap();
    agent.close().await.unwrap();
    let session = Session::open(store(), id).await.unwrap();
    assert_eq!(session.memory().messages(), before.messages());
    session.close().await.unwrap();
}

#[tokio::test]
async fn session_reopens_with_original_context_and_continues_without_duplicate_prompt()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::{
        in_ram::InRAMStore,
        persistence::{Session, load_trajectory, restore_memory},
    };
    for streaming in [false, true] {
        exercise(Arc::new(InRAMStore::new()), streaming).await;
        #[cfg(feature = "persistence-sqlite")]
        {
            let directory = tempfile::tempdir()?;
            let store =
                crate::sqlite::SqliteStore::open(directory.path().join("sessions.db")).await?;
            exercise(Arc::new(store), streaming).await;
        }
        let directory = tempfile::tempdir()?;
        exercise(
            Arc::new(crate::jsonl::JsonlStore::new(directory.path())),
            streaming,
        )
        .await;
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
    }
    async fn exercise<S: crate::persistence::SessionStore>(store: Arc<S>, streaming: bool) {
        let session =
            Session::create_with_messages(store.clone(), vec![Message::new(Role::System, "seed")])
                .await
                .unwrap();
        let id = session.id();
        let mut partial = delta(serde_json::json!({"content":"partial"}), Some("length"));
        partial.usage = usage_only().usage;
        let client = ScriptedStreamClient::new([
            vec![Ok(partial)],
            vec![Ok(delta(
                serde_json::json!({"content":"end"}),
                Some("stop"),
            ))],
        ]);
        let agent = Agent::builder(client, "model")
            .session(session)
            .streaming(streaming)
            .build()
            .unwrap();
        // The caller sees a complete answer. Replay retains both provider messages.
        assert_eq!(agent.run("hi").await.unwrap(), "partialend");
        agent.flush().await.unwrap();
        let original = agent.memory().read().unwrap();
        agent.close().await.unwrap();
        let session = Session::open(store.clone(), id.clone()).await.unwrap();
        assert_eq!(session.memory().messages(), original.messages());
        assert_eq!(session.memory().usage_totals, original.usage_totals);
        assert_eq!(session.memory().usage_totals.missing, 1);
        assert!(session.memory().last_usage.is_none());
        let context = EngineContext::from_session(
            ScriptedStreamClient::new([final_answer_chunks("again")]),
            session,
            Default::default(),
            "model",
        )
        .build()
        .unwrap();
        let resumed = Agent::new(context);
        assert_eq!(resumed.run("next").await.unwrap(), "again");
        resumed.close().await.unwrap();
        let history = load_trajectory(store.as_ref(), id.clone()).await.unwrap();
        assert!(history.unfinished_runs().is_empty());
        let starts = history
            .events()
            .filter(|(_, event)| event.kind == EventKind::RunStarted)
            .map(|(_, event)| event.run_id)
            .collect::<Vec<_>>();
        assert_eq!(starts.len(), 2);
        assert_eq!(history.run(starts[1]).count(), 6);
        let restored = restore_memory(store.as_ref(), id).await.unwrap();
        assert_eq!(
            restored
                .messages()
                .iter()
                .map(|message| message.content.text_preview())
                .collect::<Vec<_>>(),
            ["seed", "hi", "partial", "end", "next", "again"]
        );
    }
    Ok(())
}

/// Mark the final reply. A second hook verifies publication order.
struct MarkReply {
    /// The second hook must see the first hook's edit.
    second: bool,
}

#[crate::async_trait]
impl AgentHook for MarkReply {
    async fn after_llm_call(
        &self,
        _: &str,
        response: &Message,
        memory: &crate::Memory,
        _ctx: &mut crate::HookContext<'_>,
    ) -> Result<Option<crate::memory::ContextPatch>, crate::AgentError> {
        // Only the final reply reaches this callback, never the pending tool request.
        assert_eq!(response.content, "done");
        assert_eq!(memory.messages().last(), Some(response));
        assert!(memory.messages().iter().any(|m| m.role == Role::Tool));
        if self.second {
            assert!(
                memory
                    .messages()
                    .iter()
                    .any(|m| m.content == "[reply] committed")
            );
            return Ok(None);
        }
        Ok(memory.system_patch("reply", "[reply]", vec!["[reply] committed".into()])?)
    }
}

/// Cold replay must reproduce the reply edit without another model step.
#[tokio::test]
async fn ordered_reply_edits_survive_cold_replay_and_idle_clear()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::{jsonl::JsonlStore, persistence::Session};
    let directory = tempfile::tempdir()?;
    let store = || Arc::new(JsonlStore::new(directory.path()));
    let session = Session::create(store()).await?;
    let id = session.id();
    let client = ScriptedStreamClient::new([
        vec![Ok(tool_chunk(Some("tool_calls")))],
        final_answer_chunks("done"),
    ]);
    let mut agent = Agent::builder(client, "m")
        .session(session)
        .tool(RecordingTool(Arc::new(AtomicBool::new(false))))
        .hook(MarkReply { second: false })
        .hook(MarkReply { second: true })
        .build()?;
    assert_eq!(agent.run("hi").await?, "done");
    let live = agent.memory().read()?;
    assert!(
        live.messages()
            .iter()
            .any(|m| m.content == "[reply] committed")
    );
    let idle = live
        .system_patch("idle", "[idle]", vec!["[idle] committed".into()])?
        .ok_or("missing idle patch")?;
    agent.memory_mut().apply_patch(idle.clone()).await?;
    assert!(matches!(
        agent.memory_mut().apply_patch(idle).await,
        Err(crate::AgentError::Context(
            crate::memory::ContextError::Stale
        ))
    ));
    let edited = agent.memory().read()?;
    agent.close().await?;
    let restored = Session::open(store(), id).await?;
    assert_eq!(restored.memory().messages(), edited.messages());
    assert_eq!(restored.memory().version(), edited.version());
    let mut resumed = Agent::builder(super::test_support::client(), "m")
        .session(restored)
        .build()?;
    resumed.memory_mut().clear().await?;
    assert!(resumed.memory().read()?.is_empty());
    assert!(!edited.is_empty());
    resumed.close().await?;
    Ok(())
}

/// Reopen each supported store and inspect the next request seen by a text-only mock.
#[tokio::test]
async fn image_history_survives_session_reopen_and_follow_up()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::{
        ContentBlock, Image, MessageContent,
        persistence::{Session, SessionStore},
    };
    /// The first run records the structured payload. The second run sends it again.
    async fn exercise<S: SessionStore>(store: Arc<S>) -> Result<(), Box<dyn std::error::Error>> {
        let session = Session::create(store.clone()).await?;
        let id = session.id();
        let content = MessageContent::blocks(vec![
            ContentBlock::image(Image::from_bytes(b"GIF89a")?),
            ContentBlock::text("what?"),
        ])?;
        let agent = Agent::builder(
            ScriptedStreamClient::new([final_answer_chunks("chart")]),
            "model",
        )
        .session(session)
        .build()?;
        let (tx, mut events) = mpsc::unbounded_channel();
        assert_eq!(agent.run_with_events(content.clone(), tx).await?, "chart");
        assert!(
            matches!(events.recv().await,Some(AgentEvent::RunStarted{user_input,..}) if user_input=="[Image]what?")
        );
        agent.close().await?;
        let resumed = Session::open(store, id).await?;
        let client = ScriptedStreamClient::new([final_answer_chunks("blue")]);
        let requests = client.requests.clone();
        let agent = Agent::builder(client, "model").session(resumed).build()?;
        assert_eq!(agent.run("color?").await?, "blue");
        agent.close().await?;
        let sent = requests.lock().map_err(|_| "request log poisoned")?;
        assert_eq!(sent[0][0].content, content);
        assert_eq!(sent[0][2].content, "color?");
        Ok(())
    }
    exercise(Arc::new(crate::in_ram::InRAMStore::new())).await?;
    let directory = tempfile::tempdir()?;
    exercise(Arc::new(crate::jsonl::JsonlStore::new(directory.path()))).await?;
    #[cfg(feature = "persistence-sqlite")]
    exercise(Arc::new(
        crate::sqlite::SqliteStore::open(directory.path().join("images.db")).await?,
    ))
    .await?;
    Ok(())
}
