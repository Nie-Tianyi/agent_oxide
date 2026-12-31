//! Offline fixtures exercise both physical stores, grouping, filtering and
//! the actual loopback HTTP boundary. No provider or tool is invoked.
use super::*;
use agent_oxide::{
    ContentBlock, FinishReason, Image, Message, MessageContent, Role, ToolCall, Usage,
    events::{
        AttemptFailure, BatchId, ChildRun, EngineEvent, EventKind, FailureStage, RecordedMessage,
        TokenTotals, ToolExecution, ToolStatus,
    },
    memory::ContextOperation,
    persistence::{
        BodyPolicy, OpenWriterRequest, RecordBatch, Session, SessionRecord, SessionStore,
        SessionWriter, Trajectory, jsonl::JsonlStore, sqlite::SqliteStore,
    },
};
use serde_json::json;
use std::{num::NonZeroUsize, sync::Arc, time::Duration};

/// Keep setup failures visible to the test runner.
type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

/// Build two tool requests with one stream retry. The second result completes
/// first, so pairing by arrival order would associate both outputs incorrectly.
fn fixture(id: &SessionId, run: RunId) -> TestResult<Vec<RecordBatch>> {
    let request = |name: &str, path: &str| -> Result<ToolCall, serde_json::Error> {
        serde_json::from_value(
            json!({"id":name, "function":{"name":name, "arguments":json!({"path":path}).to_string()}}),
        )
    };
    let assistant = RecordedMessage::new(Message::assistant_with_tools(
        "",
        vec![
            request("list_directory", "src/")?,
            request("read_file", "Cargo.toml")?,
        ],
    ));
    let seed = SessionRecord::SessionCreated(Arc::from([RecordedMessage::new(Message::new(
        Role::System,
        "你是一名 Rust 开发助手。请基于实际文件回答问题。",
    ))]));
    let first = RecordBatch::new(id.clone(), BatchId::fresh(), 0, vec![seed])?;
    let mut records = vec![SessionRecord::Renamed("分析项目架构".into())];
    let mut push = |run_id, kind| {
        records.push(SessionRecord::Execution(EngineEvent {
            session_id: id.clone(),
            run_id,
            kind,
        }))
    };
    let dispatch = |step, attempt| EventKind::LlmRequested {
        model: "deepseek-v4-pro".into(),
        step,
        attempt,
        streaming: true,
        max_tokens: Some(4096),
        reasoning_effort: None,
        tool_count: 2,
        // A committed tool group advances the version once, for all three messages.
        context_version: if step == 1 { 1 } else { 2 },
        context_len: if step == 1 { 2 } else { 5 },
    };
    let two = NonZeroUsize::new(2).ok_or("invalid step")?;
    push(run, EventKind::RunStarted);
    push(
        run,
        EventKind::Input {
            hint: false,
            message: RecordedMessage::new(Message::new(
                Role::User,
                "帮我分析一下这个 Rust 项目的整体架构，重点说明各个模块之间的关系。",
            )),
        },
    );
    push(run, EventKind::StepStarted(NonZeroUsize::MIN));
    push(run, dispatch(1, NonZeroUsize::MIN));
    push(
        run,
        EventKind::LlmCompleted {
            step: 1,
            elapsed: Duration::from_millis(1240),
            reason: FinishReason::ToolCalls,
            usage: Some(Usage {
                prompt_tokens: 720,
                completion_tokens: 100,
                total_tokens: 820,
            }),
            message: assistant.clone(),
        },
    );
    for name in ["list_directory", "read_file"] {
        push(
            run,
            EventKind::ToolIntent {
                request: assistant.id,
                call_id: name.into(),
            },
        );
    }
    for (name, output, duration) in [
        (
            "read_file",
            "[workspace]\nmembers = [\"agent_oxide-macros\"]",
            3,
        ),
        ("list_directory", "core/\nextensions/\nlib.rs", 12),
    ] {
        push(
            run,
            EventKind::ToolResult {
                request: assistant.id,
                status: ToolStatus::Succeeded,
                message: RecordedMessage::new(Message::tool_result(name, output)),
                execution: ToolExecution {
                    elapsed: Some(Duration::from_millis(duration)),
                    interventions: vec![],
                    child: (duration == 12).then(|| ChildRun {
                        run_id: RunId::fresh(),
                        succeeded: true,
                        attempts: 1,
                        steps: 1,
                        tokens: TokenTotals {
                            total: 25,
                            prompt: 20,
                            completion: 5,
                            missing: 0,
                        },
                    }),
                },
            },
        );
    }
    push(run, EventKind::ToolGroupCommitted(assistant.id));
    push(run, EventKind::StepStarted(two));
    push(run, dispatch(2, NonZeroUsize::MIN));
    push(
        run,
        EventKind::LlmFailed {
            step: 2,
            failure: AttemptFailure {
                stage: FailureStage::Stream,
                elapsed: Duration::from_millis(562),
                backoff: Some(Duration::from_secs(1)),
                reason: None,
                usage: None,
            },
        },
    );
    push(run, dispatch(2, two));
    push(
        run,
        EventKind::LlmCompleted {
            step: 2,
            elapsed: Duration::from_millis(1860),
            reason: FinishReason::Stop,
            usage: Some(Usage {
                prompt_tokens: 940,
                completion_tokens: 320,
                total_tokens: 1260,
            }),
            message: RecordedMessage::new(Message::new(
                Role::Assistant,
                "Agent Oxide 是一个模块化的 Rust Agent 框架。项目将核心引擎与可选能力分开，通过统一的接口组合使用。\n\n### 核心模块\n\n| 模块 | 职责 |\n| --- | --- |\n| `provider` | 定义模型调用接口 |\n| `engine` | 驱动推理与工具调用 |\n| `persistence` | 保存会话并支持回放 |\n\n```rust\nlet store = JsonlStore::default();\n```",
            )),
        },
    );
    push(run, EventKind::RunFinished { succeeded: true });
    let next = RunId::fresh();
    push(next, EventKind::RunStarted);
    push(
        next,
        EventKind::Input {
            hint: false,
            message: RecordedMessage::new(Message::new(Role::User, "哪些模块适合独立扩展？")),
        },
    );
    push(next, EventKind::RunCancelled);
    push(RunId::fresh(), EventKind::RunStarted);
    Ok(vec![
        first,
        RecordBatch::new(id.clone(), BatchId::fresh(), 1, records)?,
    ])
}

/// Publish the same record IDs and sequence boundaries on either backend.
async fn write<S: SessionStore>(store: &S, batches: &[RecordBatch]) -> TestResult {
    let (first, rest) = batches.split_first().ok_or("missing seed")?;
    let mut writer = store
        .open_writer(OpenWriterRequest::CreateNew(first.clone()))
        .await?;
    for batch in rest {
        writer.append_batch(batch).await?;
    }
    writer.close().await?;
    Ok(())
}

/// Both views and the per-run endpoint share one projection and reducer.
#[tokio::test]
async fn identical_backends_preserve_order_retries_unknown_usage_and_partial_runs() -> TestResult {
    let root = tempfile::tempdir()?;
    let database = root.path().join("sessions.db");
    let id = SessionId::fresh();
    let run = RunId::fresh();
    let batches = fixture(&id, run)?;
    write(&JsonlStore::new(root.path()), &batches).await?;
    write(&SqliteStore::open(&database).await?, &batches).await?;
    let files = Source::directory(root.path());
    let sqlite = Source::open(database).await?;
    let history = files.load(id.clone()).await?;
    // Verify that the synthetic history also obeys the engine's replay rules.
    assert_eq!(history.restore_memory()?.len(), 7);
    let session = project::view(&history, None)?;
    assert_eq!(session, project::view(&sqlite.load(id).await?, None)?);
    let focus = project::view(&history, Some(run))?;
    assert_eq!(focus, session["entries"][0]);
    assert_eq!(focus["retries"], 1);
    assert_eq!(focus["tokens"]["missing"], 1);
    assert_eq!(focus["direct"]["total"], 2080);
    assert_eq!(focus["children"]["total"], 25);
    let calls = &focus["nodes"][2]["tools"];
    assert_eq!(calls[0]["result"]["call_id"], "list_directory");
    assert_eq!(calls[1]["result"]["call_id"], "read_file");
    assert!(calls[1]["seq"].as_u64() < calls[0]["seq"].as_u64());
    assert_eq!(session["entries"][1]["status"], "cancelled");
    assert_eq!(session["entries"][2]["status"], "unfinished");
    assert!(matches!(
        project::view(&history, Some(RunId::fresh())),
        Err(ViewerError::Missing)
    ));
    Ok(())
}

/// Adjacent assistant messages can reuse a provider call ID. Rejecting one
/// does not settle the next, even if the second call already has intent.
#[test]
fn rejected_then_pending_calls_with_reused_ids_stay_distinct() -> TestResult {
    let id = SessionId::fresh();
    let run_id = RunId::fresh();
    let seed = RecordBatch::new(
        id.clone(),
        BatchId::fresh(),
        0,
        vec![SessionRecord::SessionCreated(Arc::from([]))],
    )?;
    let mut events = vec![EventKind::RunStarted];
    for number in 1..=2 {
        let step = NonZeroUsize::new(number).ok_or("invalid step")?;
        let call = serde_json::from_value(json!({
            "id":"same", "function":{"name":"lookup","arguments":"{}"}
        }))?;
        let message = RecordedMessage::new(Message::assistant_with_tools("", vec![call]));
        let request = message.id;
        events.push(EventKind::StepStarted(step));
        events.push(EventKind::LlmRequested {
            step: number,
            attempt: NonZeroUsize::MIN,
            model: "offline".into(),
            context_len: (number - 1) * 2,
            context_version: (number - 1) as u64,
            tool_count: 1,
            max_tokens: None,
            reasoning_effort: None,
            streaming: false,
        });
        events.push(EventKind::LlmCompleted {
            step: number,
            message,
            reason: FinishReason::ToolCalls,
            elapsed: Duration::ZERO,
            usage: None,
        });
        if number == 1 {
            events.push(EventKind::ToolResult {
                request,
                status: ToolStatus::Rejected,
                message: RecordedMessage::new(Message::tool_result("same", "denied")),
                execution: ToolExecution {
                    elapsed: None,
                    interventions: vec![],
                    child: None,
                },
            });
            events.push(EventKind::ToolGroupCommitted(request));
        } else {
            events.push(EventKind::ToolIntent {
                request,
                call_id: "same".into(),
            });
        }
    }
    let records = events
        .into_iter()
        .map(|kind| {
            SessionRecord::Execution(EngineEvent {
                session_id: id.clone(),
                run_id,
                kind,
            })
        })
        .collect();
    let batch = RecordBatch::new(id, BatchId::fresh(), 1, records)?;
    let history = Trajectory {
        through: batch.receipt().last,
        batches: vec![seed, batch],
    };
    let run = project::view(&history, Some(run_id))?;
    assert_eq!(run["status"], "unfinished");
    assert_eq!(run["rejected"], 1);
    assert_eq!(run["tool_calls"], 0);
    assert_eq!(run["nodes"][1]["tools"][0]["status"], "rejected");
    let pending = &run["nodes"][3]["tools"][0];
    assert!(pending["intent"].is_number());
    assert!(pending["result"].is_null());
    Ok(())
}

/// Keep Markdown tables and code, but never interpolate HTML, active links,
/// remote images or signed URLs into the viewer's markup.
#[tokio::test]
async fn untrusted_content_and_idle_edits_are_projected_without_active_markup() -> TestResult {
    let root = tempfile::tempdir()?;
    let store = Arc::new(JsonlStore::new(root.path()));
    let image = Image::from_url("https://example.com/private?secret=private-signature")?;
    let blocks = MessageContent::blocks(vec![
        ContentBlock::text(
            "<script>danger()</script>\n\n**safe** [go](javascript:bad) ![alt](https://example.com/remote)\n\n|x|\n|-|\n|`value`|",
        ),
        ContentBlock::image(image),
        ContentBlock::image(Image::from_bytes(b"GIF89a")?),
    ])?;
    let session = Session::create_with_messages(
        store.clone(),
        vec![Message::with_content(Role::User, blocks)?],
    )
    .await?;
    let id = session.id();
    let patch = session
        .memory()
        .patch("test", vec![ContextOperation::Clear])?;
    session.close().await?;
    let mut writer = store
        .open_writer(OpenWriterRequest::Resume(id.clone()))
        .await?;
    let event = EngineEvent {
        session_id: id.clone(),
        run_id: RunId::fresh(),
        kind: EventKind::ContextEdited(Arc::new(patch)),
    };
    writer
        .append_batch(&RecordBatch::new(
            id.clone(),
            BatchId::fresh(),
            1,
            vec![SessionRecord::Execution(event)],
        )?)
        .await?;
    writer.close().await?;
    let history: Trajectory = Source::directory(root.path()).load(id).await?;
    let view = project::view(&history, None)?;
    let html = view["initial"][0]["blocks"][0]["html"]
        .as_str()
        .ok_or("missing html")?;
    for active in ["<script", "href=", "<img", "javascript:", "example.com"] {
        assert!(!html.contains(active));
    }
    assert!(
        html.contains("<strong>safe</strong>")
            && html.contains("<table>")
            && html.contains("<code>value</code>")
    );
    assert!(!view.to_string().contains("private-signature"));
    assert_eq!(view["initial"][0]["blocks"][2]["image"], "inline");
    assert_eq!(view["entries"][0]["changes"][0]["op"], "clear");
    Ok(())
}

/// A damaged file and a writer lease must not suppress a masked archive.
#[tokio::test]
async fn catalog_isolates_busy_files_corruption_and_single_file_scope() -> TestResult {
    let root = tempfile::tempdir()?;
    let store = Arc::new(JsonlStore::new(root.path()));
    let busy = Session::create(store.clone()).await?;
    let archive = Session::create_with_policy(
        store,
        vec![Message::new(Role::System, "secret")],
        BodyPolicy::Mask,
    )
    .await?;
    let id = archive.id();
    archive.close().await?;
    let file = |id: &SessionId| root.path().join(format!("{}.jsonl", id.as_str()));
    std::fs::write(file(&SessionId::fresh()), b"broken\n")?;
    let page = Source::directory(root.path()).page(None).await?;
    let entries = page["sessions"].as_array().ok_or("missing listing")?;
    assert_eq!(entries.len(), 3);
    // Both diagnostics are available even if the language changes after paging.
    let failures: Vec<_> = entries
        .iter()
        .filter(|item| item["error"].is_string())
        .collect();
    assert_eq!(failures.len(), 2);
    for failure in failures {
        assert!(failure["error_en"].is_string());
        assert!(!failure.to_string().contains("broken"));
    }
    let single = Source::open(file(&id)).await?;
    assert_eq!(single.page(None).await?["sessions"][0]["id"], id.as_str());
    assert!(matches!(
        single.load(busy.id()).await,
        Err(ViewerError::Missing)
    ));
    let view = project::view(&single.load(id).await?, None)?;
    assert_eq!(view["origin"], "masked");
    assert!(!view.to_string().contains("secret"));
    busy.close().await?;
    Ok(())
}

/// Exercise host, origin and custom-header checks through a real TCP listener.
#[tokio::test]
async fn loopback_serves_bundled_views_and_rejects_cross_site_reads() -> TestResult {
    let root = tempfile::tempdir()?;
    let id = SessionId::fresh();
    let run = RunId::fresh();
    write(&JsonlStore::new(root.path()), &fixture(&id, run)?).await?;
    let listener = TcpListener::bind(("127.0.0.1", 0)).await?;
    let address = listener.local_addr()?;
    let app = router(Source::directory(root.path()), address);
    let task = tokio::spawn(async move { axum::serve(listener, app).await });
    let client = reqwest::Client::builder().no_proxy().build()?;
    let url = format!("http://{address}");
    let api = format!("{url}/api/sessions");
    let get = |path: &str| {
        client
            .get(format!("{api}{path}"))
            .header("x-oxide-viewer", "1")
    };
    let page = client.get(&url).send().await?.error_for_status()?;
    assert_eq!(page.headers()["cache-control"], "no-store");
    assert!(
        page.headers()["content-security-policy"]
            .to_str()?
            .contains("default-src 'none'")
    );
    // Preferences must initialize before the stylesheet can paint the page.
    let html = page.text().await?;
    let preferences = html.find("/i18n.js").ok_or("missing language bundle")?;
    assert!(preferences < html.find("/viewer.css").ok_or("missing stylesheet")?);
    let bundle = client
        .get(format!("{url}/i18n.js"))
        .send()
        .await?
        .error_for_status()?;
    assert_eq!(
        bundle.headers()["content-type"],
        "text/javascript; charset=utf-8"
    );
    assert_eq!(client.get(&api).send().await?.status(), 403);
    assert_eq!(
        get("").header("host", "example.com").send().await?.status(),
        403
    );
    assert_eq!(
        get("")
            .header("origin", "https://example.com")
            .send()
            .await?
            .status(),
        403
    );
    // Each failure includes both safe messages without disclosing the input.
    let invalid = get("/not-a-uuid").send().await?;
    assert_eq!(invalid.status(), 400);
    assert_eq!(
        invalid.json::<Value>().await?,
        json!({"error": "标识符无效", "error_en": "Invalid identifier."})
    );
    let path = format!("/{}", id.as_str());
    let history = get(&path)
        .send()
        .await?
        .error_for_status()?
        .json::<Value>()
        .await?;
    let focused = get(&format!("{path}/runs/{run}"))
        .send()
        .await?
        .error_for_status()?
        .json::<Value>()
        .await?;
    assert_eq!(history["entries"][0], focused);
    task.abort();
    Ok(())
}
