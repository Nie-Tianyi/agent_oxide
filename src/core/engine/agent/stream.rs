//! Consume provider deltas once, forwarding previews while retaining trailing usage.
//! Timeouts and incomplete streams fail before any assistant message is committed.

use super::{Agent, AgentError, AgentEvent, EventSender};
use crate::events::{AttemptFailure, FailureStage};
use crate::provider::{
    CompletionRequest, FinishReason, LLMClient, Message, Role, StreamChunk, ToolCall,
    ToolCallFunction, ToolCallKind, Usage,
};
use futures_util::StreamExt;
use std::collections::{BTreeMap, HashSet};
use std::time::Duration;
use tokio::sync::mpsc;

impl<C: LLMClient> Agent<C> {
    /// Open the SSE stream and assemble one complete assistant message.
    ///
    /// # Chunk handling
    ///
    /// [`emit_chunk_events`] forwards previews and feeds the accumulator.
    /// Without an event sender, feed it directly so that each chunk is
    /// ingested exactly once in either mode.
    ///
    /// A provider may send usage in a separate chunk after the finish reason.
    /// Drain to EOF before validating the response.  Each read has its own
    /// 120-second timeout, including the wait for trailing usage.
    pub(super) async fn stream_completion(
        &self,
        request: CompletionRequest,
        events: &EventSender,
        report: &mut AttemptFailure,
    ) -> Result<(Message, FinishReason), AgentError> {
        let mut stream = self.ctx.llm.stream(request).await?;
        report.stage = FailureStage::Stream;
        // ── Per-chunk timeout — prevents hanging forever on a stalled
        //    SSE connection.  120s is long enough for the provider to
        //    generate a very large token, but short enough that the user
        //    isn't waiting indefinitely.
        const STREAM_CHUNK_TIMEOUT_SECS: u64 = 120;

        // ── Inner loop: drain the SSE stream chunk by chunk ──
        let mut completion = CompletionStreamAccumulator::new();
        loop {
            let chunk_result = match tokio::time::timeout(
                Duration::from_secs(STREAM_CHUNK_TIMEOUT_SECS),
                stream.next(),
            )
            .await
            {
                Ok(Some(result)) => result,
                Ok(None) => break, // validate completion after draining usage
                Err(_elapsed) => {
                    tracing::error!(
                        timeout_secs = STREAM_CHUNK_TIMEOUT_SECS,
                        "SSE stream timed out — no chunk received from provider",
                    );
                    return Err(AgentError::StreamTimeout);
                }
            };
            let chunk = chunk_result?;
            if let Some(tx) = events.channel() {
                emit_chunk_events(tx, &chunk, &mut completion);
            } else {
                completion.ingest(&chunk);
            }
            report.usage = completion.usage.clone();
            report.reason = completion.finish_reason.clone();
        }
        report.stage = FailureStage::Validation;
        completion.finish()
    }
}

/// Accumulates incremental SSE deltas into a complete assistant [`Message`].
///
/// # Why this exists
///
/// The DeepSeek (and OpenAI-compatible) streaming API sends responses as
/// Server-Sent Events.  Each chunk carries a [`StreamChunk`] with a `delta`
/// field that contains **partial** updates:
///
/// | Delta field | Arrival pattern |
/// |-------------|-----------------|
/// | `content` | One or a few text tokens per chunk, concatenated in order |
/// | `reasoning_content` | Same as content, but for chain-of-thought |
/// | `tool_calls` | Fragmented — `id` and `name` may arrive in one chunk, |
/// |             | `arguments` dribble in over many subsequent chunks |
/// | `finish_reason` | `null` on every chunk except the final one |
///
/// # Tool-call fragmentation
///
/// This is the tricky part.  The provider sends tool calls incrementally:
///
/// ```text
/// Chunk 1:  delta.tool_calls[0] = { index: 0, id: "call_1", function.name: "read" }
/// Chunk 2:  delta.tool_calls[0] = { index: 0, function.arguments: "{\"file" }
/// Chunk 3:  delta.tool_calls[0] = { index: 0, function.arguments: "_path\": " }
/// Chunk 4:  delta.tool_calls[0] = { index: 0, function.arguments: "\"src/main.rs\"}" }
/// Chunk 5:  (final — finish_reason: "tool_calls")
/// ```
///
/// We key by `tc.index` (a `u32`), creating a [`ToolCallAccumulator`] on first
/// sight and appending argument fragments on subsequent chunks.  The `id` and
/// `name` are set once (first non-empty value wins — they're typically only
/// populated in the first chunk for a given index).
///
/// # `BTreeMap` ordering
///
/// A [`BTreeMap<u32, _>`] is used instead of [`HashMap`](std::collections::HashMap) so that when we
/// materialize the tool calls in [`CompletionStreamAccumulator::finish`], they are emitted
/// in the same order the LLM declared them.  Tool execution order matters:
/// the LLM may intend `tool[0]` to run before `tool[1]`.
struct CompletionStreamAccumulator {
    /// Usage-only chunks do not count as model choices.
    saw_choice: bool,
    /// Accumulated text content (the assistant's "answer" text).
    content: String,
    /// Accumulated reasoning / chain-of-thought text.
    reasoning: String,
    /// In-progress tool calls, keyed by the LLM-assigned index.
    tool_calls: BTreeMap<u32, ToolCallAccumulator>,
    /// The `finish_reason` from the terminal chunk; `None` until the
    /// final chunk arrives.
    finish_reason: Option<FinishReason>,
    /// Usage may arrive in a separate chunk after the terminal choice.
    usage: Option<Usage>,
    /// Indices of tool calls that have already been announced via a
    /// [`ToolCallStart`](AgentEvent::ToolCallStart) event.  Prevents
    /// duplicate announcements across multiple chunks for the same index.
    announced: HashSet<u32>,
}

/// Buffers incremental fields for a single tool call during streaming.
///
/// The SSE protocol fragments tool calls across multiple chunks —
/// `id` and `name` typically arrive in one chunk, while `arguments`
/// stream in as incremental JSON fragments over subsequent chunks.
struct ToolCallAccumulator {
    /// Provider identity for pairing the result.
    id: String,
    /// Function selected by the model.
    name: String,
    /// Raw argument fragments in arrival order.
    arguments: String,
}

impl CompletionStreamAccumulator {
    /// Start a response without a choice or a terminal reason.
    fn new() -> Self {
        Self {
            saw_choice: false,
            content: String::new(),
            reasoning: String::new(),
            tool_calls: BTreeMap::new(),
            finish_reason: None,
            usage: None,
            announced: HashSet::new(),
        }
    }

    /// Ingest one SSE chunk, appending its deltas to the internal buffers.
    ///
    /// Called once per chunk in the inner streaming loop.  For each
    /// [`choice`](StreamChunk::choices) in the chunk:
    ///
    /// - **Text content** and **reasoning** are appended verbatim to their
    ///   respective `String` buffers.  These are simple concatenations —
    ///   the provider sends them in display order.
    ///
    /// - **Tool calls** are merged by `index`.  A [`ToolCallAccumulator`] is
    ///   created on first encounter; subsequent chunks append `function.arguments`
    ///   fragments and overwrite `id`/`function.name` if the incoming chunk
    ///   carries non-empty values for those fields.
    ///
    /// - **`finish_reason`** is captured from the final chunk (it's `null` on
    ///   all intermediate chunks).  Only the last non-null value is retained.
    ///
    /// This method is deliberately infallible — SSE parse errors are handled
    /// upstream in `stream_completion`, and this is pure string accumulation.
    fn ingest(&mut self, chunk: &StreamChunk) {
        self.saw_choice |= !chunk.choices.is_empty();
        for choice in &chunk.choices {
            if let Some(ref c) = choice.delta.content {
                self.content.push_str(c);
            }
            if let Some(ref r) = choice.delta.reasoning_content {
                self.reasoning.push_str(r);
            }
            if let Some(ref tool_calls) = choice.delta.tool_calls {
                for tc in tool_calls {
                    let entry =
                        self.tool_calls
                            .entry(tc.index)
                            .or_insert_with(|| ToolCallAccumulator {
                                id: tc.id.clone(),
                                name: String::new(),
                                arguments: String::new(),
                            });
                    // id and name are typically set in the first chunk for a
                    // given index; subsequent chunks carry only argument fragments.
                    // Non-empty checks prevent clobbering with empty strings.
                    if !tc.id.is_empty() {
                        entry.id = tc.id.clone();
                    }
                    if !tc.function.name.is_empty() {
                        entry.name = tc.function.name.clone();
                    }
                    // Arguments are always appended — they arrive as JSON
                    // fragments spread across multiple chunks.
                    entry.arguments.push_str(&tc.function.arguments);
                }
            }
            // finish_reason is `null` on every intermediate chunk.  Only the
            // terminal chunk carries a value like `"stop"`, `"tool_calls"`,
            // or `"length"`.
            if let Some(ref fr) = choice.finish_reason {
                self.finish_reason = Some(fr.clone());
            }
        }
        if let Some(ref u) = chunk.usage {
            self.usage = Some(u.clone());
        }
    }

    /// Drain newly-announced `(id, name)` pairs since the last call.
    ///
    /// Called after [`ingest`](Self::ingest) in the streaming loop.  A tool call is
    /// "announceable" when its name is non-empty and its index has not
    /// yet been announced.  Once announced, an index is tracked in the
    /// [`announced`](CompletionStreamAccumulator::announced) set to prevent duplicates.
    fn take_announcements(&mut self) -> Vec<(String, String)> {
        let mut announcements = Vec::new();
        for (&idx, tc) in &self.tool_calls {
            if !tc.name.is_empty() && !self.announced.contains(&idx) {
                self.announced.insert(idx);
                announcements.push((tc.id.clone(), tc.name.clone()));
            }
        }
        announcements
    }

    /// Materialize all accumulated deltas into a single assistant [`Message`].
    ///
    /// Require an explicit terminal reason before committing any deltas.
    ///
    /// # Tool-call materialization
    ///
    /// The `BTreeMap<u32, ToolCallAccumulator>` is drained in index order,
    /// producing a `Vec<ToolCall>` where each entry has:
    /// - `index: 0` (set after draining — the field is not meaningful on
    ///   constructed messages, only for the provider protocol)
    /// - `id`, `function.name`, `function.arguments` — the fully accumulated values
    ///
    /// An empty tool-calls list is normalized to `None` (the provider
    /// distinguishes "no tool calls" from "empty tool-calls list").
    fn finish(self) -> Result<(Message, FinishReason), AgentError> {
        if !self.saw_choice {
            return Err(AgentError::NoChoices);
        }
        let reason = self.finish_reason.ok_or(AgentError::IncompleteStream)?;

        let tool_calls: Vec<ToolCall> = self
            .tool_calls
            .into_values()
            .map(|tool_call| ToolCall {
                index: 0,
                id: tool_call.id,
                kind: ToolCallKind::Function,
                function: ToolCallFunction {
                    name: tool_call.name,
                    arguments: tool_call.arguments,
                },
            })
            .collect();

        let tool_calls = if tool_calls.is_empty() {
            None
        } else {
            Some(tool_calls)
        };

        let msg = Message {
            role: Role::Assistant,
            content: self.content,
            reasoning_content: if self.reasoning.is_empty() {
                None
            } else {
                Some(self.reasoning)
            },
            tool_calls,
            tool_call_id: None,
            name: None,
        };
        Ok((msg, reason))
    }
}

// ── Event emission ────────────────────────────────────────────────────────────

/// Push per-chunk events to the TUI channel and update the accumulator.
///
/// This is the glue between the streaming pipeline and the user interface.
/// For each choice in the chunk:
///
/// - **`content` delta** → emits [`AgentEvent::Token`] so the TUI can render
///   text character-by-character as the model generates it.
/// - **`reasoning_content` delta** → emits [`AgentEvent::ReasoningToken`] for
///   chain-of-thought display (typically rendered in a collapsible section or
///   dimmed style in the TUI).
///
/// After emitting events, the chunk is passed to [`CompletionStreamAccumulator::ingest`]
/// so the full message can be materialized later.
///
/// # Why two paths?
///
/// The TUI needs **immediate** text for real-time rendering, but the agent
/// loop needs the **complete** message for tool-call extraction and memory
/// storage.  Events are fire-and-forget (the `let _ =` drops send errors
/// when the TUI has gone away), while accumulation is infallible.
///
/// When `tx` is `None` (library mode — no TUI attached), this function is
/// not called at all; the inner loop calls `completion.ingest()` directly to skip
/// the event-send overhead.
fn emit_chunk_events(
    tx: &mpsc::UnboundedSender<AgentEvent>,
    chunk: &StreamChunk,
    completion: &mut CompletionStreamAccumulator,
) {
    for choice in &chunk.choices {
        if let Some(ref c) = choice.delta.content {
            let _ = tx.send(AgentEvent::Token(c.clone()));
        }
        if let Some(ref r) = choice.delta.reasoning_content {
            let _ = tx.send(AgentEvent::ReasoningToken(r.clone()));
        }
    }
    completion.ingest(chunk);

    // Emit ToolCallStart for tool calls whose name just became known.
    // This gives the TUI immediate feedback — the tool name appears
    // with a spinner while arguments are still streaming in.
    for (id, name) in completion.take_announcements() {
        let _ = tx.send(AgentEvent::ToolCallStart { id, name });
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{ScriptedStreamClient, delta};
    use super::*;
    use crate::engine::EngineContext;
    use crate::events::EventKind;
    use crate::provider::{CompletionResponse, ProviderError};
    use std::sync::Arc;

    #[test]
    fn completion_without_finish_reason_is_incomplete() {
        let mut completion = CompletionStreamAccumulator::new();
        let chunk: StreamChunk = serde_json::from_str(
            r#"{"id":"1","object":"c","created":1,"model":"m","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}],"usage":null}"#,
        )
        .unwrap();
        completion.ingest(&chunk);
        assert!(matches!(
            completion.finish(),
            Err(AgentError::IncompleteStream)
        ));
    }

    #[test]
    fn completion_accumulates_trailing_usage() {
        let mut completion = CompletionStreamAccumulator::new();

        // Intermediate chunk — usage is null
        let chunk1: StreamChunk = serde_json::from_str(
            r#"{"id":"1","object":"c","created":1,"model":"m","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}],"usage":null}"#,
        )
        .unwrap();
        completion.ingest(&chunk1);
        assert!(completion.usage.is_none());

        // Final chunk — carries usage alongside finish_reason
        let chunk2: StreamChunk = serde_json::from_str(
            r#"{"id":"1","object":"c","created":1,"model":"m","choices":[{"index":0,"delta":{"content":""},"finish_reason":"stop"}],"usage":{"prompt_tokens":297,"completion_tokens":48,"total_tokens":345}}"#,
        )
        .unwrap();
        completion.ingest(&chunk2);
        let usage = completion.usage.as_ref().unwrap();
        assert_eq!(usage.prompt_tokens, 297);
        assert_eq!(usage.completion_tokens, 48);
        assert_eq!(usage.total_tokens, 345);
    }

    #[tokio::test]
    async fn stream_read_errors_survive_partial_output() {
        for error in [
            ProviderError::Parse("bad JSON".into()),
            ProviderError::http_message("disconnect"),
        ] {
            let chunks = vec![
                Ok(delta(serde_json::json!({"content":"partial"}), None)),
                Err(error),
            ];
            // A failed stream retains the user turn but no assistant preview.
            let store = Arc::new(crate::in_ram::InRAMStore::new());
            let session = crate::persistence::Session::create(store.clone())
                .await
                .unwrap();
            let id = session.id();
            let agent = Agent::builder(ScriptedStreamClient::new([chunks]), "test")
                .session(session)
                .streaming(true)
                .build()
                .unwrap();
            assert!(matches!(
                agent.run("hi").await,
                Err(AgentError::Provider(
                    ProviderError::Parse(_) | ProviderError::Http(_)
                ))
            ));
            assert_eq!(
                agent.memory().read().unwrap().messages(),
                [Message::new(Role::User, "hi")]
            );
            agent.close().await.unwrap();
            let history = crate::persistence::load_trajectory(store.as_ref(), id)
                .await
                .unwrap();
            assert_eq!(
                history.restore_memory().unwrap().messages(),
                [Message::new(Role::User, "hi")]
            );
            assert!(
                history
                    .events()
                    .any(|(_, event)| matches!(event.kind, EventKind::LlmFailed { step: 1, .. }))
            );
            assert!(matches!(
                history.events().last().unwrap().1.kind,
                EventKind::RunFinished { succeeded: false }
            ));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn stalled_stream_can_time_out_or_be_cancelled_without_committing_an_answer() {
        struct Stalled(Arc<tokio::sync::Notify>);
        impl LLMClient for Stalled {
            async fn generate(
                &self,
                _: CompletionRequest,
            ) -> Result<CompletionResponse, ProviderError> {
                unreachable!()
            }
            async fn stream(
                &self,
                _: CompletionRequest,
            ) -> Result<
                futures_util::stream::BoxStream<'static, Result<StreamChunk, ProviderError>>,
                ProviderError,
            > {
                self.0.notify_one();
                Ok(Box::pin(futures_util::stream::pending()))
            }
        }
        let entered = Arc::new(tokio::sync::Notify::new());
        let agent = Agent::builder(Stalled(entered.clone()), "m")
            .build()
            .unwrap();
        let start = tokio::time::Instant::now();
        assert!(matches!(
            agent.run("hi").await,
            Err(AgentError::StreamTimeout)
        ));
        assert_eq!(start.elapsed(), Duration::from_secs(120));
        assert_eq!(agent.memory().read().unwrap().len(), 1);

        // A command interrupts a stalled provider without a separately wired watch.
        // The next invocation should reach the provider and time out normally.
        let commands = agent.commands();
        let (cancelled, ()) = tokio::join!(agent.run("cancel"), async {
            tokio::task::yield_now().await;
            assert!(commands.send(crate::UserCommand::CancelGeneration).is_ok());
        });
        assert!(matches!(cancelled, Err(AgentError::Cancelled)));
        assert!(commands.send(crate::UserCommand::CancelGeneration).is_ok());
        assert!(matches!(
            agent.run("again").await,
            Err(AgentError::StreamTimeout)
        ));

        use crate::persistence::{Session, load_trajectory};
        let entered = Arc::new(tokio::sync::Notify::new());
        let store = Arc::new(crate::in_ram::InRAMStore::new());
        let session = Session::create(store.clone()).await.unwrap();
        let id = session.id();
        let (stop, signal) = tokio::sync::watch::channel(false);
        let agent = Agent::new(
            EngineContext::from_session(Stalled(entered.clone()), session, Default::default(), "m")
                .cancellation(signal)
                .build()
                .unwrap(),
        );
        let (tx, mut rx) = mpsc::unbounded_channel();
        let (result, ()) = tokio::join!(agent.run_with_events("cancel", tx), async {
            entered.notified().await;
            stop.send(true).unwrap();
        });
        assert!(matches!(result, Err(AgentError::Cancelled)));
        agent.close().await.unwrap();
        let mut events = Vec::new();
        while let Ok(event) = rx.try_recv() {
            events.push(event);
        }
        assert!(matches!(events.last(), Some(AgentEvent::Done)));
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, AgentEvent::Done))
                .count(),
            1
        );
        let history = load_trajectory(store.as_ref(), id).await.unwrap();
        assert!(history.unfinished_runs().is_empty());
        assert_eq!(
            history
                .events()
                .filter(|(_, event)| event.kind == EventKind::RunCancelled)
                .count(),
            1
        );
    }
}
