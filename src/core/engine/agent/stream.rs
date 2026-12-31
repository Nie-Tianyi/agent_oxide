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
#[cfg(test)]
use std::time::Duration;
#[cfg(test)]
use tokio::sync::mpsc;

impl<C: LLMClient> Agent<C> {
    /// Open the SSE stream and assemble one complete assistant message.
    ///
    /// # Chunk handling
    ///
    /// Validate the selected delta before publishing previews.
    ///
    /// A provider may send usage in a separate chunk after the finish reason.
    /// Drain to EOF before validating the response.  Each read has its own
    /// configurable idle timeout, including the wait for trailing usage.
    pub(super) async fn stream_completion(
        &self,
        request: CompletionRequest,
        events: &EventSender,
        report: &mut AttemptFailure,
    ) -> Result<(Message, FinishReason), AgentError> {
        let mut stream = self
            .ctx
            .policy
            .request(self.ctx.llm.stream(request))
            .await?;
        report.stage = FailureStage::Stream;
        let idle_limit = self.ctx.policy.stream_idle_timeout;
        let mut completion = CompletionStreamAccumulator::new();
        loop {
            let chunk_result = match tokio::time::timeout(idle_limit, stream.next()).await {
                Ok(Some(result)) => result,
                Ok(None) => break, // validate completion after draining usage
                Err(_elapsed) => {
                    tracing::error!(
                        ?idle_limit,
                        "SSE stream timed out — no chunk received from provider",
                    );
                    return Err(AgentError::StreamTimeout);
                }
            };
            let chunk = chunk_result?;
            completion.ingest(&chunk)?;
            if events.channel().is_some() {
                emit_chunk_events(events, &chunk, &mut completion);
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
/// `name` must agree across all non-empty fragments. A sorted map keeps
/// request order in memory even when tool executions finish out of order.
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

    /// Consume only choice zero. Reject conflicting tool identities before
    /// announcing any part of this frame. Usage-only trailers remain valid.
    fn ingest(&mut self, chunk: &StreamChunk) -> Result<(), AgentError> {
        for choice in chunk.choices.iter().filter(|choice| choice.index == 0) {
            if self.finish_reason.is_some() {
                return Err(
                    crate::ProviderError::Parse("choice after terminal frame".into()).into(),
                );
            }
            self.saw_choice = true;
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
                                id: String::new(),
                                name: String::new(),
                                arguments: String::new(),
                            });
                    if (!entry.id.is_empty() && !tc.id.is_empty() && entry.id != tc.id)
                        || (!entry.name.is_empty()
                            && !tc.function.name.is_empty()
                            && entry.name != tc.function.name)
                    {
                        return Err(AgentError::InvalidToolCall {
                            index: tc.index as usize,
                            reason: "tool identity changed during streaming",
                        });
                    }
                    if entry.id.is_empty() {
                        entry.id.push_str(&tc.id);
                    }
                    if entry.name.is_empty() {
                        entry.name.push_str(&tc.function.name);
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
        Ok(())
    }

    /// Drain newly-announced `(id, name)` pairs since the last call.
    ///
    /// Called after [`ingest`](Self::ingest) in the streaming loop.  A tool call is
    /// "announceable" when its ID and name are non-empty and its index has not
    /// yet been announced.  Once announced, an index is tracked in the
    /// [`announced`](CompletionStreamAccumulator::announced) set to prevent duplicates.
    fn take_announcements(&mut self) -> Vec<(String, String)> {
        let mut announcements = Vec::new();
        for (&idx, tc) in &self.tool_calls {
            if !tc.id.is_empty() && !tc.name.is_empty() && !self.announced.contains(&idx) {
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
            content: self.content.into(),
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

/// Announce only accepted choice-zero deltas and newly identified tools.
/// UI disconnection does not interrupt the model request.
fn emit_chunk_events(
    events: &EventSender,
    chunk: &StreamChunk,
    completion: &mut CompletionStreamAccumulator,
) {
    for choice in chunk.choices.iter().filter(|choice| choice.index == 0) {
        if let Some(ref c) = choice.delta.content {
            events.preview(|| AgentEvent::Token(c.clone()));
        }
        if let Some(ref r) = choice.delta.reasoning_content {
            events.preview(|| AgentEvent::ReasoningToken(r.clone()));
        }
    }

    // Emit ToolCallStart for tool calls whose name just became known.
    // This gives the TUI immediate feedback — the tool name appears
    // with a spinner while arguments are still streaming in.
    for (id, name) in completion.take_announcements() {
        events.send(|| AgentEvent::ToolCallStart { id, name });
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

    /// A provider cannot change a declared tool or append to a finished answer.
    #[test]
    fn conflicting_tool_identity_and_late_content_fail() -> Result<(), AgentError> {
        let mut completion = CompletionStreamAccumulator::new();
        let mut call = super::super::test_support::tool_chunk(None);
        completion.ingest(&call)?;
        call.choices[0]
            .delta
            .tool_calls
            .as_mut()
            .ok_or(AgentError::NoChoices)?[0]
            .id = "changed".into();
        assert!(matches!(
            completion.ingest(&call),
            Err(AgentError::InvalidToolCall { .. })
        ));
        let mut answer = CompletionStreamAccumulator::new();
        let stop = delta(serde_json::json!({"content":"end"}), Some("stop"));
        answer.ingest(&stop)?;
        assert!(answer.ingest(&stop).is_err());
        Ok(())
    }

    #[test]
    fn completion_without_finish_reason_is_incomplete() {
        let mut completion = CompletionStreamAccumulator::new();
        let chunk: StreamChunk = serde_json::from_str(
            r#"{"id":"1","object":"c","created":1,"model":"m","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}],"usage":null}"#,
        )
        .unwrap();
        assert!(completion.ingest(&chunk).is_ok());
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
        assert!(completion.ingest(&chunk1).is_ok());
        assert!(completion.usage.is_none());

        // Final chunk — carries usage alongside finish_reason
        let chunk2: StreamChunk = serde_json::from_str(
            r#"{"id":"1","object":"c","created":1,"model":"m","choices":[{"index":0,"delta":{"content":""},"finish_reason":"stop"}],"usage":{"prompt_tokens":297,"completion_tokens":48,"total_tokens":345}}"#,
        )
        .unwrap();
        assert!(completion.ingest(&chunk2).is_ok());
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
            let store = Arc::new(crate::persistence::in_ram::InRAMStore::new());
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
    async fn stalled_stream_can_time_out_or_be_cancelled_without_committing_an_answer()
    -> Result<(), Box<dyn std::error::Error>> {
        struct Stalled(Arc<tokio::sync::Notify>);
        #[crate::async_trait]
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
        let agent = Agent::builder(Stalled(entered.clone()), "m").build()?;
        let start = tokio::time::Instant::now();
        assert!(matches!(
            agent.run("hi").await,
            Err(AgentError::StreamTimeout)
        ));
        assert_eq!(start.elapsed(), Duration::from_secs(120));
        assert_eq!(agent.memory().read()?.len(), 1);

        // A custom idle limit starts only after opening the stream.
        let custom = Agent::builder(Stalled(entered.clone()), "m")
            .execution_policy(crate::ExecutionPolicy {
                stream_idle_timeout: Duration::from_secs(4),
                ..Default::default()
            })
            .build()?;
        let custom_start = tokio::time::Instant::now();
        assert!(matches!(
            custom.run("idle").await,
            Err(AgentError::StreamTimeout)
        ));
        assert_eq!(custom_start.elapsed(), Duration::from_secs(4));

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

        use crate::persistence::{Session, in_ram::InRAMStore, load_trajectory};
        let entered = Arc::new(tokio::sync::Notify::new());
        let store = Arc::new(InRAMStore::new());
        let session = Session::create(store.clone()).await?;
        let id = session.id();
        let (stop, signal) = tokio::sync::watch::channel(false);
        let agent = Agent::new(
            EngineContext::from_session(Stalled(entered.clone()), session, Default::default(), "m")
                .cancellation(signal)
                .build()?,
        );
        let (tx, mut rx) = mpsc::unbounded_channel();
        let (result, ()) = tokio::join!(agent.run_with_events("cancel", tx), async {
            entered.notified().await;
            stop.send(true).unwrap();
        });
        assert!(matches!(result, Err(AgentError::Cancelled)));
        agent.close().await?;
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
        let history = load_trajectory(store.as_ref(), id).await?;
        assert!(history.unfinished_runs().is_empty());
        assert_eq!(
            history
                .events()
                .filter(|(_, event)| event.kind == EventKind::RunCancelled)
                .count(),
            1
        );
        Ok(())
    }
}
