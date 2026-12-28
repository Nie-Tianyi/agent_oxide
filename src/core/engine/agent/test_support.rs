//! Deterministic provider and tool fixtures shared by engine tests.
//! Each model attempt consumes one scripted response without external I/O.

use crate::provider::{
    Choice, ChoiceMessage, CompletionRequest, CompletionResponse, FinishReason, LLMClient, Message,
    ProviderError, Role, StreamChunk, Usage,
};
use crate::tools::ToolError;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Scripted LLM client — pops responses from a queue.
pub(super) struct ScriptedClient {
    /// FIFO responses for non-streaming calls.
    pub(super) responses: Mutex<VecDeque<CompletionResponse>>,
}

#[crate::async_trait]
impl LLMClient for ScriptedClient {
    async fn generate(&self, _req: CompletionRequest) -> Result<CompletionResponse, ProviderError> {
        Ok(self
            .responses
            .lock()
            .unwrap()
            .pop_front()
            .expect("no scripted response left"))
    }

    async fn stream(
        &self,
        _req: CompletionRequest,
    ) -> Result<
        futures_util::stream::BoxStream<'static, Result<StreamChunk, ProviderError>>,
        ProviderError,
    > {
        unreachable!("ScriptedClient::stream should not be called (streaming disabled)")
    }
}

/// Build a complete non-streaming answer.
pub(super) fn plain_response(text: &str) -> CompletionResponse {
    CompletionResponse {
        id: "2".into(),
        object: "chat.completion".into(),
        created: 0,
        model: "test".into(),
        choices: vec![Choice {
            index: 0,
            message: ChoiceMessage {
                role: Role::Assistant,
                content: Some(text.into()),
                reasoning_content: None,
                tool_calls: None,
            },
            finish_reason: Some(FinishReason::Stop),
        }],
        usage: None,
    }
}

/// One response including any trailing usage or transport failure.
pub(super) type Script = Vec<Result<StreamChunk, ProviderError>>;

/// One chunk sequence per model step.
pub(super) struct ScriptedStreamClient {
    /// Capture exact provider inputs independently of the session recorder.
    pub(super) requests: Arc<Mutex<Vec<Vec<Message>>>>,
    /// Remaining provider attempts in dispatch order.
    pub(super) steps: Mutex<VecDeque<Script>>,
}

impl ScriptedStreamClient {
    /// Queue one response per expected attempt.
    pub(super) fn new<const N: usize>(steps: [Script; N]) -> Self {
        Self {
            requests: Default::default(),
            steps: Mutex::new(steps.into()),
        }
    }
}

#[crate::async_trait]
impl LLMClient for ScriptedStreamClient {
    async fn generate(&self, req: CompletionRequest) -> Result<CompletionResponse, ProviderError> {
        // Single-chunk fixtures can exercise the same step in either mode.
        self.requests.lock().unwrap().push(req.messages);
        let mut chunks = self
            .steps
            .lock()
            .unwrap()
            .pop_front()
            .expect("unexpected model step");
        assert_eq!(chunks.len(), 1);
        let chunk = chunks.pop().unwrap()?;
        let mut response = plain_response("");
        response.usage = chunk.usage;
        response.choices = chunk
            .choices
            .into_iter()
            .map(|choice| Choice {
                index: choice.index,
                finish_reason: choice.finish_reason,
                message: ChoiceMessage {
                    role: Role::Assistant,
                    content: choice.delta.content,
                    reasoning_content: choice.delta.reasoning_content,
                    tool_calls: choice.delta.tool_calls,
                },
            })
            .collect();
        Ok(response)
    }

    async fn stream(
        &self,
        req: CompletionRequest,
    ) -> Result<
        futures_util::stream::BoxStream<'static, Result<StreamChunk, ProviderError>>,
        ProviderError,
    > {
        self.requests.lock().unwrap().push(req.messages);
        let chunks = self
            .steps
            .lock()
            .unwrap()
            .pop_front()
            .expect("unexpected model step");
        Ok(Box::pin(futures_util::stream::iter(chunks)))
    }
}

/// A single erased provider serves both auxiliary completions and streaming callers.
#[tokio::test]
async fn dynamic_provider_preserves_hook_failures_and_stream_chunks()
-> Result<(), Box<dyn std::error::Error>> {
    use futures_util::TryStreamExt;

    // Fail the hook call first. Its error must not consume the following stream.
    let client: Arc<dyn LLMClient> = Arc::new(ScriptedStreamClient::new([
        vec![Err(ProviderError::InvalidRequest("fixture"))],
        final_answer_chunks("answer"),
    ]));
    let mut hook = crate::HookContext::new(client.as_ref());
    let request = || CompletionRequest::new("test", Vec::new());
    assert!(matches!(
        hook.generate(request()).await,
        Err(ProviderError::InvalidRequest("fixture"))
    ));
    assert_eq!(hook.calls.len(), 1);
    assert!(hook.calls[0].failed);

    let chunks: Vec<_> = client.stream(request()).await?.try_collect().await?;
    assert_eq!(chunks.len(), 2);
    assert_eq!(
        chunks[0].choices[0].delta.content.as_deref(),
        Some("answer")
    );
    assert_eq!(chunks[1].choices[0].finish_reason, Some(FinishReason::Stop));
    Ok(())
}

/// Two-chunk final-answer stream: a content delta followed by the
/// terminal `"stop"` chunk (no tool calls, no truncation).
/// Split text and its terminal marker into separate chunks.
pub(super) fn final_answer_chunks(text: &str) -> Vec<Result<StreamChunk, ProviderError>> {
    let chunk = |content: &str, finish_reason: Option<&str>| {
        serde_json::from_value(serde_json::json!({
            "id": "1",
            "object": "c",
            "created": 1,
            "model": "m",
            "choices": [{
                "index": 0,
                "delta": {"content": content},
                "finish_reason": finish_reason,
            }],
            "usage": null,
        }))
        .unwrap()
    };
    vec![Ok(chunk(text, None)), Ok(chunk("", Some("stop")))]
}

/// Build a single choice with the supplied terminal reason.
pub(super) fn delta(value: serde_json::Value, reason: Option<&str>) -> StreamChunk {
    serde_json::from_value(serde_json::json!({
        "id":"1","object":"c","created":1,"model":"m",
        "choices":[{"index":0,"delta":value,"finish_reason":reason}]
    }))
    .unwrap()
}

/// Produce a trailing usage sample without choices.
pub(super) fn usage_only() -> StreamChunk {
    let mut chunk = delta(serde_json::json!({}), None);
    chunk.choices.clear();
    chunk.usage = Some(Usage {
        prompt_tokens: 2,
        completion_tokens: 1,
        total_tokens: 3,
    });
    chunk
}

/// Simulate a model request for the recording tool.
pub(super) fn tool_chunk(reason: Option<&str>) -> StreamChunk {
    delta(
        serde_json::json!({"tool_calls":[{
            "index":0,"id":"call_1","type":"function",
            "function":{"name":"echo","arguments":"{}"}
        }]}),
        reason,
    )
}

/// Flip the shared flag on execution so tests can detect premature dispatch.
pub(super) struct RecordingTool(pub(super) Arc<AtomicBool>);

impl crate::tools::Tool for RecordingTool {
    fn name(&self) -> &str {
        "echo"
    }
    fn description(&self) -> &str {
        "Record execution"
    }
    fn parameter_schema(&self) -> serde_json::Value {
        serde_json::json!({"type":"object"})
    }
}
impl crate::BlockingTool for RecordingTool {
    fn execute(&self, _: &str, _ctx: &crate::ToolContext) -> Result<String, ToolError> {
        self.0.store(true, Ordering::SeqCst);
        Ok("ok".into())
    }
}

/// A fresh script supports two runs on the same agent.
pub(super) fn client() -> ScriptedStreamClient {
    ScriptedStreamClient::new([final_answer_chunks("ok"), final_answer_chunks("ok")])
}
