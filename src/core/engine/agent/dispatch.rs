//! Execute one model step with retries and cancellation.
//! Only a validated response may return to the loop for publication.

use super::{Agent, AgentError, EventSender};
use crate::events::{AttemptFailure, EventKind, FailureStage, RunId};
use crate::provider::{
    CompletionRequest, FinishReason, LLMClient, Message, ProviderError, Role, Usage,
};
use std::collections::HashSet;
use std::num::NonZeroUsize;
use std::time::Duration;

use tokio::time::Instant;

/// Next loop transition after validating the entire model response.
pub(super) enum CompletionAction {
    /// End the run with visible text.
    FinalAnswer,
    /// Dispatch a complete set of tool calls.
    ExecuteTools,
    /// Request the remainder of a length-limited response.
    ContinueGeneration,
}

impl CompletionAction {
    /// Derive the sole valid recorded reason for this transition.
    pub(super) fn reason(&self) -> FinishReason {
        match self {
            Self::FinalAnswer => FinishReason::Stop,
            Self::ContinueGeneration => FinishReason::Length,
            Self::ExecuteTools => FinishReason::ToolCalls,
        }
    }
}

/// Check a durable assistant body against the same rules used before dispatch.
pub(in crate::core) fn valid_recorded_completion(reason: &FinishReason, message: &Message) -> bool {
    message.content.as_text().is_some()
        && message.role == Role::Assistant
        && message.tool_call_id.is_none()
        && resolve_completion(reason.clone(), message).is_ok()
}

/// Reject inconsistent finish reasons and malformed calls before dispatch.
fn resolve_completion(
    reason: FinishReason,
    message: &Message,
) -> Result<CompletionAction, AgentError> {
    let calls = message.tool_calls.as_deref().unwrap_or_default();
    match reason {
        FinishReason::Stop if calls.is_empty() => {
            if message.content.text_preview().trim().is_empty() {
                return Err(AgentError::NoOutput);
            }
            Ok(CompletionAction::FinalAnswer)
        }
        FinishReason::Length if calls.is_empty() => Ok(CompletionAction::ContinueGeneration),
        FinishReason::ToolCalls if !calls.is_empty() => {
            // Validate the whole batch before any call can have side effects.
            let mut ids = HashSet::new();
            for (index, call) in calls.iter().enumerate() {
                let invalid = |reason| AgentError::InvalidToolCall { index, reason };
                if call.id.trim().is_empty() {
                    return Err(invalid("missing id"));
                }
                if !ids.insert(&call.id) {
                    return Err(invalid("duplicate id"));
                }
                if call.function.name.trim().is_empty() {
                    return Err(invalid("missing function name"));
                }
                if !matches!(
                    serde_json::from_str(&call.function.arguments),
                    Ok(serde_json::Value::Object(_))
                ) {
                    return Err(invalid("arguments must be a JSON object"));
                }
            }
            Ok(CompletionAction::ExecuteTools)
        }
        FinishReason::ContentFilter => Err(AgentError::ContentFiltered),
        FinishReason::InsufficientSystemResource => {
            Err(ProviderError::InsufficientSystemResource.into())
        }
        _ => Err(AgentError::InvalidFinishReason(reason)),
    }
}

/// One validated assistant body ready for a single atomic publication.
pub(super) struct AcceptedCompletion {
    /// Provider body.
    pub(super) message: Message,
    /// Provider-reported consumption.
    pub(super) usage: Option<Usage>,
    /// Validated loop transition.
    pub(super) action: CompletionAction,
    /// Provider time including trailing usage.
    pub(super) elapsed: Duration,
}

impl<C: LLMClient> Agent<C> {
    /// Commit each dispatch before I/O. A stop during backoff prevents the
    /// next request. A stop after dispatch can cancel I/O but never a commit.
    pub(super) async fn dispatch_model(
        &self,
        run_id: RunId,
        step: usize,
        request: CompletionRequest,
        events: &EventSender,
    ) -> Result<AcceptedCompletion, AgentError> {
        let step_started = Instant::now();
        let step_limit = self.ctx.policy.model_step_timeout;
        let mut attempt = NonZeroUsize::MIN;
        let mut delay = Duration::from_millis(500);
        let mut pending = Some(request);
        loop {
            if self.stopping() {
                return Err(AgentError::Cancelled);
            }
            if let Some(limit) = step_limit
                && step_started.elapsed() >= limit
            {
                return Err(ProviderError::StepTimeout(limit).into());
            }
            // Retain a copy only while a retry remains possible.
            let request = if attempt.get() <= self.ctx.max_retries {
                pending.clone()
            } else {
                pending.take()
            }
            .ok_or_else(|| AgentError::Memory("missing retry request".into()))?;
            if self.ctx.delivery.enabled() {
                let context_version = self.memory().with_read(crate::Memory::version)?;
                self.ctx
                    .delivery
                    .publish(
                        self.session_id(),
                        run_id,
                        EventKind::LlmRequested {
                            step,
                            attempt,
                            model: request.model.clone(),
                            context_len: request.messages.len(),
                            context_version,
                            streaming: request.stream,
                            tool_count: request.tools.as_ref().map_or(0, Vec::len),
                            max_tokens: request.max_tokens,
                            reasoning_effort: request.reasoning_effort,
                        },
                    )
                    .await?;
            }
            if attempt.get() > 1 {
                for registration in &self.ctx.hooks {
                    registration
                        .hook
                        .on_llm_retry(self.session_id().as_str(), attempt.get());
                }
            }
            let mut report = AttemptFailure {
                stage: FailureStage::Request,
                elapsed: Duration::ZERO,
                reason: None,
                usage: None,
                backoff: None,
            };
            let started = Instant::now();
            let response = {
                let generation = async {
                    if request.stream {
                        self.stream_completion(request, events, &mut report).await
                    } else {
                        self.generate_completion(request, &mut report).await
                    }
                };
                // Confirmation is indivisible. Check remaining wall time again
                // afterwards so an expired request never starts provider I/O.
                let bounded = async {
                    let Some(limit) = step_limit else {
                        return generation.await;
                    };
                    let remaining = limit.saturating_sub(step_started.elapsed());
                    if remaining.is_zero() {
                        return Err(ProviderError::StepTimeout(limit).into());
                    }
                    tokio::time::timeout(remaining, generation)
                        .await
                        .map_err(|_| ProviderError::StepTimeout(limit))?
                };
                tokio::select! {
                    biased;
                    result = bounded => result,
                    () = self.cancelled() => Err(AgentError::Cancelled),
                }
            };
            report.elapsed = started.elapsed();
            let validated = response.and_then(|(message, reason)| {
                let action = resolve_completion(reason, &message)?;
                Ok(AcceptedCompletion {
                    message,
                    usage: report.usage.take(),
                    action,
                    elapsed: report.elapsed,
                })
            });
            let error = match validated {
                Ok(accepted) => return Ok(accepted),
                Err(error) => error,
            };
            if matches!(error, AgentError::Cancelled) {
                report.stage = FailureStage::Cancelled;
            }
            if let AgentError::Provider(source) = &error {
                // Reopening a stream could duplicate already displayed previews.
                let retry = report.stage == FailureStage::Request
                    && attempt.get() <= self.ctx.max_retries
                    && attempt.get() < usize::MAX
                    && is_retryable(source);
                report.backoff = retry.then_some(delay);
                for registration in &self.ctx.hooks {
                    registration.hook.on_llm_error(
                        self.session_id().as_str(),
                        source,
                        attempt.get(),
                        retry,
                    );
                }
            }
            let retry = report.backoff.is_some();
            if self.ctx.delivery.enabled() {
                self.ctx
                    .delivery
                    .publish(
                        self.session_id(),
                        run_id,
                        EventKind::LlmFailed {
                            step,
                            failure: report,
                        },
                    )
                    .await?;
            }
            if !retry {
                return Err(error);
            }
            // Backoff consumes the same step budget as provider I/O.
            let wait = step_limit.map_or(delay, |limit| {
                delay.min(limit.saturating_sub(step_started.elapsed()))
            });
            tokio::select! {
                () = self.cancelled() => return Err(AgentError::Cancelled),
                () = tokio::time::sleep(wait) => {}
            }
            delay = delay.saturating_mul(2);
            attempt = attempt.saturating_add(1);
        }
    }

    /// Preserve metadata even if response validation rejects the assistant body.
    async fn generate_completion(
        &self,
        request: CompletionRequest,
        report: &mut AttemptFailure,
    ) -> Result<(Message, FinishReason), AgentError> {
        let response = self
            .ctx
            .policy
            .request(self.ctx.llm.generate(request))
            .await?;
        report.stage = FailureStage::Validation;
        report.usage = response.usage;
        let choice = response
            .choices
            .into_iter()
            .find(|choice| choice.index == 0)
            .ok_or(AgentError::NoChoices)?;
        report.reason = choice.finish_reason.clone();
        let reason = choice
            .finish_reason
            .ok_or(AgentError::MissingFinishReason)?;
        let msg = Message {
            role: Role::Assistant,
            content: choice.message.content.unwrap_or_default().into(),
            reasoning_content: choice.message.reasoning_content,
            tool_calls: choice.message.tool_calls.filter(|calls| !calls.is_empty()),
            tool_call_id: None,
            name: None,
        };

        Ok((msg, reason))
    }
}

/// Classify provider errors before opening a stream.
fn is_retryable(err: &ProviderError) -> bool {
    match err {
        ProviderError::Http(_) => true,
        ProviderError::Api { status, .. } => status >= &500u16,
        ProviderError::Parse(_)
        | ProviderError::RequestTimeout(_)
        | ProviderError::StepTimeout(_)
        | ProviderError::InvalidRequest(_)
        | ProviderError::InvalidLimit(_) => false,
        ProviderError::ClientUnavailable
        | ProviderError::StreamingNotSupported
        | ProviderError::InsufficientSystemResource => false,
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{
        RecordingTool, ScriptedStreamClient, delta, final_answer_chunks, plain_response,
        tool_chunk, usage_only,
    };
    use super::*;
    use crate::AgentEvent;
    use crate::engine::{AgentHook, EngineContext};
    use crate::provider::{
        CompletionResponse, StreamChunk, ToolCall, ToolCallFunction, ToolCallKind,
    };
    use futures_util::StreamExt;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use tokio::sync::mpsc;

    /// Validate the transmitted policy before stalling provider startup.
    struct NeverOpens;

    #[crate::async_trait]
    impl LLMClient for NeverOpens {
        async fn generate(
            &self,
            request: CompletionRequest,
        ) -> Result<CompletionResponse, ProviderError> {
            assert_eq!(request.reasoning_effort, None);
            assert!(request.tools.is_none());
            std::future::pending().await
        }

        async fn stream(
            &self,
            request: CompletionRequest,
        ) -> Result<
            futures_util::stream::BoxStream<'static, Result<StreamChunk, ProviderError>>,
            ProviderError,
        > {
            assert_eq!(request.reasoning_effort, None);
            assert!(request.tools.is_none());
            std::future::pending().await
        }
    }

    /// A request timeout must cover both opening a stream and a plain response.
    #[tokio::test(start_paused = true)]
    async fn request_deadline_applies_before_any_response() -> Result<(), AgentError> {
        let timeout = Duration::from_secs(3);
        let policy = crate::ExecutionPolicy {
            request_timeout: Some(timeout),
            ..Default::default()
        };
        for streaming in [true, false] {
            let agent = Agent::builder(NeverOpens, "test")
                .streaming(streaming)
                .execution_policy(policy)
                .reasoning_effort(None)
                .build()?;
            let started = Instant::now();
            assert!(matches!(agent.run("hi").await,
                Err(AgentError::Provider(ProviderError::RequestTimeout(limit))) if limit == timeout));
            assert_eq!(started.elapsed(), timeout);
            assert_eq!(agent.memory().read()?.len(), 1);
        }
        Ok(())
    }

    /// The provider fails immediately. Backoff cannot exceed the step deadline
    /// or dispatch a second attempt even with remaining retries.
    #[tokio::test(start_paused = true)]
    async fn model_step_deadline_includes_retry_backoff() -> Result<(), AgentError> {
        let client = ScriptedStreamClient::new([vec![Err(ProviderError::http_message("offline"))]]);
        let timeout = Duration::from_millis(100);
        let agent = Agent::builder(client, "test")
            .streaming(false)
            .execution_policy(crate::ExecutionPolicy {
                model_step_timeout: Some(timeout),
                ..Default::default()
            })
            .build()?;
        let started = Instant::now();
        assert!(matches!(agent.run("hi").await,
            Err(AgentError::Provider(ProviderError::StepTimeout(limit))) if limit == timeout));
        assert_eq!(started.elapsed(), timeout);
        Ok(())
    }

    /// All construction paths must forward the same explicit settings.
    #[test]
    fn execution_policy_matches_across_builders() -> Result<(), AgentError> {
        let policy = crate::ExecutionPolicy {
            max_parallel_tools: Some(NonZeroUsize::MIN),
            ..Default::default()
        };
        let simple = Agent::builder(NeverOpens, "test")
            .execution_policy(policy)
            .reasoning_effort(crate::ReasoningEffort::Low)
            .build()?;
        let advanced = Agent::new(
            EngineContext::builder(NeverOpens, Default::default(), Default::default(), "test")
                .execution_policy(policy)
                .reasoning_effort(crate::ReasoningEffort::Low)
                .build()?,
        );
        let assembled = crate::AgentAssembler::new(NeverOpens, "test")
            .config(
                crate::BuildConfig::default()
                    .execution_policy(policy)
                    .reasoning_effort(crate::ReasoningEffort::Low),
            )
            .build()?;
        let expected = crate::ExecutionPolicy {
            reasoning_effort: Some(crate::ReasoningEffort::Low),
            ..policy
        };
        for agent in [simple, advanced, assembled] {
            assert_eq!(agent.execution_policy(), expected);
        }
        // Replacing the complete policy also restores its reasoning setting.
        let replaced = Agent::builder(NeverOpens, "test")
            .reasoning_effort(None)
            .execution_policy(policy)
            .build()?;
        assert_eq!(replaced.execution_policy(), policy);
        assert!(matches!(
            Agent::builder(NeverOpens, "test")
                .execution_policy(crate::ExecutionPolicy {
                    stream_idle_timeout: Duration::ZERO,
                    ..policy
                })
                .build(),
            Err(AgentError::Provider(ProviderError::InvalidLimit(
                "stream_idle_timeout"
            )))
        ));
        Ok(())
    }

    /// Reordered alternatives must never leak into previews, history or answers.
    #[tokio::test]
    async fn only_choice_zero_reaches_the_user_and_memory() -> Result<(), Box<dyn std::error::Error>>
    {
        for streaming in [true, false] {
            let mut frame = delta(serde_json::json!({"content":"apple"}), Some("stop"));
            let mut alternative = frame.choices[0].clone();
            alternative.index = 1;
            alternative.delta.content = Some("orange".into());
            frame.choices.insert(0, alternative);
            let agent = Agent::builder(ScriptedStreamClient::new([vec![Ok(frame)]]), "test")
                .streaming(streaming)
                .build()?;
            let (tx, mut rx) = mpsc::unbounded_channel();
            assert_eq!(agent.run_with_events("hi", tx).await?, "apple");
            let mut preview = String::new();
            while let Ok(event) = rx.try_recv() {
                if let AgentEvent::Token(text) = event {
                    preview.push_str(&text);
                }
            }
            assert_eq!(preview, "apple");
            assert_eq!(
                agent
                    .memory()
                    .read()?
                    .messages()
                    .last()
                    .ok_or("no reply")?
                    .content,
                "apple"
            );
        }
        Ok(())
    }

    #[test]
    fn test_is_retryable() {
        assert!(!is_retryable(&ProviderError::InvalidRequest(
            "too many images"
        )));
        assert!(is_retryable(&ProviderError::http_message("timeout")));
        assert!(is_retryable(&ProviderError::Api {
            status: 503,
            body: "".into()
        }));
        assert!(!is_retryable(&ProviderError::Api {
            status: 400,
            body: "".into()
        }));
        assert!(!is_retryable(&ProviderError::Parse("oops".into())));
    }

    struct RejectCompletionHook;

    impl AgentHook for RejectCompletionHook {
        fn on_llm_end(&self, _: &str, _: &Message) {
            panic!("unvalidated response reached on_llm_end");
        }
    }

    #[tokio::test]
    async fn failures_never_commit_or_execute() {
        let text = |reason| delta(serde_json::json!({"content":"partial"}), reason);
        let batch = |id: &str, name: &str, args: &str, reason| {
            let mut chunk = tool_chunk(Some(reason));
            chunk.choices[0]
                .delta
                .tool_calls
                .as_mut()
                .unwrap()
                .push(ToolCall {
                    index: 1,
                    id: id.into(),
                    kind: ToolCallKind::Function,
                    function: ToolCallFunction {
                        name: name.into(),
                        arguments: args.into(),
                    },
                });
            vec![Ok(chunk)]
        };
        let invalid = |reason| AgentError::InvalidToolCall { index: 1, reason };
        for streaming in [true, false] {
            for (mut chunks, expected) in [
                (
                    batch("2", "echo", "{", "length"),
                    AgentError::InvalidFinishReason(FinishReason::Length),
                ),
                (
                    batch(" ", "echo", "{}", "tool_calls"),
                    invalid("missing id"),
                ),
                (
                    batch("2", "", "{}", "tool_calls"),
                    invalid("missing function name"),
                ),
                (
                    batch("2", "echo", "{", "tool_calls"),
                    invalid("arguments must be a JSON object"),
                ),
                (
                    batch("2", "echo", "[]", "tool_calls"),
                    invalid("arguments must be a JSON object"),
                ),
                (
                    vec![Ok(tool_chunk(Some("content_filter")))],
                    AgentError::ContentFiltered,
                ),
                (vec![Ok(text(None))], AgentError::IncompleteStream),
                (vec![], AgentError::NoChoices),
                (vec![Ok(usage_only())], AgentError::NoChoices),
                (
                    vec![Ok(delta(serde_json::json!({"role":"assistant"}), None))],
                    AgentError::IncompleteStream,
                ),
                (
                    vec![Ok(text(None)), Ok(usage_only())],
                    AgentError::IncompleteStream,
                ),
                (vec![Ok(tool_chunk(None))], AgentError::IncompleteStream),
                (final_answer_chunks("  "), AgentError::NoOutput),
                (
                    vec![Ok(tool_chunk(Some("stop")))],
                    AgentError::InvalidFinishReason(FinishReason::Stop),
                ),
                (
                    vec![Ok(tool_chunk(Some("length")))],
                    AgentError::InvalidFinishReason(FinishReason::Length),
                ),
                (
                    vec![Ok(text(Some("tool_calls")))],
                    AgentError::InvalidFinishReason(FinishReason::ToolCalls),
                ),
                (
                    vec![Ok(text(Some("content_filter")))],
                    AgentError::ContentFiltered,
                ),
                (
                    vec![Ok(text(Some("insufficient_system_resource")))],
                    AgentError::Provider(ProviderError::InsufficientSystemResource),
                ),
                (
                    vec![Ok(text(Some("unknown")))],
                    AgentError::InvalidFinishReason(FinishReason::Other("unknown".into())),
                ),
            ] {
                if !streaming && chunks.len() != 1 {
                    continue; // Stream-only EOF and trailing usage cases.
                }
                let expected = match expected {
                    AgentError::IncompleteStream if !streaming => AgentError::MissingFinishReason,
                    other => other,
                };
                if let [Ok(chunk)] = chunks.as_mut_slice() {
                    chunk.usage = usage_only().usage;
                }
                let executed = Arc::new(AtomicBool::new(false));
                let agent = Agent::builder(ScriptedStreamClient::new([chunks]), "test")
                    .hook(RejectCompletionHook)
                    .tool(RecordingTool(executed.clone()))
                    .streaming(streaming)
                    .build()
                    .unwrap();
                let (tx, mut rx) = mpsc::unbounded_channel();
                let err = agent.run_with_events("hi", tx).await.unwrap_err();
                assert!(!executed.load(Ordering::SeqCst));
                assert_eq!(format!("{err:?}"), format!("{expected:?}"));
                let mut lifecycle = Vec::new();
                while let Some(event) = rx.recv().await {
                    match event {
                        AgentEvent::RunStarted { .. } => lifecycle.push("started"),
                        AgentEvent::RunFailed { .. } => lifecycle.push("failed"),
                        AgentEvent::Done => lifecycle.push("done"),
                        AgentEvent::RunCompleted { .. } | AgentEvent::ToolCall { .. } => {
                            panic!("invalid response committed")
                        }
                        _ => {}
                    }
                }
                assert_eq!(lifecycle, ["started", "failed", "done"]);
                let memory = agent.memory().read().unwrap();
                assert!(memory.usage_totals == Default::default() && memory.last_usage.is_none());
                assert!(!memory.messages().iter().any(|m| m.role == Role::Assistant));
            }
        }
    }

    #[tokio::test]
    async fn continues_after_length_and_tools_and_keeps_trailing_usage() {
        for streaming in [true, false] {
            let answer = if streaming {
                let mut answer = final_answer_chunks("done");
                answer.push(Ok(usage_only()));
                answer
            } else {
                let mut chunk = delta(serde_json::json!({"content":"done"}), Some("stop"));
                chunk.usage = usage_only().usage;
                vec![Ok(chunk)]
            };
            let client = ScriptedStreamClient::new([
                vec![Ok(delta(
                    serde_json::json!({"content":"prefix"}),
                    Some("length"),
                ))],
                vec![Ok(tool_chunk(Some("tool_calls")))],
                answer,
            ]);
            let executed = Arc::new(AtomicBool::new(false));
            let agent = Agent::builder(client, "test")
                .streaming(streaming)
                .tool(RecordingTool(executed.clone()))
                .build()
                .unwrap();
            assert_eq!(agent.run("hi").await.unwrap(), "done");
            assert!(executed.load(Ordering::SeqCst));
            let memory = agent.memory().read().unwrap();
            assert!(memory.messages().iter().any(|m| m.content == "prefix"));
            assert!(memory.messages().iter().any(|m| m.role == Role::Tool));
            assert_eq!(memory.last_usage.as_ref().unwrap().total_tokens, 3);
        }
    }

    /// Fragment boundaries may affect previews but cannot alter calls, final
    /// context or token accounting, even when usage arrives after the stop.
    #[tokio::test]
    async fn fragmented_tool_arguments_match_plain_responses_and_usage()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut baseline = None;
        for streaming in [false, true] {
            let mut call = tool_chunk(Some("tool_calls"));
            let mut reply = delta(serde_json::json!({"content":"done"}), Some("stop"));
            let script = if streaming {
                let first = delta(
                    serde_json::json!({"tool_calls":[{
                        "index":0, "id":"call_1", "type":"function",
                        "function":{"name":"echo", "arguments":"{"}
                    }]}),
                    None,
                );
                let last = delta(
                    serde_json::json!({"tool_calls":[{
                        "index":0, "function":{"arguments":"}"}
                    }]}),
                    Some("tool_calls"),
                );
                [
                    vec![Ok(first), Ok(last), Ok(usage_only())],
                    vec![Ok(reply), Ok(usage_only())],
                ]
            } else {
                call.usage = usage_only().usage;
                reply.usage = usage_only().usage;
                [vec![Ok(call)], vec![Ok(reply)]]
            };
            let executed = Arc::new(AtomicBool::new(false));
            let agent = Agent::builder(ScriptedStreamClient::new(script), "test")
                .streaming(streaming)
                .tool(RecordingTool(executed.clone()))
                .build()?;
            assert_eq!(agent.run("go").await?, "done");
            assert!(executed.load(Ordering::SeqCst));
            let memory = agent.memory().read()?;
            assert_eq!(memory.usage_totals.total, 6);
            let observed = (memory.to_context_vec(), memory.usage_totals);
            if let Some(expected) = &baseline {
                assert_eq!(&observed, expected);
            } else {
                baseline = Some(observed);
            }
        }
        Ok(())
    }

    /// A retry reuses the approved context and tool catalog. Only a new step
    /// may run the editing hook again.
    #[tokio::test(start_paused = true)]
    async fn retry_reuses_the_edited_request_and_advances_only_attempt()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::persistence::{Session, load_trajectory};
        use std::sync::atomic::AtomicUsize;

        /// Count hook invocations even if the patch would be idempotent.
        struct Seed(Arc<AtomicUsize>);
        #[crate::async_trait]
        impl AgentHook for Seed {
            async fn before_llm_call(
                &self,
                _: &str,
                snapshot: &crate::Memory,
                _: &mut crate::HookContext<'_>,
            ) -> Result<Option<crate::memory::ContextPatch>, AgentError> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(snapshot.system_patch("test", "[test]", vec!["[test] seed".into()])?)
            }
        }
        /// Preserve both requests independently of the engine's event log.
        struct FailOnce(Arc<Mutex<Vec<CompletionRequest>>>);
        #[crate::async_trait]
        impl LLMClient for FailOnce {
            async fn generate(
                &self,
                request: CompletionRequest,
            ) -> Result<CompletionResponse, ProviderError> {
                let mut log = self
                    .0
                    .lock()
                    .map_err(|_| ProviderError::Parse("fixture lock poisoned".into()))?;
                log.push(request);
                if log.len() == 1 {
                    Err(ProviderError::http_message("temporary outage"))
                } else {
                    Ok(plain_response("done"))
                }
            }
            async fn stream(
                &self,
                _: CompletionRequest,
            ) -> Result<
                futures_util::stream::BoxStream<'static, Result<StreamChunk, ProviderError>>,
                ProviderError,
            > {
                unreachable!("non-streaming fixture")
            }
        }
        let store = Arc::new(crate::persistence::in_ram::InRAMStore::new());
        let session = Session::create(store.clone()).await?;
        let id = session.id();
        let inputs = Arc::default();
        let edits = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder(FailOnce(Arc::clone(&inputs)), "test")
            .session(session)
            .streaming(false)
            .max_retries(1)
            .reasoning_effort(crate::ReasoningEffort::Low)
            .hook(Seed(edits.clone()))
            .tool(RecordingTool(Default::default()))
            .build()?;
        let input = crate::MessageContent::blocks(vec![
            crate::ContentBlock::text("go"),
            crate::ContentBlock::image(crate::Image::from_bytes(b"GIF89a")?),
        ])?;
        assert_eq!(agent.run(input.clone()).await?, "done");
        agent.close().await?;
        assert_eq!(edits.load(Ordering::Relaxed), 1);
        let history = load_trajectory(store.as_ref(), id).await?;
        let attempts: Vec<_> = history
            .events()
            .filter_map(|(_, event)| match &event.kind {
                EventKind::LlmRequested { step, attempt, .. } => Some((*step, attempt.get())),
                _ => None,
            })
            .collect();
        assert_eq!(attempts, [(1, 1), (1, 2)]);
        let log = inputs.lock().map_err(|_| "request log poisoned")?;
        let [first, retry] = log.as_slice() else {
            return Err("expected two attempts".into());
        };
        assert!(
            first
                .messages
                .iter()
                .any(|message| message.content == "[test] seed")
        );
        assert!(
            first
                .messages
                .iter()
                .any(|message| message.content == input)
        );
        assert_eq!(first.messages, retry.messages);
        assert_eq!(first.model, retry.model);
        assert_eq!(first.stream, retry.stream);
        assert_eq!(first.reasoning_effort, Some(crate::ReasoningEffort::Low));
        assert_eq!(first.reasoning_effort, retry.reasoning_effort);
        assert!(first.tools.is_some());
        assert_eq!(
            serde_json::to_value(&first.tools)?,
            serde_json::to_value(&retry.tools)?
        );
        Ok(())
    }

    /// First open fails. The next stream returns Length and a delayed usage
    /// chunk. Subsequent Stop responses deliberately omit usage.
    struct RetryingStream(std::sync::atomic::AtomicUsize);
    #[crate::async_trait]
    impl LLMClient for RetryingStream {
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
            use futures_util::stream;
            match self.0.fetch_add(1, Ordering::Relaxed) {
                0 => Err(ProviderError::http_message("failed opening")),
                1 => Ok(Box::pin(
                    stream::iter([Ok(delta(
                        serde_json::json!({"content":"partial"}),
                        Some("length"),
                    ))])
                    .chain(stream::once(async {
                        tokio::time::sleep(Duration::from_millis(75)).await;
                        Ok(usage_only())
                    })),
                )),
                _ => Ok(Box::pin(stream::iter([Ok(delta(
                    serde_json::json!({"content":"done"}),
                    Some("stop"),
                ))]))),
            }
        }
    }

    /// The same reducer must account for every attempt across a cold JSONL read.
    #[tokio::test(start_paused = true)]
    async fn retries_length_and_trailing_usage_match_each_replayed_run()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::{
            observability::{RunMetrics, RunSnapshot, RunState, TracingObserver},
            persistence::{Session, jsonl::JsonlStore, load_trajectory},
        };
        let directory = tempfile::tempdir()?;
        let store = Arc::new(JsonlStore::new(directory.path()));
        let session = Session::create(store.clone()).await?;
        let id = session.id();
        let metrics = Arc::new(RunMetrics::new());
        let agent = Agent::builder(RetryingStream(Default::default()), "m")
            .session(session)
            .streaming(true)
            .metrics(metrics.clone())
            .observer(Arc::new(TracingObserver))
            .max_retries(2)
            .build()?;
        assert_eq!(agent.run("first").await?, "partialdone");
        let first = metrics.snapshot();
        assert_eq!(
            (
                first.steps,
                first.llm_calls,
                first.attempts,
                first.retries,
                first.length_stops,
                first.llm_errors
            ),
            (2, 2, 3, 1, 1, 1)
        );
        assert_eq!(first.llm_elapsed, Duration::from_millis(75));
        assert_eq!((first.direct.total, first.direct.missing), (3, 1));
        agent.run("second").await?;
        let second = metrics.snapshot();
        assert_eq!(
            (
                second.steps,
                second.retries,
                second.direct.total,
                second.direct.missing
            ),
            (1, 0, 0, 1)
        );
        agent.close().await?;
        let history = load_trajectory(store.as_ref(), id).await?;
        for snapshot in [first, second] {
            assert_eq!(snapshot.state, RunState::Succeeded);
            let run = snapshot.run_id.ok_or("missing run ID")?;
            assert_eq!(
                snapshot,
                RunSnapshot::from_events(history.run(run).map(|(_, event)| event))
            );
        }
        Ok(())
    }

    /// A retry decision is not an additional dispatch.
    #[tokio::test(start_paused = true)]
    async fn stopping_during_backoff_records_only_one_dispatch() -> Result<(), AgentError> {
        let (stop, signal) = tokio::sync::watch::channel(false);
        let metrics = Arc::new(crate::observability::RunMetrics::new());
        let agent = Agent::new(
            EngineContext::builder(
                RetryingStream(Default::default()),
                crate::SharedMemory::from(crate::Memory::new()),
                Default::default(),
                "m",
            )
            .streaming(true)
            .max_retries(2)
            .cancellation(signal)
            .metrics(metrics.clone())
            .build()?,
        );
        let (result, ()) = tokio::join!(agent.run("stop"), async {
            tokio::time::sleep(Duration::from_millis(100)).await;
            stop.send_replace(true);
        });
        assert!(matches!(result, Err(AgentError::Cancelled)));
        let snapshot = metrics.snapshot();
        assert_eq!(
            (snapshot.attempts, snapshot.retries, snapshot.llm_errors),
            (1, 0, 1)
        );
        assert_eq!(snapshot.state, crate::observability::RunState::Cancelled);
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn retry_contract() {
        /// Return the programmed HTTP status for the first N dispatches.
        struct RetryClient {
            status: u16,
            failures: usize,
            calls: Arc<AtomicUsize>,
        }
        #[crate::async_trait]
        impl LLMClient for RetryClient {
            async fn generate(
                &self,
                _: CompletionRequest,
            ) -> Result<CompletionResponse, ProviderError> {
                if self.calls.fetch_add(1, Ordering::Relaxed) < self.failures {
                    Err(ProviderError::Api {
                        status: self.status,
                        body: String::new(),
                    })
                } else {
                    Ok(plain_response("done"))
                }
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
        use std::sync::atomic::AtomicUsize;
        struct Errors(Arc<Mutex<Vec<(usize, bool)>>>);
        impl AgentHook for Errors {
            fn on_llm_error(&self, _: &str, _: &ProviderError, n: usize, retry: bool) {
                self.0.lock().unwrap().push((n, retry));
            }
        }
        for (limit, status, failures, expected) in [
            (0, 500, 1, vec![(1, false)]),
            (2, 500, 1, vec![(1, true)]),
            (2, 503, 3, vec![(1, true), (2, true), (3, false)]),
            (3, 400, 1, vec![(1, false)]),
        ] {
            let errors = Arc::new(Mutex::new(vec![]));
            let calls = Arc::new(AtomicUsize::new(0));
            let client = RetryClient {
                status,
                failures,
                calls: calls.clone(),
            };
            let agent = Agent::builder(client, "test")
                .streaming(false)
                .max_retries(limit)
                .hook(Errors(errors.clone()))
                .build()
                .unwrap();
            let start = Instant::now();
            let result = agent.run("retry").await;
            let calls = calls.load(Ordering::Relaxed);
            let success = expected.last().unwrap().1;
            assert_eq!(result.is_ok(), success);
            assert_eq!(calls, expected.len() + usize::from(success));
            assert_eq!(*errors.lock().unwrap(), expected);
            assert_eq!(
                start.elapsed(),
                Duration::from_millis([0, 500, 1500][calls - 1])
            );
        }
    }
}
