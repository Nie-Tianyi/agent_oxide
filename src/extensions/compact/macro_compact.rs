//! Summarize old context through the hook client when the token budget is exceeded.
//! Only a successful summary produces a patch. Failed attempts leave history intact.

use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::engine::AgentHook;
use crate::memory::{ContextOperation, ContextPatch, SharedMemory};
use crate::provider::{CompletionRequest, Message, Role};

/// Default character budget before macro-compaction triggers.
pub const DEFAULT_COMPACT_CHAR_LIMIT: usize = 2_000_000;

/// Default token budget before macro-compaction triggers.
/// 1M tokens — conservative for modern 1M+ context windows,
/// leaving ample headroom for completion tokens.
pub const DEFAULT_COMPACT_TOKEN_LIMIT: usize = 1_000_000;

/// Default number of non-System messages preserved during macro-compaction drain.
pub const DEFAULT_KEEP_LAST_N: usize = 10;

/// Marker prefix that identifies macro-compaction summary System messages.
///
/// Each successful compaction incorporates the previous summary and
/// replaces it with a single message carrying this prefix.
pub const COMPACT_SUMMARY_MARKER: &str = "[COMPACT_SUMMARY]";

/// Failure reported by the summarization model.
#[derive(Debug, Clone)]
pub enum CompactError {
    /// The summarisation model returned an error.
    SummariserFailed(String),
}

impl fmt::Display for CompactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SummariserFailed(reason) => write!(f, "summariser failed: {reason}"),
        }
    }
}

impl std::error::Error for CompactError {}

/// Propose a summary of older messages when the previous prompt exceeds the budget.
/// The engine applies the patch only if the snapshot is still current. Failed or
/// interrupted requests leave history intact.
///
/// The hook selects the summary model. Register with `hook` to reuse the main
/// provider or `hook_with_client` for a different provider or credentials.
///
/// ```
/// use agent_oxide::{Agent, AgentError, compact::MacroCompactHook, provider::LLMClient};
///
/// fn build<C: LLMClient>(main: C, other: impl LLMClient + 'static)
///     -> Result<Agent<C>, AgentError> {
///     let summary = MacroCompactHook::new("flash", 100_000, 10);
///     Agent::builder(main, "pro").hook_with_client(summary, other).build()
/// }
/// ```
#[non_exhaustive]
pub struct MacroCompactHook {
    /// Model name for summarisation (cheap model).
    pub compact_model: String,
    /// Token budget before compaction triggers (compared against
    /// `prompt_tokens` from the previous LLM response).
    pub threshold: usize,
    /// Number of non-System messages to preserve during drain.
    pub keep_last_n: usize,
    /// Application instructions shared by initial and merged summaries.
    instructions: String,
    /// Prompt tokens at the last failure. Zero clears the retry delay because
    /// compaction only runs above the threshold, even when the threshold is zero.
    last_failed_tokens: AtomicUsize,
}

impl MacroCompactHook {
    /// Summarise history above the token threshold, keeping at least `keep_last_n` recent messages.
    pub fn new(compact_model: impl Into<String>, threshold: usize, keep_last_n: usize) -> Self {
        Self {
            compact_model: compact_model.into(),
            threshold,
            keep_last_n,
            instructions:
                "Summarise the conversation concisely. Preserve user goals, constraints, \
                preferences, key decisions, outcomes and unfinished tasks."
                    .into(),
            last_failed_tokens: AtomicUsize::new(0),
        }
    }

    /// Replace the default summary instructions. The hook still supplies
    /// the transcript, previous summary and output format.
    pub fn with_instructions(mut self, instructions: impl Into<String>) -> Self {
        self.instructions = instructions.into();
        self
    }

    /// Return the prompt size only when both the budget and retry margin are exceeded.
    fn eligible_prompt_tokens(&self, memory: &crate::Memory) -> Option<usize> {
        let Some(usage) = &memory.last_usage else {
            tracing::debug!("macro-compaction skipped: no usage data yet");
            return None;
        };
        let prompt_tokens = usage.prompt_tokens as usize;
        if prompt_tokens <= self.threshold {
            tracing::debug!(
                prompt_tokens,
                threshold = self.threshold,
                "macro-compaction not triggered"
            );
            return None;
        }

        // Avoid paying for repeated attempts on nearly identical history.
        let failed_at = self.last_failed_tokens.load(Ordering::Relaxed);
        if failed_at > 0 {
            let growth = (self.threshold / 10).max(4096);
            let retry_at = failed_at.saturating_add(growth);
            if prompt_tokens <= retry_at {
                tracing::debug!(
                    prompt_tokens,
                    retry_at,
                    "macro-compaction skipped: last attempt failed, waiting for context growth"
                );
                return None;
            }
        }
        Some(prompt_tokens)
    }

    /// Allow the next over-budget prompt to trigger compaction.
    fn reset_retry_state(&self) {
        self.last_failed_tokens.store(0, Ordering::Relaxed);
    }

    /// Remember the failed prompt size and report whether this is the first failure.
    fn record_failure(&self, prompt_tokens: usize) -> bool {
        self.last_failed_tokens
            .swap(prompt_tokens, Ordering::Relaxed)
            == 0
    }

    /// Build the request and count the non-system messages it covers.
    /// Skip the model entirely when the retained suffix covers all history.
    fn summary_request(&self, messages: &[Message]) -> Option<(CompletionRequest, usize)> {
        let entries: Vec<_> = compact_prefix(messages, self.keep_last_n)
            .map(|message| {
                format!(
                    "[{}]: {}",
                    message.role.label(),
                    message.content.text_preview()
                )
            })
            .collect();
        if entries.is_empty() {
            return None;
        }

        let transcript = entries.join("\n\n");
        let instructions = &self.instructions;
        let prompt = if let Some(previous) = previous_summary(messages) {
            let prev = previous
                .content
                .as_text()?
                .trim_start_matches(COMPACT_SUMMARY_MARKER)
                .trim();
            format!(
                "{instructions}\n\nA previous summary of earlier conversation exists — incorporate its key \
                 points so the output reflects the FULL history:\n\n\
                 [Previous summary]\n{prev}\n\n\
                 [New conversation]\n{transcript}\n\n\
                 Output only the updated summary, no preamble or meta-commentary."
            )
        } else {
            format!(
                "{instructions}\n\nOutput only the summary, no preamble or meta-commentary:\n\n{transcript}"
            )
        };
        let request =
            CompletionRequest::new(&self.compact_model, vec![Message::new(Role::User, prompt)]);
        Some((request, entries.len()))
    }

    /// Request a complete summary. Cancellation drops the request before any state update.
    async fn summarize(
        &self,
        request: CompletionRequest,
        prompt_tokens: usize,
        ctx: &mut crate::HookContext<'_>,
    ) -> Option<String> {
        let response = match ctx.generate(request).await {
            Ok(response) => response,
            Err(_) => {
                if self.record_failure(prompt_tokens) {
                    tracing::warn!(
                        prompt_tokens,
                        "Macro-compaction summarisation failed — history untouched; will retry once the context grows"
                    );
                }
                return None;
            }
        };

        // A truncated answer may omit decisions that the patch would discard.
        let summary = response
            .choices
            .into_iter()
            .next()
            .filter(|choice| choice.finish_reason == Some(crate::FinishReason::Stop))
            .and_then(|choice| choice.message.content)
            .filter(|content| !content.trim().is_empty());
        if summary.is_none() {
            self.record_failure(prompt_tokens);
            tracing::warn!(
                "macro-compaction produced empty or incomplete summary — history untouched"
            );
        }
        summary
    }
}

#[crate::async_trait]
impl AgentHook for MacroCompactHook {
    fn name(&self) -> &'static str {
        "compaction"
    }

    /// A new run may retry even if the previous run failed at the same size.
    async fn on_run_start(
        &self,
        _session_id: &str,
        _user_input: &str,
        _memory: &SharedMemory,
        _ctx: &mut crate::HookContext<'_>,
    ) {
        self.reset_retry_state();
    }

    /// Propose a replacement only after successful summarisation. Propagate patch validation errors.
    async fn before_llm_call(
        &self,
        _session_id: &str,
        memory: &crate::Memory,
        ctx: &mut crate::HookContext<'_>,
    ) -> Result<Option<ContextPatch>, crate::AgentError> {
        let Some(prompt_tokens) = self.eligible_prompt_tokens(memory) else {
            return Ok(None);
        };
        let Some((request, history_len)) = self.summary_request(memory.messages()) else {
            return Ok(None);
        };
        let Some(summary) = self.summarize(request, prompt_tokens, ctx).await else {
            return Ok(None);
        };

        self.reset_retry_state();
        Ok(Some(summary_patch(memory, history_len, &summary)?))
    }
}

/// Replace the summarised prefix and any prior summaries in one version-checked patch.
/// Keep unrelated system messages and the complete recent tool groups.
fn summary_patch(
    memory: &crate::Memory,
    mut remaining_to_remove: usize,
    summary: &str,
) -> Result<ContextPatch, crate::memory::ContextError> {
    let mut removed = Vec::new();
    let mut insert_at = 0;
    // RemoveMany runs first, so only retained messages determine the system prefix.
    let mut in_system_prefix = true;
    for (message, key) in memory.messages().iter().zip(memory.references()) {
        if message.role == Role::System {
            if message.content.starts_with(COMPACT_SUMMARY_MARKER) {
                removed.push(*key);
            } else if in_system_prefix {
                insert_at += 1;
            }
        } else if remaining_to_remove > 0 {
            removed.push(*key);
            remaining_to_remove -= 1;
        } else {
            // Keep looking for old summaries without moving the insertion point.
            in_system_prefix = false;
        }
    }

    let replacement = Message::new(
        Role::System,
        format!("{COMPACT_SUMMARY_MARKER}\n\n{summary}"),
    );
    memory.patch(
        "macro_compact",
        vec![
            ContextOperation::RemoveMany(removed),
            ContextOperation::insert(insert_at, replacement),
        ],
    )
}

/// Find the previous summary to merge into the next one.
fn previous_summary(messages: &[Message]) -> Option<&Message> {
    messages
        .iter()
        .find(|m| m.role == Role::System && m.content.starts_with(COMPACT_SUMMARY_MARKER))
}

/// Retain complete assistant/tool groups even when the requested suffix cuts one.
fn compact_prefix(messages: &[Message], keep: usize) -> impl Iterator<Item = &Message> {
    let history = messages.iter().filter(|m| m.role != Role::System);
    let mut count = history.clone().count().saturating_sub(keep);
    // If the retained suffix starts with a result, keep its whole group.
    let mut start = 0;
    for (i, msg) in history.clone().enumerate() {
        if msg.role != Role::Tool {
            start = i;
        }
        if i == count {
            count = start;
            break;
        }
    }
    history.take(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{ContextError, Memory};

    /// Drain the selected prefix from a detached test history.
    fn drain_for_compact(messages: &mut Vec<Message>, keep_last_n: usize) -> Vec<Message> {
        let to_drain = compact_prefix(messages, keep_last_n).count();
        if to_drain == 0 {
            return Vec::new();
        }
        let mut drained = Vec::with_capacity(to_drain);
        let mut kept = Vec::with_capacity(messages.len() - to_drain);
        let mut drained_so_far = 0;
        for msg in messages.drain(..) {
            if msg.role != Role::System && drained_so_far < to_drain {
                drained.push(msg);
                drained_so_far += 1;
            } else {
                kept.push(msg);
            }
        }
        *messages = kept;
        drained
    }

    fn user_msg(content: &str) -> Message {
        Message::new(Role::User, content)
    }

    fn sys_msg(content: &str) -> Message {
        Message::new(Role::System, content)
    }

    /// Exercise prefix selection and patch validation with a fixed summary instead of a model.
    fn compact_with_fixed_summary(
        messages: Vec<Message>,
        keep_last_n: usize,
    ) -> Result<Memory, ContextError> {
        let memory = Memory::from(messages);
        let history_len = compact_prefix(memory.messages(), keep_last_n).count();
        let patch = summary_patch(&memory, history_len, "summary")?;
        memory.patched(&patch)
    }

    /// A trailing instruction must stay after both halves of the retained tool exchange.
    #[test]
    fn trailing_system_message_keeps_tool_group_intact() -> Result<(), ContextError> {
        use crate::{ToolCall, ToolCallFunction, ToolCallKind};

        let request = Message::assistant_with_tools(
            "",
            vec![ToolCall {
                index: 0,
                id: "lookup-1".into(),
                kind: ToolCallKind::Function,
                function: ToolCallFunction {
                    name: "lookup".into(),
                    arguments: "{}".into(),
                },
            }],
        );
        let result = Message::tool_result("lookup-1", "found");
        let history = vec![
            user_msg("old"),
            request.clone(),
            result.clone(),
            sys_msg("later instruction"),
        ];

        let compacted = compact_with_fixed_summary(history, 2)?;
        assert_eq!(
            compacted.messages(),
            [
                sys_msg(&format!("{COMPACT_SUMMARY_MARKER}\n\nsummary")),
                request,
                result,
                sys_msg("later instruction"),
            ]
        );
        Ok(())
    }

    /// Removing the old turn makes one instruction part of the prefix, but not the later one.
    #[test]
    fn summary_follows_only_the_retained_system_prefix() -> Result<(), ContextError> {
        let history = vec![
            sys_msg("initial"),
            user_msg("old"),
            sys_msg("updated policy"),
            user_msg("recent"),
            sys_msg("reminder"),
            Message::new(Role::Assistant, "reply"),
            sys_msg(&format!("{COMPACT_SUMMARY_MARKER}\n\nprevious")),
        ];

        let compacted = compact_with_fixed_summary(history, 2)?;
        assert_eq!(
            compacted.messages(),
            [
                sys_msg("initial"),
                sys_msg("updated policy"),
                sys_msg(&format!("{COMPACT_SUMMARY_MARKER}\n\nsummary")),
                user_msg("recent"),
                sys_msg("reminder"),
                Message::new(Role::Assistant, "reply"),
            ]
        );
        Ok(())
    }

    // ── drain_for_compact tests ────────────────────────────────────────────

    #[test]
    fn test_drain_preserves_last_n_messages() {
        let mut messages: Vec<Message> = (0..15).map(|i| user_msg(&format!("msg_{i}"))).collect();
        let initial_len = messages.len();
        let old = drain_for_compact(&mut messages, 10);
        assert_eq!(old.len(), initial_len - 10);
        assert_eq!(messages.len(), 10);
    }

    #[test]
    fn test_drain_noop_when_fewer_than_keep() {
        let mut messages = vec![user_msg("a"), user_msg("b")];
        let old = drain_for_compact(&mut messages, 10);
        assert!(old.is_empty());
    }

    #[test]
    fn test_drain_preserves_system_messages() {
        let mut messages = vec![sys_msg("System instructions")];
        for i in 0..12 {
            messages.push(user_msg(&format!("msg_{i}")));
        }
        let old = drain_for_compact(&mut messages, 10);
        assert_eq!(old.len(), 2);
        assert_eq!(messages[0].role, Role::System);
    }

    #[test]
    fn test_role_label_all_variants() {
        assert_eq!(Role::System.label(), "System");
        assert_eq!(Role::User.label(), "User");
        assert_eq!(Role::Assistant.label(), "Assistant");
        assert_eq!(Role::Tool.label(), "Tool");
    }

    #[test]
    fn test_compact_error_display() {
        assert!(
            CompactError::SummariserFailed("test".into())
                .to_string()
                .contains("summariser failed")
        );
    }

    // ── MacroCompactHook token-based threshold tests ──────────────────────

    use crate::provider::{
        Choice, ChoiceMessage, CompletionRequest, CompletionResponse, FinishReason, LLMClient,
        ProviderError, Usage,
    };
    use std::sync::Arc;

    /// Never forward an attachment or signed URL to the separate summary model.
    #[test]
    fn image_summary_uses_only_ordered_placeholders() -> Result<(), Box<dyn std::error::Error>> {
        use crate::{ContentBlock, Image, MessageContent};
        let input = MessageContent::blocks(vec![
            ContentBlock::text("before"),
            ContentBlock::image(Image::from_url("https://example.org/secret")?),
            ContentBlock::text("after"),
        ])?;
        let messages = vec![
            Message::user(input),
            Message::new(Role::Assistant, "answer"),
            Message::new(Role::User, "latest"),
        ];
        let (request, _) = MacroCompactHook::new("summary", 1, 1)
            .summary_request(&messages)
            .ok_or("missing summary")?;
        let prompt = request.messages[0]
            .content
            .as_text()
            .ok_or("non-text summary")?;
        assert!(prompt.contains("before[Image]after") && !prompt.contains("secret"));
        Ok(())
    }

    /// Panic if a skipped compaction reaches the model.
    struct PanicClient;

    #[crate::async_trait]
    impl LLMClient for PanicClient {
        async fn generate(
            &self,
            _req: CompletionRequest,
        ) -> Result<CompletionResponse, ProviderError> {
            panic!("skipped compaction must not call generate");
        }

        async fn stream(
            &self,
            _req: CompletionRequest,
        ) -> Result<
            futures_util::stream::BoxStream<
                'static,
                Result<crate::provider::StreamChunk, ProviderError>,
            >,
            ProviderError,
        > {
            panic!("MacroCompactHook should not call stream when last_usage is None");
        }
    }

    #[tokio::test]
    async fn test_macro_compact_skips_when_no_usage() {
        // When `last_usage` is `None` (first LLM call), compaction should
        // be skipped entirely — no LLM call, no messages modified.
        let client = PanicClient;
        let hook = MacroCompactHook::new("test-model", 10, 5);
        let mem: SharedMemory = SharedMemory::default();
        // mem.last_usage is None by default
        crate::memory::test_edit_with_context(&hook, &mem, &mut crate::HookContext::new(&client))
            .await;
        // Should have returned early — memory is still empty.
        assert!(mem.read().unwrap().messages().is_empty());
    }

    /// The fixture has exactly 5000 prompt tokens and two non-system messages.
    /// Neither the threshold boundary nor a fully retained history needs a summary.
    #[tokio::test]
    async fn threshold_or_fully_retained_history_skips_summary() -> Result<(), crate::AgentError> {
        let memory = make_memory_with_history(1).read()?;
        for (threshold, keep) in [(5000, 0), (4999, 2)] {
            let hook = MacroCompactHook::new("test", threshold, keep);
            assert!(
                hook.before_llm_call("test", &memory, &mut crate::HookContext::new(&PanicClient))
                    .await?
                    .is_none()
            );
        }
        Ok(())
    }

    /// A mock LLM client that records every summarisation prompt it
    /// receives and returns a fixed summary.
    struct RecordingClient {
        prompts: Arc<std::sync::Mutex<Vec<String>>>,
    }

    #[crate::async_trait]
    impl LLMClient for RecordingClient {
        async fn generate(
            &self,
            req: CompletionRequest,
        ) -> Result<CompletionResponse, ProviderError> {
            tokio::task::yield_now().await;
            self.prompts
                .lock()
                .expect("prompt log poisoned")
                .push(req.messages[0].content.text_preview().into_owned());
            Ok(CompletionResponse {
                id: "test".into(),
                object: "chat.completion".into(),
                created: 0,
                model: "test-model".into(),
                choices: vec![Choice {
                    index: 0,
                    message: ChoiceMessage {
                        role: Role::Assistant,
                        content: Some("Fresh merged summary".into()),
                        reasoning_content: None,
                        tool_calls: None,
                    },
                    finish_reason: Some(FinishReason::Stop),
                }],
                usage: None,
            })
        }

        async fn stream(
            &self,
            _req: CompletionRequest,
        ) -> Result<
            futures_util::stream::BoxStream<
                'static,
                Result<crate::provider::StreamChunk, ProviderError>,
            >,
            ProviderError,
        > {
            panic!("RecordingClient::stream should not be called");
        }
    }

    /// Build a memory with a core system prompt, `n` user/assistant pairs,
    /// and `last_usage` set well over any test threshold.
    fn make_memory_with_history(n: usize) -> SharedMemory {
        let mem: SharedMemory = SharedMemory::default();
        {
            let mut m = mem.write().expect("memory lock poisoned");
            m.push(Message::new(Role::System, "[SYSPROMPT]\n\ncore prompt"));
            for i in 0..n {
                m.push(Message::new(Role::User, format!("user message {i}")));
                m.push(Message::new(
                    Role::Assistant,
                    format!("assistant reply {i}"),
                ));
            }
            m.last_usage = Some(Usage {
                prompt_tokens: 5000,
                completion_tokens: 10,
                total_tokens: 5010,
            });
        }
        mem
    }

    fn summary_count(mem: &SharedMemory) -> usize {
        mem.read()
            .expect("memory lock poisoned")
            .messages()
            .iter()
            .filter(|m| m.content.starts_with(COMPACT_SUMMARY_MARKER))
            .count()
    }

    /// A successful retry clears the delay even if the next prompt is smaller.
    #[tokio::test]
    async fn successful_retry_allows_smaller_over_budget_prompts() -> Result<(), crate::AgentError>
    {
        let client = RecordingClient {
            prompts: Arc::default(),
        };
        let hook = MacroCompactHook::new("test", 0, 0);
        let mut memory = make_memory_with_history(1).read()?;

        // Simulate a failed request and check both sides of the 4096-token margin.
        assert!(hook.record_failure(5000));
        for (tokens, expected) in [(9096, false), (9097, true), (5000, true)] {
            memory.last_usage = Some(Usage {
                prompt_tokens: tokens,
                completion_tokens: 0,
                total_tokens: tokens,
            });
            let patch = hook
                .before_llm_call("test", &memory, &mut crate::HookContext::new(&client))
                .await?;
            assert_eq!(patch.is_some(), expected, "prompt tokens = {tokens}");
        }
        Ok(())
    }

    /// Suspend the model, apply another edit to the same context, then
    /// check that no stale proposal can overwrite any newer revision.
    #[tokio::test]
    async fn stale_summary_cannot_replace_edited_appended_or_resummarized_context() {
        let client = RecordingClient {
            prompts: Default::default(),
        };
        let hook = MacroCompactHook::new("test", 10, 2);
        let mem = make_memory_with_history(6);
        let snapshot = mem.read().unwrap();
        let mut context = crate::HookContext::new(&client);
        let mut pending = std::pin::pin!(hook.before_llm_call("test", &snapshot, &mut context));
        assert!(futures_util::poll!(&mut pending).is_pending());
        let edits = [
            ContextOperation::Replace(snapshot.references()[1], user_msg("edited").into()),
            ContextOperation::insert(snapshot.len(), user_msg("new turn")),
            ContextOperation::insert(1, sys_msg(&format!("{COMPACT_SUMMARY_MARKER} new summary"))),
        ];
        let changed = edits.map(|op| {
            snapshot
                .patched(&snapshot.patch("concurrent", vec![op]).unwrap())
                .unwrap()
        });
        let summary = pending.await.unwrap().unwrap();
        for context in changed {
            assert_eq!(context.context_id(), snapshot.context_id());
            assert!(matches!(
                context.patched(&summary),
                Err(crate::memory::ContextError::Stale)
            ));
        }
    }

    #[tokio::test]
    async fn test_macro_compact_summary_has_marker() {
        let prompts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let client = RecordingClient {
            prompts: prompts.clone(),
        };
        let hook = MacroCompactHook::new("test-model", 10, 2);
        let mem = make_memory_with_history(6);

        crate::memory::test_edit_with_context(&hook, &mem, &mut crate::HookContext::new(&client))
            .await;

        let m = mem.read().expect("memory lock poisoned");
        assert_eq!(
            summary_count(&mem),
            1,
            "exactly one [COMPACT_SUMMARY] message"
        );
        let summary = m
            .messages()
            .iter()
            .find(|m| m.content.starts_with(COMPACT_SUMMARY_MARKER))
            .expect("summary present");
        assert_eq!(
            summary.content,
            format!("{COMPACT_SUMMARY_MARKER}\n\nFresh merged summary"),
            "summary must carry the marker prefix"
        );
    }

    #[tokio::test]
    async fn test_macro_compact_replaces_and_merges_old_summary() {
        let prompts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let client = RecordingClient {
            prompts: prompts.clone(),
        };
        let hook =
            MacroCompactHook::new("test-model", 10, 2).with_instructions("Keep order numbers.");
        let mem = make_memory_with_history(6);

        // Capture a real message before the first summary replaces it.
        let original = mem
            .read()
            .unwrap()
            .messages()
            .iter()
            .find(|message| message.role == Role::User)
            .unwrap()
            .content
            .clone();
        // First compaction — no previous summary to merge.
        crate::memory::test_edit_with_context(&hook, &mem, &mut crate::HookContext::new(&client))
            .await;
        assert_eq!(summary_count(&mem), 1, "one summary after first compaction");

        assert!(
            mem.read()
                .unwrap()
                .messages()
                .iter()
                .all(|m| m.content != original)
        );
        // Continue the conversation so there is new material to drain.
        {
            let mut m = mem.write().expect("memory lock poisoned");
            for i in 6..9 {
                m.push(Message::new(Role::User, format!("user message {i}")));
                m.push(Message::new(
                    Role::Assistant,
                    format!("assistant reply {i}"),
                ));
            }
        }

        // Second compaction — old summary must be replaced, not duplicated,
        // and its content must be fed into the new summarisation prompt.
        crate::memory::test_edit_with_context(&hook, &mem, &mut crate::HookContext::new(&client))
            .await;
        assert_eq!(
            summary_count(&mem),
            1,
            "still exactly one summary after re-compaction"
        );

        let log = prompts.lock().expect("prompt log poisoned");
        assert_eq!(log.len(), 2, "two summarisation calls");
        assert!(
            log.iter()
                .all(|prompt| prompt.starts_with("Keep order numbers.\n\n"))
        );
        assert!(
            !log[0].contains("Previous summary"),
            "first prompt must not reference a previous summary"
        );
        assert!(
            log[1].contains("Previous summary"),
            "second prompt must incorporate the old summary"
        );
        assert!(
            log[1].contains("Fresh merged summary"),
            "old summary content must be fed into the new summarisation"
        );
    }

    struct FailingClient;
    #[crate::async_trait]
    impl LLMClient for FailingClient {
        async fn generate(
            &self,
            _req: CompletionRequest,
        ) -> Result<CompletionResponse, ProviderError> {
            Err(ProviderError::StreamingNotSupported)
        }
        async fn stream(
            &self,
            _req: CompletionRequest,
        ) -> Result<
            futures_util::stream::BoxStream<
                'static,
                Result<crate::provider::StreamChunk, ProviderError>,
            >,
            ProviderError,
        > {
            panic!("FailingClient::stream should not be called");
        }
    }

    #[tokio::test]
    async fn test_macro_compact_failure_preserves_old_summary() {
        // A client that always fails — compaction must not remove the
        // previous summary when the new one cannot be produced.
        let client = FailingClient;
        let hook = MacroCompactHook::new("test-model", 10, 2);
        let mem = make_memory_with_history(6);

        // First attempt fails — no summary inserted.
        crate::memory::test_edit_with_context(&hook, &mem, &mut crate::HookContext::new(&client))
            .await;
        assert_eq!(summary_count(&mem), 0, "no summary on failure");

        // Seed a summary manually, then fail again — it must survive.
        {
            let mut m = mem.write().expect("memory lock poisoned");
            m.push(Message::new(
                Role::System,
                format!("{COMPACT_SUMMARY_MARKER}\n\nvaluable old summary"),
            ));
        }
        hook.on_run_start("test", "", &mem, &mut crate::HookContext::default())
            .await;
        crate::memory::test_edit_with_context(&hook, &mem, &mut crate::HookContext::new(&client))
            .await;
        assert_eq!(
            summary_count(&mem),
            1,
            "old summary must survive a failed re-compaction"
        );
    }

    #[tokio::test]
    async fn test_macro_compact_failure_keeps_history_intact() {
        // The H1 regression anchor: before the summarise-first redesign,
        // the drain happened BEFORE the summariser call, so a failed
        // summarisation permanently destroyed every drained message.
        let client = FailingClient;
        let hook = MacroCompactHook::new("test-model", 10, 2);
        let mem = make_memory_with_history(6);
        let before = mem.read().expect("memory lock poisoned").messages().len();

        crate::memory::test_edit_with_context(&hook, &mem, &mut crate::HookContext::new(&client))
            .await;

        let m = mem.read().expect("memory lock poisoned");
        assert_eq!(
            m.messages().len(),
            before,
            "no message may be lost when the summariser fails"
        );
        assert_eq!(summary_count(&mem), 0, "no summary on failure");
        assert!(
            m.messages()
                .iter()
                .any(|msg| msg.content == "user message 0"),
            "the oldest message must survive a failed compaction"
        );
    }

    #[tokio::test]
    async fn test_macro_compact_retry_gate_waits_for_growth() {
        // After a failed attempt, further calls at the same context size
        // must NOT re-invoke the summariser; once the context grows past
        // the gate, the next attempt is allowed; a fresh run resets the
        // gate.
        struct CountingFailingClient {
            calls: Arc<std::sync::atomic::AtomicUsize>,
        }
        #[crate::async_trait]
        impl LLMClient for CountingFailingClient {
            async fn generate(
                &self,
                _req: CompletionRequest,
            ) -> Result<CompletionResponse, ProviderError> {
                use std::sync::atomic::Ordering;
                self.calls.fetch_add(1, Ordering::Relaxed);
                Err(ProviderError::http_message("summariser down"))
            }
            async fn stream(
                &self,
                _req: CompletionRequest,
            ) -> Result<
                futures_util::stream::BoxStream<
                    'static,
                    Result<crate::provider::StreamChunk, ProviderError>,
                >,
                ProviderError,
            > {
                panic!("CountingFailingClient::stream should not be called");
            }
        }

        use std::sync::atomic::{AtomicUsize, Ordering};

        let calls = Arc::new(AtomicUsize::new(0));
        let client = CountingFailingClient {
            calls: Arc::clone(&calls),
        };
        let hook = MacroCompactHook::new("test-model", 10, 2);
        // make_memory_with_history sets last_usage to 5000 prompt tokens.
        let mem = make_memory_with_history(6);

        // First attempt: gate open → summariser called, fails.
        crate::memory::test_edit_with_context(&hook, &mem, &mut crate::HookContext::new(&client))
            .await;
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        // Same context size → gate blocks the retry.
        crate::memory::test_edit_with_context(&hook, &mem, &mut crate::HookContext::new(&client))
            .await;
        assert_eq!(
            calls.load(Ordering::Relaxed),
            1,
            "retry gate must block same-size retries"
        );

        // Context grows past failed_at + growth (5000 + 4096) → gate opens.
        mem.write().expect("memory lock poisoned").last_usage = Some(Usage {
            prompt_tokens: 9100,
            completion_tokens: 10,
            total_tokens: 9110,
        });
        crate::memory::test_edit_with_context(&hook, &mem, &mut crate::HookContext::new(&client))
            .await;
        assert_eq!(
            calls.load(Ordering::Relaxed),
            2,
            "retry gate must open after meaningful context growth"
        );

        // A fresh run resets the gate.
        hook.on_run_start(
            "test",
            "new input",
            &mem,
            &mut crate::HookContext::default(),
        )
        .await;
        crate::memory::test_edit_with_context(&hook, &mem, &mut crate::HookContext::new(&client))
            .await;
        assert_eq!(
            calls.load(Ordering::Relaxed),
            3,
            "on_run_start must reset the retry gate"
        );
    }
}
