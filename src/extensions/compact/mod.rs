//! # Compaction — context memory management
//!
//! Two-tier context compaction:
//!
//! - [`MicroCompactHook`] — an [`AgentHook`] that
//!   proposes a new revision for each eligible old tool result.
//!
//! - [`MacroCompactHook`] — full LLM summarisation: calls a cheap model
//!   when the token budget is exceeded, draining old non-System messages
//!   and inserting a summary as a System message.
//!
//! Other ready-to-use hooks live in their feature module (e.g.
//! [`SkillHook`](crate::skills::SkillHook) in `skills`).  The shared
//! injection helper is [`crate::Memory::system_patch`].

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::engine::AgentHook;
use crate::memory::SharedMemory;
use crate::provider::{CompletionRequest, LLMClient, Message, Role};

use crate::memory::{ContextOperation, ContextPatch};

// ── Constants ─────────────────────────────────────────────────────────────────

/// Fallback placeholder used when a compacted tool output's arguments
/// cannot be parsed into a contextual description.
pub const COMPACTED_TOOL_OUTPUT_PLACEHOLDER: &str = "[Old tool result content cleared]";

/// Prefix shared by all contextual compaction placeholders — also used to
/// detect already-compacted tool outputs (see `format_compact_placeholder`).
pub const COMPACTED_TOOL_OUTPUT_PREFIX: &str = "[Cleared: ";

/// Maximum characters kept from a tool-call argument (command / pattern)
/// when embedded in a contextual placeholder.
const PLACEHOLDER_ARG_TRUNCATE: usize = 60;

/// Default number of recent tool outputs to preserve during compaction.
pub const DEFAULT_KEEP_RECENT_TOOL_OUTPUTS: usize = 15;

/// Default set of tool names whose outputs are eligible for compaction.
pub const DEFAULT_COMPACT_ELIGIBLE_TOOLS: &[&str] =
    &["read", "shell", "grep", "glob", "edit", "write", "ls"];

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
/// Used to keep exactly **one** summary in memory: each time a new summary
/// is generated, the old `[COMPACT_SUMMARY]` message is removed and its
/// content is merged into the new summary (see
/// [`MacroCompactHook::context_patch`]).  The `/new` handler in the TUI also
/// discards this message — a cleared conversation has no history worth
/// summarising.
pub const COMPACT_SUMMARY_MARKER: &str = "[COMPACT_SUMMARY]";

// ── CompactError ───────────────────────────────────────────────────────────────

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

// ── MicroCompactHook ──────────────────────────────────────────────────────────

/// Lightweight tool-output compaction hook.
///
/// Implements [`AgentHook`] — in `context_patch`, clears old tool-result
/// content by replacing it with a contextual placeholder describing
/// what was cleared (tool, file path, line range — see
/// `format_compact_placeholder`).  The most recent `keep_recent` outputs
/// per compactable tool are preserved.
pub struct MicroCompactHook {
    /// How many of the most recent tool outputs to preserve.
    pub keep_recent: usize,
    /// Which tool names are eligible for output compaction.
    pub compact_eligible_tools: HashSet<String>,
}

impl MicroCompactHook {
    pub fn new(keep_recent: usize, compact_eligible_tools: HashSet<String>) -> Self {
        Self {
            keep_recent,
            compact_eligible_tools,
        }
    }
}

#[crate::async_trait]
impl AgentHook for MicroCompactHook {
    async fn context_patch(
        &self,
        mem: &crate::Memory,
    ) -> Result<Option<ContextPatch>, crate::AgentError> {
        let ops = compact_replacements(
            mem.messages(),
            self.keep_recent,
            &self.compact_eligible_tools,
        )
        .into_iter()
        .map(|(i, body)| ContextOperation::Replace(mem.references()[i], body.into()))
        .collect::<Vec<_>>();
        if ops.is_empty() {
            return Ok(None);
        }
        Ok(Some(mem.patch("micro_compact", ops)?))
    }
}

// ── MacroCompactHook ──────────────────────────────────────────────────────────

/// Full LLM summarisation hook.
///
/// Implements [`AgentHook`] — in `context_patch`, checks whether the
/// conversation's `prompt_tokens` (from the previous LLM response, stored
/// on `Memory::last_usage`) exceeds `threshold` tokens.  If it does:
/// snapshots the messages that would be drained, calls the compact model
/// for a summary, and **only after a successful summarisation** drains
/// old non-System messages (keeping the most recent `keep_last_n`) and
/// inserts the summary as a System message.  A failed summarisation
/// leaves the history untouched; retries are gated until the context
/// grows beyond the size at which it last failed.
///
/// The engine awaits the summary before running the next hook.
#[non_exhaustive]
pub struct MacroCompactHook<C: LLMClient> {
    /// Model name for summarisation (cheap model).
    pub compact_model: String,
    /// Token budget before compaction triggers (compared against
    /// `prompt_tokens` from the previous LLM response).
    pub threshold: usize,
    /// Number of non-System messages to preserve during drain.
    pub keep_last_n: usize,
    /// LLM client (same provider, different model).
    pub client: C,
    /// Set when a summarisation attempt fails.  The retry gate in
    /// `context_patch` **reads** this flag: after a failure, no further
    /// attempt is made until the context grows meaningfully beyond the
    /// size at which it last failed (see `last_failed_tokens`).
    pub compaction_failed: AtomicBool,
    /// Prompt-token count at the last failed summarisation — the retry
    /// gate re-attempts once the context exceeds this plus a growth
    /// margin.
    last_failed_tokens: AtomicUsize,
}

impl<C: LLMClient> MacroCompactHook<C> {
    pub fn new(compact_model: String, threshold: usize, keep_last_n: usize, client: C) -> Self {
        Self {
            compact_model,
            threshold,
            keep_last_n,
            client,
            compaction_failed: AtomicBool::new(false),
            last_failed_tokens: AtomicUsize::new(0),
        }
    }
}

#[crate::async_trait]
impl<C: LLMClient> AgentHook for MacroCompactHook<C> {
    /// Reset the retry gate at the start of a fresh run — a new
    /// conversation deserves a fresh compaction attempt.
    async fn on_run_start(&self, _session_id: &str, _user_input: &str, _memory: &SharedMemory) {
        self.compaction_failed.store(false, Ordering::Relaxed);
        self.last_failed_tokens.store(0, Ordering::Relaxed);
    }

    async fn context_patch(
        &self,
        mem: &crate::Memory,
    ) -> Result<Option<ContextPatch>, crate::AgentError> {
        let prompt_tokens = {
            match &mem.last_usage {
                Some(usage) if usage.prompt_tokens as usize > self.threshold => usage.prompt_tokens,
                Some(usage) => {
                    tracing::debug!(
                        prompt_tokens = usage.prompt_tokens,
                        threshold = self.threshold,
                        "macro-compaction not triggered",
                    );
                    return Ok(None);
                }
                None => {
                    // No usage data yet (first LLM call of the session).
                    // Skip compaction — after this call completes,
                    // `last_usage` will be populated for the next check.
                    tracing::debug!("macro-compaction skipped: no usage data yet");
                    return Ok(None);
                }
            }
        };

        // ── Retry gate (after a failed attempt) ─────────────────────
        // A failed attempt no longer loses any history (see the commit
        // step below), so this gate is pure cost control: do not burn a
        // summariser call on EVERY subsequent LLM call — wait until the
        // context grows meaningfully beyond the size at which it last
        // failed.
        if self.compaction_failed.load(Ordering::Relaxed) {
            let growth = (self.threshold / 10).max(4096);
            let retry_at = self.last_failed_tokens.load(Ordering::Relaxed) + growth;
            if prompt_tokens as usize <= retry_at {
                tracing::debug!(
                    prompt_tokens,
                    retry_at,
                    "macro-compaction skipped: last attempt failed, waiting for context growth"
                );
                return Ok(None);
            }
        }

        // ── Snapshot the messages that WOULD be drained ─────────────
        // Nothing leaves memory yet — if the summariser fails, the
        // history is untouched.  The drain itself happens in the commit
        // step, only after a successful summarisation.

        let (old, previous) = {
            let old: Vec<_> = compact_prefix(mem.messages(), self.keep_last_n)
                .cloned()
                .collect();
            (old, previous_summary(mem.messages()).cloned())
        };
        if old.is_empty() {
            return Ok(None);
        }
        let prev_summary = previous
            .as_ref()
            .map(|m| m.content.trim_start_matches(COMPACT_SUMMARY_MARKER).trim());

        tracing::info!(
            drained_count = old.len(),
            keep_last_n = self.keep_last_n,
            prev_summary = prev_summary.is_some(),
            "macro-compaction triggered, summarising drained messages",
        );

        // Build summarisation transcript
        let transcript: String = old
            .iter()
            .map(|m| format!("[{}]: {}", m.role.label(), m.content))
            .collect::<Vec<_>>()
            .join("\n\n");
        tracing::debug!(
            message_count = old.len(),
            transcript_chars = transcript.len(),
            "macro-compaction transcript built",
        );

        // When a previous summary exists, the output must cover the FULL
        // history (old summary + newly drained messages), not just the
        // new segment — this keeps context intact across compactions.
        let prompt = if let Some(prev) = prev_summary {
            format!(
                "Summarise the following conversation history concisely into a single paragraph. \
                 You MUST preserve:\n\
                 - Every file path the agent read or modified, with line ranges when known\n\
                 - Every shell command the agent ran and its outcome (success/failure)\n\
                 - All unfinished tasks and pending user requests\n\
                 - All decisions the agent made and the reasoning behind them\n\
                 - User preferences, constraints, and feedback\n\
                 A previous summary of earlier conversation exists — incorporate its key \
                 points so the output reflects the FULL history:\n\n\
                 [Previous summary]\n{prev}\n\n\
                 [New conversation]\n{transcript}\n\n\
                 Output only the updated summary, no preamble or meta-commentary."
            )
        } else {
            format!(
                "Summarise the following conversation history concisely into a single paragraph. \
                 You MUST preserve:\n\
                 - Every file path the agent read or modified, with line ranges when known\n\
                 - Every shell command the agent ran and its outcome (success/failure)\n\
                 - All unfinished tasks and pending user requests\n\
                 - All decisions the agent made and the reasoning behind them\n\
                 - User preferences, constraints, and feedback\n\
                 Output only the summary, no preamble or meta-commentary:\n\n{transcript}"
            )
        };

        tracing::debug!(
            model = %self.compact_model,
            prompt_chars = prompt.len(),
            merges_prev_summary = prev_summary.is_some(),
            "macro-compaction calling summariser",
        );

        let request =
            CompletionRequest::new(&self.compact_model, vec![Message::new(Role::User, prompt)]);

        let result = self.client.generate(request).await;

        match result {
            Ok(resp) => {
                let finish_reason = resp.choices.first().and_then(|c| c.finish_reason.clone());
                let summary = resp
                    .choices
                    .into_iter()
                    .next()
                    .and_then(|c| c.message.content)
                    .unwrap_or_default();
                tracing::debug!(
                    model = %resp.model,
                    finish_reason = ?finish_reason,
                    usage = ?resp.usage,
                    summary_chars = summary.len(),
                    "macro-compaction summariser succeeded",
                );
                if summary.trim().is_empty() || finish_reason != Some(crate::FinishReason::Stop) {
                    // Degenerate model output — treat as failure: leave
                    // the history untouched and gate the next attempt.
                    tracing::warn!(
                        "macro-compaction produced empty or incomplete summary — history untouched"
                    );
                    self.compaction_failed.store(true, Ordering::Relaxed);
                    self.last_failed_tokens
                        .store(prompt_tokens as usize, Ordering::Relaxed);
                    return Ok(None);
                }

                // Success — clear the retry gate.
                self.compaction_failed.store(false, Ordering::Relaxed);
                self.last_failed_tokens.store(0, Ordering::Relaxed);

                // Keep the retained suffix and every unrelated system message.
                let mut remaining = old.len();
                let mut removed = Vec::new();
                let mut insert = 0;
                for (body, key) in mem.messages().iter().zip(mem.references()) {
                    if body.role == Role::System {
                        if body.content.starts_with(COMPACT_SUMMARY_MARKER) {
                            removed.push(*key);
                        } else {
                            insert += 1;
                        }
                    } else if remaining > 0 {
                        removed.push(*key);
                        remaining -= 1;
                    }
                }
                let mut ops = vec![ContextOperation::RemoveMany(removed)];
                ops.push(ContextOperation::insert(
                    insert,
                    Message::new(
                        Role::System,
                        format!("{COMPACT_SUMMARY_MARKER}\n\n{summary}"),
                    ),
                ));
                return Ok(Some(mem.patch("macro_compact", ops)?));
            }
            Err(e) => {
                // Nothing was drained — the history is fully intact.
                // Record the failure and gate retries until the context
                // grows (see the retry gate above).
                let first_failure = !self.compaction_failed.swap(true, Ordering::Relaxed);
                self.last_failed_tokens
                    .store(prompt_tokens as usize, Ordering::Relaxed);
                if first_failure {
                    tracing::warn!(
                        error = %e,
                        prompt_tokens,
                        "Macro-compaction summarisation failed — history untouched; will retry once the context grows",
                    );
                }
            }
        }
        Ok(None)
    }
}

// ── Tool Output Compaction (core algorithm) ───────────────────────────────────

/// Resolve IDs within each assistant group. Providers may reuse the same
/// call ID in another step. Keep only borrowed candidates until the recent
/// suffix has been excluded, then build small replacement bodies.
fn compact_replacements(
    messages: &[Message],
    keep_recent: usize,
    compactable: &HashSet<String>,
) -> Vec<(usize, Message)> {
    let mut calls = HashMap::new();
    let mut eligible = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        if message.role != Role::Tool {
            calls.clear();
            for call in message.tool_calls.iter().flatten() {
                calls.insert(call.id.as_str(), &call.function);
            }
            continue;
        }
        if !is_compacted(message)
            && let Some(id) = message.tool_call_id.as_deref()
            && let Some(function) = calls.get(id)
            && compactable.contains(&function.name)
        {
            eligible.push((index, id, *function));
        }
    }
    eligible.truncate(eligible.len().saturating_sub(keep_recent));
    eligible
        .into_iter()
        .map(|(index, id, function)| {
            let text = format_compact_placeholder(&function.name, &function.arguments);
            let mut body = Message::tool_result(id, text);
            body.name = messages[index].name.clone();
            (index, body)
        })
        .collect()
}

#[cfg(test)]
fn compact_messages(messages: &mut [Message], keep: usize, tools: &HashSet<String>) -> usize {
    let replacements = compact_replacements(messages, keep, tools);
    let count = replacements.len();
    for (i, m) in replacements {
        messages[i] = m;
    }
    count
}

/// Whether a Tool message has already been compacted (either by a
/// contextual placeholder or the legacy fallback).
fn is_compacted(msg: &Message) -> bool {
    msg.content == COMPACTED_TOOL_OUTPUT_PLACEHOLDER
        || msg.content.starts_with(COMPACTED_TOOL_OUTPUT_PREFIX)
}

/// Build a contextual placeholder for a compacted tool output.
///
/// Extracts the file path / command / pattern from the tool-call arguments
/// (a JSON string) so the agent still knows *what* was cleared and can
/// re-fetch it cheaply (e.g. a targeted `read` with `offset`/`limit`).
/// Falls back to [`COMPACTED_TOOL_OUTPUT_PLACEHOLDER`] when the arguments
/// cannot be parsed or lack the expected fields.
fn format_compact_placeholder(tool_name: &str, arguments_json: &str) -> String {
    let Ok(args) = serde_json::from_str::<serde_json::Value>(arguments_json) else {
        return COMPACTED_TOOL_OUTPUT_PLACEHOLDER.to_string();
    };

    let get = |key: &str| args.get(key).and_then(|v| v.as_str()).map(str::to_string);

    let path = match tool_name {
        "read" | "edit" | "write" => get("file_path"),
        "ls" => get("path"),
        _ => None,
    };

    let description = match tool_name {
        "read" => match (path, line_range(&args)) {
            (Some(p), Some(r)) => format!("read {p}{r}"),
            (Some(p), None) => format!("read {p}"),
            _ => return COMPACTED_TOOL_OUTPUT_PLACEHOLDER.to_string(),
        },
        "shell" => match get("command") {
            Some(cmd) => format!("shell \"{}\"", truncate(&cmd)),
            None => return COMPACTED_TOOL_OUTPUT_PLACEHOLDER.to_string(),
        },
        "grep" => match get("pattern") {
            Some(pattern) => match get("path_glob") {
                Some(p) => format!("grep \"{}\" in {p}", truncate(&pattern)),
                None => format!("grep \"{}\"", truncate(&pattern)),
            },
            None => return COMPACTED_TOOL_OUTPUT_PLACEHOLDER.to_string(),
        },
        "glob" => match get("pattern") {
            Some(pattern) => format!("glob \"{}\"", truncate(&pattern)),
            None => return COMPACTED_TOOL_OUTPUT_PLACEHOLDER.to_string(),
        },
        "edit" => match path {
            Some(p) => match get("old_content") {
                // The matched fragment is what was changed — a truncated
                // snippet helps the agent remember which part of the file.
                Some(old) => format!("edit {p}: \"{}\"", truncate(&old)),
                None => format!("edit {p}"),
            },
            None => return COMPACTED_TOOL_OUTPUT_PLACEHOLDER.to_string(),
        },
        // `write` content is deliberately omitted — it can be as large as
        // the output itself and adds no navigation value.
        "write" => match path {
            Some(p) => format!("write {p}"),
            None => return COMPACTED_TOOL_OUTPUT_PLACEHOLDER.to_string(),
        },
        "ls" => match path {
            Some(p) => format!("ls {p}"),
            // `ls` with no path lists the workspace root — still useful.
            None => "ls (workspace root)".to_string(),
        },
        _ => return COMPACTED_TOOL_OUTPUT_PLACEHOLDER.to_string(),
    };

    format!("{COMPACTED_TOOL_OUTPUT_PREFIX}{description} — re-fetch with the tool if needed]")
}

/// Render a line range from `read` arguments (`offset`/`limit`).  Returns
/// `None` when no range info is present. (`edit` is content-based and has
/// no line-range arguments.)
fn line_range(args: &serde_json::Value) -> Option<String> {
    match (args.get("offset"), args.get("limit")) {
        // `offset` is 1-indexed, `limit` is a count — render as inclusive.
        (Some(offset), Some(limit)) => {
            let (Some(offset), Some(limit)) = (offset.as_u64(), limit.as_u64()) else {
                return None;
            };
            Some(format!(
                ":{}-{}",
                offset,
                offset.saturating_add(limit).saturating_sub(1)
            ))
        }
        (Some(offset), None) => Some(format!(":{}", offset.as_u64()?)),
        _ => None,
    }
}

/// Truncate a string to [`PLACEHOLDER_ARG_TRUNCATE`] chars, appending an
/// ellipsis when cut.  Preserves char boundaries.
fn truncate(s: &str) -> String {
    if s.chars().count() <= PLACEHOLDER_ARG_TRUNCATE {
        return s.to_string();
    }
    let cut = crate::util::floor_char_boundary(s, PLACEHOLDER_ARG_TRUNCATE);
    format!("{}…", &s[..cut])
}

// ── Private helpers (also used by tests) ──────────────────────────────────────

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

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::{ToolCall, ToolCallFunction, ToolCallKind};

    fn user_msg(content: &str) -> Message {
        Message::new(Role::User, content)
    }

    fn assistant_msg(content: &str) -> Message {
        Message::new(Role::Assistant, content)
    }

    fn sys_msg(content: &str) -> Message {
        Message::new(Role::System, content)
    }

    fn assistant_with_tool_call(id: &str, tool_name: &str) -> Message {
        assistant_with_tool_call_args(id, tool_name, "{}")
    }

    fn assistant_with_tool_call_args(id: &str, tool_name: &str, arguments: &str) -> Message {
        Message::assistant_with_tools(
            "",
            vec![ToolCall {
                index: 0,
                id: id.to_string(),
                kind: ToolCallKind::Function,
                function: ToolCallFunction {
                    name: tool_name.to_string(),
                    arguments: arguments.to_string(),
                },
            }],
        )
    }

    fn tool_msg(id: &str, content: &str) -> Message {
        Message::tool_result(id, content)
    }

    fn compactable_set(names: &[&str]) -> HashSet<String> {
        names.iter().map(|s| s.to_string()).collect()
    }

    // ── compact_messages tests ─────────────────────────────────────────────

    #[test]
    fn test_compact_tool_output_noop_when_no_tools() {
        let mut messages = vec![user_msg("hello"), assistant_msg("hi there")];
        let compacted = compact_messages(&mut messages, 5, &compactable_set(&["read"]));
        assert_eq!(compacted, 0);
    }

    #[test]
    fn test_compact_tool_output_preserves_recent() {
        let mut messages = vec![
            sys_msg("system prompt"),
            assistant_with_tool_call("call_1", "read"),
            tool_msg("call_1", "file contents one"),
            assistant_msg("processed file one"),
            assistant_with_tool_call("call_2", "read"),
            tool_msg("call_2", "file contents two"),
            assistant_msg("processed file two"),
            assistant_with_tool_call("call_3", "read"),
            tool_msg("call_3", "file contents three"),
            assistant_msg("processed file three"),
        ];
        let compacted = compact_messages(&mut messages, 2, &compactable_set(&["read"]));
        assert_eq!(compacted, 1);
        assert_eq!(messages[2].content, COMPACTED_TOOL_OUTPUT_PLACEHOLDER);
        assert_eq!(messages[5].content, "file contents two");
        assert_eq!(messages[8].content, "file contents three");
    }

    #[test]
    fn test_compact_tool_output_keep_zero_compacts_all() {
        let mut messages = vec![
            assistant_with_tool_call("call_1", "shell"),
            tool_msg("call_1", "command output 1"),
            assistant_with_tool_call("call_2", "shell"),
            tool_msg("call_2", "command output 2"),
        ];
        let compacted = compact_messages(&mut messages, 0, &compactable_set(&["shell"]));
        assert_eq!(compacted, 2);
    }

    /// Call IDs are scoped to a single assistant response.
    #[test]
    fn repeated_call_id_uses_each_groups_own_tool_policy() {
        let messages = [
            assistant_with_tool_call("same", "read"),
            tool_msg("same", "large"),
            assistant_with_tool_call("same", "calculator"),
            tool_msg("same", "42"),
        ];
        let edits = compact_replacements(&messages, 0, &compactable_set(&["read"]));
        assert_eq!(edits.len(), 1);
        assert_eq!(edits[0].0, 1);
    }

    #[test]
    fn test_compact_tool_output_respects_filter() {
        let mut messages = vec![
            assistant_with_tool_call("call_1", "read"),
            tool_msg("call_1", "read output"),
            assistant_with_tool_call("call_2", "calculator"),
            tool_msg("call_2", "42"),
        ];
        let compacted = compact_messages(&mut messages, 0, &compactable_set(&["read"]));
        assert_eq!(compacted, 1);
        assert_eq!(messages[3].content, "42");
    }

    #[test]
    fn test_compact_tool_output_skips_already_compacted() {
        let mut messages = vec![
            assistant_with_tool_call("call_1", "read"),
            tool_msg("call_1", "read output 1"),
            assistant_with_tool_call("call_2", "read"),
            tool_msg("call_2", "read output 2"),
            assistant_with_tool_call("call_3", "read"),
            tool_msg("call_3", "read output 3"),
        ];
        let c1 = compact_messages(&mut messages, 1, &compactable_set(&["read"]));
        assert_eq!(c1, 2);
        let c2 = compact_messages(&mut messages, 2, &compactable_set(&["read"]));
        assert_eq!(c2, 0);
    }

    #[test]
    fn test_compact_tool_output_empty_compactable_set() {
        let mut messages = vec![
            assistant_with_tool_call("call_1", "read"),
            tool_msg("call_1", "output"),
        ];
        let compacted = compact_messages(&mut messages, 0, &HashSet::new());
        assert_eq!(compacted, 0);
    }

    #[test]
    fn test_default_compact_eligible_tools_is_non_empty() {
        assert!(!DEFAULT_COMPACT_ELIGIBLE_TOOLS.is_empty());
    }

    #[test]
    fn test_placeholder_is_non_empty() {
        assert!(!COMPACTED_TOOL_OUTPUT_PLACEHOLDER.is_empty());
    }

    // ── format_compact_placeholder tests ────────────────────────────────────

    #[test]
    fn test_placeholder_read_includes_path_and_range() {
        let p = format_compact_placeholder(
            "read",
            r#"{"file_path": "src/main.rs", "offset": 10, "limit": 50}"#,
        );
        assert_eq!(
            p,
            "[Cleared: read src/main.rs:10-59 — re-fetch with the tool if needed]"
        );
    }

    #[test]
    fn test_placeholder_read_without_range() {
        let p = format_compact_placeholder("read", r#"{"file_path": "src/main.rs"}"#);
        assert_eq!(
            p,
            "[Cleared: read src/main.rs — re-fetch with the tool if needed]"
        );
    }

    #[test]
    fn test_placeholder_read_offset_only() {
        let p = format_compact_placeholder("read", r#"{"file_path": "f.rs", "offset": 42}"#);
        assert!(p.contains("read f.rs:42"), "got: {p}");
    }

    #[test]
    fn test_placeholder_shell_includes_truncated_command() {
        let long_cmd = "cargo ".repeat(20); // 120 chars — over the 60-char cap
        let p = format_compact_placeholder("shell", &format!(r#"{{"command": "{long_cmd}"}}"#));
        assert!(p.starts_with("[Cleared: shell \""), "got: {p}");
        assert!(
            p.ends_with("…\" — re-fetch with the tool if needed]"),
            "got: {p}"
        );
        assert!(p.len() < 120, "placeholder not truncated: {p}");
    }

    #[test]
    fn test_placeholder_grep_glob_edit_ls() {
        let grep = format_compact_placeholder(
            "grep",
            r#"{"pattern": "fn\\s+main", "path_glob": "src/**/*.rs"}"#,
        );
        assert_eq!(
            grep,
            "[Cleared: grep \"fn\\s+main\" in src/**/*.rs — re-fetch with the tool if needed]"
        );

        let glob = format_compact_placeholder("glob", r#"{"pattern": "**/*.rs"}"#);
        assert_eq!(
            glob,
            "[Cleared: glob \"**/*.rs\" — re-fetch with the tool if needed]"
        );

        let edit = format_compact_placeholder(
            "edit",
            r#"{"file_path": "src/fs.rs", "old_content": "fn foo() {\n    let x = 1;\n}"}"#,
        );
        assert_eq!(
            edit,
            "[Cleared: edit src/fs.rs: \"fn foo() {\n    let x = 1;\n}\" — re-fetch with the tool if needed]"
        );

        let ls = format_compact_placeholder("ls", r#"{"path": "src/"}"#);
        assert_eq!(ls, "[Cleared: ls src/ — re-fetch with the tool if needed]");
    }

    #[test]
    fn test_placeholder_ls_without_path() {
        let p = format_compact_placeholder("ls", "{}");
        assert_eq!(
            p,
            "[Cleared: ls (workspace root) — re-fetch with the tool if needed]"
        );
    }

    #[test]
    fn test_placeholder_write_omits_content() {
        let p = format_compact_placeholder(
            "write",
            r#"{"file_path": "output/result.md", "content": "HUGE_CONTENT_SHOULD_NOT_APPEAR"}"#,
        );
        assert_eq!(
            p,
            "[Cleared: write output/result.md — re-fetch with the tool if needed]"
        );
        assert!(!p.contains("HUGE_CONTENT_SHOULD_NOT_APPEAR"));
    }

    #[test]
    fn test_placeholder_fallback_on_invalid_json() {
        assert_eq!(
            format_compact_placeholder("read", "not json at all"),
            COMPACTED_TOOL_OUTPUT_PLACEHOLDER
        );
    }

    #[test]
    fn test_placeholder_fallback_on_missing_fields() {
        // Args parse but lack file_path — not enough to be useful.
        assert_eq!(
            format_compact_placeholder("read", "{}"),
            COMPACTED_TOOL_OUTPUT_PLACEHOLDER
        );
        // Unknown tool names are not summarised.
        assert_eq!(
            format_compact_placeholder("calculator", r#"{"expr": "1+1"}"#),
            COMPACTED_TOOL_OUTPUT_PLACEHOLDER
        );
    }

    // ── compact_messages integration with contextual placeholders ─────────

    #[test]
    fn test_compact_uses_contextual_placeholder() {
        let mut messages = vec![
            assistant_with_tool_call_args(
                "call_1",
                "read",
                r#"{"file_path": "src/fs.rs", "offset": 1, "limit": 320}"#,
            ),
            tool_msg("call_1", "full file contents..."),
            assistant_msg("processed"),
        ];
        let compacted = compact_messages(&mut messages, 0, &compactable_set(&["read"]));
        assert_eq!(compacted, 1);
        assert!(
            messages[1]
                .content
                .starts_with("[Cleared: read src/fs.rs:1-320")
        );
    }

    #[test]
    fn test_compact_skips_contextual_placeholders() {
        let mut messages = vec![
            assistant_with_tool_call_args("call_1", "read", r#"{"file_path": "src/fs.rs"}"#),
            tool_msg("call_1", "file contents"),
        ];
        let c1 = compact_messages(&mut messages, 0, &compactable_set(&["read"]));
        assert_eq!(c1, 1);
        // Second pass must recognise the contextual placeholder and skip it.
        let c2 = compact_messages(&mut messages, 0, &compactable_set(&["read"]));
        assert_eq!(c2, 0);
        assert!(messages[1].content.starts_with("[Cleared: read src/fs.rs"));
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

    /// A mock LLM client that panics if called — used to verify that
    /// `MacroCompactHook::context_patch` returns early when `last_usage` is
    /// `None`, without ever invoking the LLM client.
    struct PanicClient;

    impl LLMClient for PanicClient {
        async fn generate(
            &self,
            _req: CompletionRequest,
        ) -> Result<CompletionResponse, ProviderError> {
            panic!("MacroCompactHook should not call generate when last_usage is None");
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
        let hook: MacroCompactHook<PanicClient> = MacroCompactHook::new(
            "test-model".into(),
            10, // very low threshold — would trigger if checked
            5,
            PanicClient,
        );
        let mem: SharedMemory = SharedMemory::default();
        // mem.last_usage is None by default
        crate::memory::test_edit(&hook, &mem).await;
        // Should have returned early — memory is still empty.
        assert!(mem.read().unwrap().messages().is_empty());
    }

    /// A mock LLM client that records every summarisation prompt it
    /// receives and returns a fixed summary.
    struct RecordingClient {
        prompts: Arc<std::sync::Mutex<Vec<String>>>,
    }

    impl LLMClient for RecordingClient {
        async fn generate(
            &self,
            req: CompletionRequest,
        ) -> Result<CompletionResponse, ProviderError> {
            tokio::task::yield_now().await;
            self.prompts
                .lock()
                .expect("prompt log poisoned")
                .push(req.messages[0].content.clone());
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

    /// Suspend the model, apply another edit to the same context, then
    /// check that no stale proposal can overwrite any newer revision.
    #[tokio::test]
    async fn stale_summary_cannot_replace_edited_appended_or_resummarized_context() {
        let hook = MacroCompactHook::new(
            "test".into(),
            10,
            2,
            RecordingClient {
                prompts: Default::default(),
            },
        );
        let mem = make_memory_with_history(6);
        let snapshot = mem.read().unwrap();
        let mut pending = std::pin::pin!(hook.context_patch(&snapshot));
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
        let hook: MacroCompactHook<RecordingClient> = MacroCompactHook::new(
            "test-model".into(),
            10,
            2,
            RecordingClient {
                prompts: prompts.clone(),
            },
        );
        let mem = make_memory_with_history(6);

        crate::memory::test_edit(&hook, &mem).await;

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
        let hook: MacroCompactHook<RecordingClient> = MacroCompactHook::new(
            "test-model".into(),
            10,
            2,
            RecordingClient {
                prompts: prompts.clone(),
            },
        );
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
        crate::memory::test_edit(&hook, &mem).await;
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
        crate::memory::test_edit(&hook, &mem).await;
        assert_eq!(
            summary_count(&mem),
            1,
            "still exactly one summary after re-compaction"
        );

        let log = prompts.lock().expect("prompt log poisoned");
        assert_eq!(log.len(), 2, "two summarisation calls");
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
        let hook: MacroCompactHook<FailingClient> =
            MacroCompactHook::new("test-model".into(), 10, 2, FailingClient);
        let mem = make_memory_with_history(6);

        // First attempt fails — no summary inserted.
        crate::memory::test_edit(&hook, &mem).await;
        assert_eq!(summary_count(&mem), 0, "no summary on failure");

        // Seed a summary manually, then fail again — it must survive.
        {
            let mut m = mem.write().expect("memory lock poisoned");
            m.push(Message::new(
                Role::System,
                format!("{COMPACT_SUMMARY_MARKER}\n\nvaluable old summary"),
            ));
        }
        hook.on_run_start("test", "", &mem).await;
        crate::memory::test_edit(&hook, &mem).await;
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
        let hook: MacroCompactHook<FailingClient> =
            MacroCompactHook::new("test-model".into(), 10, 2, FailingClient);
        let mem = make_memory_with_history(6);
        let before = mem.read().expect("memory lock poisoned").messages().len();

        crate::memory::test_edit(&hook, &mem).await;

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
        let hook: MacroCompactHook<CountingFailingClient> = MacroCompactHook::new(
            "test-model".into(),
            10,
            2,
            CountingFailingClient {
                calls: Arc::clone(&calls),
            },
        );
        // make_memory_with_history sets last_usage to 5000 prompt tokens.
        let mem = make_memory_with_history(6);

        // First attempt: gate open → summariser called, fails.
        crate::memory::test_edit(&hook, &mem).await;
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        // Same context size → gate blocks the retry.
        crate::memory::test_edit(&hook, &mem).await;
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
        crate::memory::test_edit(&hook, &mem).await;
        assert_eq!(
            calls.load(Ordering::Relaxed),
            2,
            "retry gate must open after meaningful context growth"
        );

        // A fresh run resets the gate.
        hook.on_run_start("test", "new input", &mem).await;
        crate::memory::test_edit(&hook, &mem).await;
        assert_eq!(
            calls.load(Ordering::Relaxed),
            3,
            "on_run_start must reset the retry gate"
        );
    }
}
