//! Observability hook — captures full-chain trace events via the [`AgentHook`] interface.
//!
//! This hook instruments every phase of the agent lifecycle: run start/finish,
//! step transitions, LLM calls (start/end/error), and tool execution (start/end/reject).
//! Events are dispatched to the [`tracing`] infrastructure via [`TraceStore::emit`].

use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::engine::{AgentError, AgentHook};
use crate::memory::SharedMemory;
use crate::provider::{Message, ProviderError, ToolCall};

use super::{TraceEvent, TraceStore};

/// An [`AgentHook`] that records trace events into a shared [`TraceStore`].
///
/// The hook holds its own clone of [`SharedMemory`] so it can read
/// `last_usage` during [`on_llm_end`](AgentHook::on_llm_end) (which only
/// receives `&Message`, not `&SharedMemory`).
pub struct ObservabilityHook {
    store: Arc<TraceStore>,
    memory: SharedMemory,

    /// Captured at `on_run_start` for computing total run duration.
    run_start: Mutex<Option<Instant>>,
    /// Captured at `on_llm_start` for computing LLM call duration.
    llm_start: Mutex<Option<Instant>>,
    /// Captured at `before_tool_call` for computing tool execution duration,
    /// keyed by tool call ID.
    tool_starts: Mutex<HashMap<String, Instant>>,
}

impl ObservabilityHook {
    pub fn new(store: Arc<TraceStore>, memory: SharedMemory) -> Self {
        Self {
            store,
            memory,
            run_start: Mutex::new(None),
            llm_start: Mutex::new(None),
            tool_starts: Mutex::new(HashMap::new()),
        }
    }

    /// Convenience — emit a trace event and update metrics atomically.
    fn emit(&self, event: TraceEvent) {
        self.store.emit(event);
    }
}

#[crate::async_trait]
impl AgentHook for ObservabilityHook {
    // ── Run lifecycle ──────────────────────────────────────────────────────────

    async fn on_run_start(&self, session_id: &str, user_input: &str, _memory: &SharedMemory) {
        // Reset per-run accumulators.
        self.store.reset_metrics();
        if let Ok(mut ts) = self.tool_starts.lock() {
            ts.clear();
        }

        let now = Instant::now();
        if let Ok(mut rs) = self.run_start.lock() {
            *rs = Some(now);
        }
        self.store
            .metrics
            .is_streaming
            .store(true, Ordering::Relaxed);
        self.store
            .metrics
            .run_started
            .store(true, Ordering::Relaxed);

        // Truncate user input to 200 chars for storage efficiency,
        // using floor_char_boundary to avoid splitting multi-byte UTF-8 chars.
        let truncated = if user_input.len() > 200 {
            let boundary = crate::util::floor_char_boundary(user_input, 200);
            let mut s = user_input[..boundary].to_string();
            s.push('…');
            s
        } else {
            user_input.to_string()
        };

        self.emit(TraceEvent::RunStarted {
            session_id: session_id.to_string(),
            user_input: truncated,
            max_steps: 0,
            max_retries: 0,
        });
    }

    async fn on_run_finish(
        &self,
        _session_id: &str,
        outcome: &crate::engine::RunOutcome,
        _memory: &SharedMemory,
    ) {
        let duration = self
            .run_start
            .lock()
            .ok()
            .and_then(|rs| *rs)
            .map(|start| start.elapsed())
            .unwrap_or_default();

        let outcome_str = match outcome {
            crate::engine::RunOutcome::Success { answer: _ } => "success".to_string(),
            crate::engine::RunOutcome::Error { error } => format!("error: {error}"),
            crate::engine::RunOutcome::Cancelled => "cancelled".to_string(),
        };

        let cumulative_usage = match self.memory.read() {
            Ok(memory) => memory.cumulative_usage(),
            Err(_) => {
                tracing::error!("memory lock poisoned — reporting zero cumulative usage");
                Default::default()
            }
        };

        self.emit(TraceEvent::RunFinished {
            outcome: outcome_str,
            total_duration: duration,
            total_steps: self.store.metrics.steps(),
            total_llm_calls: self.store.metrics.llm_calls_total(),
            total_tool_calls: self.store.metrics.tool_calls(),
            cumulative_usage,
        });

        self.store
            .metrics
            .is_streaming
            .store(false, Ordering::Relaxed);
    }

    // ── Step lifecycle ─────────────────────────────────────────────────────────

    fn on_step_start(&self, _session_id: &str, step: usize, _max_steps: usize) {
        self.store.metrics.step_count.store(step, Ordering::Relaxed);
        self.emit(TraceEvent::StepStarted { step });
    }

    // ── LLM lifecycle ──────────────────────────────────────────────────────────

    async fn on_llm_start(&self, _session_id: &str, memory: &SharedMemory) {
        let step = self.store.metrics.steps();
        self.store
            .metrics
            .total_llm_calls
            .fetch_add(1, Ordering::Relaxed);
        let message_count = memory.read().map(|m| m.len()).unwrap_or(0);

        let now = Instant::now();
        if let Ok(mut ls) = self.llm_start.lock() {
            *ls = Some(now);
        }

        self.emit(TraceEvent::LlmCallStarted {
            step,
            attempt: 0,
            message_count,
        });
    }

    fn on_llm_retry(&self, _: &str, _: usize) {
        self.store
            .metrics
            .total_llm_retries
            .fetch_add(1, Ordering::Relaxed);
        self.store
            .metrics
            .total_llm_calls
            .fetch_add(1, Ordering::Relaxed);
    }

    fn on_llm_end(&self, _session_id: &str, _response: &Message) {
        let step = self.store.metrics.steps();
        let duration = self
            .llm_start
            .lock()
            .ok()
            .and_then(|ls| *ls)
            .map(|start| start.elapsed())
            .unwrap_or_default();

        let usage = self
            .memory
            .read()
            .ok()
            .and_then(|mem| mem.last_usage.clone())
            .unwrap_or(crate::provider::Usage {
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
            });

        self.store.metrics.add_token_usage(&usage);
        self.store.metrics.add_step_tokens(step, usage.clone());

        let finish_reason = inferred_finish_reason(_response);

        self.emit(TraceEvent::LlmCallFinished {
            step,
            attempt: 0,
            duration,
            usage,
            finish_reason,
        });
    }

    fn on_llm_error(
        &self,
        _session_id: &str,
        error: &ProviderError,
        attempt: usize,
        will_retry: bool,
    ) {
        let step = self.store.metrics.steps();
        let duration = self
            .llm_start
            .lock()
            .ok()
            .and_then(|ls| *ls)
            .map(|start| start.elapsed())
            .unwrap_or_default();

        self.store.metrics.add_error(error.to_string());

        self.emit(TraceEvent::LlmCallFailed {
            step,
            attempt,
            error: error.to_string(),
            will_retry,
            duration,
        });
    }

    // ── Tool lifecycle ─────────────────────────────────────────────────────────

    fn before_tool_call(&self, _session_id: &str, tool_call: &ToolCall) -> Result<(), AgentError> {
        let step = self.store.metrics.steps();

        if let Ok(mut ts) = self.tool_starts.lock() {
            ts.insert(tool_call.id.clone(), Instant::now());
        }

        self.emit(TraceEvent::ToolCallStarted {
            tool_call_id: tool_call.id.clone(),
            tool_name: tool_call.function.name.clone(),
            step,
        });

        Ok(())
    }

    fn after_tool_call(&self, _session_id: &str, tool_call: &ToolCall, observation: &str) {
        let duration = self
            .tool_starts
            .lock()
            .ok()
            .and_then(|mut ts| ts.remove(&tool_call.id))
            .map(|start| start.elapsed())
            .unwrap_or_default();

        self.store
            .metrics
            .total_tool_calls
            .fetch_add(1, Ordering::Relaxed);
        self.store
            .metrics
            .add_tool_timing(&tool_call.function.name, duration);

        self.emit(TraceEvent::ToolCallFinished {
            tool_call_id: tool_call.id.clone(),
            tool_name: tool_call.function.name.clone(),
            duration,
            success: true,
            output_size_bytes: observation.len(),
        });
    }

    fn on_tool_failed(&self, _session_id: &str, tool_call: &ToolCall, _error: &str) {
        let duration = self
            .tool_starts
            .lock()
            .ok()
            .and_then(|mut ts| ts.remove(&tool_call.id))
            .map(|start| start.elapsed())
            .unwrap_or_default();

        self.store
            .metrics
            .total_tool_calls
            .fetch_add(1, Ordering::Relaxed);
        self.store
            .metrics
            .total_tool_errors
            .fetch_add(1, Ordering::Relaxed);

        self.emit(TraceEvent::ToolCallFinished {
            tool_call_id: tool_call.id.clone(),
            tool_name: tool_call.function.name.clone(),
            duration,
            success: false,
            output_size_bytes: 0,
        });
    }

    fn on_tool_rejected(&self, _session_id: &str, tool_call: &ToolCall, error: &str) {
        // A later hook rejected this call after our before_tool_call
        // recorded its start — remove the timing entry so it cannot
        // linger, count the rejection (this was previously a dead
        // counter), and emit the trace event.
        if let Ok(mut ts) = self.tool_starts.lock() {
            ts.remove(&tool_call.id);
        }
        self.store
            .metrics
            .total_tool_rejections
            .fetch_add(1, Ordering::Relaxed);

        self.emit(TraceEvent::ToolCallRejected {
            tool_call_id: tool_call.id.clone(),
            tool_name: tool_call.function.name.clone(),
            reason: error.to_string(),
        });
    }
}

/// Infer the legacy reason from tool presence because the hook lacks provider metadata.
fn inferred_finish_reason(response: &Message) -> Option<String> {
    response
        .tool_calls
        .as_ref()
        .map(|tcs| if tcs.is_empty() { "stop" } else { "tool_calls" })
        .or(Some("stop"))
        .map(|s| s.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn counts_started_calls_and_separates_rejections() {
        let store = Arc::new(TraceStore::new());
        let memory = SharedMemory::default();
        let h = ObservabilityHook::new(store.clone(), memory.clone());
        let m = &store.metrics;
        h.on_run_start("s", "", &memory).await;
        h.on_step_start("s", 1, 3);
        h.on_llm_start("s", &memory).await;
        assert_eq!((m.steps(), m.llm_calls(), m.llm_calls_total()), (1, 1, 1));
        h.on_llm_error("s", &ProviderError::http_message("busy"), 0, true);
        assert_eq!(m.llm_calls_total(), 1, "backoff is not a request");
        h.on_llm_retry("s", 1);
        assert_eq!((m.llm_calls(), m.llm_calls_total()), (1, 2));
        let tc: ToolCall = serde_json::from_value(serde_json::json!({
            "index":0, "id":"1", "type":"function",
            "function":{"name":"test","arguments":"{}"}
        }))
        .unwrap();
        h.before_tool_call("s", &tc).unwrap();
        h.on_tool_rejected("s", &tc, "no");
        assert_eq!(
            (m.tool_calls(), m.tool_errors(), m.tool_rejections()),
            (0, 0, 1)
        );
        h.on_run_start("s", "new", &memory).await;
        assert_eq!(
            (
                m.steps(),
                m.llm_calls(),
                m.llm_calls_total(),
                m.tool_rejections()
            ),
            (0, 0, 0, 0)
        );
    }
    use crate::provider::{Role, Usage};

    /// A retry adds an attempt while the accepted response contributes usage once.
    #[tokio::test]
    async fn retry_counts_two_attempts_and_one_usage_with_inferred_stop() {
        // A length-truncated response is indistinguishable from stop in this hook.
        let memory = SharedMemory::default();
        memory.write().unwrap().last_usage = Some(Usage {
            prompt_tokens: 2,
            completion_tokens: 3,
            total_tokens: 5,
        });
        let store = Arc::new(TraceStore::new());
        let hook = ObservabilityHook::new(store.clone(), memory.clone());
        let response = Message::new(Role::Assistant, "partial");
        hook.on_llm_start("test", &memory).await;
        hook.on_llm_retry("test", 1);
        hook.on_llm_end("test", &response);
        assert_eq!(store.metrics.llm_calls(), 1);
        assert_eq!(store.metrics.llm_calls_total(), 2);
        assert_eq!(store.metrics.total_tokens(), 5);
        assert_eq!(inferred_finish_reason(&response).as_deref(), Some("stop"));
    }
}
