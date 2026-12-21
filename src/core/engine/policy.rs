//! Configuration shared by both engine builders. Deadlines cover provider
//! waits and retry delays. Confirmations and dispatched tools always drain.

use crate::{ProviderError, ReasoningEffort};
use std::{num::NonZeroUsize, time::Duration};

/// Limits for one agent. A child has its own policy. Optional limits default
/// to unrestricted. Use struct update syntax to inherit future defaults.
///
/// ```
/// use agent_oxide::ExecutionPolicy;
/// use std::{num::NonZeroUsize, time::Duration};
/// let policy = ExecutionPolicy {
///     reasoning_effort: None,
///     request_timeout: Some(Duration::from_secs(30)),
///     max_parallel_tools: NonZeroUsize::new(4),
///     ..Default::default()
/// };
/// assert_eq!(policy.stream_idle_timeout, Duration::from_secs(120));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecutionPolicy {
    /// None leaves the main model's reasoning effort to the provider.
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Per attempt, wait for a complete response or for a stream to open.
    pub request_timeout: Option<Duration>,
    /// Maximum silence between stream frames, including trailing usage.
    pub stream_idle_timeout: Duration,
    /// Total wall time for one logical model dispatch, including retries.
    /// Expiration never interrupts an in-flight durable confirmation.
    pub model_step_timeout: Option<Duration>,
    /// Concurrent tool tasks per batch. Admission follows request order.
    pub max_parallel_tools: Option<NonZeroUsize>,
    /// Accepted prompts waiting in the managed mailbox or hint queue.
    pub max_pending_prompts: Option<NonZeroUsize>,
    /// Maximum token, reasoning and progress notifications per run. Zero
    /// suppresses previews. Approval and terminal events remain available.
    pub max_preview_events: Option<usize>,
}

impl Default for ExecutionPolicy {
    /// Preserve existing behavior unless an application explicitly sets limits.
    fn default() -> Self {
        Self {
            reasoning_effort: Some(ReasoningEffort::Max),
            request_timeout: None,
            stream_idle_timeout: Duration::from_secs(120),
            model_step_timeout: None,
            max_parallel_tools: None,
            max_pending_prompts: None,
            max_preview_events: None,
        }
    }
}

impl ExecutionPolicy {
    /// Reject invalid limits before claiming resources or starting any work.
    pub(super) fn validate(self) -> Result<(), ProviderError> {
        for (name, limit) in [
            ("request_timeout", self.request_timeout),
            ("stream_idle_timeout", Some(self.stream_idle_timeout)),
            ("model_step_timeout", self.model_step_timeout),
        ] {
            if let Some(duration) = limit
                && (duration.is_zero() || std::time::Instant::now().checked_add(duration).is_none())
            {
                return Err(ProviderError::InvalidLimit(name));
            }
        }
        if self
            .max_pending_prompts
            .is_some_and(|n| n.get() > tokio::sync::Semaphore::MAX_PERMITS)
        {
            return Err(ProviderError::InvalidLimit("max_pending_prompts"));
        }
        Ok(())
    }

    /// Await provider startup or a non-streaming reply. No timer is created
    /// when disabled. A timeout drops the request without replaying it.
    pub(super) async fn request<T>(
        self,
        future: impl Future<Output = Result<T, ProviderError>>,
    ) -> Result<T, ProviderError> {
        match self.request_timeout {
            Some(limit) => tokio::time::timeout(limit, future)
                .await
                .map_err(|_| ProviderError::RequestTimeout(limit))?,
            None => future.await,
        }
    }
}
