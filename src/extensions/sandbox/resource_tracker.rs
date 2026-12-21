//! In-memory quotas shared by sandbox hooks across runs.
//!
//! Approval reserves capacity before dispatch. A terminal callback commits the
//! attempt or refunds the reservation. Each transition takes one short lock.

use super::config::SandboxConfig;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Counts completed and pending calls independently for each session ID.
pub struct ResourceTracker {
    /// The same lock protects admission and all counters, including across hooks.
    sessions: Mutex<HashMap<String, SessionStats>>,
    /// Limit on model responses requesting tools, across runs.
    max_steps_per_session: usize,
    /// Maximum completed plus pending operations per session.
    max_total_operations: usize,
    /// Maximum outstanding shell approvals per session.
    max_concurrent_shells: usize,
}

/// Reservations count towards the total immediately and are refundable until committed.
#[derive(Default)]
struct SessionStats {
    /// Count whole confirmed tool batches, independent of their call count.
    tool_steps: usize,
    /// Successes and failures from this session's current and previous runs.
    completed: usize,
    /// Shell reservations also occupy concurrent execution slots.
    pending_shells: usize,
    /// Other tools only consume the total operation budget.
    pending_other: usize,
}

impl SessionStats {
    /// Select the reservation counter shared by calls of this kind.
    fn pending(&mut self, tool_name: &str) -> &mut usize {
        if tool_name == "shell" {
            &mut self.pending_shells
        } else {
            &mut self.pending_other
        }
    }

    /// Release one reservation. Direct callers may also record an unreserved
    /// operation, so an empty counter must never wrap around.
    fn release(&mut self, tool_name: &str) {
        let pending = self.pending(tool_name);
        *pending = pending.saturating_sub(1);
    }
}

impl ResourceTracker {
    /// Start with no sessions. A zero limit denies all calls subject to that limit.
    pub fn new(config: &SandboxConfig) -> Self {
        Self {
            sessions: Mutex::new(HashMap::new()),
            max_steps_per_session: config.quotas.max_steps_per_session,
            max_total_operations: config.quotas.max_total_operations,
            max_concurrent_shells: config.quotas.max_concurrent_shells,
        }
    }

    /// Count a confirmed tool-calling response once before its approvals.
    /// Rejections still consumed the model step. No tool slot is reserved here.
    pub(super) fn begin_tool_step(&self, session_id: &str) {
        let mut sessions = self
            .sessions
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let stats = sessions.entry(session_id.to_owned()).or_default();
        stats.tool_steps = stats.tool_steps.saturating_add(1);
    }

    /// Reserve one operation and, for shell calls, one concurrent shell slot.
    /// Pair each success with exactly one [`record`](Self::record) or
    /// [`cancel`](Self::cancel). Prefer [`acquire_slot`](Self::acquire_slot)
    /// when approval can fail or be abandoned.
    ///
    /// # Errors
    /// Returns the exhausted limit without reserving anything if either check fails.
    pub fn check(&self, session_id: &str, tool_name: &str) -> Result<(), String> {
        let mut sessions = self
            .sessions
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let stats = sessions.entry(session_id.to_owned()).or_default();

        if self.max_steps_per_session == 0 || stats.tool_steps > self.max_steps_per_session {
            return Err(format!(
                "session quota exceeded: {} tool-calling steps",
                self.max_steps_per_session
            ));
        }
        // All approvals in a batch can arrive before the first completion.
        let used = stats
            .completed
            .saturating_add(stats.pending_shells)
            .saturating_add(stats.pending_other);
        if used >= self.max_total_operations {
            return Err(format!(
                "session quota exceeded: {} total operations",
                self.max_total_operations
            ));
        }
        if tool_name == "shell" && stats.pending_shells >= self.max_concurrent_shells {
            return Err(format!(
                "too many concurrent shells (max {})",
                self.max_concurrent_shells
            ));
        }
        *stats.pending(tool_name) += 1;
        Ok(())
    }

    /// Reserve capacity until the caller commits or drops the returned guard.
    ///
    /// # Errors
    /// Propagates the exhausted quota from [`check`](Self::check).
    pub fn acquire_slot(
        self: &Arc<Self>,
        session_id: &str,
        tool_name: &str,
    ) -> Result<QuotaReservation, String> {
        self.check(session_id, tool_name)?;
        Ok(QuotaReservation {
            session_id: session_id.to_owned(),
            tool_name: tool_name.to_owned(),
            tracker: Arc::clone(self),
            committed: false,
        })
    }

    /// Reserve both quotas for a shell call. Dropping the guard refunds both.
    ///
    /// # Errors
    /// Returns the exhausted session or shell limit.
    pub fn acquire_shell_slot(
        self: &Arc<Self>,
        session_id: &str,
    ) -> Result<ShellQuotaReservation, String> {
        self.acquire_slot(session_id, "shell")
    }

    /// Forget a retired session after all its runs and guards have drained.
    /// Reusing the ID then starts a fresh budget. Unknown IDs are harmless.
    pub fn finish_session(&self, session_id: &str) {
        let mut sessions = self
            .sessions
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        sessions.remove(session_id);
    }

    /// Refund one approval without counting an attempt. Unknown sessions are ignored.
    pub fn cancel(&self, session_id: &str, tool_name: &str) {
        let mut sessions = self
            .sessions
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(stats) = sessions.get_mut(session_id) {
            stats.release(tool_name);
        }
    }

    /// Convert a reservation to a completed attempt, including tool failures.
    /// A direct record without a prior check still counts towards future limits.
    pub fn record(&self, session_id: &str, tool_name: &str) {
        let mut sessions = self
            .sessions
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let stats = sessions.entry(session_id.to_owned()).or_default();
        stats.release(tool_name);
        stats.completed = stats.completed.saturating_add(1);
    }
}

/// A refundable reservation from [`ResourceTracker::acquire_slot`].
/// Dropping an uncommitted guard releases all capacity reserved for this call.
#[must_use = "dropping the reservation immediately refunds the quota"]
pub struct QuotaReservation {
    /// Session whose budget covers this call.
    session_id: String,
    /// Selects the counter reserved by the original check.
    tool_name: String,
    /// Keeps accounting alive through the terminal callback.
    tracker: Arc<ResourceTracker>,
    /// Prevents a second refund during drop after a commit.
    committed: bool,
}

/// A shell reservation holds both session quota and concurrent shell capacity.
pub type ShellQuotaReservation = QuotaReservation;

impl QuotaReservation {
    /// Count the completed attempt once and release any concurrent shell slot.
    pub fn commit(mut self) {
        self.tracker.record(&self.session_id, &self.tool_name);
        self.committed = true;
    }
}

impl Drop for QuotaReservation {
    /// Refund rejected or abandoned approvals, including unwinding paths.
    fn drop(&mut self) {
        if !self.committed {
            self.tracker.cancel(&self.session_id, &self.tool_name);
        }
    }
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn make_tracker() -> ResourceTracker {
        ResourceTracker::new(&SandboxConfig::default())
    }

    fn make_tracker_with_limits(max_total: usize, max_shells: usize) -> ResourceTracker {
        let mut config = SandboxConfig::default();
        config.quotas.max_total_operations = max_total;
        config.quotas.max_concurrent_shells = max_shells;
        ResourceTracker::new(&config)
    }

    #[test]
    fn test_check_passes_within_limits() {
        let tracker = make_tracker();
        assert!(tracker.check("s1", "read").is_ok());
        assert!(tracker.check("s1", "grep").is_ok());
    }

    #[test]
    fn test_check_fails_total_operations() {
        let tracker = make_tracker_with_limits(1, 10);
        // check() passes — no operations recorded yet.
        assert!(tracker.check("s1", "read").is_ok());
        // Recording converts the reservation into a completed attempt.
        tracker.record("s1", "read");
        // Now the next check should fail because total >= max (1).
        let err = tracker.check("s1", "write").unwrap_err();
        assert!(err.contains("quota exceeded"), "got: {err}");
    }

    #[test]
    fn test_check_fails_concurrent_shells() {
        let tracker = make_tracker_with_limits(100, 1);
        assert!(tracker.check("s1", "shell").is_ok());
        let err = tracker.check("s1", "shell").unwrap_err();
        assert!(err.contains("too many concurrent shells"), "got: {err}");
    }

    #[test]
    fn test_record_decrements_active_shells() {
        let tracker = make_tracker_with_limits(100, 1);
        tracker.check("s1", "shell").unwrap();
        // Record the shell as done; concurrent counter should drop.
        tracker.record("s1", "shell");
        // Now another shell should be allowed.
        assert!(tracker.check("s1", "shell").is_ok());
    }

    #[test]
    fn test_cancel_decrements_active_shells() {
        let tracker = make_tracker_with_limits(100, 1);
        tracker.check("s1", "shell").unwrap();
        // Cancel (no execution) — concurrent counter should drop.
        tracker.cancel("s1", "shell");
        // Now another shell should be allowed.
        assert!(tracker.check("s1", "shell").is_ok());
    }

    /// Refunding a read restores capacity for a different tool kind.
    #[test]
    fn cancelled_read_refunds_the_last_operation() -> Result<(), String> {
        let tracker = make_tracker_with_limits(1, 1);
        tracker.check("s1", "read")?;
        assert!(tracker.check("s1", "shell").is_err());
        tracker.cancel("s1", "read");
        tracker.check("s1", "shell")
    }

    /// Concurrent hooks must not each claim the last slot. Thread results
    /// retain the guards until both contenders have finished checking.
    #[test]
    fn concurrent_approvals_share_one_remaining_slot() -> Result<(), String> {
        let tracker = Arc::new(make_tracker_with_limits(1, 1));
        let (read, shell) = std::thread::scope(|scope| {
            let read = scope.spawn(|| tracker.acquire_slot("s", "read"));
            let shell = scope.spawn(|| tracker.acquire_shell_slot("s"));
            (read.join(), shell.join())
        });
        let read = read.map_err(|_| "read approval panicked")?;
        let shell = shell.map_err(|_| "shell approval panicked")?;
        assert_ne!(read.is_ok(), shell.is_ok());

        // The winning guard refunds the budget when the batch is abandoned.
        drop((read, shell));
        tracker.acquire_shell_slot("s")?.commit();
        assert!(tracker.acquire_slot("s", "read").is_err());
        Ok(())
    }

    #[test]
    fn test_multiple_sessions_independent() {
        let tracker = make_tracker_with_limits(100, 1);
        // Session 1 takes the shell slot.
        assert!(tracker.check("s1", "shell").is_ok());
        // Session 2 is independent — should also be allowed.
        assert!(tracker.check("s2", "shell").is_ok());
        // Session 1 should be blocked on second shell.
        assert!(tracker.check("s1", "shell").is_err());
    }

    #[test]
    fn test_record_creates_session_if_missing() {
        let tracker = make_tracker_with_limits(1, 10);
        tracker.record("new_session", "read");
        assert!(
            tracker
                .check("new_session", "read")
                .unwrap_err()
                .contains("quota exceeded")
        );
        assert!(tracker.check("other", "read").is_ok());
    }

    #[test]
    fn test_record_increments_total_operations() {
        let tracker = make_tracker_with_limits(2, 10);
        assert!(tracker.check("s1", "read").is_ok());
        tracker.record("s1", "read");
        assert!(tracker.check("s1", "grep").is_ok());
        tracker.record("s1", "grep");
        // Third operation should fail (limit is 2).
        let err = tracker.check("s1", "ls").unwrap_err();
        assert!(err.contains("quota exceeded"), "got: {err}");
    }

    /// A zero limit denies even the first read in an empty session.
    #[test]
    fn zero_budget_rejects_the_first_operation() {
        let tracker = make_tracker_with_limits(0, 10);
        assert!(matches!(
            tracker.check("s1", "read"),
            Err(reason) if reason.contains("quota exceeded")
        ));
    }

    // ── ShellQuotaReservation RAII ────────────────────────────────────────────

    #[test]
    fn test_reservation_commit_records_operation() {
        let tracker = Arc::new(make_tracker_with_limits(100, 1));
        let reservation = tracker.acquire_shell_slot("s1").unwrap();
        reservation.commit();
        // Committed slot released the shell counter and counted the op.
        assert!(tracker.acquire_shell_slot("s1").is_ok());
    }

    #[test]
    fn test_reservation_drop_cancels_reservation() {
        let tracker = Arc::new(make_tracker_with_limits(100, 1));
        let reservation = tracker.acquire_shell_slot("s1").unwrap();
        // Dropping without commit cancels — the slot is free again.
        drop(reservation);
        assert!(
            tracker.acquire_shell_slot("s1").is_ok(),
            "dropped slot must release the reservation"
        );
    }

    #[test]
    fn test_reservation_enforces_concurrent_limit() {
        let tracker = Arc::new(make_tracker_with_limits(100, 1));
        let first = tracker.acquire_shell_slot("s1").unwrap();
        assert!(
            tracker.acquire_shell_slot("s1").is_err(),
            "second slot must be rejected while the first is held"
        );
        first.commit();
        assert!(tracker.acquire_shell_slot("s1").is_ok());
    }

    #[test]
    fn test_finish_session_removes_counters() {
        let tracker = Arc::new(make_tracker_with_limits(100, 1));
        tracker.check("s1", "shell").unwrap();
        tracker.finish_session("s1");
        // After finish_session the session starts fresh — the leaked
        // counter is gone.
        assert!(tracker.acquire_shell_slot("s1").is_ok());
    }
}
