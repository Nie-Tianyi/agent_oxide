//! Process watchdog — kills a child process (by PID) if it exceeds a
//! timeout.
//!
//! Shared between the in-library [`crate::sandbox::ShellRunner`] and user
//! `!command` execution in downstream crates (e.g. your binary).

use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// What the watchdog kills when it fires.
#[derive(Debug, Clone, Copy)]
enum KillScope {
    /// Kill only the process identified by `pid`.
    Process,
    /// Kill the process tree — on Unix the process *group* (`kill -9 -- -<pid>`,
    /// requires the child to be spawned with `CommandExt::process_group(0)`);
    /// on Windows `taskkill /F /T` already kills the tree in both scopes.
    Tree,
}

/// A watchdog thread that kills a process (by PID) if it exceeds a timeout.
///
/// The watchdog checks a shared [`AtomicBool`] every 100ms. When the process
/// finishes normally, the owner calls [`disarm()`](Watchdog::disarm) which
/// sets the flag and joins the thread. If termination has started, the
/// join also waits for the bounded Windows process-tree cleanup attempt.
///
/// # Platform behaviour
///
/// | OS | `spawn` | `spawn_tree` |
/// |----|---------|--------------|
/// | Windows | `taskkill /F /T /PID <pid>` | `taskkill /F /T /PID <pid>` |
/// | Unix | `kill -9 <pid>` | `kill -9 -- -<pid>` (process group) |
///
/// # Example
///
/// ```no_run
/// use agent_oxide::sandbox::Watchdog;
/// use std::{process::Command, time::Duration};
/// # fn run(mut command: Command) -> std::io::Result<()> {
/// let mut child = command.spawn()?;
/// let watchdog = Watchdog::spawn(child.id(), Duration::from_secs(30));
/// let status = child.wait()?;
/// let timed_out = watchdog.fired();
/// watchdog.disarm();
/// println!("status {status}, watchdog fired {timed_out}");
/// # Ok(())
/// # }
/// ```
pub struct Watchdog {
    /// Shared flag — set to `true` by `disarm()` to signal the watchdog
    /// thread that the process finished normally.
    done: Arc<AtomicBool>,
    /// Set to `true` when the watchdog fires (the kill command is issued).
    /// Read it **before** [`disarm()`](Self::disarm) to learn whether the
    /// process was killed — a far more reliable signal than comparing
    /// elapsed time against the timeout.
    fired: Arc<AtomicBool>,
    /// The watchdog thread handle. `None` only during the `disarm` drop.
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Watchdog {
    /// Spawn a watchdog for the given PID with the given timeout.
    ///
    /// The watchdog polls `done` every 100ms. If `done` is still `false`
    /// when the timeout expires, it kills the process identified by `pid`.
    /// The kill is best-effort — if the PID is invalid (process already
    /// exited), the kill command is a no-op.
    pub fn spawn(pid: u32, timeout: Duration) -> Self {
        Self::spawn_impl(pid, timeout, KillScope::Process)
    }

    /// Spawn a watchdog that kills the **process tree** on timeout.
    ///
    /// Unix: kills the process group (`kill -9 -- -<pid>`) — the child
    /// must have been spawned with `CommandExt::process_group(0)` so its
    /// pgid equals its pid and background grandchildren inherit it.
    /// Windows: identical to [`spawn`](Self::spawn) (`taskkill /F /T`
    /// already kills the tree).
    pub fn spawn_tree(pid: u32, timeout: Duration) -> Self {
        Self::spawn_impl(pid, timeout, KillScope::Tree)
    }

    fn spawn_impl(pid: u32, timeout: Duration, scope: KillScope) -> Self {
        let done = Arc::new(AtomicBool::new(false));
        let fired = Arc::new(AtomicBool::new(false));
        let done_signal = Arc::clone(&done);
        let fired_signal = Arc::clone(&fired);

        let thread = std::thread::spawn(move || {
            let deadline = Instant::now() + timeout;
            while Instant::now() < deadline {
                if done_signal.load(Ordering::Relaxed) {
                    tracing::debug!(pid, "Process finished normally before watchdog timeout");
                    return; // process finished normally
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            // Timeout reached — mark fired, then best-effort kill.
            // Fired is set *before* the kill so `fired()` reports true
            // even if the kill command itself fails to spawn.
            fired_signal.store(true, Ordering::Relaxed);
            tracing::warn!(
                pid,
                scope = ?scope,
                timeout_secs = timeout.as_secs(),
                "Watchdog timeout reached — killing process"
            );
            kill_by_scope(pid, scope);
        });

        Self {
            done,
            fired,
            thread: Some(thread),
        }
    }

    /// Whether the watchdog fired — i.e. issued its kill command.
    ///
    /// Meaningful only while the watchdog is still armed: read this
    /// **before** calling [`disarm()`](Self::disarm).
    pub fn fired(&self) -> bool {
        self.fired.load(Ordering::Relaxed)
    }

    /// Permit the shell fallback only once tree cleanup has finished.
    #[cfg(windows)]
    pub(super) fn kill_finished(&self) -> bool {
        self.fired()
            && self
                .thread
                .as_ref()
                .is_some_and(std::thread::JoinHandle::is_finished)
    }

    /// Signal that the process finished normally and wait for the watchdog
    /// thread to exit.
    ///
    /// The sleeping worker polls every 100 ms. A worker already terminating
    /// the tree finishes its cleanup attempt before returning.
    pub fn disarm(mut self) {
        // Signal the watchdog to exit.
        self.done.store(true, Ordering::Relaxed);
        // Join even when the deadline raced with normal exit.
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
        // Prevent the Drop impl from trying to join again.
    }
}

impl Drop for Watchdog {
    /// If `disarm()` was not called (e.g. early return due to error),
    /// signal the watchdog and join the thread. This prevents orphan
    /// watchdog threads from accumulating.
    fn drop(&mut self) {
        self.done.store(true, Ordering::Relaxed);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

// ── Kill helpers ─────────────────────────────────────────────────────────────

/// Kill the **process tree** for `pid` — best-effort, idempotent, silent
/// on failure (the process may already be gone).
///
/// Shared by the watchdog and [`crate::sandbox::ShellRunner`] (which
/// kills the tree early when a command floods the output budget).
pub(crate) fn kill_tree(pid: u32) {
    kill_by_scope(pid, KillScope::Tree);
}

fn kill_by_scope(pid: u32, scope: KillScope) {
    #[cfg(target_os = "windows")]
    {
        // /T = tree kill (child processes too) — covers both scopes.
        let mut cleanup = match Command::new("taskkill")
            .args(["/F", "/T", "/PID", &pid.to_string()])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
        {
            Ok(child) => child,
            Err(error) => {
                tracing::error!(pid, ?scope, %error, "Failed to launch taskkill");
                return;
            }
        };
        // taskkill needs the parent PID to discover descendants. Killing the
        // shell immediately after spawn can strand a child holding both pipes.
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            match cleanup.try_wait() {
                Ok(Some(status)) => {
                    if !status.success() {
                        tracing::warn!(pid, %status, "Tree termination failed");
                    }
                    return;
                }
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(20));
                    continue;
                }
                Ok(None) => tracing::warn!(pid, "Tree termination timed out"),
                Err(error) => tracing::warn!(pid, %error, "Cannot check taskkill status"),
            }
            if let Err(error) = cleanup.kill() {
                tracing::warn!(pid, %error, "Cannot stop taskkill");
            }
            break;
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        // Negative PID (after `--`) targets the process *group* — the
        // child must share its pgid with the processes to be killed.
        let target = match scope {
            KillScope::Process => pid.to_string(),
            KillScope::Tree => format!("-{pid}"),
        };
        if let Err(e) = Command::new("kill")
            .args(["-9", "--", &target])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
        {
            tracing::error!(pid, scope = ?scope, error = %e, "Failed to spawn kill for watchdog kill");
        }
    }
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_disarm_returns_quickly() {
        // Spawn a watchdog with a very long timeout, then disarm immediately.
        let watchdog = Watchdog::spawn(99999, Duration::from_secs(3600));
        let start = Instant::now();
        watchdog.disarm();
        let elapsed = start.elapsed();
        // Should return within 200ms (the 100ms poll + join overhead).
        assert!(
            elapsed < Duration::from_millis(200),
            "disarm took too long: {elapsed:?}"
        );
    }

    #[test]
    fn test_disarm_idempotent_via_drop() {
        // Verify that dropping a watchdog without calling disarm() doesn't
        // panic (the Drop impl handles it).
        let watchdog = Watchdog::spawn(99999, Duration::from_secs(3600));
        drop(watchdog); // should not panic
    }

    #[test]
    fn test_watchdog_kills_nonexistent_pid_without_panic() {
        // Use a very short timeout on a non-existent PID.
        // The kill command will fail silently — no panic.
        let watchdog = Watchdog::spawn(99999, Duration::from_millis(50));
        // Wait for the watchdog to fire.
        std::thread::sleep(Duration::from_millis(200));
        // Disarming after timeout should still work (done flag already set
        // by the Drop prevention — actually the thread already returned).
        watchdog.disarm();
    }

    #[test]
    fn test_disarm_after_timeout_does_not_panic() {
        // Spawn with a very short timeout so the watchdog fires.
        let watchdog = Watchdog::spawn(99999, Duration::from_millis(10));
        std::thread::sleep(Duration::from_millis(100));
        // Disarming after the watchdog has already returned should be fine.
        watchdog.disarm();
    }

    #[test]
    fn test_fired_false_when_disarmed_before_timeout() {
        let watchdog = Watchdog::spawn(99999, Duration::from_secs(3600));
        assert!(!watchdog.fired(), "watchdog must not have fired");
        watchdog.disarm();
    }

    #[test]
    fn test_fired_true_after_timeout() {
        let watchdog = Watchdog::spawn(99999, Duration::from_millis(50));
        std::thread::sleep(Duration::from_millis(300));
        // The watchdog fired (the kill was a no-op for a nonexistent PID,
        // but the fired flag must be set).
        assert!(watchdog.fired(), "watchdog should have fired after timeout");
        watchdog.disarm();
    }

    #[test]
    fn test_spawn_tree_fires_without_panic() {
        // Smoke test — tree kill of a nonexistent PID must not panic.
        let watchdog = Watchdog::spawn_tree(99999, Duration::from_millis(50));
        std::thread::sleep(Duration::from_millis(300));
        assert!(watchdog.fired());
        watchdog.disarm();
    }
}
