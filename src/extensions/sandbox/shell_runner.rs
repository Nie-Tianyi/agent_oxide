//! [`ShellRunner`] — the sandboxed shell **execution** layer (layers 4–5
//! of the sandbox system).
//!
//! One component composes the full execution chain that used to be
//! hand-wired in downstream crates:
//!
//! ```text
//! command ──► build (cmd /D /S /C | sh -c) ──► env sanitize
//!          ──► spawn ──► tree watchdog (timeout kill)
//!          ──► bounded stdout/stderr capture (budget kill)
//!          ──► decode (UTF-8 / ANSI) + truncate
//! ```
//!
//! **Policy-free by design** — [`ShellRunner`] never classifies commands.
//! Approval policy lives in [`crate::sandbox::ShellTool`] (second-pass
//! [`crate::sandbox::ShellFilter`] check) and
//! [`crate::sandbox::SandboxHook`].  Never call the runner directly on
//! model-supplied commands — register `ShellTool` instead, so the policy
//! layers always run.

use std::fmt;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use super::config::ShellConfig;
use super::encoding::{decode_stdout, truncate_output};
use super::env_sanitizer::sanitize;
use super::watchdog::{self, Watchdog};

/// Output of a sandboxed shell execution.
#[derive(Debug, Clone, Default)]
pub struct ShellOutput {
    /// Decoded, budget-truncated stdout.
    pub stdout: String,
    /// Decoded, budget-truncated stderr.
    pub stderr: String,
    /// Exit code; `None` when the process was killed by a signal.
    pub exit_code: Option<i32>,
    /// True when the watchdog killed the process (timeout exceeded).
    pub timed_out: bool,
    /// True when the output exceeded the capture budget and was cut short.
    pub truncated: bool,
}

/// Errors from [`ShellRunner::run`].
#[derive(Debug)]
pub enum ShellRunnerError {
    /// The command string was empty after trimming.
    EmptyCommand,
    /// The child process could not be spawned (bad workspace root,
    /// missing shell binary, …).
    Spawn(std::io::Error),
    /// Invalid execution limits or an I/O error waiting for the child.
    Io(std::io::Error),
}

impl fmt::Display for ShellRunnerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyCommand => write!(f, "shell command is empty"),
            Self::Spawn(e) => write!(f, "failed to spawn shell process: {e}"),
            Self::Io(e) => write!(f, "shell process I/O error: {e}"),
        }
    }
}

impl std::error::Error for ShellRunnerError {}

/// Extra capture budget above `max_output_bytes` so the truncation
/// markers still fit after decoding.
const CAPTURE_SLACK: usize = 256;

/// Per-read chunk size for the pipe readers.
const READ_CHUNK: usize = 8192;

/// Hard cap on waiting for pipe readers after the child exits — a
/// grandchild can hold the pipe write end and delay EOF indefinitely.
const REAP_TIMEOUT: Duration = Duration::from_secs(5);

/// Poll interval while waiting for the child to exit.
const WAIT_POLL: Duration = Duration::from_millis(50);

/// Sandboxed shell executor — env sanitization, tree-kill watchdog,
/// bounded capture, decoding and truncation in one component.
#[derive(Debug, Clone)]
pub struct ShellRunner {
    workspace_root: PathBuf,
    config: ShellConfig,
}

impl ShellRunner {
    /// Bind a working directory and process limits. No process starts until `run`.
    pub fn new(workspace_root: PathBuf, config: ShellConfig) -> Self {
        Self {
            workspace_root,
            config,
        }
    }

    /// Execute `command` through the full sandbox execution chain.
    ///
    /// Blocks the calling thread until the command finishes, times out,
    /// or overflows the output budget (whichever comes first — all
    /// bounded by `max_timeout_secs`).
    ///
    /// Policy-free — the caller must have classified the command (see
    /// module docs).
    pub fn run(
        &self,
        command: &str,
        timeout_secs: Option<u64>,
    ) -> Result<ShellOutput, ShellRunnerError> {
        let command = command.trim();
        if command.is_empty() {
            return Err(ShellRunnerError::EmptyCommand);
        }

        // Reject impossible limits before creating a process that needs reaping.
        let invalid_limit = |message| {
            ShellRunnerError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                message,
            ))
        };
        if self.config.max_timeout_secs == 0 {
            return Err(invalid_limit("max_timeout_secs must be positive"));
        }
        let timeout = self.resolve_timeout(timeout_secs);
        let capture_bytes = self
            .config
            .max_output_bytes
            .checked_add(CAPTURE_SLACK)
            .ok_or_else(|| invalid_limit("shell capture budget exceeds usize"))?;
        let mut child = self
            .build_command(command)
            .spawn()
            .map_err(ShellRunnerError::Spawn)?;
        let pid = child.id();

        // Start the bounded pipe readers before waiting, so the pipes
        // never fill and block the child.
        let output_capture = ProcessOutputCapture::start(&mut child, capture_bytes);
        let watchdog = Watchdog::spawn_tree(pid, timeout);

        // Poll until the child exits, the watchdog kills it, or the
        // output budget overflows (kill early — no point waiting for
        // the timeout while gigabytes stream in).
        let exit_status = loop {
            if output_capture.truncated() {
                tracing::warn!(pid, "Output budget exceeded — killing process tree");
                watchdog::kill_tree(pid);
                break child.wait().map_err(ShellRunnerError::Io)?;
            }
            // Windows can deny taskkill in a restricted environment. The
            // owned handle still lets us stop the shell if it remains alive.
            #[cfg(windows)]
            if watchdog.kill_finished() {
                let _ = child.kill();
                break child.wait().map_err(ShellRunnerError::Io)?;
            }
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) => std::thread::sleep(WAIT_POLL),
                Err(e) => return Err(ShellRunnerError::Io(e)),
            }
        };

        // Read the fired flag BEFORE disarming — it is the only reliable
        // "was it killed" signal.  Elapsed-time heuristics misreport
        // processes that exit naturally right at the deadline.
        let timed_out = watchdog.fired();
        watchdog.disarm();

        // A fast child can exit before its readers observe the final chunk.
        let truncation_flag = Arc::clone(&output_capture.truncated);
        let (stdout_bytes, stderr_bytes) = output_capture.finish(pid);
        let truncated = truncation_flag.load(Ordering::Relaxed);

        let stdout = truncate_output(&decode_stdout(&stdout_bytes), self.config.max_output_bytes);
        let stderr = truncate_output(
            &decode_stdout(&stderr_bytes),
            self.config.max_output_bytes / 4,
        );

        Ok(ShellOutput {
            stdout,
            stderr,
            exit_code: exit_status.code(),
            timed_out,
            truncated,
        })
    }

    /// Resolve the effective timeout: explicit request (clamped into
    /// `1..=max_timeout_secs`) or the configured default.
    fn resolve_timeout(&self, requested: Option<u64>) -> Duration {
        let secs = requested.unwrap_or(self.config.default_timeout_secs);
        Duration::from_secs(secs.clamp(1, self.config.max_timeout_secs))
    }

    /// Apply cwd, stdio wiring, and env sanitization to a shell command.
    fn finish_command(&self, cmd: &mut Command) {
        cmd.current_dir(&self.workspace_root)
            // Null stdin — interactive commands (`more`, REPLs) must not
            // hang on inherited input or steal TUI keystrokes.
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        sanitize(cmd, &self.workspace_root, self.config.sanitize_environment);
    }

    #[cfg(target_os = "windows")]
    fn build_command(&self, command: &str) -> Command {
        use std::os::windows::process::CommandExt;

        // raw_arg passes each argument verbatim — Rust's default
        // CRT-style quoting (backslash-escaped `\"` inside the arg) is
        // incompatible with cmd's /S /C quote-stripping, which does not
        // unescape backslashes.  `cmd /S /C "echo "hello world""` keeps
        // inner quotes intact (cmd strips only the outermost pair);
        // `cmd /S /C "echo \"hello world\""` prints the backslashes.
        // Wrapping the whole command in an outer quote pair preserves
        // inner quotes for `findstr /c:"a b"`, `git commit -m "msg"`, …
        let mut cmd = Command::new("cmd");
        // `/D` disables the AutoRun registry hook — a command-injection
        // vector the env sanitizer cannot see.
        cmd.raw_arg("/D");
        cmd.raw_arg("/S");
        cmd.raw_arg("/C");
        cmd.raw_arg(format!("\"{command}\""));
        self.finish_command(&mut cmd);
        cmd
    }

    #[cfg(not(target_os = "windows"))]
    fn build_command(&self, command: &str) -> Command {
        use std::os::unix::process::CommandExt;

        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(command);
        // New process group — the child's pgid equals its pid, so the
        // tree watchdog kills background grandchildren with one group
        // kill instead of leaving them holding the pipe write ends.
        cmd.process_group(0);
        self.finish_command(&mut cmd);
        cmd
    }
}

// ── Bounded capture ──────────────────────────────────────────────────────────

/// Concurrent, budget-bounded stdout/stderr capture.
///
/// Each reader publishes bytes before its next blocking read. A descendant
/// can keep a pipe open after shell exit, so EOF cannot gate access to output.
struct ProcessOutputCapture {
    /// Disconnects when both readers drop their sender.
    finished: std::sync::mpsc::Receiver<()>,
    /// Captured standard output, locked only while appending or taking bytes.
    stdout: Arc<std::sync::Mutex<Vec<u8>>>,
    /// Captured diagnostics, independent of the stdout lock.
    stderr: Arc<std::sync::Mutex<Vec<u8>>>,
    /// Shared overflow flag observed by the process supervisor.
    truncated: Arc<AtomicBool>,
}

impl ProcessOutputCapture {
    /// Share a single byte budget. Reader lifetimes signal completion even
    /// when a pipe is absent or a reader exits early.
    fn start(child: &mut Child, capture_bytes: usize) -> Self {
        let remaining = Arc::new(AtomicUsize::new(capture_bytes));
        let truncated = Arc::new(AtomicBool::new(false));
        let (running, finished) = std::sync::mpsc::channel();
        let capture = |pipe: Option<Box<dyn std::io::Read + Send>>| {
            let buffer = Arc::new(std::sync::Mutex::new(Vec::new()));
            if let Some(mut pipe) = pipe {
                let output = buffer.clone();
                let remaining = remaining.clone();
                let truncated = truncated.clone();
                let running = running.clone();
                std::thread::spawn(move || {
                    read_bounded(&mut pipe, &remaining, &truncated, |chunk| {
                        // A poisoned buffer still contains a valid byte prefix.
                        output
                            .lock()
                            .unwrap_or_else(|error| error.into_inner())
                            .extend_from_slice(chunk);
                    });
                    drop(running);
                });
            }
            buffer
        };
        let stdout = capture(child.stdout.take().map(|pipe| Box::new(pipe) as _));
        let stderr = capture(child.stderr.take().map(|pipe| Box::new(pipe) as _));
        Self {
            finished,
            stdout,
            stderr,
            truncated,
        }
    }

    /// Signal the supervisor as soon as either reader exceeds the shared cap.
    fn truncated(&self) -> bool {
        self.truncated.load(Ordering::Relaxed)
    }

    /// Wait for both readers under one deadline, then take any available
    /// prefix even if a descendant still holds an inherited pipe.
    fn finish(self, pid: u32) -> (Vec<u8>, Vec<u8>) {
        if let Err(std::sync::mpsc::RecvTimeoutError::Timeout) =
            self.finished.recv_timeout(REAP_TIMEOUT)
        {
            tracing::warn!(pid, "Shell output incomplete at reader deadline");
            self.truncated.store(true, Ordering::Relaxed);
            // Unix process groups can survive the original leader. On Windows
            // the shell PID is already retired and may have been reassigned.
            #[cfg(unix)]
            watchdog::kill_tree(pid);
        }
        let take = |buffer: Arc<std::sync::Mutex<Vec<u8>>>| {
            std::mem::take(&mut *buffer.lock().unwrap_or_else(|error| error.into_inner()))
        };
        (take(self.stdout), take(self.stderr))
    }
}

/// Atomically reserve up to `requested` bytes for one pipe. Return the
/// actual grant. Only the counter is shared, so relaxed ordering suffices.
fn reserve_capture_bytes(remaining: &AtomicUsize, requested: usize) -> usize {
    let mut available = remaining.load(Ordering::Relaxed);
    loop {
        let grant = available.min(requested);
        match remaining.compare_exchange_weak(
            available,
            available - grant,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => return grant,
            // A competing pipe may have consumed some or all of the allowance.
            Err(current) => available = current,
        }
    }
}

/// Drain `pipe` into a buffer, stopping as soon as the shared budget is
/// exhausted (setting `truncated`).  Never blocks on a full pipe.
fn read_bounded(
    pipe: &mut impl std::io::Read,
    remaining: &Arc<AtomicUsize>,
    truncated: &Arc<AtomicBool>,
    mut append: impl FnMut(&[u8]),
) {
    let mut chunk = [0u8; READ_CHUNK];
    loop {
        match pipe.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                let accepted = reserve_capture_bytes(remaining, n);
                append(&chunk[..accepted]);
                if accepted < n {
                    truncated.store(true, Ordering::Relaxed);
                    break;
                }
            }
            Err(_) => break,
        }
    }
}

// ── Tests ────────────────────────────────────────────────────────────────────

/// Run a single test in a separate process without depending on shell utilities.
/// Copying the test binary gives the shell a fixed path even under a checkout
/// with spaces. Each caller owns an isolated temporary working directory.
#[cfg(test)]
pub(super) fn slow_command(root: &std::path::Path) -> std::io::Result<&'static str> {
    std::fs::copy(std::env::current_exe()?, root.join("fixture.exe"))?;
    Ok(if cfg!(windows) {
        r".\fixture.exe --ignored --nocapture watchdog_child_waits_for_kill"
    } else {
        "./fixture.exe --ignored --nocapture watchdog_child_waits_for_kill"
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Drain two pipes in a deterministic order, including exact fits and empty budgets.
    #[test]
    fn shared_capture_budget_never_wraps_after_truncation() {
        for limit in 0..=7 {
            for first_len in 0..=7 {
                let remaining = Arc::new(AtomicUsize::new(limit));
                let truncated = Arc::new(AtomicBool::new(false));
                let data = [0; 7];
                let mut first = Vec::new();
                let mut second = Vec::new();
                read_bounded(&mut &data[..first_len], &remaining, &truncated, |chunk| {
                    first.extend_from_slice(chunk)
                });
                read_bounded(&mut &data[..], &remaining, &truncated, |chunk| {
                    second.extend_from_slice(chunk)
                });
                assert_eq!(first.len(), first_len.min(limit));
                assert_eq!(first.len() + second.len(), limit);
                assert_eq!(remaining.load(Ordering::Relaxed), 0);
                assert_eq!(
                    truncated.load(Ordering::Relaxed),
                    first_len + data.len() > limit
                );
            }
        }
    }

    /// An absent working directory would yield Spawn if validation ran too late.
    #[test]
    fn invalid_limits_fail_before_spawn() -> Result<(), std::io::Error> {
        let dir = tempfile::tempdir()?;
        for config in [
            ShellConfig {
                max_timeout_secs: 0,
                ..test_config()
            },
            ShellConfig {
                max_output_bytes: usize::MAX,
                ..test_config()
            },
        ] {
            let runner = ShellRunner::new(dir.path().join("missing"), config);
            assert!(matches!(runner.run("echo test", None),
                Err(ShellRunnerError::Io(error)) if error.kind() == std::io::ErrorKind::InvalidInput));
        }
        Ok(())
    }

    /// Small test config: tight timeout and tiny output budget so
    /// timeout/truncation tests run fast.
    fn test_config() -> ShellConfig {
        ShellConfig {
            default_timeout_secs: 2,
            max_timeout_secs: 5,
            max_output_bytes: 64,
            sanitize_environment: true,
            ..ShellConfig::default()
        }
    }

    fn make_runner(tmp: &tempfile::TempDir) -> ShellRunner {
        ShellRunner::new(tmp.path().to_path_buf(), test_config())
    }

    #[test]
    fn echo_hello() {
        let tmp = tempfile::tempdir().unwrap();
        let out = make_runner(&tmp).run("echo hello", None).unwrap();
        assert!(out.stdout.contains("hello"), "stdout: {:?}", out.stdout);
        assert_eq!(out.exit_code, Some(0));
        assert!(!out.timed_out);
        assert!(!out.truncated);
    }

    #[test]
    fn multiple_commands_pass_through_verbatim() {
        // Verifies the single-argument form is not split or re-parsed —
        // both parts of the chained command must run.
        let tmp = tempfile::tempdir().unwrap();
        #[cfg(target_os = "windows")]
        let out = make_runner(&tmp).run("echo a & echo b", None).unwrap();
        #[cfg(not(target_os = "windows"))]
        let out = make_runner(&tmp).run("echo a; echo b", None).unwrap();
        assert!(out.stdout.contains('a'), "stdout: {:?}", out.stdout);
        assert!(out.stdout.contains('b'), "stdout: {:?}", out.stdout);
    }

    /// Regression: quoted arguments must survive to cmd.  Rust's default
    /// CRT-style quoting (`\"` inside the arg) is incompatible with
    /// cmd /S /C quote-stripping — `findstr /c:` with a space in the
    /// search string used to be mangled into a broken pattern.
    #[cfg(target_os = "windows")]
    #[test]
    fn quoted_findstr_pattern_survives() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("probe.txt"), "alpha beta\n").unwrap();
        let command = format!(
            "findstr /n /c:\"alpha beta\" {}",
            tmp.path().join("probe.txt").display()
        );
        let out = make_runner(&tmp).run(&command, None).unwrap();
        assert!(
            out.stdout.contains("alpha beta"),
            "stdout: {:?}",
            out.stdout
        );
    }

    /// Regression: inner quotes must be preserved, not escaped into
    /// backslash-quotes that cmd prints verbatim.
    #[cfg(target_os = "windows")]
    #[test]
    fn quoted_echo_preserves_inner_quotes() {
        let tmp = tempfile::tempdir().unwrap();
        let out = make_runner(&tmp)
            .run(r#"echo "hello world""#, None)
            .unwrap();
        assert_eq!(
            out.stdout.trim(),
            r#""hello world""#,
            "stdout: {:?}",
            out.stdout
        );
        assert!(
            !out.stdout.contains("\\\""),
            "backslash-quote escaping must not leak to cmd: {:?}",
            out.stdout
        );
    }

    #[test]
    fn exit_code_propagates() {
        // `exit 7` works identically in cmd and sh.
        let tmp = tempfile::tempdir().unwrap();
        let out = make_runner(&tmp).run("exit 7", None).unwrap();
        assert_eq!(out.exit_code, Some(7));
    }

    #[test]
    fn stderr_with_exit_zero_is_not_an_error() {
        let tmp = tempfile::tempdir().unwrap();
        #[cfg(target_os = "windows")]
        let out = make_runner(&tmp).run("echo err 1>&2", None).unwrap();
        #[cfg(not(target_os = "windows"))]
        let out = make_runner(&tmp).run("echo err >&2", None).unwrap();
        assert_eq!(out.exit_code, Some(0), "stderr alone must not fail");
        assert!(out.stderr.contains("err"), "stderr: {:?}", out.stderr);
    }

    /// Signal readiness before blocking. The fallback exit bounds the lifetime
    /// of an orphan if the parent fails to terminate the process tree.
    #[test]
    #[ignore = "child process launched by both watchdog integration tests"]
    fn watchdog_child_waits_for_kill() -> std::io::Result<()> {
        // A manual run of ignored tests must never write into the checkout.
        if std::env::current_exe()?.file_name() != Some(std::ffi::OsStr::new("fixture.exe")) {
            return Ok(());
        }
        std::fs::File::create_new("child.ready")?;
        println!("watchdog ready");
        std::thread::sleep(Duration::from_secs(12));
        Ok(())
    }

    /// Distinguish a failed launch, a premature exit and a stalled runner.
    #[test]
    fn timeout_kills_process() -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let command = slow_command(tmp.path())?;
        let mut runner = make_runner(&tmp);
        // The Rust test harness also prints its own test name.
        runner.config.max_output_bytes = 4096;
        let (finished, result) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            // A disconnected receiver means the outer deadline already expired.
            let _ = finished.send(runner.run(command, Some(2)));
        });
        let out = result.recv_timeout(Duration::from_secs(11))??;
        assert!(
            tmp.path().join("child.ready").is_file(),
            "child failed to start: {out:?}"
        );
        assert!(out.timed_out, "child exited before watchdog: {out:?}");
        #[cfg(not(target_os = "windows"))]
        assert!(
            out.exit_code.is_none(),
            "SIGKILL must report no exit code, got {:?}",
            out.exit_code
        );
        #[cfg(target_os = "windows")]
        assert_ne!(out.exit_code, Some(0));
        Ok(())
    }

    #[test]
    fn large_output_is_truncated_and_killed() {
        let tmp = tempfile::tempdir().unwrap();
        // ~550 bytes (Windows) / 400 bytes (Unix) — far beyond the
        // 64+256 capture budget.
        #[cfg(target_os = "windows")]
        let command = "for /L %i in (1,1,50) do @echo 0123456789";
        #[cfg(not(target_os = "windows"))]
        let command = "dd if=/dev/zero bs=200 count=2 | tr '\\0' a";

        let out = make_runner(&tmp).run(command, None).unwrap();
        assert!(out.truncated, "output must be marked truncated");
        assert!(
            out.stdout.len() <= test_config().max_output_bytes + CAPTURE_SLACK,
            "captured stdout must respect the budget: {} bytes",
            out.stdout.len()
        );
    }

    /// Run this test in a child with a synthetic secret so parallel tests
    /// never observe a changed process environment. Check both switch settings
    /// to prove the command can actually read an inherited variable.
    #[test]
    fn environment_is_sanitized() -> Result<(), Box<dyn std::error::Error>> {
        /// Only the child test receives this environment variable.
        const VARIABLE: &str = "AGENT_OXIDE_SANDBOX_TEST_SECRET";
        /// Synthetic payload that distinguishes inherited and filtered environments.
        const MARKER: &str = "sandbox-probe-value";
        if std::env::var(VARIABLE).as_deref() != Ok(MARKER) {
            // libtest names omit the crate prefix. Check the probe's output
            // because an unmatched test filter would also exit successfully.
            let (_, module) = module_path!()
                .split_once("::")
                .ok_or("missing test module")?;
            let probe = Command::new(std::env::current_exe()?)
                .arg("--exact")
                .arg(format!("{module}::environment_is_sanitized"))
                .arg("--nocapture")
                .env(VARIABLE, MARKER)
                .output()?;
            assert!(
                probe.status.success(),
                "environment probe failed: {}",
                probe.status
            );
            assert!(String::from_utf8_lossy(&probe.stdout).contains("environment probe passed"));
            return Ok(());
        }

        let workspace = tempfile::tempdir()?;
        let mut runner = make_runner(&workspace);
        #[cfg(windows)]
        let command = "echo %AGENT_OXIDE_SANDBOX_TEST_SECRET%";
        #[cfg(not(windows))]
        let command = "echo $AGENT_OXIDE_SANDBOX_TEST_SECRET";
        for sanitize in [false, true] {
            runner.config.sanitize_environment = sanitize;
            let result = runner.run(command, None)?;
            assert_eq!(result.exit_code, Some(0));
            assert_eq!(result.stdout.contains(MARKER), !sanitize);
        }
        println!("environment probe passed");
        Ok(())
    }

    #[test]
    fn path_is_preserved() {
        let tmp = tempfile::tempdir().unwrap();
        #[cfg(target_os = "windows")]
        let out = make_runner(&tmp).run("echo %PATH%", None).unwrap();
        #[cfg(not(target_os = "windows"))]
        let out = make_runner(&tmp).run("echo $PATH", None).unwrap();
        assert!(
            !out.stdout.trim().is_empty(),
            "PATH must survive sanitization"
        );
    }

    #[test]
    fn working_directory_is_workspace_root() {
        let tmp = tempfile::tempdir().unwrap();
        let mut runner = make_runner(&tmp);
        runner.config.max_output_bytes = tmp.path().as_os_str().len() * 4 + 128;
        let out = runner
            .run(if cfg!(windows) { "cd" } else { "pwd" }, None)
            .unwrap();
        assert_eq!(
            std::fs::canonicalize(out.stdout.trim()).unwrap(),
            tmp.path().canonicalize().unwrap()
        );
    }

    #[test]
    fn empty_command_is_rejected() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(matches!(
            make_runner(&tmp).run("   ", None),
            Err(ShellRunnerError::EmptyCommand)
        ));
    }

    #[test]
    fn missing_workspace_fails_to_spawn() {
        let runner = ShellRunner::new(
            PathBuf::from("this/workspace/does/not/exist"),
            test_config(),
        );
        assert!(matches!(
            runner.run("echo hi", None),
            Err(ShellRunnerError::Spawn(_))
        ));
    }

    #[test]
    fn resolve_timeout_clamps_to_max() {
        let tmp = tempfile::tempdir().unwrap();
        let runner = make_runner(&tmp);
        assert_eq!(runner.resolve_timeout(Some(999)), Duration::from_secs(5));
        assert_eq!(runner.resolve_timeout(Some(0)), Duration::from_secs(1));
        assert_eq!(runner.resolve_timeout(None), Duration::from_secs(2));
    }
}
