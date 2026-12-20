//! Metadata-only sandbox decisions and tool outcomes.
//!
//! Writes newline-delimited JSON to the configured audit log path
//! (relative to the workspace root).  A small in-memory ring buffer
//! holds the most recent entries so the UI can display them without
//! re-reading the file. Both destinations receive the same sanitized entry.
//! A file error leaves the in-memory history available.

use super::config::SandboxConfig;
use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::Mutex;

/// Maximum number of entries kept in the in-memory ring buffer.
/// Capacity hint and eviction threshold use the same constant to
/// prevent drift between allocation and logic.
const RING_CAPACITY: usize = 256;

/// Append-only JSONL audit log.
pub struct AuditLogger {
    /// Disable both destinations together.
    enabled: bool,
    /// Writers serialize complete lines when the file could be opened.
    file: Option<Mutex<File>>,
    /// Bounded recent history for the UI, oldest entry first.
    ring: Mutex<VecDeque<AuditEntry>>,
    /// Resolved audit file path (for error reporting).
    path: std::path::PathBuf,
}

/// A single audit record.
#[derive(Debug, Clone, serde::Serialize)]
pub struct AuditEntry {
    /// ISO 8601 time of the decision.
    pub timestamp: String,
    /// Opaque session identifier, never a prompt.
    pub session_id: String,
    /// Tool name or the run boundary marker.
    pub tool: String,
    /// Legacy JSON field. The logger always clears it before storage.
    pub command: String,
    /// Decision code, such as `auto_approved` or `tool_failed`.
    pub verdict: String,
    /// Fixed status derived from the verdict. Free-form results are discarded.
    pub outcome: String,
}

impl AuditLogger {
    /// Open the configured file for append when enabled. Report filesystem
    /// failures through tracing and continue with UI history only.
    pub fn new(config: &SandboxConfig, workspace_root: &Path) -> Self {
        let log_path = workspace_root.join(&config.audit.log_file);
        let file = if config.audit.enabled {
            let directory = log_path.parent().map(std::fs::create_dir_all).transpose();
            match directory
                .and_then(|_| OpenOptions::new().create(true).append(true).open(&log_path))
            {
                Ok(f) => Some(Mutex::new(f)),
                Err(e) => {
                    tracing::error!(
                        path = %log_path.display(),
                        error = %e,
                        "Failed to open audit log file — audit entries will not be persisted"
                    );
                    None
                }
            }
        } else {
            None
        };

        Self {
            enabled: config.audit.enabled,
            file,
            ring: Mutex::new(VecDeque::with_capacity(RING_CAPACITY)),
            path: log_path,
        }
    }

    /// Record a hook decision using a fixed code instead of a free-form message.
    pub(super) fn record(&self, session_id: &str, tool: &str, verdict: &'static str) {
        self.log(AuditEntry {
            timestamp: crate::util::iso8601_now(),
            session_id: session_id.to_owned(),
            tool: tool.to_owned(),
            command: String::new(),
            verdict: verdict.to_owned(),
            outcome: String::new(),
        });
    }

    /// Append metadata to the UI ring and JSONL file. Callers must supply
    /// non-sensitive identifiers and verdict codes. Legacy command and outcome
    /// payloads are discarded even when this method is called directly.
    pub fn log(&self, mut entry: AuditEntry) {
        if !self.enabled {
            return;
        }

        // Normalize before either destination sees the entry, including on I/O failure.
        entry.command = String::new();
        entry.outcome = match entry.verdict.as_str() {
            "auto_approved" | "user_approved" => "allowed",
            "allowed" | "success" => "succeeded",
            "blocked" | "user_denied" | "hook_rejected" | "quota_exceeded" => "rejected",
            "tool_failed" | "error" => "failed",
            "tool_aborted" => "aborted",
            "cancelled" => "cancelled",
            _ => "",
        }
        .to_owned();

        // Keep the UI lock out of file I/O. After a panic, the deque remains usable.
        {
            let mut ring = self.ring.lock().unwrap_or_else(|error| error.into_inner());
            if ring.len() >= RING_CAPACITY {
                ring.pop_front();
            }
            ring.push_back(entry.clone());
        }

        // Serialize writers so concurrent calls cannot interleave JSON lines.
        if let Some(file_mutex) = self.file.as_ref() {
            let mut file = file_mutex.lock().unwrap_or_else(|error| error.into_inner());
            match serde_json::to_string(&entry) {
                Ok(json) => {
                    if let Err(e) = writeln!(file, "{json}") {
                        tracing::error!(
                            path = %self.path.display(),
                            error = %e,
                            "Failed to write audit log entry"
                        );
                    }
                }
                Err(e) => {
                    tracing::error!(error = %e, "Failed to serialize audit log entry");
                }
            }
        }
    }

    /// Return up to `count` sanitized entries, newest first, for display via `/audit`.
    pub fn recent(&self, count: usize) -> Vec<AuditEntry> {
        let ring = self.ring.lock().unwrap_or_else(|error| error.into_inner());
        ring.iter().rev().take(count).cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Force a directory creation failure using a regular file as the parent.
    /// UI history must remain available and bounded even without a disk log.
    #[test]
    fn unavailable_log_keeps_only_the_latest_decisions_in_memory() -> std::io::Result<()> {
        let workspace = tempfile::tempdir()?;
        std::fs::write(workspace.path().join(".agent"), b"regular file")?;
        let logger = AuditLogger::new(&SandboxConfig::default(), workspace.path());
        assert!(logger.file.is_none());
        for index in 0..=RING_CAPACITY {
            logger.record(&index.to_string(), "read", "allowed");
        }
        let entries = logger.recent(RING_CAPACITY + 1);
        assert_eq!(entries.len(), RING_CAPACITY);
        assert_eq!(entries[0].session_id, RING_CAPACITY.to_string());
        assert_eq!(entries[RING_CAPACITY - 1].session_id, "1");
        Ok(())
    }

    /// Legacy callers may still pass payloads directly, bypassing SandboxHook.
    #[test]
    fn direct_log_discards_legacy_payloads_before_both_writes()
    -> Result<(), Box<dyn std::error::Error>> {
        let workspace = tempfile::tempdir()?;
        let config = SandboxConfig::default();
        let logger = AuditLogger::new(&config, workspace.path());
        logger.log(AuditEntry {
            timestamp: crate::util::iso8601_now(),
            session_id: "session".into(),
            tool: "shell".into(),
            command: "private-command".into(),
            verdict: "tool_failed".into(),
            outcome: "private-error".into(),
        });

        // Compare parsed JSON to the UI entry to cover both destinations and field names.
        let line = std::fs::read_to_string(workspace.path().join(config.audit.log_file))?;
        let stored: serde_json::Value = serde_json::from_str(&line)?;
        assert_eq!(stored["command"], "");
        assert_eq!(stored["outcome"], "failed");
        assert_eq!(stored["verdict"], "tool_failed");
        assert!(!line.contains("private-"));
        assert_eq!(
            serde_json::to_value(logger.recent(1))?,
            serde_json::json!([stored])
        );
        Ok(())
    }
}
