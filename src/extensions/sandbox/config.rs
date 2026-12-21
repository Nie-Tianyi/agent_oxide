//! [`SandboxConfig`] — user-facing security policy.
//!
//! All fields are optional in the TOML file; missing keys use the
//! baked-in safe defaults (equivalent to the `"strict"` profile).

use serde::{Deserialize, Serialize};

// ── Filesystem ─────────────────────────────────────────────────────────────────

/// Safety limits applied to file reads and writes by [`crate::sandbox::WorkspaceFs`].
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct FilesystemConfig {
    /// Maximum bytes that `read()` will return for a single file.
    pub max_read_bytes: usize,
    /// Maximum bytes that `write()` will accept in a single call.
    pub max_write_bytes: usize,
    /// Reject writes whose content contains a null byte (binary heuristic).
    pub forbid_binary_writes: bool,
    /// Reject writes to dot-files (e.g. `.env`, `.gitignore`).
    pub forbid_hidden_file_writes: bool,
    /// File extensions that cannot be created or modified.
    pub blocked_write_extensions: Vec<String>,
    /// Additional **absolute** directories (outside the workspace) that
    /// read-only operations (`read`, `ls`, `glob`, `grep`) may access.
    /// Writes are always confined to the workspace — these roots are
    /// readable, never writable. By default only the workspace is accessible.
    pub read_only_paths: Vec<String>,
}

impl Default for FilesystemConfig {
    fn default() -> Self {
        Self {
            max_read_bytes: 1_048_576, // 1 MiB
            max_write_bytes: 524_288,  // 512 KiB
            forbid_binary_writes: true,
            forbid_hidden_file_writes: true,
            blocked_write_extensions: vec![
                ".exe".into(),
                ".dll".into(),
                ".so".into(),
                ".dylib".into(),
                ".sys".into(),
                ".bin".into(),
            ],
            read_only_paths: Vec::new(),
        }
    }
}

// ── Sandbox ────────────────────────────────────────────────────────────────────

/// Root configuration for the sandbox system.
///
/// The config file path is provided by the caller (see
/// [`SandboxConfig::load`]). If the file is missing, a fresh one is
/// written with safe defaults so the user can inspect and customise it.
/// If any key is absent in an existing file,
/// [`SandboxConfig::default`] provides fallback values.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct SandboxConfig {
    /// Workspace access rules and byte limits.
    pub filesystem: FilesystemConfig,
    /// Shell process limits and command classification rules.
    pub shell: ShellConfig,
    /// Session consumption and concurrency limits.
    pub quotas: QuotaConfig,
    /// Audit destination and enablement.
    pub audit: AuditConfig,
}

impl SandboxConfig {
    /// Load config from `config_path` (a `.toml` file).
    ///
    /// When the file does not exist, its parent directory and the file
    /// itself are created with the default values.  If writing the
    /// default file fails, the error is logged (via `tracing`) and the
    /// in-memory defaults are still returned — the application should
    /// not refuse to start just because it cannot persist the config
    /// template.
    pub fn load(config_path: &std::path::Path) -> Result<Self, ConfigError> {
        Self::load_or_init(config_path, Self::default)
    }

    /// Load an existing policy or create a new one using application defaults.
    /// The initializer runs only for a missing file. Existing files retain
    /// their explicit settings and use framework defaults for omitted keys.
    /// Read and parse errors propagate. Template writes are best effort.
    pub fn load_or_init(
        config_path: &std::path::Path,
        init: impl FnOnce() -> Self,
    ) -> Result<Self, ConfigError> {
        match std::fs::read_to_string(config_path) {
            Ok(contents) => {
                let config = toml::from_str(&contents).map_err(ConfigError::Parse)?;
                tracing::info!(path = %config_path.display(), "Loaded sandbox config");
                Ok(config)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                tracing::info!(
                    path = %config_path.display(),
                    "Sandbox config not found — using safe defaults"
                );
                let default_config = init();
                Self::try_write_default(config_path, &default_config);
                Ok(default_config)
            }
            Err(e) => Err(ConfigError::Io(e)),
        }
    }

    /// Best-effort write of the default config to disk.
    ///
    /// Creates the parent directory if needed.  Failures are traced but
    /// never propagated — the caller always continues with in-memory
    /// defaults.
    fn try_write_default(config_path: &std::path::Path, config: &Self) {
        // Ensure the parent directory exists.
        if let Some(parent) = config_path.parent()
            && let Err(e) = std::fs::create_dir_all(parent)
        {
            tracing::warn!(
                dir = %parent.display(),
                error = %e,
                "Cannot create config directory; config template not written",
            );
            return;
        }

        // Serialise with pretty formatting so the file is human-editable.
        let toml_str = match toml::to_string_pretty(config) {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!(error = %e, "Failed to serialise default config");
                return;
            }
        };

        if let Err(e) = std::fs::write(config_path, &toml_str) {
            tracing::warn!(
                path = %config_path.display(),
                error = %e,
                "Cannot write default config.toml",
            );
        } else {
            tracing::info!(
                path = %config_path.display(),
                "Created config.toml with safe defaults",
            );
        }
    }
}

// ── Shell ──────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
/// Shell defaults include a 30-second timeout and a 120-second ceiling.
pub struct ShellConfig {
    /// Default timeout in seconds when the model omits `timeout_secs`.
    pub default_timeout_secs: u64,
    /// Hard cap on timeout (model cannot request more).
    pub max_timeout_secs: u64,
    /// Maximum bytes returned to the model from a single command.
    pub max_output_bytes: usize,
    /// When true, clear all environment variables and only pass a safe
    /// allowlist before spawning child processes.
    pub sanitize_environment: bool,
    /// Commands eligible for automatic approval.
    pub auto_approve: AutoApproveConfig,
    /// Patterns that block commands before approval.
    pub deny_patterns: DenyPatternsConfig,
    /// Optional restriction on executable names.
    pub allowed_commands: AllowedCommandsConfig,
}

impl Default for ShellConfig {
    fn default() -> Self {
        Self {
            default_timeout_secs: 30,
            max_timeout_secs: 120,
            // Single source of truth: [`encoding::MAX_OUTPUT_BYTES`] is
            // the canonical output cap; the config default refers to it
            // instead of repeating the literal.
            max_output_bytes: super::encoding::MAX_OUTPUT_BYTES,
            sanitize_environment: true,
            auto_approve: AutoApproveConfig::default(),
            deny_patterns: DenyPatternsConfig::default(),
            allowed_commands: AllowedCommandsConfig::default(),
        }
    }
}

/// Commands whose first word matches one of these prefixes are allowed
/// to run without user confirmation.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct AutoApproveConfig {
    /// Command prefixes eligible for automatic approval.
    pub prefixes: Vec<String>,
}

impl Default for AutoApproveConfig {
    fn default() -> Self {
        Self {
            prefixes: vec![
                "cargo".into(),
                "git".into(),
                "npm".into(),
                "node".into(),
                "python".into(),
                "python3".into(),
                "dir".into(),
                "echo".into(),
                "type".into(),
                "ls".into(),
                "cat".into(),
                "head".into(),
                "tail".into(),
                "wc".into(),
                "pwd".into(),
                "date".into(),
                "which".into(),
                "where".into(),
                "printenv".into(),
            ],
        }
    }
}

/// Regex patterns that, when matched against the full command string,
/// cause immediate rejection (no user prompt).
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct DenyPatternsConfig {
    /// Patterns checked against the proposed command.
    pub patterns: Vec<String>,
}

impl Default for DenyPatternsConfig {
    fn default() -> Self {
        Self {
            patterns: vec![
                r"rm\s+-rf\s+(/|~)".into(),
                r"sudo\s+".into(),
                r"chmod\s+[0-7]{3,4}\s+/".into(),
                r"dd\s+if=".into(),
                r"mkfs\.".into(),
                "shutdown".into(),
                "reboot".into(),
                r">\s*/dev/".into(),
                r"\|\s*sudo".into(),
            ],
        }
    }
}

/// When non-empty, ONLY these exact binary names are allowed.
/// Empty vec = permissive mode (deny_patterns + auto_approve apply).
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct AllowedCommandsConfig {
    /// Exact executable names. Empty disables this additional restriction.
    pub binaries: Vec<String>,
}

// ── Quotas ─────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
/// In-memory session budgets. Defaults allow 50 tool steps, 2 concurrent shells and 10,000 operations.
pub struct QuotaConfig {
    /// Maximum confirmed model responses requesting tools per session.
    /// A shared ResourceTracker retains this count across runs in memory.
    pub max_steps_per_session: usize,
    /// Maximum number of shell commands running concurrently.
    pub max_concurrent_shells: usize,
    /// Hard cap on total tool operations per session.
    pub max_total_operations: usize,
}

impl Default for QuotaConfig {
    fn default() -> Self {
        Self {
            max_steps_per_session: 50,
            max_concurrent_shells: 2,
            max_total_operations: 10_000,
        }
    }
}

// ── Audit ──────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
/// Audit log settings, enabled by default under `.agent/audit.jsonl`.
pub struct AuditConfig {
    /// Master switch for audit logging.
    pub enabled: bool,
    /// Path relative to workspace root for the JSONL audit file.
    pub log_file: String,
}

impl Default for AuditConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            log_file: ".agent/audit.jsonl".into(),
        }
    }
}

// ── Config Error ────────────────────────────────────────────────────────────────

#[derive(Debug)]
/// Failure to read or decode sandbox configuration.
pub enum ConfigError {
    /// The configuration file could not be read.
    Io(std::io::Error),
    /// TOML syntax or a field type was invalid.
    Parse(toml::de::Error),
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error reading config: {e}"),
            Self::Parse(e) => write!(f, "TOML parse error in config: {e}"),
        }
    }
}

impl std::error::Error for ConfigError {}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_read_only_paths_round_trip() {
        let cfg = FilesystemConfig {
            read_only_paths: vec!["C:/some/read/root".into()],
            ..Default::default()
        };
        let s = toml::to_string(&cfg).unwrap();
        assert!(s.contains("read_only_paths"), "got: {s}");
        let back: FilesystemConfig = toml::from_str(&s).unwrap();
        assert_eq!(back.read_only_paths, cfg.read_only_paths);
    }

    /// Application roots belong only to newly initialized policies.
    #[test]
    fn existing_policy_does_not_inherit_extra_roots() -> Result<(), Box<dyn std::error::Error>> {
        assert!(FilesystemConfig::default().read_only_paths.is_empty());
        let workspace = tempfile::tempdir()?;
        let path = workspace.path().join("config.toml");
        let init = || {
            let mut config = SandboxConfig::default();
            config.filesystem.read_only_paths.push("extra".into());
            config
        };
        assert_eq!(
            SandboxConfig::load_or_init(&path, init)?
                .filesystem
                .read_only_paths,
            ["extra"]
        );
        for existing in ["[filesystem]", "[filesystem]\nread_only_paths = []"] {
            std::fs::write(&path, existing)?;
            assert!(
                SandboxConfig::load_or_init(&path, init)?
                    .filesystem
                    .read_only_paths
                    .is_empty()
            );
        }
        Ok(())
    }

    #[test]
    fn test_shell_max_output_bytes_matches_encoding_constant() {
        // Single source of truth — the config default and the encoding
        // constant must never drift apart.
        assert_eq!(
            ShellConfig::default().max_output_bytes,
            crate::extensions::sandbox::encoding::MAX_OUTPUT_BYTES,
        );
    }
}
