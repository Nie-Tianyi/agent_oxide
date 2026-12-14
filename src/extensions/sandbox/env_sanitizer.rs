//! Environment sanitizer for sandboxed child processes.
//!
//! When `sanitize_environment` is enabled, we clear all environment
//! variables and only pass a known-safe allowlist.  This prevents
//! leaking secrets (`DEEPSEEK_API`, etc.) and neutralises
//! injection vectors like `LD_PRELOAD`.  Code-loading path variables
//! (`PYTHONPATH`, `NODE_PATH`, `RUSTC_WRAPPER`) are deliberately
//! excluded from the allowlist — they execute code on import; project
//! tooling should go through `workspace_root/bin` on `PATH` instead.

use std::path::Path;
use std::process::Command;

/// Apply environment sanitization to a [`Command`] before spawning.
///
/// When `enabled` is true:
/// - All variables are cleared.
/// - Only the safe allowlist below is restored.
/// - `LD_PRELOAD` and other code-loading vectors are excluded.
/// - `workspace_root/bin` is prepended to `PATH`.
pub fn sanitize(cmd: &mut Command, workspace_root: &Path, enabled: bool) {
    if !enabled {
        return;
    }

    // Save values before clearing.
    let preserved = collect_safe_vars();

    // Record which variables get cleared — names only, never values
    // (values may contain secrets such as API keys).
    let cleared: Vec<String> = std::env::vars_os()
        .map(|(k, _)| k.to_string_lossy().into_owned())
        .filter(|k| !preserved.contains_key(k))
        .collect();
    if !cleared.is_empty() {
        tracing::debug!(
            count = cleared.len(),
            names = ?cleared,
            "Cleared environment variables for sandboxed child process"
        );
    }

    cmd.env_clear();

    // Restore safe variables
    for (key, val) in &preserved {
        cmd.env(key, val);
    }

    // Prepend workspace bin to PATH so project-local tools are available.
    let ws_bin = workspace_root.join("bin");
    if ws_bin.is_dir() {
        let separator = if cfg!(target_os = "windows") {
            ";"
        } else {
            ":"
        };
        if let Some(existing_path) = preserved.get("PATH") {
            cmd.env(
                "PATH",
                format!("{}{}{}", ws_bin.display(), separator, existing_path),
            );
        } else {
            cmd.env("PATH", ws_bin.display().to_string());
        }
    }
}

/// Returns the values of environment variables that are safe to pass
/// to child processes.
pub fn collect_safe_vars() -> std::collections::HashMap<String, String> {
    safe_vars_from(|key| std::env::var(key).ok())
}

fn safe_vars_from(
    read: impl Fn(&str) -> Option<String>,
) -> std::collections::HashMap<String, String> {
    // Variables we consider safe for child processes.
    let safe_keys = [
        // Standard
        "PATH",
        "HOME",
        "USER",
        "USERNAME",
        "TEMP",
        "TMP",
        "TMPDIR",
        "SHELL",
        "LANG",
        "LC_ALL",
        // Windows
        "SYSTEMROOT",
        "SYSTEMDRIVE",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "PROGRAMDATA",
        "APPDATA",
        "LOCALAPPDATA",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        // Dev tooling.
        // NOTE: PYTHONPATH / NODE_PATH / RUSTC_WRAPPER are intentionally
        // NOT here — they load code on interpreter/compiler startup and
        // are classic injection vectors (see module docs).
        "CARGO_HOME",
        "RUSTUP_HOME",
        "NPM_CONFIG_USERCONFIG",
        "GOPATH",
        "JAVA_HOME",
        // Terminal / display
        "TERM",
        "COLORTERM",
        "NO_COLOR",
        "CLICOLOR",
        "FORCE_COLOR",
        // CI
        "CI",
        "GITHUB_ACTIONS",
        // pkg-config
        "PKG_CONFIG_PATH",
    ];
    safe_keys
        .into_iter()
        .filter_map(|key| read(key).map(|value| (key.to_owned(), value)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_environment_respects_switch_and_workspace_bin() {
        let tmp = tempfile::tempdir().unwrap();
        let bin = tmp.path().join("bin");
        for (enabled, has_bin) in [(false, false), (true, false), (true, true)] {
            if has_bin {
                std::fs::create_dir(&bin).unwrap();
            }
            let mut cmd = Command::new("echo");
            cmd.env("TEST_MARKER", "keep");
            sanitize(&mut cmd, tmp.path(), enabled);
            let vars: std::collections::HashMap<_, _> = cmd
                .get_envs()
                .map(|(k, v)| (k.to_string_lossy().to_uppercase(), v.unwrap()))
                .collect();
            assert_eq!(vars.contains_key("TEST_MARKER"), !enabled);
            if enabled {
                let mut expected: Vec<_> = std::env::var_os("PATH")
                    .iter()
                    .flat_map(std::env::split_paths)
                    .collect();
                if has_bin {
                    expected.insert(0, bin.clone());
                }
                let actual: Vec<_> = vars
                    .get("PATH")
                    .into_iter()
                    .flat_map(std::env::split_paths)
                    .collect();
                assert_eq!(actual, expected, "bin={has_bin}");
            }
        }
    }

    #[test]
    fn test_collect_safe_vars_excludes_secrets() {
        let vars = safe_vars_from(|_| Some("present".into()));
        // LD_PRELOAD must never be in the safe list
        assert!(
            !vars.contains_key("LD_PRELOAD"),
            "LD_PRELOAD must not be in safe vars"
        );
        // API keys must never leak
        assert!(
            !vars.contains_key("DEEPSEEK_API"),
            "DEEPSEEK_API must not be in safe vars"
        );
        assert!(
            !vars.contains_key("OPENAI_API_KEY"),
            "OPENAI_API_KEY must not be in safe vars"
        );
    }

    #[test]
    fn test_collect_safe_vars_excludes_code_loading_paths() {
        let vars = safe_vars_from(|_| Some("present".into()));
        // Code-loading path variables execute code on import — they must
        // never reach sandboxed child processes.
        for key in ["PYTHONPATH", "NODE_PATH", "RUSTC_WRAPPER"] {
            assert!(
                !vars.contains_key(key),
                "{key} is a code-loading vector and must not be in safe vars"
            );
        }
    }

    #[test]
    fn platform_and_tooling_variables_are_preserved() {
        let vars = safe_vars_from(|key| Some(format!("value-{key}")));
        for key in [
            "SYSTEMROOT",
            "COMSPEC",
            "USERPROFILE",
            "HOME",
            "PATH",
            "CARGO_HOME",
            "RUSTUP_HOME",
            "GOPATH",
            "JAVA_HOME",
            "NPM_CONFIG_USERCONFIG",
        ] {
            assert_eq!(vars[key], format!("value-{key}"));
        }
    }
}
