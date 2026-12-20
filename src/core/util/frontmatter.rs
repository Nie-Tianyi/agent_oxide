//! Discover Markdown definitions without exposing their bodies in diagnostics.
//! Each file is independent. Recovery only changes a temporary YAML string.

use serde::de::DeserializeOwned;
use std::{
    fmt,
    path::{Path, PathBuf},
};

/// Successful definitions and nonfatal discovery problems in scan order.
pub struct DiscoveryReport<T> {
    /// Registry containing every successfully loaded definition after overrides.
    pub registry: T,
    /// File problems, including warnings for definitions that loaded.
    pub diagnostics: Vec<DiscoveryDiagnostic>,
}

/// Whether a file loaded despite the reported problem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagnosticSeverity {
    /// Definition loaded.
    Warning,
    /// File or directory skipped.
    Error,
}

/// Why discovery reported a problem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagnosticKind {
    /// Directory traversal or file reading failed.
    Read,
    /// YAML or definition validation failed.
    InvalidDefinition,
    /// A plain description required quoting to preserve a colon.
    RecoveredDescription,
    /// YAML interpreted a possible code attribute as a comment.
    PossibleTruncation,
}

/// A diagnostic with one-based Markdown coordinates when available.
#[derive(Debug, Clone)]
pub struct DiscoveryDiagnostic {
    /// Source file or directory.
    pub path: PathBuf,
    /// Whether the definition was skipped.
    pub severity: DiagnosticSeverity,
    /// Stable category for callers.
    pub kind: DiagnosticKind,
    /// Explanation that omits the source text.
    pub message: String,
    /// Original Markdown line.
    pub line: Option<usize>,
    /// Unicode character column.
    pub column: Option<usize>,
}

impl fmt::Display for DiscoveryDiagnostic {
    /// Render a single problem for logs or a local frontend.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?} {}", self.severity, self.path.display())?;
        if let Some(line) = self.line {
            write!(f, ":{line}")?;
        }
        if let Some(column) = self.column {
            write!(f, ":{column}")?;
        }
        write!(f, " — {}", self.message)
    }
}

/// Per-file state used to attach source coordinates to validation errors.
#[derive(Default)]
pub(crate) struct ParseNotes {
    /// Position of the original YAML problem, before any retry.
    location: Option<(usize, usize)>,
    /// Advisory emitted only if the complete definition passes validation.
    warning: Option<DiagnosticKind>,
}

impl ParseNotes {
    /// Decode the header, retrying only a bare description at a failing colon.
    /// Prefer a later error if retrying exposes an invalid field below the description.
    pub(crate) fn decode<T: DeserializeOwned>(
        &mut self,
        raw: &str,
        yaml: &str,
    ) -> Result<T, serde_yaml::Error> {
        // Account for leading whitespace and the opening delimiter.
        let offset = raw[..raw.len() - raw.trim_start().len()]
            .matches('\n')
            .count()
            + 2;
        let parsed = serde_yaml::from_str(yaml);
        if let Err(error) = &parsed {
            self.location = error
                .location()
                .map(|p| (offset + p.line().saturating_sub(1), p.column()));
        }
        for (index, line) in yaml.lines().enumerate() {
            let Some(rest) = line.strip_prefix("description:") else {
                continue;
            };
            let value = rest.trim_start();
            // Leave explicit YAML styles, tags, anchors and collections alone.
            if !rest.starts_with(char::is_whitespace)
                || value.is_empty()
                || value.starts_with([
                    '\'', '"', '>', '|', '[', '{', '!', '&', '*', '#', '@', '`', '%',
                ])
            {
                continue;
            }
            let row = offset + index;
            if parsed.is_ok() {
                // A normal trailing comment is legal. Only flag attribute syntax.
                if let Some((prefix, comment)) = line.split_once(" #")
                    && comment.starts_with('[')
                    && comment.contains(']')
                {
                    self.location = Some((row, prefix.chars().count() + 2));
                    self.warning = Some(DiagnosticKind::PossibleTruncation);
                }
                break;
            }
            // Require the parser to point at this exact mapping separator.
            let Some((error_row, column)) = self.location else {
                break;
            };
            let separator = line.chars().skip(column.saturating_sub(1)).take(2);
            if row != error_row || !separator.eq(": ".chars()) {
                break;
            }
            // Replace precisely the source line. An earlier quoted value may
            // contain identical text and must never be modified by recovery.
            let start = yaml
                .split_inclusive('\n')
                .take(index)
                .map(str::len)
                .sum::<usize>();
            let quoted = format!("description: '{}'", value.replace('\'', "''"));
            let mut repaired = yaml.to_owned();
            repaired.replace_range(start..start + line.len(), &quoted);
            match serde_yaml::from_str(&repaired) {
                Ok(decoded) => {
                    self.warning = Some(DiagnosticKind::RecoveredDescription);
                    return Ok(decoded);
                }
                Err(error) => {
                    // Quoting changes only this line. A later error still has
                    // exact coordinates in the original Markdown document.
                    if let Some(position) = error.location()
                        && position.line() > index + 1
                    {
                        self.location = Some((offset + position.line() - 1, position.column()));
                        return Err(error);
                    }
                    break;
                }
            }
        }
        parsed
    }
}

/// Keep source values out of diagnostics, including malformed tool settings.
/// Serde may include untrusted strings or secrets in a type mismatch.
pub(crate) fn yaml_problem(error: serde_yaml::Error) -> String {
    let detail = error.to_string();
    for field in [
        "name",
        "description",
        "tools",
        "model",
        "max_steps",
        "max_retries",
        "streaming",
        "timeout_secs",
        "inherit_context_messages",
    ] {
        if detail.starts_with(&format!("missing field `{field}`")) {
            return format!("missing required field {field}");
        }
        if detail.starts_with(&format!("{field}:")) {
            return format!("check the value and type of {field}");
        }
    }
    "check YAML syntax and required fields. Quote descriptions containing ': ' or use >-".into()
}

/// Read ordered search roots, skip missing directories and collect independent
/// failures. Callers retain control of name resolution and registry ordering.
pub(crate) fn discover<T, E: fmt::Display>(
    roots: &[PathBuf],
    parse: fn(&str, &mut ParseNotes) -> Result<T, E>,
    mut insert: impl FnMut(T),
) -> Vec<DiscoveryDiagnostic> {
    let mut diagnostics = Vec::new();
    // Route both legacy logging and structured output through one boundary.
    let mut report = |path: &Path,
                      kind: DiagnosticKind,
                      location: Option<(usize, usize)>,
                      message: String| {
        let severity = match kind {
            DiagnosticKind::Read | DiagnosticKind::InvalidDefinition => DiagnosticSeverity::Error,
            _ => DiagnosticSeverity::Warning,
        };
        let (line, column) = location.unzip();
        let issue = DiscoveryDiagnostic {
            path: path.to_owned(),
            severity,
            kind,
            message,
            line,
            column,
        };
        tracing::warn!(diagnostic=%issue,"Markdown discovery");
        diagnostics.push(issue);
    };
    for root in roots {
        let paths = match glob::glob(&root.join("*.md").to_string_lossy()) {
            Ok(paths) => paths,
            Err(error) => {
                report(root, DiagnosticKind::Read, None, error.to_string());
                continue;
            }
        };
        for entry in paths {
            let path = match entry {
                Ok(path) => path,
                Err(error) => {
                    report(
                        error.path(),
                        DiagnosticKind::Read,
                        None,
                        error.error().to_string(),
                    );
                    continue;
                }
            };
            let raw = match std::fs::read_to_string(&path) {
                Ok(raw) => raw,
                Err(error) => {
                    report(&path, DiagnosticKind::Read, None, error.to_string());
                    continue;
                }
            };
            let mut notes = ParseNotes::default();
            match parse(&raw, &mut notes) {
                Ok(definition) => {
                    insert(definition);
                    if let Some(kind) = notes.warning {
                        let message = if kind == DiagnosticKind::RecoveredDescription {
                            "Loaded after quoting description in memory. Use >- to preserve ': '."
                        } else {
                            "YAML treated #[...] as a comment. Quote description or use >- to keep it."
                        };
                        report(&path, kind, notes.location, message.into());
                    }
                }
                Err(error) => report(
                    &path,
                    DiagnosticKind::InvalidDefinition,
                    notes.location,
                    error.to_string(),
                ),
            }
        }
    }
    diagnostics
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{skills::SkillRegistry, subagent::SubagentRegistry};

    /// Both registries must agree on valid YAML, recovery, and comment warnings.
    #[test]
    fn registries_preserve_description_and_report_only_ambiguous_input()
    -> Result<(), Box<dyn std::error::Error>> {
        let directory = tempfile::tempdir()?;
        let roots = [directory.path().to_owned()];
        let path = directory.path().join("review.md");
        let long = "x".repeat(2000);
        let medium = "a".repeat(599);
        for (source, expected, kind) in [
            ("Plain text # ordinary comment", "Plain text", None),
            ("'Rust #[tool]'", "Rust #[tool]", None),
            ("\"diff: checks\"", "diff: checks", None),
            (
                ">-\r\n  Rust #[tool]\r\n  中文: 检查",
                "Rust #[tool] 中文: 检查",
                None,
            ),
            (
                "中文: 检查",
                "中文: 检查",
                Some(DiagnosticKind::RecoveredDescription),
            ),
            (
                "Rust vs #[async_trait]",
                "Rust vs",
                Some(DiagnosticKind::PossibleTruncation),
            ),
            (&medium, &medium, None),
            (&long, &long, None),
        ] {
            let raw = format!("\r\n---\r\nname: review\r\ndescription: {source}\r\n---\r\nBody");
            std::fs::write(&path, &raw)?;
            let skills = SkillRegistry::discover_with_diagnostics(&roots);
            let agents = SubagentRegistry::discover_with_diagnostics(&roots);
            assert_eq!(
                skills
                    .registry
                    .by_name("review")
                    .ok_or("missing skill")?
                    .description,
                expected
            );
            assert_eq!(
                agents
                    .registry
                    .by_name("review")
                    .ok_or("missing agent")?
                    .description,
                expected
            );
            for problems in [skills.diagnostics, agents.diagnostics] {
                assert_eq!(problems.len(), usize::from(kind.is_some()));
                if let Some(issue) = problems.first() {
                    assert_eq!(Some(issue.kind), kind);
                    assert_eq!(issue.line, Some(4));
                    assert_eq!(issue.severity, DiagnosticSeverity::Warning);
                }
            }
            assert_eq!(std::fs::read_to_string(&path)?, raw);
        }
        Ok(())
    }

    /// Invalid permissions stay invalid even when the description is recoverable.
    #[test]
    fn invalid_tools_skip_only_the_bad_file_and_hide_values()
    -> Result<(), Box<dyn std::error::Error>> {
        let directory = tempfile::tempdir()?;
        let root = directory.path();
        std::fs::write(
            root.join("bad.md"),
            "---\nname: bad\ndescription: diff: checks\ntools: private-value\n---\nPrivate body",
        )?;
        std::fs::write(
            root.join("ok.md"),
            "---\nname: good\ndescription: Plain\n---\nBody",
        )?;
        let report = SubagentRegistry::discover_with_diagnostics(&[root.to_owned()]);
        assert!(report.registry.by_name("good").is_some());
        assert!(report.registry.by_name("bad").is_none());
        let [issue] = report.diagnostics.as_slice() else {
            return Err("expected one error".into());
        };
        assert_eq!(issue.severity, DiagnosticSeverity::Error);
        assert_eq!(issue.line, Some(4));
        assert!(!issue.message.contains("private-value"));
        Ok(())
    }
}
