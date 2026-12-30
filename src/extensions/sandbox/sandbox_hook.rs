//! Sandbox approvals and per-session tool reservations.
//!
//! Each call reserves quota before shell policy or user intervention. Rejections
//! and pre-execution aborts refund the guard locally or via on_tool_finish.
//! Run boundaries drain only abandoned reservations for the affected session.
//! Audit records carry decisions and statuses, never tool inputs or outputs.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::engine::intervention::InterventionError;
use crate::engine::{AgentError, AgentHook, RunOutcome, ToolOutcome};
use crate::memory::SharedMemory;
use crate::provider::ToolCall;
use crate::{InterventionOption, ToolContext};

use super::audit_logger::AuditLogger;
use super::resource_tracker::{QuotaReservation, ResourceTracker};
use super::shell_filter::{CommandVerdict, ShellFilter};

/// Limit how much pasted denial text can enter the model context.
const MAX_DENIAL_REASON_BYTES: usize = 200;

/// Applies operation limits to every tool and approval policy to shell commands.
pub struct SandboxHook {
    /// Compiled command policy.
    shell_filter: ShellFilter,
    /// Per-session quota tracker.
    resource_tracker: Arc<ResourceTracker>,
    /// Append-only audit log.
    audit_logger: Arc<AuditLogger>,
    /// Session ID then call ID. Different sessions may reuse provider call IDs.
    pending_reservations: Mutex<HashMap<String, HashMap<String, QuotaReservation>>>,
}

impl SandboxHook {
    /// Create a policy hook. Approval prompts use the current call’s context.
    pub fn new(
        shell_filter: ShellFilter,
        resource_tracker: Arc<ResourceTracker>,
        audit_logger: Arc<AuditLogger>,
    ) -> Self {
        Self {
            shell_filter,
            resource_tracker,
            audit_logger,
            pending_reservations: Mutex::new(HashMap::new()),
        }
    }

    /// Remove one approval before committing or dropping it outside the map lock.
    fn take_reservation(&self, session_id: &str, call_id: &str) -> Option<QuotaReservation> {
        let mut sessions = self
            .pending_reservations
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        sessions.get_mut(session_id)?.remove(call_id)
    }

    /// Release outstanding guards for a single run. Drop them after unlocking
    /// so the tracker lock is never nested inside the pending map lock.
    fn release_pending(&self, session_id: &str) {
        let abandoned = self
            .pending_reservations
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .remove(session_id);
        drop(abandoned);
    }

    /// Charge a success or failure once. Missing approvals cannot safely be
    /// reconstructed from a terminal callback.
    fn commit_reservation(&self, session_id: &str, call_id: &str) {
        if let Some(reservation) = self.take_reservation(session_id, call_id) {
            reservation.commit();
        } else {
            tracing::warn!(session_id, "tool completed without a pending reservation");
        }
    }

    /// Await the user’s decision. A custom denial reason
    /// reaches the model but stays out of the sandbox audit log.
    ///
    /// # Errors
    /// Denies execution on rejection, timeout, or a disconnected UI.
    async fn request_user_approval(command: &str, ctx: &ToolContext) -> Result<(), AgentError> {
        let response = ctx
            .request_intervention(
                "Approve shell command?".into(),
                command.to_string(),
                vec![
                    "Approve".into(),
                    "Deny".into(),
                    InterventionOption::TextInput("Deny with reason…".into()),
                ],
                Duration::from_secs(120),
            )
            .await;

        match response {
            Ok(resp) => match resp.chosen {
                Some(0) => Ok(()), // "Approve"
                Some(2) => {
                    let reason = resp.custom_text.as_deref().unwrap_or_default().trim();
                    let reason = if reason.is_empty() {
                        "User denied shell command execution".to_string()
                    } else {
                        let boundary = reason.floor_char_boundary(MAX_DENIAL_REASON_BYTES);
                        format!(
                            "User denied shell command execution: {}",
                            &reason[..boundary]
                        )
                    };
                    Err(AgentError::ToolRejected {
                        name: "shell".into(),
                        reason,
                    })
                }
                _ => {
                    // Deny, cancel, or unknown.
                    Err(AgentError::ToolRejected {
                        name: "shell".into(),
                        reason: "User denied shell command execution".into(),
                    })
                }
            },
            Err(InterventionError::Timeout) => {
                // Treat timeout as deny.
                Err(AgentError::ToolRejected {
                    name: "shell".into(),
                    reason: "Shell command approval timed out (2 minutes)".into(),
                })
            }
            Err(InterventionError::Disconnected) => Err(AgentError::ToolRejected {
                name: "shell".into(),
                reason: "Intervention channel disconnected (TUI may have exited)".into(),
            }),
        }
    }

    /// Extract the command string from shell tool arguments.
    pub fn parse_command(args: &str) -> String {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(args) {
            v.get("command")
                .and_then(|c| c.as_str())
                .unwrap_or("")
                .to_string()
        } else {
            args.to_string()
        }
    }
}

#[crate::async_trait]
impl AgentHook for SandboxHook {
    /// Count the batch before any individual approval. Plain replies and
    /// provider retries do not consume the sandbox's session step quota.
    fn on_llm_end(&self, session_id: &str, response: &crate::Message) {
        if response
            .tool_calls
            .as_ref()
            .is_some_and(|calls| !calls.is_empty())
        {
            self.resource_tracker.begin_tool_step(session_id);
        }
    }

    /// Hold a local guard during the approval prompt. Any early return refunds
    /// it without holding either accounting lock while waiting for the user.
    async fn before_tool_call(
        &self,
        session_id: &str,
        tool_call: &ToolCall,
        ctx: &ToolContext,
    ) -> Result<(), AgentError> {
        let tool = tool_call.function.name.as_str();
        let reservation = self
            .resource_tracker
            .acquire_slot(session_id, tool)
            .map_err(|reason| {
                self.audit_logger.record(session_id, tool, "quota_exceeded");
                AgentError::ToolRejected {
                    name: tool.to_owned(),
                    reason,
                }
            })?;

        if tool == "shell" {
            let command = Self::parse_command(&tool_call.function.arguments);
            let verdict = match self.shell_filter.classify(&command) {
                CommandVerdict::Blocked { reason } => {
                    self.audit_logger.record(session_id, tool, "blocked");
                    return Err(AgentError::ToolRejected {
                        name: tool.to_owned(),
                        reason: format!("Blocked by sandbox: {reason}"),
                    });
                }
                CommandVerdict::AutoApproved => "auto_approved",
                CommandVerdict::RequiresApproval => {
                    if let Err(error) = Self::request_user_approval(&command, ctx).await {
                        self.audit_logger.record(session_id, tool, "user_denied");
                        return Err(error);
                    }
                    "user_approved"
                }
            };
            self.audit_logger.record(session_id, tool, verdict);
        }

        // The engine validates unique IDs per batch. Never overwrite a live
        // guard if a direct caller violates that contract.
        let mut sessions = self
            .pending_reservations
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let calls = sessions.entry(session_id.to_owned()).or_default();
        let std::collections::hash_map::Entry::Vacant(entry) = calls.entry(tool_call.id.clone())
        else {
            return Err(AgentError::ToolRejected {
                name: tool.to_owned(),
                reason: "duplicate pending tool call ID".into(),
            });
        };
        entry.insert(reservation);
        Ok(())
    }

    /// Charge attempts that entered the tool. Drop unused reservations to
    /// refund capacity before auditing the outcome without its payload.
    fn on_tool_finish(&self, session_id: &str, tool_call: &ToolCall, outcome: ToolOutcome<'_>) {
        let verdict = match outcome {
            ToolOutcome::Success(_) => {
                self.commit_reservation(session_id, &tool_call.id);
                "allowed"
            }
            ToolOutcome::Failed(_) => {
                self.commit_reservation(session_id, &tool_call.id);
                "tool_failed"
            }
            ToolOutcome::Rejected(_) => {
                drop(self.take_reservation(session_id, &tool_call.id));
                "hook_rejected"
            }
            ToolOutcome::Aborted(_) => {
                drop(self.take_reservation(session_id, &tool_call.id));
                "tool_aborted"
            }
        };
        self.audit_logger
            .record(session_id, &tool_call.function.name, verdict);
    }

    /// Recover reservations if a previous run was dropped before its finish hook.
    async fn on_run_start(
        &self,
        session_id: &str,
        _user_input: &str,
        _memory: &SharedMemory,
        _ctx: &mut crate::HookContext<'_>,
    ) {
        self.release_pending(session_id);
    }

    /// Refund unpaired approvals and retain completed operations across runs.
    async fn on_run_finish(
        &self,
        session_id: &str,
        outcome: &RunOutcome,
        _memory: &SharedMemory,
        _ctx: &mut crate::HookContext<'_>,
    ) {
        self.release_pending(session_id);
        let verdict = match outcome {
            RunOutcome::Success { .. } => "success",
            RunOutcome::Error { .. } => "error",
            RunOutcome::Cancelled => "cancelled",
        };
        self.audit_logger
            .record(session_id, "__run_finish__", verdict);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{AgentEvent, InterventionResponse, ResponseRouter};
    use crate::provider::{ToolCallFunction, ToolCallKind};
    use crate::sandbox::SandboxConfig;
    use tokio::sync::mpsc;

    #[test]
    fn test_parse_command_extracts_shell_arg() {
        let cmd = SandboxHook::parse_command(r#"{"command": "echo hello"}"#);
        assert_eq!(cmd, "echo hello");
    }

    #[test]
    fn test_parse_command_empty_args() {
        let cmd = SandboxHook::parse_command("");
        assert_eq!(cmd, "");
    }

    #[test]
    fn test_parse_command_missing_command_field() {
        let cmd = SandboxHook::parse_command(r#"{"other": "value"}"#);
        assert_eq!(cmd, "");
    }

    #[test]
    fn test_parse_command_raw_string_fallback() {
        let cmd = SandboxHook::parse_command("not json at all");
        assert_eq!(cmd, "not json at all");
    }

    // ── Approval prompt plumbing (end-to-end without a TUI) ──────────
    //
    /// Answer a real prompt and verify that only the decision reaches the audit log.
    /// Return the model-facing error on denial, including any custom reason.
    async fn run_approval_case(
        response: InterventionResponse,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let workspace = tempfile::tempdir()?;
        let hook = limited_hook(&workspace, 1);
        let router = Arc::new(ResponseRouter::new());
        let (tx, mut rx) = mpsc::unbounded_channel::<AgentEvent>();
        let ctx = ToolContext::new(router.clone(), Some(tx));

        // Exercise both halves on the same Tokio worker.
        let responder = async move {
            let Some(AgentEvent::InterventionRequired(request)) = rx.recv().await else {
                panic!("expected an intervention request");
            };
            assert_eq!(
                request.options,
                [
                    "Approve".into(),
                    "Deny".into(),
                    InterventionOption::TextInput("Deny with reason…".into())
                ]
            );
            assert!(
                router.route(&request.request_id, response),
                "router must deliver the response"
            );
        };

        let mut call = shell_tool_call("prompt");
        call.function.arguments = r#"{"command":"curl private-command"}"#.into();
        let (result, ()) = tokio::join!(hook.before_tool_call("s", &call, &ctx), responder);

        let recent = hook.audit_logger.recent(1);
        let [decision] = recent.as_slice() else {
            return Err("missing approval audit entry".into());
        };
        assert!(decision.command.is_empty());
        if result.is_ok() {
            assert_eq!(decision.verdict, "user_approved");
            assert_eq!(decision.outcome, "allowed");
        } else {
            assert_eq!(decision.verdict, "user_denied");
            assert_eq!(decision.outcome, "rejected");
        }
        result?;
        Ok(())
    }

    /// A prompt without a UI must fail closed and release the reserved shell slot.
    #[tokio::test]
    async fn missing_ui_rejects_shell_and_refunds_quota() -> Result<(), Box<dyn std::error::Error>>
    {
        let workspace = tempfile::tempdir()?;
        let hook = limited_hook(&workspace, 1);
        let mut prompt = shell_tool_call("prompt");
        prompt.function.arguments = r#"{"command":"curl example.com"}"#.into();
        assert!(matches!(
            hook.before_tool_call("s", &prompt, &ToolContext::default())
                .await,
            Err(AgentError::ToolRejected { .. })
        ));
        let allowed = shell_tool_call("allowed");
        hook.before_tool_call("s", &allowed, &ToolContext::default())
            .await?;
        hook.on_tool_finish("s", &allowed, ToolOutcome::Success("ok"));
        Ok(())
    }

    #[tokio::test]
    async fn test_approve_option_approves() {
        assert!(
            run_approval_case(InterventionResponse {
                chosen: Some(0),
                custom_text: None,
            })
            .await
            .is_ok()
        );
    }

    #[tokio::test]
    async fn test_deny_option_rejects() {
        let err = run_approval_case(InterventionResponse {
            chosen: Some(1),
            custom_text: None,
        })
        .await
        .unwrap_err();
        assert!(err.to_string().contains("denied"), "got: {err}");
    }

    #[tokio::test]
    async fn test_deny_with_reason_rejects_and_keeps_text() {
        let err = run_approval_case(InterventionResponse {
            chosen: Some(2),
            custom_text: Some("use pip install instead".into()),
        })
        .await
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("denied"), "got: {msg}");
        assert!(
            msg.contains("use pip install instead"),
            "custom denial reason must reach the model: {msg}"
        );
    }

    /// Leave one byte for a three-byte character to exercise the model-facing cutoff.
    #[tokio::test]
    async fn denial_reason_ends_before_a_partial_character()
    -> Result<(), Box<dyn std::error::Error>> {
        let prefix = "a".repeat(MAX_DENIAL_REASON_BYTES - 1);
        let error = run_approval_case(InterventionResponse {
            chosen: Some(2),
            custom_text: Some(format!("{prefix}字")),
        })
        .await
        .err()
        .ok_or("expected the command to be rejected")?;

        let Some(AgentError::ToolRejected { reason, .. }) = error.downcast_ref::<AgentError>()
        else {
            return Err(error);
        };
        assert!(reason.ends_with(&prefix));
        Ok(())
    }

    #[tokio::test]
    async fn test_deny_with_empty_reason_still_rejects() {
        // Empty custom text must not be mistaken for approval.
        let err = run_approval_case(InterventionResponse {
            chosen: Some(2),
            custom_text: None,
        })
        .await
        .unwrap_err();
        assert!(err.to_string().contains("denied"), "got: {err}");
    }

    #[tokio::test]
    async fn test_dismissed_prompt_rejects() {
        let err = run_approval_case(InterventionResponse {
            chosen: None,
            custom_text: None,
        })
        .await
        .unwrap_err();
        assert!(err.to_string().contains("denied"), "got: {err}");
    }

    // ── Slot lifecycle pairing ─────────────────────────────────────

    /// Multiple calls share one step. Session handoff retains the old
    /// budget until the application explicitly retires the tracker entry.
    #[tokio::test]
    async fn tool_steps_count_batches_and_isolate_sessions()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let mut config = SandboxConfig::default();
        config.quotas.max_steps_per_session = 1;
        let tracker = Arc::new(ResourceTracker::new(&config));
        let hook = SandboxHook::new(
            ShellFilter::from_config(&config),
            tracker.clone(),
            Arc::new(AuditLogger::new(&config, tmp.path())),
        );
        let calls = [read_call("first"), read_call("second")];
        let batch = crate::Message::assistant_with_tools("", calls.to_vec());
        let context = ToolContext::default();
        hook.on_llm_end("a", &crate::Message::new(crate::Role::Assistant, "done"));
        for session in ["a", "b"] {
            hook.on_llm_end(session, &batch);
            for call in &calls {
                hook.before_tool_call(session, call, &context).await?;
                hook.on_tool_finish(session, call, ToolOutcome::Success("done"));
            }
        }
        hook.on_llm_end("a", &batch);
        assert!(
            matches!(hook.before_tool_call("a", &calls[0], &context).await,
            Err(AgentError::ToolRejected { reason, .. }) if reason.contains("tool-calling steps"))
        );
        tracker.finish_session("a");
        hook.on_llm_end("a", &batch);
        hook.before_tool_call("a", &calls[0], &context).await?;
        hook.on_tool_finish("a", &calls[0], ToolOutcome::Success("done"));
        Ok(())
    }

    /// Limit concurrent shells to one so a leaked slot blocks the next command.
    /// The operation budget can be smaller than a single model response.
    fn limited_hook(tmp: &tempfile::TempDir, max_operations: usize) -> SandboxHook {
        let mut config = SandboxConfig::default();
        config.quotas.max_concurrent_shells = 1;
        config.quotas.max_total_operations = max_operations;
        SandboxHook::new(
            ShellFilter::from_config(&config),
            Arc::new(ResourceTracker::new(&config)),
            Arc::new(AuditLogger::new(&config, tmp.path())),
        )
    }

    /// An auto-approved call that exercises quota checks without starting a process.
    fn shell_tool_call(id: &str) -> ToolCall {
        ToolCall {
            index: 0,
            id: id.into(),
            kind: ToolCallKind::Function,
            function: ToolCallFunction {
                name: "shell".into(),
                arguments: r#"{"command": "echo hi"}"#.into(),
            },
        }
    }

    /// A non-shell call with a distinctive payload for privacy assertions.
    fn read_call(id: &str) -> ToolCall {
        let mut call = shell_tool_call(id);
        call.function.name = "read".into();
        call.function.arguments = r#"{"path":"private-argument"}"#.into();
        call
    }

    /// Run callbacks only need a fresh, empty memory handle.
    fn make_memory() -> SharedMemory {
        SharedMemory::default()
    }

    /// Mirror engine preflight, where every approval precedes the first result.
    #[tokio::test]
    async fn mixed_batch_reserves_total_quota_and_refunds_rejections()
    -> Result<(), Box<dyn std::error::Error>> {
        let workspace = tempfile::tempdir()?;
        let hook = limited_hook(&workspace, 2);
        let read = read_call("read");
        let shell = shell_tool_call("shell");
        let extra = read_call("extra");

        hook.before_tool_call("s", &read, &ToolContext::default())
            .await?;
        hook.before_tool_call("s", &shell, &ToolContext::default())
            .await?;
        assert!(matches!(
            hook.before_tool_call("s", &extra, &ToolContext::default()).await,
            Err(AgentError::ToolRejected { reason, .. }) if reason.contains("total operations")
        ));
        // A later hook rejects the read, so its replacement can use the last slot.
        hook.on_tool_finish("s", &read, ToolOutcome::Rejected("policy"));
        hook.before_tool_call("s", &extra, &ToolContext::default())
            .await?;
        hook.on_tool_finish("s", &shell, ToolOutcome::Failed("failed"));
        hook.on_tool_finish("s", &extra, ToolOutcome::Success("ok"));
        assert!(
            hook.before_tool_call("s", &read, &ToolContext::default())
                .await
                .is_err()
        );
        Ok(())
    }

    /// Each terminal callback frees the concurrent shell slot immediately.
    /// Only an approved attempt spends one of the three session operations.
    #[tokio::test]
    async fn shell_terminals_release_concurrency_without_refunding_attempts()
    -> Result<(), Box<dyn std::error::Error>> {
        let workspace = tempfile::tempdir()?;
        let hook = limited_hook(&workspace, 3);
        let first = shell_tool_call("first");
        let second = shell_tool_call("second");
        let third = shell_tool_call("third");

        hook.before_tool_call("s", &first, &ToolContext::default())
            .await?;
        // A concurrent denial must not consume the second operation.
        assert!(matches!(
            hook.before_tool_call("s", &second, &ToolContext::default()).await,
            Err(AgentError::ToolRejected { reason, .. }) if reason.contains("concurrent shells")
        ));
        hook.on_tool_finish("s", &first, ToolOutcome::Success("ok"));
        hook.before_tool_call("s", &second, &ToolContext::default())
            .await?;
        hook.on_tool_finish("s", &second, ToolOutcome::Failed("failed"));
        hook.before_tool_call("s", &third, &ToolContext::default())
            .await?;
        hook.on_tool_finish("s", &third, ToolOutcome::Success("ok"));
        assert!(matches!(
            hook.before_tool_call("s", &read_call("fourth"), &ToolContext::default()).await,
            Err(AgentError::ToolRejected { reason, .. }) if reason.contains("total operations")
        ));
        Ok(())
    }

    /// Run boundaries release unpaired calls while retaining successful and failed attempts.
    #[tokio::test]
    async fn session_budget_survives_runs_until_explicit_finish()
    -> Result<(), Box<dyn std::error::Error>> {
        let workspace = tempfile::tempdir()?;
        let hook = limited_hook(&workspace, 2);
        let memory = make_memory();
        let read = read_call("read");
        let shell = shell_tool_call("shell");

        hook.before_tool_call("s", &read, &ToolContext::default())
            .await?;
        hook.on_tool_finish("s", &read, ToolOutcome::Failed("failed"));
        hook.before_tool_call("s", &shell, &ToolContext::default())
            .await?;
        // Cancellation leaves the shell without a terminal callback.
        hook.on_run_finish(
            "s",
            &RunOutcome::Cancelled,
            &memory,
            &mut crate::HookContext::default(),
        )
        .await;
        hook.on_run_start("s", "retry", &memory, &mut crate::HookContext::default())
            .await;
        hook.before_tool_call("s", &shell, &ToolContext::default())
            .await?;
        hook.on_tool_finish("s", &shell, ToolOutcome::Success("ok"));
        hook.on_run_finish(
            "s",
            &RunOutcome::Success {
                answer: "done".into(),
            },
            &memory,
            &mut crate::HookContext::default(),
        )
        .await;
        hook.on_run_start("s", "again", &memory, &mut crate::HookContext::default())
            .await;
        assert!(
            hook.before_tool_call("s", &read, &ToolContext::default())
                .await
                .is_err()
        );
        hook.before_tool_call("other", &read, &ToolContext::default())
            .await?;
        hook.on_tool_finish("other", &read, ToolOutcome::Success("ok"));
        hook.resource_tracker.finish_session("s");
        hook.before_tool_call("s", &read, &ToolContext::default())
            .await?;
        Ok(())
    }

    /// Simulate an abandoned run alongside a live session reusing the same call ID.
    #[tokio::test]
    async fn run_cleanup_only_refunds_its_own_session() -> Result<(), Box<dyn std::error::Error>> {
        let workspace = tempfile::tempdir()?;
        let hook = limited_hook(&workspace, 1);
        let call = shell_tool_call("shared");
        hook.before_tool_call("live", &call, &ToolContext::default())
            .await?;
        hook.before_tool_call("abandoned", &call, &ToolContext::default())
            .await?;
        hook.on_run_start(
            "abandoned",
            "retry",
            &make_memory(),
            &mut crate::HookContext::default(),
        )
        .await;
        hook.before_tool_call("abandoned", &call, &ToolContext::default())
            .await?;
        assert!(
            hook.before_tool_call("live", &shell_tool_call("extra"), &ToolContext::default())
                .await
                .is_err()
        );
        Ok(())
    }

    /// Both the UI ring and JSONL file must exclude raw content on every terminal path.
    #[tokio::test]
    async fn audit_stores_decisions_without_tool_payloads() -> Result<(), Box<dyn std::error::Error>>
    {
        let workspace = tempfile::tempdir()?;
        let hook = limited_hook(&workspace, 10);
        let read = read_call("read");
        let mut shell = shell_tool_call("shell");
        shell.function.arguments = r#"{"command":"echo private-command"}"#.into();

        hook.before_tool_call("s", &shell, &ToolContext::default())
            .await?;
        hook.on_tool_finish("s", &shell, ToolOutcome::Success("private-shell-output"));
        hook.before_tool_call("s", &read, &ToolContext::default())
            .await?;
        hook.on_tool_finish("s", &read, ToolOutcome::Success("private-output"));
        hook.before_tool_call("s", &read, &ToolContext::default())
            .await?;
        hook.on_tool_finish("s", &read, ToolOutcome::Failed("private-error"));
        hook.before_tool_call("s", &read, &ToolContext::default())
            .await?;
        hook.on_tool_finish("s", &read, ToolOutcome::Rejected("private-rejection"));
        hook.before_tool_call("s", &read, &ToolContext::default())
            .await?;
        hook.on_tool_finish("s", &read, ToolOutcome::Aborted("private-abort"));
        shell.function.arguments = r#"{"command":"sudo private-blocked"}"#.into();
        assert!(
            hook.before_tool_call("s", &shell, &ToolContext::default())
                .await
                .is_err()
        );

        let recent = hook.audit_logger.recent(20);
        let log_path = workspace
            .path()
            .join(SandboxConfig::default().audit.log_file);
        let persisted = std::fs::read_to_string(log_path)?;
        assert_eq!(persisted.lines().count(), recent.len());
        for verdict in [
            "auto_approved",
            "allowed",
            "tool_failed",
            "hook_rejected",
            "tool_aborted",
            "blocked",
        ] {
            assert!(recent.iter().any(|entry| entry.verdict == verdict));
        }
        assert!(!serde_json::to_string(&recent)?.contains("private-"));
        assert!(!persisted.contains("private-"));
        Ok(())
    }

    /// One operation and one shell slot are available. An abort must release
    /// both immediately, while a started failure consumes the operation.
    #[tokio::test]
    async fn aborted_shell_refunds_quota_before_run_finish()
    -> Result<(), Box<dyn std::error::Error>> {
        let workspace = tempfile::tempdir()?;
        let hook = limited_hook(&workspace, 1);
        let shell = shell_tool_call("first");
        hook.before_tool_call("s", &shell, &ToolContext::default())
            .await?;
        hook.on_tool_finish("s", &shell, ToolOutcome::Aborted("cancelled"));
        assert!(
            matches!(hook.audit_logger.recent(1).as_slice(), [entry] if entry.outcome == "aborted")
        );
        let retry = shell_tool_call("retry");
        hook.before_tool_call("s", &retry, &ToolContext::default())
            .await?;
        hook.on_tool_finish("s", &retry, ToolOutcome::Failed("execution error"));
        assert!(
            hook.before_tool_call("s", &read_call("extra"), &ToolContext::default())
                .await
                .is_err()
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_rejection_by_later_hook_releases_slot() {
        let tmp = tempfile::tempdir().unwrap();
        let hook = limited_hook(&tmp, 1);

        // The shell passes the sandbox checks (echo is auto-approved)
        // and reserves the only slot.
        hook.before_tool_call("s", &shell_tool_call("call_1"), &ToolContext::default())
            .await
            .unwrap();

        // A later hook rejects the call — the engine notifies us via
        // on_tool_finish with Rejected.  Without the slot release, every subsequent
        // shell call in this session would fail with "too many
        // concurrent shells" forever (the pre-fix bug).
        hook.on_tool_finish(
            "s",
            &shell_tool_call("call_1"),
            ToolOutcome::Rejected("blocked by policy hook"),
        );

        // The slot is free again.
        hook.before_tool_call("s", &shell_tool_call("call_2"), &ToolContext::default())
            .await
            .unwrap();
        // Run finish releases the second uncommitted slot.
        hook.on_run_finish(
            "s",
            &RunOutcome::Success {
                answer: "done".into(),
            },
            &make_memory(),
            &mut crate::HookContext::default(),
        )
        .await;
        hook.before_tool_call("s", &shell_tool_call("call_3"), &ToolContext::default())
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn test_own_denial_releases_slot() {
        let tmp = tempfile::tempdir().unwrap();
        let hook = limited_hook(&tmp, 1);

        // `curl` requires approval; without an agent channel the prompt
        // fails → denial path → the reserved slot must be released.
        let tc = ToolCall {
            index: 0,
            id: "call_1".into(),
            kind: ToolCallKind::Function,
            function: ToolCallFunction {
                name: "shell".into(),
                arguments: r#"{"command": "curl example.com"}"#.into(),
            },
        };
        assert!(
            hook.before_tool_call("s", &tc, &ToolContext::default())
                .await
                .is_err()
        );

        // Slot free again — a fresh auto-approved shell passes.
        hook.before_tool_call("s", &shell_tool_call("call_2"), &ToolContext::default())
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn test_run_finish_drains_stale_slots() {
        let tmp = tempfile::tempdir().unwrap();
        let hook = limited_hook(&tmp, 1);

        // Simulate the panic path: the slot is parked but no terminal
        // callback ever fires.
        hook.before_tool_call("s", &shell_tool_call("call_1"), &ToolContext::default())
            .await
            .unwrap();

        // Run finish is the backstop.
        hook.on_run_finish(
            "s",
            &RunOutcome::Error {
                error: "boom".into(),
            },
            &make_memory(),
            &mut crate::HookContext::default(),
        )
        .await;

        // The abandoned approval did not consume the operation budget.
        hook.before_tool_call("s", &shell_tool_call("call_2"), &ToolContext::default())
            .await
            .unwrap();
    }
}
