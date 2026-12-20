//! Resolved run configuration for a [`SubagentTool`](crate::subagent::SubagentTool).

/// Resolved runtime settings for a subagent invocation.
///
/// Internal type — constructed from a
/// [`SubagentDef`](crate::subagent::SubagentDef) via
/// `SubagentDef::into_config`.  All fields have sensible defaults.
#[derive(Clone, Debug)]
pub(crate) struct SubagentConfig {
    /// LLM model name for the subagent (e.g. `"deepseek-v4-flash"`).
    pub model: String,

    /// System prompt injected into the subagent's fresh memory.
    pub system_prompt: String,

    /// Maximum ReAct loop iterations before the subagent is terminated.
    pub max_steps: usize,

    /// Maximum retries for transient LLM provider failures.
    pub max_retries: usize,

    /// Whether to enable SSE streaming for the subagent's LLM calls.
    pub streaming: bool,

    /// Hard wall-clock timeout in seconds for the entire subagent run.
    /// When elapsed, the subagent task is aborted and a timeout message
    /// is returned as the tool result.
    ///
    /// `None` means no configured timeout — the tool's built-in 300 s
    /// safety fallback applies. (`Some(0)` is the definition-file spelling
    /// for `None`; [`SubagentDef`](crate::subagent::SubagentDef) maps it.)
    pub timeout_secs: Option<u64>,

    /// If `Some(n)`, copy the last `n` non-System messages from the
    /// parent's conversation memory into the subagent's fresh memory
    /// as inherited context.  Useful for maintaining continuity across
    /// delegation calls.  `None` means no context is inherited.
    pub inherit_context_messages: Option<usize>,
}

impl Default for SubagentConfig {
    fn default() -> Self {
        Self {
            model: String::new(),         // must be set explicitly
            system_prompt: String::new(), // supplied by the subagent definition
            max_steps: 25,
            max_retries: 2,
            streaming: true,
            timeout_secs: Some(120),
            inherit_context_messages: None,
        }
    }
}
