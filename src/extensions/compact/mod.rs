//! Two independent hooks for reducing the model's context.
//!
//! - [`MicroCompactHook`] replaces old tool results with placeholders.
//! - [`MacroCompactHook`] summarizes older messages when the prompt exceeds
//!   its token budget.

mod macro_compact;
mod micro_compact;

pub use macro_compact::{
    COMPACT_SUMMARY_MARKER, CompactError, DEFAULT_COMPACT_CHAR_LIMIT, DEFAULT_COMPACT_TOKEN_LIMIT,
    DEFAULT_KEEP_LAST_N, MacroCompactHook,
};
pub use micro_compact::{
    COMPACTED_TOOL_OUTPUT_PLACEHOLDER, COMPACTED_TOOL_OUTPUT_PREFIX,
    DEFAULT_KEEP_RECENT_TOOL_OUTPUTS, MicroCompactHook, PlaceholderFormatter,
};
