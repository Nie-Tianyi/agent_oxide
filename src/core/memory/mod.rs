//! # Memory — conversation memory management
//!
//! In-memory conversation buffer types. Disk persistence lives in the
//! [`crate::persistence`] module; shared utilities live in [`crate::util`].

mod buffer;
mod patch;
pub(in crate::core) use buffer::Publication;
pub(crate) use patch::validate_pairs;
pub use patch::{ContextError, ContextOperation, ContextPatch, MessageRef};

pub use buffer::{Memory, PendingHints, SharedMemory};

/// Apply a hook to a detached test handle with the engine's validation semantics.
#[cfg(test)]
pub(crate) async fn test_edit(hook: &impl crate::AgentHook, mem: &SharedMemory) {
    let snapshot = mem.read().unwrap();
    if let Some(patch) = hook.context_patch(&snapshot).await.unwrap() {
        *mem.write().unwrap() = snapshot.patched(&patch).unwrap();
    }
}
