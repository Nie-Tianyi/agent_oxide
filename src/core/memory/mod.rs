//! # Memory — conversation memory management
//!
//! In-memory conversation buffer types. Disk persistence lives in the
//! [`crate::persistence`] module; shared utilities live in [`crate::util`].

mod buffer;
mod hints;
mod manager;
mod patch;
mod shared;
pub use hints::PendingHints;
pub use manager::MemoryEditor;
pub(in crate::core) use manager::MemoryManager;
pub(crate) use patch::validate_pairs;
pub use patch::{ContextError, ContextOperation, ContextPatch, MessageRef};
pub use shared::SharedMemory;

pub use buffer::Memory;

/// Apply a hook to a detached test handle with the engine's validation semantics.
#[cfg(test)]
pub(crate) async fn test_edit(hook: &impl crate::AgentHook, mem: &SharedMemory) {
    let snapshot = mem.read().unwrap();
    if let Some(patch) = hook.before_llm_call("test", &snapshot).await.unwrap() {
        *mem.write().unwrap() = snapshot.patched(&patch).unwrap();
    }
}
