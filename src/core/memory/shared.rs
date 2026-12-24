//! Share one live context. Only the memory manager writes it, always synchronously.
use super::Memory;
use std::sync::{
    Arc, OnceLock, RwLock, RwLockWriteGuard,
    atomic::{AtomicBool, Ordering},
};

/// Single live context shared by the agent and attached session readers.
type LiveMemory = Arc<RwLock<Memory>>;

/// Read-only handle. Clones follow the same live conversation.
/// Only one engine may ever claim a handle, including via cloned builders.
#[derive(Clone, Debug, Default)]
pub struct SharedMemory {
    /// The agent owns this slot for its entire lifetime.
    inner: LiveMemory,
    /// A replacement session follows the original agent slot on every later switch.
    attached: Arc<OnceLock<LiveMemory>>,
    /// Prevent attaching a clone to another engine as writable initial state.
    claimed: Arc<AtomicBool>,
}
impl From<Memory> for SharedMemory {
    fn from(memory: Memory) -> Self {
        Self {
            inner: Arc::new(RwLock::new(memory)),
            claimed: Arc::default(),
            attached: Arc::default(),
        }
    }
}
impl SharedMemory {
    /// Inspect the live context under a short read lock without copying messages.
    /// Return owned data. Do not block or re-enter this handle from the closure.
    /// A poisoned writer returns an error. Panics from the closure propagate.
    ///
    /// ```
    /// # fn main() -> Result<(), agent_oxide::memory::ContextError> {
    /// let reader = agent_oxide::SharedMemory::default();
    /// let count = reader.with_read(|memory| memory.len())?;
    /// assert_eq!(count, 0);
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_read<T>(
        &self,
        inspect: impl FnOnce(&Memory) -> T,
    ) -> Result<T, super::ContextError> {
        let current = self
            .attached
            .get()
            .unwrap_or(&self.inner)
            .read()
            .map_err(|_| super::ContextError::Invalid("poisoned context"))?;
        Ok(inspect(&current))
    }

    /// Copy the entire conversation for use across awaits. Changes to the returned
    /// value are local. Reports a poisoned writer. Use [Self::with_read] for queries.
    pub fn read(&self) -> Result<Memory, super::ContextError> {
        self.with_read(Memory::clone)
    }

    /// Connect an incoming session's prebuilt readers directly to the agent's
    /// permanent slot. The caller holds that slot for writing during handoff.
    pub(super) fn follow(&self, agent: &Self) -> Result<(), super::ContextError> {
        self.attached
            .set(agent.inner.clone())
            .map_err(|_| super::ContextError::Invalid("session already attached"))
    }

    /// Reserve the sole writer during construction.
    pub(crate) fn claim(&self) -> Result<(), super::ContextError> {
        self.claimed
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| ())
            .map_err(|_| super::ContextError::Invalid("context already owned"))
    }
    /// Replace the current context after validation and confirmation.
    pub(super) fn publish(&self, candidate: Memory) -> Result<(), super::ContextError> {
        *self.acquire()? = candidate;
        Ok(())
    }
    /// Replace a session under the same lock that protects reader handoff.
    /// A failed binding leaves both contexts intact.
    pub(super) fn replace_session(
        &self,
        next: &mut Memory,
        bind: impl FnOnce() -> Result<(), super::ContextError>,
    ) -> Result<(), super::ContextError> {
        let mut current = self.acquire()?;
        bind()?;
        *current = std::mem::take(next);
        Ok(())
    }

    /// Acquire the engine's internal publication guard. Never await while held.
    #[cfg(test)]
    pub(crate) fn write(&self) -> Result<RwLockWriteGuard<'_, Memory>, super::ContextError> {
        self.acquire()
    }

    /// Borrow the publication slot exclusively until this synchronous update ends.
    pub(super) fn acquire(&self) -> Result<RwLockWriteGuard<'_, Memory>, super::ContextError> {
        self.inner
            .write()
            .map_err(|_| super::ContextError::Invalid("poisoned context"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Message, Role, memory::ContextError};

    /// The message allocation survives a move into live memory. A full read must
    /// give the caller independent storage, even before the next engine write.
    #[test]
    fn short_reads_borrow_messages_and_owned_reads_isolate_edits() -> Result<(), ContextError> {
        let message = Message::new(Role::User, "original");
        let original = message.content.as_text().map(str::as_ptr);
        let shared = SharedMemory::from(Memory::from(vec![message]));
        let reader = shared.clone();
        assert_eq!(
            reader.with_read(|live| live.messages()[0].content.as_text().map(str::as_ptr))?,
            original
        );
        let mut detached: Memory = reader.read()?;
        assert_ne!(
            detached.messages()[0].content.as_text().map(str::as_ptr),
            original
        );
        detached.push(Message::new(Role::Assistant, "local"));
        assert_eq!(shared.with_read(Memory::len)?, 1);

        // The owned copy retains no guard and the live writer reuses the original body.
        shared
            .acquire()?
            .push(Message::new(Role::Assistant, "confirmed"));
        assert_eq!(detached.messages()[1].content, "local");
        reader.with_read(|live| {
            assert_eq!(
                live.messages()[0].content.as_text().map(str::as_ptr),
                original
            );
            assert_eq!(live.messages()[1].content, "confirmed");
        })?;
        Ok(())
    }
}
