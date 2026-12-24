//! # Context blocks — dynamic system-prompt injection
//!
//! Mirrors NVIDIA OO Agents' "context blocks" (`agent.context["notes"] =
//! Context(expr="self.render_notes()")`): named blocks of content that
//! appear in the agent's system prompt, re-evaluated before every LLM
//! call when dynamic.
//!
//! Implemented as a standard [`AgentHook`] that proposes `[CONTEXT:key]`
//! System messages via [`crate::Memory::system_patch`]. The marker identifies
//! which messages to update on subsequent calls.

use crate::engine::{AgentError, AgentHook};
#[cfg(test)]
use crate::memory::SharedMemory;
use serde::Serialize;

/// A named block of context injected into the system prompt.
///
/// `render()` is called on every LLM call for dynamic blocks; static
/// blocks hold fixed content. Returning `None` omits the block
/// (e.g. when a skill is not active).
pub struct ContextBlock {
    /// Marker name used in the prompt and in rendering errors.
    key: String,
    /// Lower priorities render first. Equal priorities preserve insertion order.
    priority: i32,
    /// Absence is intentional. A serialization failure must stop model dispatch.
    render: Box<dyn Fn() -> Result<Option<String>, String> + Send + Sync>,
}

impl ContextBlock {
    /// A fixed-content block.
    pub fn static_block(key: impl Into<String>, priority: i32, content: impl Into<String>) -> Self {
        let content = content.into();
        Self {
            key: key.into(),
            priority,
            render: Box::new(move || Ok(Some(content.clone()))),
        }
    }

    /// A block whose content is recomputed before every LLM call.
    pub fn dynamic_block(
        key: impl Into<String>,
        priority: i32,
        render: impl Fn() -> Option<String> + Send + Sync + 'static,
    ) -> Self {
        Self {
            key: key.into(),
            priority,
            render: Box::new(move || Ok(render())),
        }
    }

    /// Capture a JSON snapshot for a derived static field. Keep any failure
    /// until rendering because blueprint construction itself is infallible.
    pub fn static_json(key: &str, priority: i32, value: &impl Serialize) -> Self {
        let snapshot = serde_json::to_string(value).map_err(|error| error.to_string());
        Self {
            key: key.to_owned(),
            priority,
            render: Box::new(move || snapshot.clone().map(Some)),
        }
    }

    /// Serialize a captured field on each read. Shared values can recover
    /// from a transient failure without rebuilding the hook.
    pub fn dynamic_json(
        key: &str,
        priority: i32,
        value: impl Serialize + Send + Sync + 'static,
    ) -> Self {
        Self {
            key: key.to_owned(),
            priority,
            render: Box::new(move || {
                serde_json::to_string(&value)
                    .map(Some)
                    .map_err(|error| error.to_string())
            }),
        }
    }

    /// Return the stable field name without rendering its value.
    pub fn key(&self) -> &str {
        &self.key
    }

    /// Return the ordering weight assigned at construction.
    pub fn priority(&self) -> i32 {
        self.priority
    }

    /// Preview a block. Omit failed values with a warning that contains
    /// neither the value nor the serializer's potentially sensitive message.
    pub fn render(&self) -> Option<String> {
        self.try_render().unwrap_or_else(|_| {
            tracing::warn!(field = %self.key, "context preview omitted a field");
            None
        })
    }

    /// Render a field for model input. A failed serialization is distinct
    /// from a callback deliberately omitting its value.
    pub fn try_render(&self) -> Result<Option<String>, AgentError> {
        (self.render)().map_err(|reason| {
            AgentError::Memory(format!("serialize context field `{}`: {reason}", self.key))
        })
    }
}

/// An [`AgentHook`] that injects [`ContextBlock`]s into the system prompt.
///
/// Blocks are rendered in priority order (lower first) into
/// `[CONTEXT:key]`-prefixed System messages, placed at the tail of the
/// System block via `Memory::system_patch` (prompt-cache friendly).
pub struct ContextBlockHook {
    /// Kept in rendering order so all consumers see the same prompt.
    blocks: Vec<ContextBlock>,
}

impl ContextBlockHook {
    /// Start with no context fields.
    pub fn new() -> Self {
        Self { blocks: Vec::new() }
    }

    /// Insert a block and preserve registration order within its priority.
    pub fn add(&mut self, block: ContextBlock) {
        self.blocks.push(block);
        self.blocks.sort_by_key(|b| b.priority());
    }

    /// Add preformatted text to every prompt.
    pub fn add_static(
        &mut self,
        key: impl Into<String>,
        priority: i32,
        content: impl Into<String>,
    ) {
        self.add(ContextBlock::static_block(key, priority, content));
    }

    /// Add a callback whose `None` result intentionally omits the field.
    pub fn add_dynamic(
        &mut self,
        key: impl Into<String>,
        priority: i32,
        render: impl Fn() -> Option<String> + Send + Sync + 'static,
    ) {
        self.add(ContextBlock::dynamic_block(key, priority, render));
    }

    /// Count registered blocks including currently omitted ones.
    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    /// Return whether a render would have no callbacks to invoke.
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Preview visible blocks. Failed fields emit a warning and are omitted.
    /// Model-facing paths use checked rendering instead.
    pub fn render_all(&self) -> Vec<(String, String)> {
        self.blocks
            .iter()
            .filter_map(|block| {
                block
                    .render()
                    .map(|content| (block.key().to_owned(), content))
            })
            .collect()
    }

    /// Render a complete set of marked messages or fail before proposing a patch.
    fn messages(&self) -> Result<Vec<String>, AgentError> {
        let mut messages = Vec::with_capacity(self.len());
        for block in &self.blocks {
            if let Some(content) = block.try_render()? {
                messages.push(format!("[CONTEXT:{}]\n{content}", block.key()));
            }
        }
        Ok(messages)
    }

    /// Build the suffix for generated methods, including one leading newline
    /// per block. Return the field error before starting a provider request.
    pub fn try_render_prompt(&self) -> Result<String, AgentError> {
        let mut prompt = String::new();
        for message in self.messages()? {
            prompt.push('\n');
            prompt.push_str(&message);
        }
        Ok(prompt)
    }
}

impl Default for ContextBlockHook {
    fn default() -> Self {
        Self::new()
    }
}

#[crate::async_trait]
impl AgentHook for ContextBlockHook {
    async fn before_llm_call(
        &self,
        _session_id: &str,
        mem: &crate::Memory,
        _ctx: &mut crate::HookContext<'_>,
    ) -> Result<Option<crate::memory::ContextPatch>, crate::AgentError> {
        let contents = self.messages()?;
        Ok(mem.system_patch("agent_kit", "[CONTEXT:", contents)?)
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed field produces exactly one marked system message.
    #[tokio::test]
    async fn static_block_renders_once() -> Result<(), AgentError> {
        let mut hook = ContextBlockHook::new();
        hook.add_static("project", 10, "You are working on a Rust project.");
        let memory = SharedMemory::default();
        crate::memory::test_edit(&hook, &memory).await;
        let snapshot = memory.read()?;
        assert_eq!(snapshot.messages().len(), 1);
        assert!(
            snapshot.messages()[0]
                .content
                .starts_with("[CONTEXT:project]")
        );
        Ok(())
    }

    /// Re-rendering a shared counter replaces the old block without duplicating it.
    #[tokio::test]
    async fn dynamic_block_replaces_prior_content() -> Result<(), AgentError> {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let counter = Arc::new(AtomicUsize::new(1));
        let reader = Arc::clone(&counter);
        let mut hook = ContextBlockHook::new();
        hook.add_dynamic("count", 10, move || {
            Some(format!("count={}", reader.load(Ordering::Relaxed)))
        });
        let memory = SharedMemory::default();
        crate::memory::test_edit(&hook, &memory).await;
        counter.store(42, Ordering::Relaxed);
        crate::memory::test_edit(&hook, &memory).await;
        let snapshot = memory.read()?;
        assert_eq!(snapshot.messages().len(), 1);
        assert!(
            snapshot.messages()[0]
                .content
                .text_preview()
                .contains("count=42")
        );
        Ok(())
    }

    /// An intentionally omitted value is successful in both rendering paths.
    #[tokio::test]
    async fn optional_block_can_be_absent() -> Result<(), AgentError> {
        let mut hook = ContextBlockHook::new();
        hook.add_dynamic("maybe", 10, || None);
        let memory = SharedMemory::default();
        crate::memory::test_edit(&hook, &memory).await;
        assert!(memory.read()?.is_empty());
        assert!(hook.try_render_prompt()?.is_empty());
        Ok(())
    }

    /// A lower priority value sorts first even when registered last.
    #[tokio::test]
    async fn lower_priority_renders_first() -> Result<(), AgentError> {
        let mut hook = ContextBlockHook::new();
        hook.add_static("late", 100, "L");
        hook.add_static("early", 10, "E");
        let memory = SharedMemory::default();
        crate::memory::test_edit(&hook, &memory).await;
        let snapshot = memory.read()?;
        assert!(
            snapshot.messages()[0]
                .content
                .text_preview()
                .contains("early")
        );
        assert!(
            snapshot.messages()[1]
                .content
                .text_preview()
                .contains("late")
        );
        Ok(())
    }
}
