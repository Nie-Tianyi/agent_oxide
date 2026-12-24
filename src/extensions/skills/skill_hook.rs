//! SkillHook — injects active skills as System messages before each LLM call.
//!
//! [`SkillTool`](crate::skills::SkillTool) writes activated skills into the
//! shared [`ActiveSkills`] state. This hook proposes only changed revisions
//! in deterministic name order. Each saved block carries the skill name
//! and original instructions so recovery does not reread changed files.

use crate::engine::AgentHook;
#[cfg(test)]
use crate::memory::SharedMemory;
#[cfg(test)]
use crate::provider::{Message, Role};

use super::ActiveSkills;

/// Prefix of injected skill System messages — the marker this hook uses to
/// find and drain its own injections (symmetrical with
/// [`COMPACT_SUMMARY_MARKER`](crate::compact::COMPACT_SUMMARY_MARKER)).
pub const SKILL_MARKER: &str = "[SKILL]";

/// Inject the currently active skills as System messages on every LLM call.
///
/// Create one alongside the [`SkillTool`](crate::skills::SkillTool) and pass
/// the same [`ActiveSkills`] `Arc` to both.
///
/// # Volatility order
///
/// Skills change rarely, so this hook should run **early** in the hook
/// chain (before the more volatile injectors like plan-mode or todo-list
/// hooks) — the ordering inside the System tail follows registration order.
#[derive(Debug)]
pub struct SkillHook {
    /// Mutable view used by this agent's skill tool.
    active: ActiveSkills,
    /// None selects explicit application-wide sharing. Otherwise bind the
    /// view to one session at a time, restoring committed blocks on handoff.
    owner: Option<std::sync::Mutex<Option<crate::events::SessionId>>>,
}

impl SkillHook {
    /// Decode a saved block independently of the current skill registry.
    /// JSON quoting keeps names with embedded whitespace unambiguous.
    pub fn saved_skill(message: &crate::Message) -> Option<(String, &str)> {
        if message.role != crate::Role::System {
            return None;
        }
        let (key, content) = message
            .content
            .as_text()?
            .strip_prefix(SKILL_MARKER)?
            .split_once("\n\n")?;
        Some((serde_json::from_str(key).ok()?, content))
    }

    /// Bind one tool and hook pair to a single agent. A preloaded map seeds
    /// the first fresh session. Saved blocks take precedence on recovery.
    pub fn new(active: ActiveSkills) -> Self {
        Self {
            active,
            owner: Some(Default::default()),
        }
    }

    /// Use the supplied map across sessions, ignoring saved skill selections.
    pub fn global(active: ActiveSkills) -> Self {
        Self {
            active,
            owner: None,
        }
    }

    /// Rebind only on entry. Clearing the active set within the same session
    /// must remove saved blocks instead of resurrecting them on the next call.
    fn bind(&self, memory: &crate::Memory) -> Result<(), crate::AgentError> {
        let Some(owner) = &self.owner else {
            return Ok(());
        };
        let mut current = owner
            .lock()
            .map_err(|_| crate::AgentError::Memory("skill binding poisoned".into()))?;
        if current.as_ref() == Some(memory.context_id()) {
            return Ok(());
        }
        let saved: std::collections::HashMap<_, _> = memory
            .messages()
            .iter()
            .filter_map(Self::saved_skill)
            .map(|(name, body)| (name, body.to_owned()))
            .collect();
        if current.is_some() || !saved.is_empty() {
            *self
                .active
                .write()
                .map_err(|_| crate::AgentError::Memory("active skills poisoned".into()))? = saved;
        }
        *current = Some(memory.context_id().clone());
        Ok(())
    }
}

#[crate::async_trait]
impl AgentHook for SkillHook {
    async fn before_llm_call(
        &self,
        _session_id: &str,
        mem: &crate::Memory,
        _ctx: &mut crate::HookContext<'_>,
    ) -> Result<Option<crate::memory::ContextPatch>, crate::AgentError> {
        self.bind(mem)?;
        let skills = self
            .active
            .read()
            .map_err(|_| crate::AgentError::Memory("active skills poisoned".into()))?;
        let mut names: Vec<_> = skills.keys().collect();
        names.sort();
        let contents = names
            .into_iter()
            .map(|name| {
                format!(
                    "{SKILL_MARKER} {}\n\n{}",
                    serde_json::Value::String(name.clone()),
                    skills[name]
                )
            })
            .collect();
        Ok(mem.system_patch("skills", SKILL_MARKER, contents)?)
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::{Arc, RwLock};

    use super::*;
    use crate::memory::Memory;

    fn active_with(skills: &[(&str, &str)]) -> ActiveSkills {
        let map: HashMap<String, String> = skills
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        Arc::new(RwLock::new(map))
    }

    fn memory_with(static_prompt: &str, user_msg: &str) -> SharedMemory {
        let mut mem = Memory::new();
        mem.push(Message::new(Role::System, static_prompt));
        mem.push(Message::new(Role::User, user_msg));
        mem.into()
    }

    /// Invoke the hook exactly like the engine does and return the messages.
    async fn inject(hook: &SkillHook, memory: &SharedMemory) -> Vec<Message> {
        crate::memory::test_edit(hook, memory).await;
        memory.read().unwrap().messages().to_vec()
    }

    #[tokio::test]
    async fn injects_after_static_system_prompt_before_user() {
        let hook = SkillHook::new(active_with(&[("code-review", "Review carefully.")]));
        let memory = memory_with("You are a helpful agent.", "Hello!");

        let messages = inject(&hook, &memory).await;
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0].role, Role::System);
        assert_eq!(messages[0].content, "You are a helpful agent.");
        assert!(messages[1].content.starts_with(SKILL_MARKER));
        assert!(
            messages[1]
                .content
                .text_preview()
                .contains("Review carefully.")
        );
        assert_eq!(messages[2].role, Role::User);
        assert_eq!(messages[2].content, "Hello!");
    }

    #[tokio::test]
    async fn injects_multiple_skills_sorted_by_name() {
        let hook = SkillHook::new(active_with(&[("zebra", "Striped."), ("alpha", "First.")]));
        let memory = memory_with("Static prompt.", "User.");

        let messages = inject(&hook, &memory).await;
        let injected: Vec<&str> = messages
            .iter()
            .filter(|m| m.content.starts_with(SKILL_MARKER))
            .map(|m| SkillHook::saved_skill(m).unwrap().1)
            .collect();
        assert_eq!(injected, vec!["First.", "Striped."]);
    }

    /// Switch through a blank session and then simulate a cold reopen of A.
    #[tokio::test]
    async fn session_changes_restore_only_their_own_saved_skills()
    -> Result<(), Box<dyn std::error::Error>> {
        let active = active_with(&[("first", "only A")]);
        let hook = SkillHook::new(active.clone());
        let a = memory_with("A", "one");
        let b = memory_with("B", "two");
        let original = inject(&hook, &a).await;
        assert_eq!(inject(&hook, &b).await.len(), 2);
        assert!(active.read().map_err(|_| "skills poisoned")?.is_empty());
        assert_eq!(inject(&hook, &a).await, original);
        let fresh = active_with(&[]);
        let reopened = SkillHook::new(fresh.clone());
        assert_eq!(inject(&reopened, &a).await, original);
        fresh.write().map_err(|_| "skills poisoned")?.clear();
        assert_eq!(inject(&reopened, &a).await.len(), 2);
        Ok(())
    }

    #[tokio::test]
    async fn repeated_injection_is_idempotent() {
        let hook = SkillHook::new(active_with(&[("code-review", "Review carefully.")]));
        let memory = memory_with("Static prompt.", "User.");

        inject(&hook, &memory).await;
        let messages = inject(&hook, &memory).await;

        let injected_count = messages
            .iter()
            .filter(|m| m.content.starts_with(SKILL_MARKER))
            .count();
        assert_eq!(injected_count, 1);
    }

    #[tokio::test]
    async fn empty_active_set_drains_stale_injections() {
        let hook = SkillHook::new(active_with(&[]));
        let memory = memory_with("Static prompt.", "User.");
        // Simulate an injection from an earlier session.
        memory.write().unwrap().push(Message::new(
            Role::System,
            format!("{SKILL_MARKER}\n\nOld skill content."),
        ));

        let messages = inject(&hook, &memory).await;
        assert_eq!(messages.len(), 2); // static + user; stale [SKILL] drained
        assert!(!messages.iter().any(|m| m.content.starts_with(SKILL_MARKER)));
    }

    #[tokio::test]
    async fn no_skills_does_not_modify_memory() {
        let hook = SkillHook::new(active_with(&[]));
        let memory = memory_with("Static prompt.", "User.");

        let messages = inject(&hook, &memory).await;
        assert_eq!(messages.len(), 2);
    }
}
