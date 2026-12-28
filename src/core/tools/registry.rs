//! [`ToolRegistry`] — a thread-safe, name-indexed collection of [`Tool`]s.
//!
//! Tools are stored as `RegisteredTool` keyed by [`Tool::name()`]. The registry
//! can convert all tools to [`ToolDef`]s for API requests
//! and dispatch execution by name.

use super::{IntoRegisteredTool, RegisteredTool};
use std::collections::HashMap;

use crate::provider::ToolDef;

use super::ToolError;
use super::tool::Tool;

/// Registry of named tools. Thread-safe via `RegisteredTool`.
#[derive(Clone, Default)]
pub struct ToolRegistry {
    /// Replacing a name leaves previously cloned registries unchanged.
    tools: HashMap<String, RegisteredTool>,
}

impl ToolRegistry {
    /// Create an empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a tool, keyed by [`Tool::name()`].
    /// Replaces any existing tool with the same name.
    /// Metadata alone cannot be executed.
    /// ```compile_fail
    /// use agent_oxide::{ToolRegistry, Tool};
    /// use std::sync::Arc;
    /// fn register_metadata(registry: &mut ToolRegistry, tool: impl Tool + 'static) {
    ///     registry.register(Arc::new(tool));
    /// }
    /// ```
    pub fn register<Mode, T: IntoRegisteredTool<Mode>>(&mut self, tool: T) {
        let tool = tool.into_registered_tool();
        let name = tool.name().to_owned();
        tracing::debug!(name = %name, "Tool registered");
        self.tools.insert(name, tool);
    }

    /// Look up a tool by name.
    pub fn get(&self, name: &str) -> Option<&RegisteredTool> {
        self.tools.get(name)
    }

    /// Check whether a tool with the given name is registered.
    pub fn has(&self, name: &str) -> bool {
        self.tools.contains_key(name)
    }

    /// Number of registered tools.
    pub fn len(&self) -> usize {
        self.tools.len()
    }

    /// Whether the registry is empty.
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// Iterate over all registered tools as `(name, tool)` pairs.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &RegisteredTool)> {
        self.tools.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Convert all registered tools to [`ToolDef`]s for API requests.
    pub fn to_tool_defs(&self) -> Vec<ToolDef> {
        self.tools.values().map(|t| t.to_def()).collect()
    }

    /// Run a named tool directly without agent hooks, filtering or recording.
    /// Returns None for unknown names. Dropping the future stops polling but
    /// cannot interrupt synchronous work that has already started.
    pub async fn execute(
        &self,
        name: &str,
        args: &str,
        ctx: &crate::ToolContext,
    ) -> Option<Result<String, ToolError>> {
        Some(self.get(name)?.execute(args, ctx).await)
    }
}

/// Convert any `&dyn Tool` to a [`ToolDef`].
pub fn tool_to_def(tool: &dyn Tool) -> ToolDef {
    tool.to_def()
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use std::sync::Arc;

    /// Minimal mock tool for testing the registry.
    struct MockTool {
        name: &'static str,
    }

    impl Tool for MockTool {
        fn name(&self) -> &str {
            self.name
        }

        fn description(&self) -> &str {
            "mock tool for testing"
        }

        fn parameter_schema(&self) -> Value {
            serde_json::json!({"type": "object", "properties": {}})
        }
    }
    impl crate::BlockingTool for MockTool {
        fn execute(&self, _args: &str, _ctx: &crate::ToolContext) -> Result<String, ToolError> {
            Ok("mock result".into())
        }
    }

    /// Explicit markers disambiguate a tool with both implementations.
    /// A single-thread runtime makes the executor thread identity deterministic.
    #[tokio::test(flavor = "current_thread")]
    async fn explicit_modes_select_the_correct_thread() {
        /// Hold the executor thread ID for comparison inside the tool.
        struct Probe(std::thread::ThreadId);

        impl Tool for Probe {
            fn name(&self) -> &str {
                "probe"
            }
            fn description(&self) -> &str {
                "Check scheduling"
            }
            fn parameter_schema(&self) -> Value {
                serde_json::json!({})
            }
        }
        impl crate::BlockingTool for Probe {
            fn execute(&self, args: &str, _: &crate::ToolContext) -> Result<String, ToolError> {
                assert_ne!(std::thread::current().id(), self.0);
                if args == "panic" {
                    panic!("blocking panic")
                }
                Ok("blocking".into())
            }
        }
        #[crate::async_trait]
        impl crate::AsyncTool for Probe {
            async fn execute(
                &self,
                _: &str,
                ctx: &crate::ToolContext,
            ) -> Result<String, ToolError> {
                tokio::task::yield_now().await;
                assert_eq!(std::thread::current().id(), self.0);
                ctx.progress("ready");
                Ok("async".into())
            }
        }
        let probe = Arc::new(Probe(std::thread::current().id()));
        let mut registry = ToolRegistry::new();
        let ctx = crate::ToolContext::default();
        registry.register::<crate::Blocking, _>(probe.clone());
        assert_eq!(
            registry.execute("probe", "{}", &ctx).await,
            Some(Ok("blocking".into()))
        );
        assert!(matches!(registry.execute("probe", "panic", &ctx).await,
            Some(Err(ToolError::Observation(message))) if message.contains("blocking panic")));
        registry.register::<crate::Async, _>(probe);
        assert_eq!(
            registry.execute("probe", "{}", &ctx).await,
            Some(Ok("async".into()))
        );
    }

    /// Async macro expansion parses arguments before calling the typed method.
    #[tokio::test]
    async fn async_macro_validates_arguments_and_returns_output() {
        /// Echo a JSON string after yielding to the executor.
        #[crate::tool(name = "echo", description = "Echo a string", args = String, mode = "async")]
        struct Echo;
        impl Echo {
            /// Report a preview before returning the decoded text.
            async fn execute(
                &self,
                text: String,
                ctx: &crate::ToolContext,
            ) -> Result<String, ToolError> {
                ctx.progress("started");
                tokio::task::yield_now().await;
                Ok(text)
            }
        }
        let mut registry = ToolRegistry::new();
        let tool: Arc<dyn crate::AsyncTool> = Arc::new(Echo);
        registry.register(tool);
        let ctx = crate::ToolContext::default();
        assert_eq!(
            registry.execute("echo", r#""ok""#, &ctx).await,
            Some(Ok("ok".into()))
        );
        assert!(matches!(
            registry.execute("echo", "{}", &ctx).await,
            Some(Err(ToolError::InvalidArgs(_)))
        ));
    }

    #[test]
    fn empty_constructors() {
        for (case, r) in [
            ("new", ToolRegistry::new()),
            ("default", ToolRegistry::default()),
        ] {
            assert!(r.is_empty(), "{case}");
            assert_eq!(r.len(), 0, "{case}");
        }
    }

    #[test]
    fn test_register_and_get() {
        let mut r = ToolRegistry::new();
        r.register(Arc::new(MockTool { name: "mock" }));
        assert!(r.has("mock"));
        assert!(r.get("mock").is_some());
        assert!(r.get("nonexistent").is_none());
    }

    #[test]
    fn test_register_replaces_existing() {
        let mut r = ToolRegistry::new();
        r.register(Arc::new(MockTool { name: "mock" }));
        let replacement = Arc::new(MockTool { name: "mock" });
        r.register(replacement.clone());
        assert_eq!(r.len(), 1);
        assert_eq!(Arc::strong_count(&replacement), 2);
    }

    #[test]
    fn test_len_tracks_registrations() {
        let mut r = ToolRegistry::new();
        r.register(Arc::new(MockTool { name: "a" }));
        r.register(Arc::new(MockTool { name: "b" }));
        assert_eq!(r.len(), 2);
    }

    #[test]
    fn test_execute_success() {
        let mut r = ToolRegistry::new();
        r.register(Arc::new(MockTool { name: "mock" }));
        let result =
            futures_executor::block_on(r.execute("mock", "{}", &crate::ToolContext::default()));
        assert_eq!(result, Some(Ok("mock result".into())));
    }

    #[test]
    fn test_execute_missing_tool() {
        let r = ToolRegistry::new();
        assert!(
            futures_executor::block_on(r.execute(
                "nonexistent",
                "{}",
                &crate::ToolContext::default()
            ))
            .is_none()
        );
    }

    #[test]
    fn test_to_tool_defs() {
        let mut r = ToolRegistry::new();
        r.register(Arc::new(MockTool { name: "a" }));
        r.register(Arc::new(MockTool { name: "b" }));
        let defs = r.to_tool_defs();
        assert_eq!(defs.len(), 2);
        let names: Vec<&str> = defs.iter().map(|d| d.function.name.as_str()).collect();
        assert!(names.contains(&"a"));
        assert!(names.contains(&"b"));
    }

    #[test]
    fn test_tool_to_def_free_function() {
        let tool = MockTool { name: "mock" };
        let def = tool_to_def(&tool as &dyn Tool);
        assert_eq!(def.function.name, "mock");
    }

    #[test]
    fn test_iter_yields_all() {
        let mut r = ToolRegistry::new();
        r.register(Arc::new(MockTool { name: "a" }));
        r.register(Arc::new(MockTool { name: "b" }));
        let names: Vec<&str> = r.iter().map(|(n, _)| n).collect();
        assert_eq!(names.len(), 2);
        assert!(names.contains(&"a"));
        assert!(names.contains(&"b"));
    }

    #[test]
    fn clone_shares_tools_but_not_membership() {
        let mut parent = ToolRegistry::new();
        let shared = Arc::new(MockTool { name: "shared" });
        parent.register(shared.clone());
        let mut child = parent.clone();
        assert_eq!(Arc::strong_count(&shared), 3);
        child.register(Arc::new(MockTool { name: "only-child" }));
        assert!(!parent.has("only-child"));
    }
}
