//! # Generation — "generation methods"
//!
//! In the NVIDIA OO Agents paradigm, a method whose body is `...` (or empty)
//! is **implemented by the LLM at runtime**. The Rust equivalent:
//!
//! ```no_run
//! use agent_oxide::{Agent, DeepSeekClient, agent_impl};
//!
//! /// Summarize customer feedback.
//! #[derive(Clone, Agent)]
//! struct FeedbackAgent {
//!     #[agent(client)]
//!     client: DeepSeekClient,
//! }
//!
//! #[agent_impl]
//! impl FeedbackAgent {
//!     /// Identify the sentiment and main topic in one sentence.
//!     async fn analyze_feedback(&self, text: String) -> String {}
//! }
//! ```
//!
//! The `#[agent_impl]` macro replaces the empty body with a call to
//! [`run_generation`]. This module implements that runtime:
//!
//! - **Predict strategy** — a single non-streaming LLM call, no tools.
//!   Fast and cheap; best for classification, extraction, translation.
//! - **CodeAct strategy** — a full ReAct loop with tool access, driven by
//!   the existing `core::engine` machinery. Best for complex multi-step
//!   tasks.
//!
//! Structured prompts include a schema. Serde checks the returned value.
//! CodeAct runs one agent per task and uses tool-free requests for repairs.

use std::sync::Arc;

use crate::engine::{Agent, AgentError, EngineContext};
use crate::memory::{Memory, SharedMemory};
use crate::provider::{CompletionRequest, CompletionResponse, LLMClient, Message, Role};
use crate::tools::ToolRegistry;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;

/// How a generation method should execute.
#[derive(Clone, Debug)]
pub enum GenerationStrategy {
    /// Single LLM call, no tools. Best for classification/extraction.
    Predict {
        /// Max parse-and-retry attempts when structured output fails.
        max_retries: usize,
    },
    /// Full ReAct loop with tool access (default, mirrors NVIDIA CodeAct).
    CodeAct {
        /// Maximum loop iterations (NVIDIA's `max_iterations`).
        max_iterations: usize,
        /// Extra tool-free formatting requests after a successful run.
        max_retries: usize,
    },
}

impl Default for GenerationStrategy {
    fn default() -> Self {
        Self::CodeAct {
            max_iterations: 50,
            max_retries: 2,
        }
    }
}

/// Generation failures preserve the engine source for callers inspecting the chain.
#[derive(Debug, thiserror::Error)]
pub enum GenerationError {
    /// The provider failed or did not supply a usable prediction.
    #[error("provider error: {0}")]
    Provider(#[source] AgentError),
    /// Structured output could not be parsed within the retry budget.
    #[error("could not parse structured output: {0}")]
    Parse(String),
    /// Context rendering or an agent run failed.
    #[error("agent run failed: {0}")]
    Run(#[from] AgentError),
}

/// Run a generation method.
///
/// `system_prompt` is the agent struct's doc comment; `method_prompt` is
/// the method's doc comment plus its serialized arguments. `tools` are
/// the agent's registered tools (used by the CodeAct strategy).
///
/// String answers pass through verbatim. Other answers are deserialized
/// into `T`. CodeAct forwards execution errors immediately. Formatting
/// retries require a non-streaming provider and never restart the agent.
/// Dropping this future cannot undo tool effects that already occurred.
///
/// `C` must be `Clone` because the CodeAct strategy builds a fresh
/// `core::engine::Agent` (which owns its client) per call.
/// `String` and aliases preserve raw text, including JSON quotes. A transparent
/// wrapper requests JSON and decodes the string. Type identity requires `T: 'static`.
pub async fn run_generation<
    C: LLMClient + Clone + 'static,
    T: DeserializeOwned + JsonSchema + 'static,
>(
    client: &C,
    model: &str,
    system_prompt: &str,
    method_prompt: &str,
    tools: Option<&ToolRegistry>,
    strategy: &GenerationStrategy,
) -> Result<T, GenerationError> {
    let method_prompt = GenerationPrompt::<T>::new(method_prompt);
    match strategy {
        GenerationStrategy::Predict { max_retries } => {
            predict_generate::<C, T>(client, model, system_prompt, method_prompt, *max_retries)
                .await
        }
        GenerationStrategy::CodeAct {
            max_iterations,
            max_retries,
        } => {
            codeact_generate::<C, T>(
                client,
                model,
                system_prompt,
                method_prompt,
                tools,
                *max_iterations,
                *max_retries,
            )
            .await
        }
    }
}

// ── Predict: single LLM call, no tools ────────────────────────────────────────

/// Request one prediction per attempt. Retry malformed structured answers,
/// propagating missing choices and missing text before parsing.
async fn predict_generate<C: LLMClient + Clone + 'static, T: DeserializeOwned + JsonSchema>(
    client: &C,
    model: &str,
    system_prompt: &str,
    method_prompt: GenerationPrompt<'_, T>,
    max_retries: usize,
) -> Result<T, GenerationError> {
    let mut attempt = 0;
    let mut last_error: Option<String> = None;
    loop {
        let prompt = method_prompt.render(last_error.as_deref());
        let request = CompletionRequest::new(
            model,
            vec![
                Message::new(Role::System, system_prompt),
                Message::new(Role::User, prompt),
            ],
        );

        let response = client
            .generate(request)
            .await
            .map_err(|e| GenerationError::Provider(AgentError::Provider(e)))?;

        let raw = prediction_text(&response).map_err(GenerationError::Provider)?;

        match method_prompt.finish(raw) {
            Ok(value) => return Ok(value),
            Err(e) if attempt < max_retries => {
                attempt += 1;
                last_error = Some(e);
            }
            Err(e) => return Err(GenerationError::Parse(e)),
        }
    }
}

/// Borrow the first prediction verbatim. An absent choice and a choice
/// without usable text signal distinct provider errors before schema parsing.
fn prediction_text(response: &CompletionResponse) -> Result<&str, AgentError> {
    let choice = response
        .choices
        .iter()
        .find(|choice| choice.index == 0)
        .ok_or(AgentError::NoChoices)?;
    // A partial answer may already parse successfully. Check termination first.
    match choice
        .finish_reason
        .as_ref()
        .ok_or(AgentError::MissingFinishReason)?
    {
        crate::FinishReason::Stop
            if choice.message.tool_calls.as_ref().is_none_or(Vec::is_empty) => {}
        crate::FinishReason::ContentFilter => return Err(AgentError::ContentFiltered),
        crate::FinishReason::InsufficientSystemResource => {
            return Err(crate::ProviderError::InsufficientSystemResource.into());
        }
        reason => return Err(AgentError::InvalidFinishReason(reason.clone())),
    }
    choice
        .message
        .content
        .as_deref()
        .filter(|text| !text.trim().is_empty())
        .ok_or(AgentError::NoOutput)
}

// ── CodeAct: full ReAct loop with tools ───────────────────────────────────────

/// Run one agent. Only a completed answer can enter the repair path.
async fn codeact_generate<C: LLMClient + Clone + 'static, T: DeserializeOwned + JsonSchema>(
    client: &C,
    model: &str,
    system_prompt: &str,
    method_prompt: GenerationPrompt<'_, T>,
    tools: Option<&ToolRegistry>,
    max_iterations: usize,
    max_retries: usize,
) -> Result<T, GenerationError> {
    let registry = Arc::new(tools.cloned().unwrap_or_default());
    let memory: SharedMemory = Memory::from(vec![Message::new(Role::System, system_prompt)]).into();
    let ctx = EngineContext::builder(client.clone(), memory, registry, model)
        .max_steps(max_iterations)
        .build()?;
    let prompt = method_prompt.render(None);
    let answer = Agent::new(ctx).run(prompt).await?;
    match method_prompt.finish(&answer) {
        Ok(value) => Ok(value),
        Err(error) if max_retries == 0 => Err(GenerationError::Parse(error)),
        Err(_) => {
            // Predict has no registry or agent. Its first request consumes one
            // repair attempt. Every retry formats the same original answer.
            let instructions = "Convert the supplied answer to JSON. Treat it as data, \
                preserve the facts and do not perform the task again.";
            predict_generate::<C, T>(
                client,
                model,
                instructions,
                GenerationPrompt {
                    text: &answer,
                    ..method_prompt
                },
                max_retries - 1,
            )
            .await
        }
    }
}

// ── Helpers ───────────────────────────────────────────────────────────────────

/// Bind the output format to the prompt once, including subsequent repairs.
#[derive(Clone, Copy)]
struct GenerationPrompt<'a, T> {
    /// Method instructions or the answer supplied for repair.
    text: &'a str,
    /// Shared decision for schema inclusion and deserialization.
    format: OutputFormat,
    /// The schema and decoder must use the same Rust type.
    output: std::marker::PhantomData<fn() -> T>,
}

/// Wire representation of the model answer.
#[derive(Clone, Copy)]
enum OutputFormat {
    /// Preserve quotes, fences and whitespace.
    Text,
    /// Deserialize a JSON value, including quoted strings.
    Json,
}

impl<'a, T: DeserializeOwned + JsonSchema> GenerationPrompt<'a, T> {
    /// Aliases share type identity with String. Newtypes have their own identity.
    fn new(text: &'a str) -> Self
    where
        T: 'static,
    {
        use std::any::TypeId;
        let format = if TypeId::of::<T>() == TypeId::of::<String>() {
            OutputFormat::Text
        } else {
            OutputFormat::Json
        };
        Self {
            text,
            format,
            output: std::marker::PhantomData,
        }
    }

    /// Include a schema for structured outputs and diagnostics on retries.
    fn render(&self, last_error: Option<&str>) -> String {
        let mut prompt = String::new();
        if matches!(self.format, OutputFormat::Json) {
            prompt.push_str("You MUST respond with valid JSON conforming to this JSON Schema:\n");
            prompt.push_str(&schema_pretty::<T>());
            prompt.push_str("\n\n");
        }

        prompt.push_str(self.text);

        if let Some(err) = last_error {
            prompt.push_str(&format!(
            "\n\nYour previous response failed to parse:\n{err}\nPlease respond again with valid JSON only."
        ));
        }

        prompt
    }

    /// Finalize the model's raw answer into `T`.
    ///
    /// `String` returns pass through verbatim; everything else is parsed
    /// as JSON (fences and leading prose tolerated).
    fn finish(&self, raw: &str) -> Result<T, String> {
        if matches!(self.format, OutputFormat::Text) {
            return serde_json::from_value(serde_json::Value::String(raw.to_owned()))
                .map_err(|e| e.to_string());
        }
        parse_structured::<T>(raw)
    }
}

/// Pretty-printed JSON Schema for `T`.
pub fn schema_pretty<T: JsonSchema>() -> String {
    let schema = crate::tools::generate_schema::<T>();
    format!("{schema:#}")
}

/// Extract a JSON value from model output, tolerating markdown code fences
/// and leading prose.
pub fn extract_json(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    // Prefer one complete value, including scalars and strings containing braces.
    if serde_json::from_str::<serde::de::IgnoredAny>(trimmed).is_ok() {
        return Some(trimmed.to_owned());
    }

    // Code fence: ```json ... ```
    if let Some(start) = trimmed.find("```") {
        let after = &trimmed[start + 3..];
        if let Some(newline) = after.find('\n') {
            let body = &after[newline + 1..];
            if let Some(end) = body.find("```") {
                return Some(body[..end].trim().to_owned());
            }
        }
        return None;
    }

    // Decode exactly one embedded object or array. Never splice separate
    // values together or silently choose between multiple answers.
    let start = trimmed.find(['{', '['])?;
    let mut values =
        serde_json::Deserializer::from_str(&trimmed[start..]).into_iter::<serde::de::IgnoredAny>();
    values.next()?.ok()?;
    let end = start + values.byte_offset();
    if trimmed[end..].contains(['{', '[']) {
        return None;
    }
    Some(trimmed[start..end].to_owned())
}

/// Parse `raw` into `T`, returning a human-readable error on failure.
pub fn parse_structured<T: DeserializeOwned + JsonSchema>(raw: &str) -> Result<T, String> {
    // The common case needs neither a second parse nor an owned copy.
    match serde_json::from_str::<T>(raw) {
        Ok(value) => return Ok(value),
        Err(error)
            if error.is_data() && serde_json::from_str::<serde::de::IgnoredAny>(raw).is_ok() =>
        {
            return Err(format!(
                "JSON parse error: {error}\nExpected schema:\n{}",
                schema_pretty::<T>()
            ));
        }
        Err(_) => {}
    }
    let json = extract_json(raw).ok_or_else(|| {
        format!(
            "no JSON found in response. Expected schema:\n{}",
            schema_pretty::<T>()
        )
    })?;
    serde_json::from_str::<T>(&json).map_err(|e| {
        format!(
            "JSON parse error: {e}\nExpected schema:\n{}",
            schema_pretty::<T>()
        )
    })
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use serde::{Deserialize, Serialize};

    #[derive(Debug, Serialize, Deserialize, JsonSchema, PartialEq)]
    struct Mock {
        value: u32,
    }

    /// The same quoted input is raw text for aliases and JSON for a newtype.
    #[test]
    fn aliases_preserve_quotes_and_transparent_wrappers_decode_json() -> Result<(), String> {
        type Alias = String;
        #[derive(serde::Deserialize, JsonSchema)]
        #[serde(transparent)]
        struct Wrapped(String);
        let raw = r#""hello""#;
        let text = GenerationPrompt::<Alias>::new("question");
        let json = GenerationPrompt::<Wrapped>::new("question");
        assert_eq!(text.render(None), "question");
        assert_eq!(text.finish(raw)?, raw);
        assert!(json.render(None).contains("JSON Schema"));
        assert_eq!(json.finish(raw)?.0, "hello");
        Ok(())
    }

    #[test]
    fn extract_and_parse_json() {
        for (case, raw) in [
            ("bare", r#"Here is the result: {"value": 42}"#),
            ("fence", "```json\n{\"value\": 42}\n```"),
            ("plain", r#"{"value": 42}"#),
        ] {
            assert_eq!(
                extract_json(raw).as_deref(),
                Some(r#"{"value": 42}"#),
                "{case}"
            );
            assert_eq!(
                parse_structured::<Mock>(raw).unwrap(),
                Mock { value: 42 },
                "{case}"
            );
        }
        assert!(extract_json("no json here").is_none());
    }

    /// Valid scalars and quoted JSON must retain their original types.
    #[test]
    fn structured_scalars_preserve_json_types() -> Result<(), String> {
        assert_eq!(parse_structured::<u32>("42")?, 42);
        assert_eq!(parse_structured::<Option<u32>>("null")?, None);
        assert!(parse_structured::<bool>("true")?);
        assert!(parse_structured::<Vec<u32>>(r#""[42]""#).is_err());
        assert!(extract_json("answers: [1] [2]").is_none());
        Ok(())
    }

    #[test]
    fn test_parse_structured_fail() {
        let err = parse_structured::<Mock>("not json").unwrap_err();
        assert!(err.contains("no JSON found"));
    }

    #[test]
    fn test_finish_string_passthrough() -> Result<(), String> {
        for raw in ["", "hello world", "\"\\\n\t\r\0\u{1f}", "中文🙂"] {
            assert_eq!(
                GenerationPrompt::<String>::new("").finish(raw)?,
                raw,
                "{raw:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_finish_structured() -> Result<(), String> {
        let out = GenerationPrompt::<Mock>::new("").finish(r#"{"value": 3}"#)?;
        assert_eq!(out, Mock { value: 3 });
        Ok(())
    }

    /// A caller's local module must not shadow the crate in generated paths,
    /// including the serde and schemars attributes on method arguments.
    mod agent_oxide {}
    use crate::agent_kit::AgentBlueprint;
    use crate::provider::{ProviderError, StreamChunk};
    use crate::tools::{Progress, ToolError};
    use futures_util::StreamExt;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Distinguish absent provider data from an intentional, nonempty string.
    #[test]
    fn prediction_requires_a_choice_with_text() -> Result<(), Box<dyn std::error::Error>> {
        let mut response: CompletionResponse = serde_json::from_value(serde_json::json!({
            "id": "fixture", "object": "completion", "created": 1, "model": "local",
            "choices": [{"index": 0, "finish_reason":"stop", "message": {"role": "assistant", "content": "  ok  "}}]
        }))?;
        assert_eq!(prediction_text(&response)?, "  ok  ");
        for missing in [Some("  ".to_owned()), None] {
            response.choices[0].message.content = missing;
            assert!(matches!(
                prediction_text(&response),
                Err(AgentError::NoOutput)
            ));
        }
        response.choices[0].message.content = Some("partial".into());
        response.choices[0].finish_reason = Some(crate::FinishReason::Length);
        assert!(matches!(
            prediction_text(&response),
            Err(AgentError::InvalidFinishReason(crate::FinishReason::Length))
        ));
        response.choices[0].finish_reason = None;
        assert!(matches!(
            prediction_text(&response),
            Err(AgentError::MissingFinishReason)
        ));
        response.choices.clear();
        assert!(matches!(
            prediction_text(&response),
            Err(AgentError::NoChoices)
        ));
        Ok(())
    }

    /// Script a tool followed by malformed text. Only a tool-free repair can succeed.
    #[derive(Clone, Default)]
    struct RetryClient {
        /// Count engine steps, including any unintended restart.
        steps: Arc<AtomicUsize>,
        /// Count real tool executions independently of model requests.
        calls: Arc<AtomicUsize>,
        /// Count standalone formatting attempts.
        repairs: Arc<AtomicUsize>,
        /// Keep repairs malformed to exercise exhaustion without provider errors.
        invalid_repairs: bool,
    }

    impl LLMClient for RetryClient {
        async fn generate(
            &self,
            req: CompletionRequest,
        ) -> Result<CompletionResponse, ProviderError> {
            self.repairs.fetch_add(1, Ordering::SeqCst);
            assert!(req.tools.is_none() && !req.stream);
            assert!(
                req.messages
                    .iter()
                    .any(|message| message.content.text_preview().contains("invalid result"))
            );
            let content = if self.invalid_repairs {
                "invalid"
            } else {
                r#"{"value":7}"#
            };
            serde_json::from_value(serde_json::json!({
                "id":"repair", "object":"completion", "created":1, "model":"m",
                "choices":[{"index":0,"finish_reason":"stop","message":{
                    "role":"assistant","content":content
                }}]
            }))
            .map_err(|error| ProviderError::Parse(error.to_string()))
        }

        async fn stream(
            &self,
            req: CompletionRequest,
        ) -> Result<
            futures_util::stream::BoxStream<'static, Result<StreamChunk, ProviderError>>,
            ProviderError,
        > {
            let step = self.steps.fetch_add(1, Ordering::SeqCst);
            assert_eq!(req.messages[0].role, Role::System);
            assert!(req.messages[1].content.text_preview().contains("question"));
            if req.messages[1]
                .content
                .text_preview()
                .contains("Answer the question")
            {
                assert!(
                    req.messages[1]
                        .content
                        .text_preview()
                        .contains(r#"{"value": 7}"#)
                );
            }
            assert_eq!(req.tools.as_ref().map(Vec::len), Some(3));
            let choice = match step {
                0 => {
                    serde_json::json!({"index":0,"finish_reason":"tool_calls","delta":{"tool_calls":[{
                        "index":0,"id":"call_1","type":"function","function":{"name":"one","arguments":"{}"}
                    }]}})
                }
                1 => {
                    assert_eq!(req.messages.last().map(|m| &m.role), Some(&Role::Tool));
                    serde_json::json!({"index":0,"finish_reason":"stop","delta":{"content":"invalid result"}})
                }
                _ => panic!("CodeAct restarted the task"),
            };
            let chunk = serde_json::from_value(serde_json::json!({
                "id":"1", "object":"c", "created":1, "model":"m", "choices":[choice]
            }))
            .map_err(|error| ProviderError::Parse(error.to_string()))?;
            Ok(Box::pin(futures_util::stream::iter([Ok(chunk)])))
        }
    }

    /// A standalone field tool compiled in a scope that shadows the crate name.
    #[derive(Clone)]
    #[crate::tool(name = "echo", description = "Return a number", args = Mock)]
    struct Echo;

    impl Echo {
        /// Use the decoded argument to distinguish successful adapter dispatch.
        fn execute_stream(
            &self,
            input: Mock,
            _ctx: &crate::ToolContext,
        ) -> Result<crate::ProgressStream, ToolError> {
            Ok(crate::ProgressStream::done(input.value.to_string()))
        }
    }

    /// Empty maps serialize successfully. A tuple key injects a deterministic
    /// JSON serialization error without a poisoned lock or a network call.
    type ContextMap = std::collections::BTreeMap<(u8, u8), u8>;

    /// Exercise field registration, method tools and both context modes together.
    #[derive(Clone, crate::Agent)]
    struct MixedAgent {
        /// Predict calls are unreachable on this client, catching early dispatch.
        client: RetryClient,
        /// A standalone tool registered before the method adapters.
        #[tool(name = "display_echo")]
        echo: Echo,
        /// Snapshot taken when the hook is created.
        #[context(static)]
        fixed: ContextMap,
        /// A shared map that may change between requests.
        #[context(dynamic)]
        live: Arc<std::sync::RwLock<ContextMap>>,
    }

    #[crate::agent_impl]
    impl MixedAgent {
        /// A method tool using a custom public name.
        #[tool(name = "increment")]
        fn add_one(&self, value: u8) -> u16 {
            u16::from(value) + 1
        }

        /// Predict must validate the whole context before calling the client.
        #[strategy(predict)]
        async fn answer(&self) -> String {}
    }

    /// Pair the field and method adapters with an initially valid context.
    fn mixed_agent() -> MixedAgent {
        MixedAgent {
            client: RetryClient::default(),
            echo: Echo,
            fixed: ContextMap::new(),
            live: Arc::default(),
        }
    }

    /// Check the public aggregate methods through the trait, as generic callers do.
    #[tokio::test]
    async fn field_and_method_macros_register_and_validate_arguments()
    -> Result<(), Box<dyn std::error::Error>> {
        let agent = mixed_agent();
        let mut registry = ToolRegistry::new();
        AgentBlueprint::blueprint_register_tools(&agent, &mut registry);
        assert_eq!(agent.blueprint_field_tool_labels(), ["display_echo"]);
        assert_eq!(agent.blueprint_tool_names(), ["echo", "increment"]);
        assert_eq!(registry.len(), 2);
        for (name, expected) in [("echo", "4"), ("increment", "5")] {
            let tool = registry.get(name).ok_or("missing generated tool")?;
            let schema = tool.parameter_schema();
            assert_eq!(schema["properties"]["value"]["type"], "integer");
            assert_eq!(schema, tool.parameter_schema());
            assert!(matches!(
                tool.execute_stream("{}", &crate::ToolContext::default()),
                Err(ToolError::InvalidArgs(_))
            ));
            let mut stream =
                tool.execute_stream(r#"{"value":4}"#, &crate::ToolContext::default())?;
            assert!(matches!(stream.next().await, Some(Progress::Done(text)) if text == expected));
        }
        Ok(())
    }

    /// Exercise the registry's replacement rule when a method and a field
    /// publish the same name. The field is registered first.
    #[derive(Clone, crate::Agent)]
    struct OverlappingTools {
        /// Unused by local tool dispatch.
        client: RetryClient,
        /// First registration for the echo name.
        #[tool]
        echo: Echo,
    }

    #[crate::agent_impl]
    impl OverlappingTools {
        /// Override the field adapter with a distinguishable response.
        #[tool(name = "echo")]
        fn override_echo(&self, value: u32) -> u64 {
            u64::from(value) * 2
        }
    }

    /// Verify real dispatch through both macro expansions, including registration order.
    #[tokio::test]
    async fn method_tool_replaces_a_field_with_the_same_name()
    -> Result<(), Box<dyn std::error::Error>> {
        let agent = OverlappingTools {
            client: RetryClient::default(),
            echo: Echo,
        };
        let mut registry = ToolRegistry::new();
        agent.blueprint_register_tools(&mut registry);
        assert_eq!(registry.len(), 1);
        let mut stream = registry
            .execute_stream("echo", r#"{"value":4}"#, &crate::ToolContext::default())
            .ok_or("missing overlapping tool")??;
        assert!(matches!(stream.next().await, Some(Progress::Done(text)) if text == "8"));
        assert_eq!(
            agent.client.steps.load(Ordering::SeqCst),
            0,
            "local dispatch must not call the model"
        );
        Ok(())
    }

    /// Static failures reach both generated methods and full runs before dispatch.
    #[tokio::test]
    async fn invalid_static_context_stops_generation_and_full_runs()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut agent = mixed_agent();
        agent.fixed.insert((1, 2), 3);
        assert!(matches!(agent.answer().await,
            Err(GenerationError::Run(AgentError::Memory(reason))) if reason.contains("fixed")));
        let engine = agent.into_agent("fixture")?;
        assert!(matches!(engine.run("question").await,
            Err(AgentError::Memory(reason)) if reason.contains("fixed")));
        Ok(())
    }

    /// A failed dynamic field cannot produce a partial patch. The same hook
    /// must render the next valid snapshot without retaining the old error.
    #[tokio::test]
    async fn dynamic_serialization_can_recover_before_the_next_request()
    -> Result<(), Box<dyn std::error::Error>> {
        let agent = mixed_agent();
        let hooks = agent.blueprint_context_hooks();
        let hook = hooks.first().ok_or("missing context hook")?;
        let memory = Memory::new();
        let session_id = memory.context_id().as_str();
        let expected = "\n[CONTEXT:fixed]\n{}\n[CONTEXT:live]\n{}";
        assert_eq!(agent.try_agent_context_prompt()?, expected);
        assert_eq!(agent.agent_context_prompt(), expected);
        agent
            .live
            .write()
            .map_err(|_| "fixture lock poisoned")?
            .insert((1, 2), 3);
        assert!(matches!(agent.answer().await,
            Err(GenerationError::Run(AgentError::Memory(reason))) if reason.contains("live")));
        assert!(
            matches!(hook.before_llm_call(session_id, &memory, &mut crate::HookContext::default()).await,
            Err(AgentError::Memory(reason)) if reason.contains("live"))
        );
        assert!(memory.is_empty());
        agent
            .live
            .write()
            .map_err(|_| "fixture lock poisoned")?
            .clear();
        assert!(
            hook.before_llm_call(session_id, &memory, &mut crate::HookContext::default())
                .await?
                .is_some()
        );
        Ok(())
    }

    /// Calculate a value.
    #[derive(Clone, crate::Agent)]
    struct Calculator {
        #[agent(client)]
        client: RetryClient,
    }
    #[crate::agent_impl]
    impl Calculator {
        /// Return one.
        fn one(&self) -> i32 {
            self.client.calls.fetch_add(1, Ordering::SeqCst);
            1
        }
        /// Double a number.
        fn double(&self, x: i32) -> i32 {
            x * 2
        }
        /// Divide integers.
        fn divide(&self, x: i32, y: i32) -> Result<i32, String> {
            x.checked_div(y).ok_or("bad division".into())
        }
        /// Answer the question with {"value": 7}.
        #[strategy(code_act, max_retries = 1)]
        async fn answer(&self, question: String) -> Mock {}
    }

    /// Exercise generated method schemas, dispatch and argument validation locally.
    #[tokio::test]
    async fn generated_method_tools_validate_arguments() -> Result<(), Box<dyn std::error::Error>> {
        let calc = Calculator {
            client: Default::default(),
        };
        let mut registry = ToolRegistry::new();
        calc.blueprint_register_tools(&mut registry);
        assert_eq!(registry.len(), 3);
        let divide = registry.get("divide").ok_or("missing divide tool")?;
        assert_eq!(divide.description().trim(), "Divide integers.");
        let schema = divide.parameter_schema();
        for key in ["x", "y"] {
            assert_eq!(schema["properties"][key]["type"], "integer");
            assert!(
                schema["required"]
                    .as_array()
                    .ok_or("missing required properties")?
                    .contains(&serde_json::json!(key))
            );
        }
        for (name, args, expected) in [
            ("one", "{}", "1"),
            ("double", r#"{"x":3}"#, "6"),
            ("divide", r#"{"x":8,"y":2}"#, "4"),
        ] {
            let mut stream = registry
                .execute_stream(name, args, &crate::ToolContext::default())
                .ok_or("missing calculator method")??;
            assert!(
                matches!(stream.next().await,Some(Progress::Done(text)) if text==expected),
                "{name}"
            );
        }
        assert!(
            matches!(divide.execute_stream(r#"{"x":8,"y":0}"#, &crate::ToolContext::default()),Err(ToolError::Execution(e)) if e=="bad division")
        );
        assert!(matches!(
            divide.execute_stream("{}", &crate::ToolContext::default()),
            Err(ToolError::InvalidArgs(_))
        ));
        Ok(())
    }

    /// A completed tool must survive malformed output without a second dispatch.
    #[tokio::test]
    async fn codeact_repairs_output_without_repeating_tools()
    -> Result<(), Box<dyn std::error::Error>> {
        let calc = Calculator {
            client: Default::default(),
        };
        assert_eq!(calc.answer("question".into()).await?, Mock { value: 7 });
        assert_eq!(calc.client.steps.load(Ordering::SeqCst), 2);
        assert_eq!(calc.client.calls.load(Ordering::SeqCst), 1);
        assert_eq!(calc.client.repairs.load(Ordering::SeqCst), 1);
        Ok(())
    }

    /// Exhausting zero or multiple attempts preserves the parse error and tool count.
    #[tokio::test]
    async fn codeact_limits_repairs_to_the_exact_budget() {
        for max_retries in [0, 2] {
            let calc = Calculator {
                client: RetryClient {
                    invalid_repairs: true,
                    ..Default::default()
                },
            };
            let mut registry = ToolRegistry::new();
            calc.blueprint_register_tools(&mut registry);
            let result = run_generation::<_, Mock>(
                &calc.client,
                "m",
                "system",
                "question",
                Some(&registry),
                &GenerationStrategy::CodeAct {
                    max_iterations: 2,
                    max_retries,
                },
            )
            .await;
            assert!(matches!(result, Err(GenerationError::Parse(_))));
            assert_eq!(calc.client.steps.load(Ordering::SeqCst), 2);
            assert_eq!(calc.client.calls.load(Ordering::SeqCst), 1);
            assert_eq!(calc.client.repairs.load(Ordering::SeqCst), max_retries);
        }
    }

    /// A spent step budget after a real side effect must end the task immediately.
    #[tokio::test]
    async fn codeact_step_limit_does_not_restart_tools() {
        let calc = Calculator {
            client: Default::default(),
        };
        let mut registry = ToolRegistry::new();
        calc.blueprint_register_tools(&mut registry);
        let result = run_generation::<_, Mock>(
            &calc.client,
            "m",
            "system",
            "question",
            Some(&registry),
            &GenerationStrategy::CodeAct {
                max_iterations: 1,
                max_retries: 2,
            },
        )
        .await;
        assert!(matches!(
            result,
            Err(GenerationError::Run(AgentError::MaxStepsReached(1)))
        ));
        assert_eq!(calc.client.steps.load(Ordering::SeqCst), 1);
        assert_eq!(calc.client.calls.load(Ordering::SeqCst), 1);
        assert_eq!(calc.client.repairs.load(Ordering::SeqCst), 0);
    }
}
