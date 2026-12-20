//! Measure memory, registry and agent operations without a network provider.
//! Each sample owns its mock tools and releases them when its registry drops.
//!
//! Run with `cargo bench` (or `cargo bench --no-run` to only check that
//! they compile).

use std::hint::black_box;
use std::sync::Arc;

use agent_oxide::{
    Agent, Memory, ProgressStream, SharedMemory, Tool, ToolError, ToolRegistry,
    provider::{
        Choice, ChoiceMessage, ChunkChoice, CompletionRequest, CompletionResponse, Delta,
        FinishReason, LLMClient, Message, ProviderError, Role, StreamChunk, ToolCall,
        ToolCallFunction, ToolCallKind,
    },
};
use criterion::{Criterion, criterion_group, criterion_main};

// ── Mock tool (no I/O, pure registry mechanics) ─────────────────────────────

/// A short tool returning one terminal event, with no I/O.
struct MockTool {
    /// Owned by the tool so repeated registration does not leak names.
    name: String,
}

impl Tool for MockTool {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        "A mock tool for benchmarking"
    }

    fn parameter_schema(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object", "properties": {} })
    }

    fn execute_stream(
        &self,
        _args: &str,
        _ctx: &agent_oxide::ToolContext,
    ) -> Result<ProgressStream, ToolError> {
        Ok(ProgressStream::done("mock output".to_string()))
    }
}

// ── Memory ───────────────────────────────────────────────────────────────────

/// Measure allocation and insertion for a fresh conversation.
fn memory_append(criterion: &mut Criterion) {
    criterion.bench_function("memory/append_100", |benchmark| {
        benchmark.iter(|| {
            let mut memory = Memory::new();
            for i in 0..100 {
                memory.push(Message::new(Role::User, format!("message {i}")));
            }
            black_box(memory.len());
        });
    });
}

/// Compare querying one scalar with cloning the active messages.
fn memory_render(criterion: &mut Criterion) {
    let mut history = Memory::new();
    for i in 0..50 {
        history.push(Message::new(
            if i % 2 == 0 {
                Role::User
            } else {
                Role::Assistant
            },
            format!("a conversation message with some content and detail {i}"),
        ));
    }
    let memory = SharedMemory::from(history);
    // Contrast inspecting one scalar with copying the complete active context.
    criterion.bench_function("memory/with_read_len_50", |benchmark| {
        benchmark.iter(|| black_box(memory.with_read(Memory::len)));
    });
    criterion.bench_function("memory/read_owned_50", |benchmark| {
        benchmark.iter(|| black_box(memory.read()));
    });
    criterion.bench_function("memory/to_context_vec_50", |benchmark| {
        benchmark.iter(|| black_box(memory.with_read(Memory::to_context_vec)));
    });
}

// ── Tool registry ─────────────────────────────────────────────────────────────

/// Measure lookup and construction using the same fifty distinct names.
fn tool_registry_ops(criterion: &mut Criterion) {
    let names: Vec<String> = (0..50).map(|i| format!("tool_{i}")).collect();

    let mut registry = ToolRegistry::new();
    for name in &names {
        registry.register(Arc::new(MockTool { name: name.clone() }));
    }

    criterion.bench_function("tool_registry/get_50_tools", |benchmark| {
        benchmark.iter(|| {
            for name in &names {
                black_box(registry.get(name));
            }
        });
    });

    criterion.bench_function("tool_registry/register_50", |benchmark| {
        benchmark.iter(|| {
            let mut registry = ToolRegistry::new();
            for index in 0..50 {
                let name = format!("tool_{index}");
                registry.register(Arc::new(MockTool { name }));
            }
            black_box(registry.get("tool_25"));
        });
    });
}

/// Local scripted responses isolate engine costs from network jitter.
struct LocalModel {
    /// The first generation requests one tool when enabled.
    request_tool: bool,
}

impl LLMClient for LocalModel {
    async fn generate(
        &self,
        request: CompletionRequest,
    ) -> Result<CompletionResponse, ProviderError> {
        // Only the first step of the tool scenario requests an action.
        // Build typed values directly so JSON conversion stays out of the timing.
        let call_tool = self.request_tool && request.messages.len() == 1;
        let tool_calls = call_tool.then(|| {
            vec![ToolCall {
                index: 0,
                id: "call".into(),
                kind: ToolCallKind::Function,
                function: ToolCallFunction {
                    name: "mock".into(),
                    arguments: "{}".into(),
                },
            }]
        });
        let choice = Choice {
            index: 0,
            finish_reason: Some(if call_tool {
                FinishReason::ToolCalls
            } else {
                FinishReason::Stop
            }),
            message: ChoiceMessage {
                role: Role::Assistant,
                content: (!call_tool).then(|| "done".to_owned()),
                reasoning_content: None,
                tool_calls,
            },
        };
        Ok(CompletionResponse {
            id: "1".into(),
            object: "chat.completion".into(),
            created: 1,
            model: "local".into(),
            choices: vec![choice],
            usage: None,
        })
    }

    async fn stream(
        &self,
        _request: CompletionRequest,
    ) -> Result<
        futures_util::stream::BoxStream<'static, Result<StreamChunk, ProviderError>>,
        ProviderError,
    > {
        // One complete terminal chunk keeps the stream deterministic.
        let chunk = StreamChunk {
            id: "1".into(),
            object: "chat.completion.chunk".into(),
            created: 1,
            model: "local".into(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: Delta {
                    role: Some(Role::Assistant),
                    content: Some("done".into()),
                    reasoning_content: None,
                    tool_calls: None,
                },
                finish_reason: Some(FinishReason::Stop),
            }],
            usage: None,
        };
        Ok(Box::pin(futures_util::stream::iter([Ok(chunk)])))
    }
}

/// Time one fresh run per iteration, excluding agent and runtime construction.
///
/// # Panics
/// Abort a broken fixture instead of collecting timings for failed runs.
fn unsubscribed_runs(criterion: &mut Criterion) {
    // All cases use one executor and no UI channel or hooks.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap_or_else(|error| panic!("cannot build benchmark runtime: {error}"));
    for (scenario, streaming, request_tool) in [
        ("plain", false, false),
        ("stream", true, false),
        ("tool", false, true),
    ] {
        criterion.bench_function(&format!("unsubscribed/{scenario}"), |benchmark| {
            benchmark.iter_batched_ref(
                || {
                    // Rebuild outside the timer so history never grows across samples.
                    let builder =
                        Agent::builder(LocalModel { request_tool }, "local").streaming(streaming);
                    if request_tool {
                        builder.tool(MockTool {
                            name: "mock".into(),
                        })
                    } else {
                        builder
                    }
                    .build()
                    .unwrap_or_else(|error| panic!("cannot build {scenario} agent: {error}"))
                },
                |agent| {
                    runtime
                        .block_on(agent.run("hello"))
                        .unwrap_or_else(|error| panic!("{scenario} run failed: {error}"))
                },
                criterion::BatchSize::PerIteration,
            )
        });
    }
}
criterion_group!(
    benches,
    memory_append,
    memory_render,
    tool_registry_ops,
    unsubscribed_runs
);
criterion_main!(benches);
