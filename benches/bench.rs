//! Micro-benchmarks for hot paths that do not need an LLM: memory
//! append/rendering and tool-registry operations.
//!
//! Run with `cargo bench` (or `cargo bench --no-run` to only check that
//! they compile).

use std::hint::black_box;
use std::sync::Arc;

use agent_oxide::{
    Memory, Message, ProgressStream, Role, SharedMemory, Tool, ToolError, ToolRegistry,
};
use criterion::{Criterion, criterion_group, criterion_main};

// ── Mock tool (no I/O, pure registry mechanics) ─────────────────────────────

struct MockTool {
    name: &'static str,
}

impl Tool for MockTool {
    fn name(&self) -> &str {
        self.name
    }

    fn description(&self) -> &str {
        "A mock tool for benchmarking"
    }

    fn parameter_schema(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object", "properties": {} })
    }

    fn execute_stream(&self, _args: &str) -> Result<ProgressStream, ToolError> {
        Ok(ProgressStream::done("mock output".to_string()))
    }
}

// ── Memory ───────────────────────────────────────────────────────────────────

fn memory_append(c: &mut Criterion) {
    c.bench_function("memory/append_100", |b| {
        b.iter(|| {
            let mut mem = Memory::new();
            for i in 0..100 {
                mem.push(Message::new(Role::User, format!("message {i}")));
            }
            black_box(mem.len());
        });
    });
}

fn memory_render(c: &mut Criterion) {
    let mut guard = Memory::new();
    for i in 0..50 {
        guard.push(Message::new(
            if i % 2 == 0 {
                Role::User
            } else {
                Role::Assistant
            },
            format!("a conversation message with some content and detail {i}"),
        ));
    }
    let mem = SharedMemory::from(guard);
    // Contrast inspecting one scalar with copying the complete active context.
    c.bench_function("memory/with_read_len_50", |b| {
        b.iter(|| black_box(mem.with_read(Memory::len)));
    });
    c.bench_function("memory/read_owned_50", |b| {
        b.iter(|| black_box(mem.read()));
    });
    c.bench_function("memory/to_context_vec_50", |b| {
        b.iter(|| black_box(mem.with_read(Memory::to_context_vec)));
    });
}

// ── Tool registry ─────────────────────────────────────────────────────────────

fn tool_registry_ops(c: &mut Criterion) {
    let names: Vec<String> = (0..50).map(|i| format!("tool_{i}")).collect();

    let mut registry = ToolRegistry::new();
    for name in &names {
        let name = Box::leak(name.clone().into_boxed_str());
        registry.register(Arc::new(MockTool { name }));
    }

    c.bench_function("tool_registry/get_50_tools", |b| {
        b.iter(|| {
            for name in &names {
                black_box(registry.get(name));
            }
        });
    });

    c.bench_function("tool_registry/register_50", |b| {
        b.iter(|| {
            let mut reg = ToolRegistry::new();
            for i in 0..50 {
                let name = Box::leak(format!("tool_{i}").into_boxed_str());
                reg.register(Arc::new(MockTool { name }));
            }
            black_box(reg.get("tool_25"));
        });
    });
}

use agent_oxide::{Agent, provider::*};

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
        // Only the initial user turn requests the tool.
        let choice = if self.request_tool && request.messages.len() == 1 {
            serde_json::json!({"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[{"index":0,"id":"call","type":"function","function":{"name":"mock","arguments":"{}"}}]}})
        } else {
            serde_json::json!({"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"done"}})
        };
        Ok(serde_json::from_value(serde_json::json!({"id":"1","object":"c","created":1,"model":"local","choices":[choice]})).unwrap())
    }

    async fn stream(
        &self,
        _request: CompletionRequest,
    ) -> Result<
        futures_util::stream::BoxStream<'static, Result<StreamChunk, ProviderError>>,
        ProviderError,
    > {
        // One complete terminal chunk keeps the stream deterministic.
        let chunk=serde_json::from_value(serde_json::json!({"id":"1","object":"c","created":1,"model":"local","choices":[{"index":0,"delta":{"content":"done"},"finish_reason":"stop"}]})).unwrap();
        Ok(Box::pin(futures_util::stream::iter([Ok(chunk)])))
    }
}

/// Time one fresh run per iteration, excluding agent and runtime construction.
fn unsubscribed_runs(criterion: &mut Criterion) {
    // All cases use one executor and no UI channel or hooks.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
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
                        builder.tool(MockTool { name: "mock" })
                    } else {
                        builder
                    }
                    .build()
                    .unwrap()
                },
                |agent| runtime.block_on(agent.run("hello")).unwrap(),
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
