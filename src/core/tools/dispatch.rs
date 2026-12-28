//! Erase tool types at registration and choose the executor before decoding input.
//! Both direct registry calls and agent dispatch share panic and timing boundaries.

use super::{AsyncTool, BlockingTool, Tool, ToolContext, ToolError};
use futures_util::FutureExt;
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::Arc,
};
use tokio::time::Instant;

/// Select the blocking implementation of a tool supporting both modes.
pub enum Blocking {}
/// Select the asynchronous implementation of a tool supporting both modes.
pub enum Async {}

/// Convert a shared tool to its executable representation, usually by inference.
pub trait IntoRegisteredTool<Mode> {
    /// Retain the shared instance without running it.
    fn into_registered_tool(self) -> RegisteredTool;
}

/// A shared executable tool. Cloning preserves its state across registries.
#[derive(Clone)]
pub struct RegisteredTool {
    /// The selected implementation determines scheduling.
    inner: ToolKind,
}

/// The executor and callable are paired at compile time.
#[derive(Clone)]
enum ToolKind {
    /// Run synchronous work outside the async worker.
    Blocking(Arc<dyn BlockingTool>),
    /// Poll a borrowed future on the calling executor.
    Async(Arc<dyn AsyncTool>),
}

impl<T: BlockingTool + 'static> IntoRegisteredTool<Blocking> for Arc<T> {
    fn into_registered_tool(self) -> RegisteredTool {
        RegisteredTool {
            inner: ToolKind::Blocking(self),
        }
    }
}

impl<T: AsyncTool + 'static> IntoRegisteredTool<Async> for Arc<T> {
    fn into_registered_tool(self) -> RegisteredTool {
        RegisteredTool {
            inner: ToolKind::Async(self),
        }
    }
}

impl IntoRegisteredTool<Async> for Arc<dyn AsyncTool> {
    fn into_registered_tool(self) -> RegisteredTool {
        RegisteredTool {
            inner: ToolKind::Async(self),
        }
    }
}

impl IntoRegisteredTool<Blocking> for Arc<dyn BlockingTool> {
    fn into_registered_tool(self) -> RegisteredTool {
        RegisteredTool {
            inner: ToolKind::Blocking(self),
        }
    }
}

impl IntoRegisteredTool<()> for RegisteredTool {
    fn into_registered_tool(self) -> RegisteredTool {
        self
    }
}

impl Tool for RegisteredTool {
    fn name(&self) -> &str {
        self.metadata().name()
    }
    fn description(&self) -> &str {
        self.metadata().description()
    }
    fn parameter_schema(&self) -> serde_json::Value {
        self.metadata().parameter_schema()
    }
    fn filter_error(&self, error: String) -> String {
        self.metadata().filter_error(error)
    }
    fn to_def(&self) -> crate::provider::ToolDef {
        self.metadata().to_def()
    }
}

impl RegisteredTool {
    /// Borrow the original tool so custom definitions and filters survive erasure.
    fn metadata(&self) -> &dyn Tool {
        match &self.inner {
            ToolKind::Blocking(tool) => tool.as_ref(),
            ToolKind::Async(tool) => tool.as_ref(),
        }
    }

    /// Execute directly without agent approvals, recording or error filtering.
    /// Scheduling failures and caught panics are returned as tool errors.
    pub async fn execute(&self, args: &str, ctx: &ToolContext) -> Result<String, ToolError> {
        self.dispatch(args, ctx).await?.1
    }

    /// Outer errors occur before startup. Charge all other failures from entry,
    /// excluding time queued for the blocking pool. No runtime means inline execution.
    pub(crate) async fn dispatch(
        &self,
        args: &str,
        ctx: &ToolContext,
    ) -> Result<(Instant, Result<String, ToolError>), ToolError> {
        let (entered, result) = match &self.inner {
            ToolKind::Blocking(tool) => {
                // Move owned inputs across the blocking pool's static boundary.
                let (tool, args, ctx) = (tool.clone(), args.to_owned(), ctx.clone());
                let start = move || {
                    let entered = Instant::now();
                    (
                        entered,
                        catch_unwind(AssertUnwindSafe(|| tool.execute(&args, &ctx))),
                    )
                };
                match tokio::runtime::Handle::try_current() {
                    Ok(runtime) => runtime
                        .spawn_blocking(start)
                        .await
                        .map_err(|_| ToolError::Observation("Tool startup cancelled".into()))?,
                    Err(_) => start(),
                }
            }
            ToolKind::Async(tool) => {
                // Construct the future inside the guard to catch eager panics too.
                let entered = Instant::now();
                let future = async { tool.execute(args, ctx).await };
                (entered, AssertUnwindSafe(future).catch_unwind().await)
            }
        };
        Ok((
            entered,
            result.unwrap_or_else(|payload| {
                Err(ToolError::Observation(format!(
                    "Tool task panicked: {}",
                    crate::engine::panic_message(&*payload)
                )))
            }),
        ))
    }
}
