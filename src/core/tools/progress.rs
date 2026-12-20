//! Progress events for long-running tool execution.
//!
//! The [`Progress`] enum together with [`ProgressStream`] enables tools to
//! report intermediate status updates.  The agent loop pulls from the stream
//! and forwards [`Progress::InProgress`] messages to the TUI in real-time.

use std::fmt;
use std::pin::Pin;
use std::task::{Context, Poll};

use futures_core::Stream;

/// A single progress event emitted during tool execution.
#[derive(Debug, Clone)]
pub enum Progress {
    /// Intermediate update — the tool is still running.  The TUI renders this
    /// under the tool's header line.
    InProgress(String),
    /// Successful terminal observation. Empty output is valid.
    Done(String),
    /// Terminal failure visible to the model, UI and configured recorders.
    /// Supply a useful explanation without credentials or private diagnostics.
    /// The agent can apply [`Tool::filter_error`](crate::tools::Tool::filter_error)
    /// before forwarding this message.
    Failed(String),
}

/// A boxed, `Send`-able stream of [`Progress`] events.
///
/// Wraps `Pin<Box<dyn Stream<Item = Progress> + Send>>` and implements
/// [`Stream`] + [`Debug`] so it interoperates with `Result::unwrap`.
pub struct ProgressStream(
    /// Tool-owned updates.
    Pin<Box<dyn Stream<Item = Progress> + Send + 'static>>,
    /// A per-invocation summary taken after the last update.
    Option<Box<dyn FnOnce() -> Option<crate::events::ChildRun> + Send>>,
);

impl ProgressStream {
    /// Wrap a boxed stream.
    pub fn new(inner: Pin<Box<dyn Stream<Item = Progress> + Send + 'static>>) -> Self {
        Self(inner, None)
    }

    /// Attach a child summary without introducing UI progress or sharing a parent counter.
    pub(crate) fn with_child(
        mut self,
        summary: impl FnOnce() -> Option<crate::events::ChildRun> + Send + 'static,
    ) -> Self {
        self.1 = Some(Box::new(summary));
        self
    }
    /// Drain the isolated child counter once when this invocation ends.
    pub(crate) fn child_summary(self) -> Option<crate::events::ChildRun> {
        self.1.and_then(|summary| summary())
    }

    /// Create a stream that emits a single [`Progress::Done`] event.
    ///
    /// This is the common case for tools that complete synchronously.
    pub fn done(result: String) -> Self {
        Self::new(Box::pin(futures_util::stream::once(async move {
            Progress::Done(result)
        })))
    }

    /// Emit one terminal failure with a model-visible explanation.
    /// Use `Err(ToolError)` when a tool cannot start.
    ///
    /// ```
    /// use agent_oxide::tools::{Progress, ProgressStream};
    /// use futures_util::StreamExt;
    /// # async fn example() {
    /// let mut stream = ProgressStream::failed("Export interrupted".into());
    /// assert!(matches!(stream.next().await, Some(Progress::Failed(_))));
    /// assert!(stream.next().await.is_none());
    /// # }
    /// # futures_executor::block_on(example());
    /// ```
    pub fn failed(message: String) -> Self {
        Self::new(Box::pin(futures_util::stream::once(async move {
            Progress::Failed(message)
        })))
    }
}

impl Stream for ProgressStream {
    type Item = Progress;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        // Pin<Box<T>> is Unpin for any T (Box is always Unpin), so the
        // inner Pin<Box<dyn Stream>> is safe to project through.
        self.0.as_mut().poll_next(cx)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
}

impl fmt::Debug for ProgressStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProgressStream").finish_non_exhaustive()
    }
}

impl From<Pin<Box<dyn Stream<Item = Progress> + Send + 'static>>> for ProgressStream {
    fn from(inner: Pin<Box<dyn Stream<Item = Progress> + Send + 'static>>) -> Self {
        Self(inner, None)
    }
}

/// Helpers for tests and synchronous consumers.
impl ProgressStream {
    /// Block on the stream and return the first [`Progress::Done`] payload.
    ///
    /// Panics if the first item is missing, an update or a failure.
    /// This is a convenience for tests — production code should use
    /// `stream.next().await` in an async context.
    pub fn poll_done(&mut self) -> String {
        use futures_util::StreamExt;
        match futures_executor::block_on(self.next()) {
            Some(Progress::Done(output)) => output,
            Some(Progress::Failed(_)) => panic!("expected Progress::Done, got Failed"),
            Some(Progress::InProgress(msg)) => {
                panic!("expected Progress::Done, got InProgress({msg:?})")
            }
            None => panic!("expected Progress::Done, got None (empty stream)"),
        }
    }
}
