//! A single command interface for managed conversations and direct calls.
//! Only external handles own mailbox senders so dropping them closes the worker.

use super::{InterventionResponse, ResponseRouter};
use crate::{PendingHints, SharedMemory, events::SessionId, memory::ContextError};
use std::sync::{Arc, Mutex};
use tokio::sync::{mpsc, watch};

/// User input for a conversation. Each submitted prompt is delivered once.
pub enum UserCommand {
    /// Interrupt model waits, release pending approvals and drain dispatched tools.
    CancelGeneration,
    /// Submit text or ordered blocks. Start a managed turn when idle or queue it while busy.
    Run(crate::MessageContent),
    /// Stop active work and clear the conversation before processing later input.
    ClearContext,
    /// Drain active work and close the managed session.
    Shutdown,
    /// Answer a pending intervention exactly once.
    InterventionResponse {
        /// Identity from AgentEvent::InterventionRequired.
        request_id: String,
        /// Choice or free-form answer supplied by the user.
        response: InterventionResponse,
    },
}

/// Reason an in-process command could not be delivered.
#[derive(Debug, thiserror::Error)]
pub enum UserCommandError {
    /// The worker has stopped accepting commands.
    #[error("agent worker closed")]
    Closed,
    /// An idle operation requires a worker created by Agent::spawn.
    #[error("command requires a spawned agent")]
    NotSpawned,
    /// The run has ended, is stopping, or has not started.
    #[error("no running agent accepts this command")]
    Inactive,
    /// The intervention expired, already received a reply or disconnected.
    #[error("intervention {0} is no longer pending")]
    InterventionUnavailable(String),
    /// The hint queue rejected the current session or could not be locked.
    #[error("queue user hint: {0}")]
    Hint(#[from] ContextError),
}

/// Run ownership shared by agent handles. Entering Running binds hints to the session.
enum AgentRunState {
    /// No invocation owns the agent.
    Idle,
    /// The current run accepts hints and approvals.
    Running(SessionId),
    /// No more input until the current invocation releases ownership.
    Cancelling,
}

/// The original managed run failure, plus any subsequent close failure.
/// Shared by every handle so a non-cloneable backend cause remains inspectable.
#[derive(Debug, thiserror::Error)]
#[error("{primary}")]
pub struct WorkerFailure {
    /// The first operation that prevented the worker from continuing.
    #[source]
    pub primary: super::AgentError,
    /// An independent failure while draining after the primary error.
    pub cleanup: Option<Box<super::AgentError>>,
}

impl From<super::AgentError> for WorkerFailure {
    /// A standalone failure has no secondary close error.
    fn from(primary: super::AgentError) -> Self {
        Self {
            primary,
            cleanup: None,
        }
    }
}

/// Only ordered operations enter the mailbox. Approvals route directly,
/// and shutdown closes the sender regardless of prompt capacity.
pub(super) enum WorkerCommand {
    /// Carry the original admission permit through to the hint queue.
    Run(crate::memory::QueuedPrompt),
    /// Stop the current run, if any.
    CancelGeneration,
    /// Drain the current run and clear the session before the next input.
    ClearContext,
}

/// Mailbox and shared completion receipt for all external handle clones.
#[derive(Clone)]
pub(super) struct AgentWorkerHandle {
    /// Take the only sender on shutdown so every clone rejects later submissions.
    pub(super) input: Arc<Mutex<Option<mpsc::UnboundedSender<WorkerCommand>>>>,
    /// Published after the writer has closed, including shutdown failures.
    pub(super) finished: watch::Receiver<Option<Result<(), Arc<WorkerFailure>>>>,
}

/// Compatibility name for controls obtained from Agent::commands.
pub type UserCommandSender = AgentHandle;

/// Clone this handle for UI tasks. Spawned agents accept new turns while idle.
/// Direct callers retain ownership of starting and closing their agent.
#[derive(Clone)]
pub struct AgentHandle {
    /// Only spawned handles schedule new turns.
    pub(super) worker_handle: Option<AgentWorkerHandle>,
    /// Read-only view shared with the agent.
    memory: SharedMemory,
    /// Wake asynchronous waits and serialize run transitions.
    run_state: watch::Sender<AgentRunState>,
    /// Shared queue drained before preparing the next request.
    hints: PendingHints,
    /// The same router used by the application's hooks and tools.
    router: Arc<ResponseRouter>,
}

impl AgentHandle {
    /// Bind commands to the validated engine's existing resources.
    pub(super) fn new(
        memory: SharedMemory,
        hints: PendingHints,
        router: Arc<ResponseRouter>,
    ) -> Self {
        Self {
            worker_handle: None,
            memory,
            run_state: watch::channel(AgentRunState::Idle).0,
            hints,
            router,
        }
    }

    /// Inspect the conversation without owning the running agent.
    pub fn memory(&self) -> &SharedMemory {
        &self.memory
    }

    /// Enqueue a command or route an approval directly to its waiting tool.
    /// Replies wake the waiter immediately. A successful enqueue
    /// does not imply completion. Direct handles only accept input during a run.
    pub fn send(&self, command: UserCommand) -> Result<(), UserCommandError> {
        if let Some(worker_handle) = &self.worker_handle {
            // Linearize submissions with shutdown, releasing the lock before routing a reply.
            let mut input = worker_handle
                .input
                .lock()
                .map_err(|_| UserCommandError::Closed)?;
            let sender = input
                .as_ref()
                .filter(|tx| !tx.is_closed())
                .ok_or(UserCommandError::Closed)?;
            let queued = match command {
                UserCommand::Run(content) => WorkerCommand::Run(self.hints.reserve(content)?),
                UserCommand::ClearContext => WorkerCommand::ClearContext,
                UserCommand::CancelGeneration => WorkerCommand::CancelGeneration,
                UserCommand::Shutdown => {
                    input.take();
                    return Ok(());
                }
                UserCommand::InterventionResponse {
                    request_id,
                    response,
                } => {
                    drop(input);
                    return self.reply(request_id, response);
                }
            };
            return sender.send(queued).map_err(|_| UserCommandError::Closed);
        }
        match command {
            UserCommand::ClearContext | UserCommand::Shutdown => {
                return Err(UserCommandError::NotSpawned);
            }
            UserCommand::CancelGeneration => {
                self.cancel();
            }
            UserCommand::Run(content) => self.enqueue_content(content)?,
            UserCommand::InterventionResponse {
                request_id,
                response,
            } => {
                return self.reply(request_id, response);
            }
        }
        Ok(())
    }

    /// Hold the active session stable until the prompt has reserved its queue slot.
    fn enqueue_content(&self, content: crate::MessageContent) -> Result<(), UserCommandError> {
        let run_state = self.run_state.borrow();
        let AgentRunState::Running(session) = &*run_state else {
            return Err(UserCommandError::Inactive);
        };
        self.hints.enqueue(session, self.hints.reserve(content)?)?;
        Ok(())
    }

    /// Route a reply without consuming prompt capacity or holding the inbox lock.
    fn reply(
        &self,
        request_id: String,
        response: InterventionResponse,
    ) -> Result<(), UserCommandError> {
        if !matches!(*self.run_state.borrow(), AgentRunState::Running(_)) {
            return Err(UserCommandError::Inactive);
        }
        if !self.router.route(&request_id, response) {
            return Err(UserCommandError::InterventionUnavailable(request_id));
        }
        Ok(())
    }

    /// Request shutdown and await the same close result from any handle clone.
    /// Dropping this future does not interrupt shutdown once requested.
    /// Use [Self::shutdown_detailed] to inspect the underlying backend error.
    pub async fn shutdown(&self) -> Result<(), super::AgentError> {
        self.shutdown_detailed()
            .await
            .map_err(|failure| super::AgentError::Worker(failure.to_string()))
    }

    /// Request shutdown and retain the typed original failure and any cleanup
    /// error. Concurrent callers receive the same receipt. Dropping a waiter
    /// does not cancel shutdown. Direct agents must use Agent::close instead.
    pub async fn shutdown_detailed(&self) -> Result<(), Arc<WorkerFailure>> {
        let missing = |reason: &str| {
            Arc::new(WorkerFailure::from(super::AgentError::Worker(
                reason.to_owned(),
            )))
        };
        let worker = self
            .worker_handle
            .as_ref()
            .ok_or_else(|| missing("direct agents use Agent::close"))?;
        let mut finished = worker.finished.clone();
        // A fatal run or a different handle may already have closed the mailbox.
        let _ = self.send(UserCommand::Shutdown);
        let receipt = finished
            .wait_for(Option::is_some)
            .await
            .map_err(|_| missing("worker exited without a close receipt"))?;
        receipt
            .clone()
            .ok_or_else(|| missing("missing close receipt"))?
    }

    /// Queue accepted text during a managed turn, including its cancellation drain.
    pub(super) fn enqueue(
        &self,
        session: &SessionId,
        prompt: crate::memory::QueuedPrompt,
    ) -> Result<(), ContextError> {
        self.hints.enqueue(session, prompt)
    }

    /// Stop the current invocation once, releasing any pending approvals.
    pub(super) fn cancel(&self) {
        self.run_state.send_if_modified(|run_state| {
            if !matches!(run_state, AgentRunState::Running(_)) {
                return false;
            }
            // Prevent a late registration from blocking after the signal.
            self.router.suspend();
            *run_state = AgentRunState::Cancelling;
            true
        });
    }
    /// Reserve exclusive run ownership. Dropping the guard resets command state
    /// even when the run future is abandoned. Session recovery is independent.
    pub(super) fn begin(&self, session: &SessionId) -> Option<ActiveRun<'_>> {
        self.run_state
            .send_if_modified(|run_state| {
                if !matches!(run_state, AgentRunState::Idle) {
                    return false;
                }
                *run_state = AgentRunState::Running(session.clone());
                true
            })
            .then(|| ActiveRun(self))
    }

    /// Check the current invocation without retaining a watch guard.
    pub(super) fn stopping(&self) -> bool {
        matches!(*self.run_state.borrow(), AgentRunState::Cancelling)
    }

    /// Wake immediately on cancellation, including a signal sent before subscription.
    pub(super) async fn cancelled(&self) {
        let mut run_state = self.run_state.subscribe();
        // This sender remains alive throughout the wait.
        let _ = run_state
            .wait_for(|run_state| matches!(run_state, AgentRunState::Cancelling))
            .await;
    }
}

/// Release the run only after its terminal delivery, or on task cancellation.
pub(super) struct ActiveRun<'a>(&'a AgentHandle);

impl Drop for ActiveRun<'_> {
    fn drop(&mut self) {
        self.0.run_state.send_modify(|run_state| {
            if matches!(run_state, AgentRunState::Cancelling) {
                self.0.router.resume();
            }
            *run_state = AgentRunState::Idle;
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Buffered replies isolate routing from thread scheduling. A pending receiver
    /// must disconnect on cancellation and a fresh run must accept new approvals.
    #[test]
    fn cancellation_releases_approvals_and_next_run_routes_once()
    -> Result<(), Box<dyn std::error::Error>> {
        let router = Arc::new(ResponseRouter::new());
        let commands = AgentHandle::new(
            SharedMemory::default(),
            PendingHints::default(),
            router.clone(),
        );
        let session = SessionId::fresh();
        assert!(matches!(
            commands.send(UserCommand::Run("idle".into())),
            Err(UserCommandError::Inactive)
        ));
        let run = commands.begin(&session).ok_or("first run busy")?;
        let (pending, mut waiting) = tokio::sync::oneshot::channel();
        router.register("first".into(), pending);
        commands.send(UserCommand::CancelGeneration)?;
        assert!(matches!(
            waiting.try_recv(),
            Err(tokio::sync::oneshot::error::TryRecvError::Closed)
        ));
        assert!(commands.begin(&session).is_none());
        drop(run);
        let _next = commands.begin(&session).ok_or("next run busy")?;
        let (response, mut received) = tokio::sync::oneshot::channel();
        router.register("next".into(), response);
        let approve = || UserCommand::InterventionResponse {
            request_id: "next".into(),
            response: InterventionResponse {
                chosen: Some(0),
                custom_text: None,
            },
        };
        commands.send(approve())?;
        assert_eq!(received.try_recv()?.chosen, Some(0));
        assert!(matches!(
            commands.send(approve()),
            Err(UserCommandError::InterventionUnavailable(_))
        ));
        Ok(())
    }
}
