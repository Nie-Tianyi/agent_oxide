//! Route each UI response to one asynchronous waiter. Registration and
//! removal hold the map lock briefly. Send and wake receivers after unlocking.

use std::collections::HashMap;
use std::sync::Mutex;
use tokio::sync::oneshot;

use super::InterventionResponse;

/// Owns pending responses until delivery, withdrawal or run cancellation.
pub struct ResponseRouter {
    /// Prevent a racing registration from blocking after cancellation.
    suspended: std::sync::atomic::AtomicBool,
    /// Each ID accepts at most one reply.
    senders: Mutex<HashMap<String, oneshot::Sender<InterventionResponse>>>,
}

impl ResponseRouter {
    /// Creates an empty router.
    pub fn new() -> Self {
        Self {
            suspended: std::sync::atomic::AtomicBool::new(false),
            senders: Mutex::new(HashMap::new()),
        }
    }

    /// Reserve an unused ID. On conflict keep the original waiter and
    /// return false, as for cancellation or a poisoned router.
    pub fn register(&self, request_id: String, tx: oneshot::Sender<InterventionResponse>) -> bool {
        let Ok(mut senders) = self.senders.lock() else {
            tracing::error!("response router lock poisoned");
            return false;
        };
        if self.suspended.load(std::sync::atomic::Ordering::Acquire) {
            return false;
        }
        let std::collections::hash_map::Entry::Vacant(slot) = senders.entry(request_id) else {
            return false;
        };
        slot.insert(tx);
        true
    }

    /// Disconnect outstanding approvals and reject new registrations while draining.
    pub fn suspend(&self) {
        self.suspended
            .store(true, std::sync::atomic::Ordering::Release);
        if let Ok(mut senders) = self.senders.lock() {
            let pending = std::mem::take(&mut *senders);
            drop(senders);
            drop(pending);
        }
    }

    /// Allow new requests after the previous run has fully stopped.
    pub fn resume(&self) {
        self.suspended
            .store(false, std::sync::atomic::Ordering::Release)
    }

    /// Remove the sender for `request_id` without delivering a response.
    ///
    /// Called by the requester on timeout or cancellation.  No-op if no
    /// sender is registered (e.g. the application already routed the response),
    /// or if the router lock is poisoned.
    pub fn unregister(&self, request_id: &str) {
        let Ok(mut senders) = self.senders.lock() else {
            tracing::error!("response router lock poisoned — intervention routing disabled");
            return;
        };
        let pending = senders.remove(request_id);
        drop(senders);
        drop(pending);
    }

    /// Route a response to the requester identified by `request_id`.
    ///
    /// Returns `true` if the response was successfully delivered, `false`
    /// if no sender was registered, the receiver has been dropped, or
    /// the router lock is poisoned.
    ///
    /// Sending wakes the waiter without waiting for it to poll.
    pub fn route(&self, request_id: &str, response: InterventionResponse) -> bool {
        let sender = {
            let Ok(mut senders) = self.senders.lock() else {
                tracing::error!("response router lock poisoned — intervention routing disabled");
                return false;
            };
            senders.remove(request_id)
        };

        match sender {
            Some(tx) => tx.send(response).is_ok(),
            None => false,
        }
    }
}

impl Default for ResponseRouter {
    fn default() -> Self {
        Self::new()
    }
}

// ── Request ID generation ─────────────────────────────────────────────────

/// Generate a unique request identifier for intervention prompts.
///
/// Uses an atomic counter for uniqueness within a session — not a UUID v4
/// (which would require randomness per RFC 4122), but sufficient for
/// correlating intervention requests and responses.
pub fn next_request_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("req-{id:016x}")
}

// ── Tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    #[test]
    fn suspension_disconnects_existing_and_racing_approvals() {
        let router = super::ResponseRouter::new();
        let (tx, rx) = oneshot::channel();
        router.register("pending".into(), tx);
        router.suspend();
        let (tx, late) = oneshot::channel();
        router.register("late".into(), tx);
        for mut receiver in [rx, late] {
            assert!(matches!(
                receiver.try_recv(),
                Err(oneshot::error::TryRecvError::Closed)
            ));
        }
        router.resume();
        let (tx, mut next) = oneshot::channel();
        router.register("next".into(), tx);
        assert!(matches!(
            next.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
    }

    use super::*;

    fn make_response(chosen: Option<usize>) -> InterventionResponse {
        InterventionResponse {
            chosen,
            custom_text: None,
        }
    }

    #[test]
    fn test_new_router_is_empty() {
        let router = ResponseRouter::new();
        // routing to unknown id should return false
        assert!(!router.route("nonexistent", make_response(Some(0))));
    }

    #[test]
    fn test_register_and_route() {
        let router = ResponseRouter::new();
        // Delivery must succeed before the receiver is polled.
        let (tx, mut rx) = oneshot::channel();

        router.register("test-1".into(), tx);
        let delivered = router.route("test-1", make_response(Some(2)));

        assert!(delivered);
        assert!(matches!(rx.try_recv(), Ok(response) if response.chosen == Some(2)));
    }

    #[test]
    fn test_route_removes_entry() {
        let router = ResponseRouter::new();
        let (tx, _rx) = oneshot::channel();

        router.register("test-2".into(), tx);
        let _ = router.route("test-2", make_response(Some(0)));

        // second route to same id should return false
        assert!(!router.route("test-2", make_response(Some(1))));
    }

    #[test]
    fn test_unregister_before_route_prevents_delivery() {
        let router = ResponseRouter::new();
        let (tx, _rx) = oneshot::channel();

        router.register("test-3".into(), tx);
        router.unregister("test-3");

        assert!(!router.route("test-3", make_response(Some(0))));
    }

    #[test]
    fn test_route_on_dropped_receiver() {
        let router = ResponseRouter::new();
        let (tx, rx) = oneshot::channel();

        router.register("test-4".into(), tx);
        drop(rx); // receiver gone

        let delivered = router.route("test-4", make_response(Some(0)));
        assert!(!delivered);
    }

    /// A caller reusing a pending ID must not disconnect unrelated requests.
    #[test]
    fn duplicate_registration_preserves_the_first_waiter_and_router() {
        let router = ResponseRouter::new();
        let (first, mut original) = oneshot::channel();
        let (duplicate, mut rejected) = oneshot::channel();
        assert!(router.register("dup".into(), first));
        assert!(!router.register("dup".into(), duplicate));
        assert!(matches!(
            rejected.try_recv(),
            Err(oneshot::error::TryRecvError::Closed)
        ));
        assert!(router.route("dup", make_response(Some(1))));
        assert!(matches!(original.try_recv(), Ok(reply) if reply.chosen == Some(1)));
        let (other, _receiver) = oneshot::channel();
        assert!(router.register("other".into(), other));
        assert!(router.route("other", make_response(None)));
    }

    #[test]
    fn test_next_request_id_is_unique() {
        let a = next_request_id();
        let b = next_request_id();
        assert_ne!(a, b);
    }
}
