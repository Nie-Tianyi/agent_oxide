//! # Session recording and replay
//!
//! Attach a [Session] to record engine-managed messages. Keep the store alive
//! across agent shutdown. Close the agent before reopening its session.
//! Versioned edits retain original bodies for inspection after compaction.
//!
//! ```no_run
//! use agent_oxide::{Agent,LLMClient,Message,Role,in_ram::InRAMStore};
//! use agent_oxide::persistence::{Session,load_trajectory};
//! use std::sync::Arc;
//!
//! async fn run_once(client:impl LLMClient)->Result<(),Box<dyn std::error::Error>>{
//!     let store=Arc::new(InRAMStore::new());
//!     let session=Session::create_with_messages(store.clone(),
//!         vec![Message::new(Role::System,"Answer briefly.")]).await?;
//!     let id=session.id();
//!     let agent=Agent::builder(client,"model").session(session).build()?;
//!     let outcome=agent.run("Hello").await;
//!     let shutdown=agent.close().await;
//!     if let Err(error)=&shutdown { eprintln!("Session close failed: {error}"); }
//!     let answer=outcome?;
//!     shutdown?;
//!     let history=load_trajectory(store.as_ref(),id.clone()).await?;
//!     let restored=Session::open(store,id).await?;
//!     assert_eq!(restored.memory().messages(),history.restore_memory()?.messages());
//!     restored.close().await?;
//!     Ok(())
//! }
//! ```

mod archive;
mod contract;
pub use archive::{BodyPolicy, HistoryOrigin, import_legacy_json};
mod replay;
mod session;
pub(crate) mod wire;
pub use contract::*;
pub use replay::{PendingCall, Trajectory, load_trajectory, restore_memory};
pub use session::Session;

#[cfg(test)]
pub(crate) mod tests;
