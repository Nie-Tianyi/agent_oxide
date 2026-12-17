//! Core framework — the engine layer (layer 3 in the four-layer architecture).

pub mod deepseek;
pub mod engine;
pub mod events;
pub mod in_ram;
pub mod jsonl;
pub mod memory;
pub mod observability;
pub mod persistence;
pub mod provider;
#[cfg(feature = "persistence-sqlite")]
pub mod sqlite;
pub mod tools;
pub mod util;
