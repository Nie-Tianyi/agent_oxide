//! Import a trusted v1 snapshot once. The caller supplies both paths and
//! retains the source file. This example never runs a model or a tool.
use agent_oxide::{
    jsonl::JsonlStore,
    persistence::{StoreError, import_legacy_json},
};
use std::{path::PathBuf, sync::Arc};

/// Report the stable ID only after close. Invalid input and I/O failures
/// propagate to the shell. A duplicate leaves the existing session untouched.
#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let paths = std::env::args_os()
        .skip(1)
        .map(PathBuf::from)
        .collect::<Vec<_>>();
    let [source, destination] = paths.as_slice() else {
        return Err("usage: import_legacy <snapshot.json> <session-directory>".into());
    };
    let store = Arc::new(JsonlStore::new(destination));
    match import_legacy_json(store, source).await {
        Ok(session) => {
            let id = session.id();
            session.close().await?;
            println!("Imported partial history into {}", id.as_str());
        }
        Err(StoreError::Exists(id)) => println!("Already present as {}", id.as_str()),
        Err(error) => return Err(error.into()),
    }
    Ok(())
}
