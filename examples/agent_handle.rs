//! Send two separate turns to a managed agent using one event receiver.
//! Requires DEEPSEEK_API. The two requests use the same conversation history.

use agent_oxide::{Agent, AgentEvent, DeepSeekClient, UserCommand};
use std::error::Error;

/// Run each prompt once and report either the terminal failure or a clean shutdown.
#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let client = DeepSeekClient::new(std::env::var("DEEPSEEK_API")?);
    let agent = Agent::builder(client, "deepseek-chat").build()?;
    let (handle, mut events) = agent.spawn()?;

    // A real UI can send Run again while this task is consuming the stream.
    let conversation: Result<(), Box<dyn Error>> = async {
        for prompt in ["Suggest one short Rust project name.", "Why that name?"] {
            handle.send(UserCommand::Run(prompt.into()))?;
            loop {
                match events.recv().await.ok_or("worker closed before Done")? {
                    AgentEvent::RunCompleted { answer } => println!("{answer}"),
                    AgentEvent::RunFailed { error } => return Err(error.into()),
                    AgentEvent::Cancelled => return Err("turn cancelled".into()),
                    AgentEvent::Done => break,
                    _ => {}
                }
            }
        }
        Ok(())
    }
    .await;
    handle.shutdown().await?;
    conversation
}
