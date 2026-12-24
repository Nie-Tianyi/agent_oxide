//! Run with DEEPSEEK_API set and a local JPEG, PNG, GIF or WebP path.
//! The supplied file is sent to DeepSeek. No persistent session is created.

use agent_oxide::prelude::*;

/// Read one local image, request a description and close the agent even on failure.
/// File, configuration, validation and provider errors propagate to the caller.
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("usage: cargo run --example deepseek_vision -- <image>")?;
    let client = DeepSeekClient::new(std::env::var("DEEPSEEK_API")?);
    let bytes = tokio::fs::read(path).await?;
    let image = Image::from_bytes(&bytes)?.with_detail(ImageDetail::Auto)?;
    let prompt = MessageContent::blocks(vec![
        ContentBlock::text("Describe this image and transcribe any visible labels."),
        ContentBlock::image(image),
    ])?;
    let agent = Agent::builder(client, "deepseek-flash").build()?;
    let answer = agent.run(prompt).await;
    let closed = agent.close().await;
    println!("{}", answer?);
    closed?;
    Ok(())
}
