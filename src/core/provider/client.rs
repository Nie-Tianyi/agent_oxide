use futures_util::stream::BoxStream;

use super::error::ProviderError;
use super::request::CompletionRequest;
use super::response::CompletionResponse;
use super::stream::StreamChunk;

/// Abstraction over an LLM provider.
///
/// Implementations handle provider-specific HTTP details, authentication,
/// and wire-protocol parsing. The rest of the agent framework only depends
/// on this trait — never on a concrete provider type.
///
/// Apply `#[agent_oxide::async_trait]` to provider implementations. Hooks can
/// borrow any provider as `&dyn LLMClient` for auxiliary calls.
#[crate::async_trait]
pub trait LLMClient: Send + Sync {
    /// Send a non-streaming completion request.
    async fn generate(&self, req: CompletionRequest) -> Result<CompletionResponse, ProviderError>;

    /// Send a streaming completion request.
    ///
    /// Returns a [`BoxStream`] that yields chunks as they arrive.
    async fn stream(
        &self,
        req: CompletionRequest,
    ) -> Result<BoxStream<'static, Result<StreamChunk, ProviderError>>, ProviderError>;
}
