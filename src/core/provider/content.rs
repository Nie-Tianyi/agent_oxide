//! Ordered conversation inputs represented as a string or an array of blocks.
//! Construction and replay both reject empty arrays before they reach a session.
//! Only preview consumers should flatten blocks. Providers need the original order.

use super::{ContentError, Image};
use serde::{Deserialize, Serialize};
use std::{borrow::Cow, ops::Deref};

/// One element of a message, independent of provider wire format.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContentBlock {
    /// Literal text at this position.
    Text(String),
    /// A validated image reference or inline attachment.
    Image(Image),
}

impl ContentBlock {
    /// Construct a literal text fragment.
    pub fn text(value: impl Into<String>) -> Self {
        Self::Text(value.into())
    }
    /// Insert an image without copying its payload.
    pub fn image(image: Image) -> Self {
        Self::Image(image)
    }
}

/// An ordered sequence of one or more content blocks.
///
/// The type is public, so callers can use a validated value with [`MessageContent::Blocks`].
///
/// ```
/// use agent_oxide::{ContentBlock, MessageBlocks, MessageContent};
///
/// let blocks = MessageBlocks::try_from(vec![ContentBlock::text("Hello")])?;
/// let content = MessageContent::Blocks(blocks);
/// assert_eq!(content.text_preview(), "Hello");
/// # Ok::<(), agent_oxide::ContentError>(())
/// ```
///
/// The private field prevents callers from bypassing validation with the tuple constructor.
///
/// ```compile_fail
/// use agent_oxide::MessageBlocks;
/// let _ = MessageBlocks(vec![]);
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "Vec<ContentBlock>")]
pub struct MessageBlocks(
    /// Keeping the vector private prevents callers from clearing it after validation.
    Vec<ContentBlock>,
);

impl TryFrom<Vec<ContentBlock>> for MessageBlocks {
    type Error = ContentError;

    /// Take ownership of the blocks and reject empty vectors during construction and replay.
    fn try_from(blocks: Vec<ContentBlock>) -> Result<Self, Self::Error> {
        if blocks.is_empty() {
            return Err(ContentError("empty message block array"));
        }
        Ok(Self(blocks))
    }
}

impl Deref for MessageBlocks {
    type Target = [ContentBlock];

    /// Borrow the blocks as a read-only slice in their original order.
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// The content of one conversation turn.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    /// Plain text.
    Text(String),
    /// Ordered blocks validated by [`MessageContent::blocks`].
    ///
    /// This variant takes [`MessageBlocks`]. A raw `Vec` has the wrong type regardless of length.
    ///
    /// ```compile_fail
    /// use agent_oxide::MessageContent;
    /// let _ = MessageContent::Blocks(vec![]);
    /// ```
    Blocks(MessageBlocks),
}

impl MessageContent {
    /// Preserve block order and return [`ContentError`] for an empty vector.
    /// A single image is valid.
    pub fn blocks(blocks: Vec<ContentBlock>) -> Result<Self, ContentError> {
        MessageBlocks::try_from(blocks).map(Self::Blocks)
    }
    /// Borrow only a plain string, useful when matching system markers.
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(text) => Some(text),
            Self::Blocks(_) => None,
        }
    }
    /// Borrow the ordered fragments, if present.
    pub fn as_blocks(&self) -> Option<&[ContentBlock]> {
        match self {
            Self::Blocks(blocks) => Some(blocks),
            Self::Text(_) => None,
        }
    }
    /// Preserve text order and substitute a safe placeholder for each image.
    pub fn text_preview(&self) -> Cow<'_, str> {
        match self {
            Self::Text(text) => Cow::Borrowed(text),
            Self::Blocks(blocks) => Cow::Owned(
                blocks
                    .iter()
                    .map(|block| match block {
                        ContentBlock::Text(text) => text.as_str(),
                        ContentBlock::Image(_) => "[Image]",
                    })
                    .collect(),
            ),
        }
    }
    /// Move plain text out without a copy, flattening only for preview consumers.
    pub(crate) fn into_preview(self) -> String {
        match self {
            Self::Text(text) => text,
            blocks => blocks.text_preview().into_owned(),
        }
    }
    /// Count UTF-8 payload bytes, excluding transport framing and metadata.
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Text(text) => text.len(),
            Self::Blocks(blocks) => blocks
                .iter()
                .map(|block| match block {
                    ContentBlock::Text(text) => text.len(),
                    ContentBlock::Image(image) => image.byte_len(),
                })
                .sum(),
        }
    }
    /// Match only a plain-text marker, never a multimodal message.
    pub(crate) fn starts_with(&self, marker: &str) -> bool {
        self.as_text().is_some_and(|text| text.starts_with(marker))
    }
}

impl From<String> for MessageContent {
    /// Move owned prompt text into a message.
    fn from(text: String) -> Self {
        Self::Text(text)
    }
}
impl From<&str> for MessageContent {
    /// Copy a borrowed prompt into an owned message.
    fn from(text: &str) -> Self {
        Self::Text(text.to_owned())
    }
}

impl From<&String> for MessageContent {
    /// Preserve borrowed String calls when generic inputs prevent deref coercion.
    fn from(text: &String) -> Self {
        Self::Text(text.clone())
    }
}

impl PartialEq<&str> for MessageContent {
    /// Match plain text only, without flattening images.
    fn eq(&self, other: &&str) -> bool {
        self.as_text() == Some(*other)
    }
}
impl PartialEq<String> for MessageContent {
    /// Match an owned plain string.
    fn eq(&self, other: &String) -> bool {
        self.as_text() == Some(other.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Construction and replay must agree so that recorded sessions can be reopened.
    #[test]
    fn construction_and_replay_reject_empty_block_arrays() {
        assert!(MessageContent::blocks(Vec::new()).is_err());
        assert!(serde_json::from_str::<MessageBlocks>("[]").is_err());
        assert!(serde_json::from_str::<MessageContent>("[]").is_err());
    }

    /// The length check applies only to arrays. Empty text and single images keep their JSON format.
    #[test]
    fn empty_text_and_image_only_history_keep_their_json_format()
    -> Result<(), Box<dyn std::error::Error>> {
        let image = Image::from_file_id("file-1")?;
        for stored in [json!(""), json!([{"image": image}])] {
            let content: MessageContent = serde_json::from_value(stored.clone())?;
            assert_eq!(serde_json::to_value(content)?, stored);
        }
        Ok(())
    }
}
