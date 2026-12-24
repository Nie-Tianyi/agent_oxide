//! Ordered conversation inputs represented as a string or an array of blocks.
//! Only preview consumers should flatten blocks. Providers need the original order.

use super::{ContentError, Image};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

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

/// The content of one conversation turn.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    /// Plain text.
    Text(String),
    /// Ordered input fragments. Prefer [Self::blocks] to reject empty input.
    Blocks(#[serde(deserialize_with = "read_blocks")] Vec<ContentBlock>),
}

/// Reject corrupt history before an empty block list can enter memory.
fn read_blocks<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<ContentBlock>, D::Error> {
    let blocks = Vec::<ContentBlock>::deserialize(deserializer)?;
    if blocks.is_empty() {
        return Err(serde::de::Error::custom("empty message block array"));
    }
    Ok(blocks)
}

impl MessageContent {
    /// Reject an empty array. An image alone is valid.
    pub fn blocks(blocks: Vec<ContentBlock>) -> Result<Self, ContentError> {
        if blocks.is_empty() {
            return Err(ContentError("empty message block array"));
        }
        Ok(Self::Blocks(blocks))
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
