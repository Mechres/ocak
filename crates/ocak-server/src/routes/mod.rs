//! HTTP handlers, grouped by API surface.

mod admin;
mod anthropic;
mod attachments;
mod audio;
mod chats;
mod hf;
mod openai;

pub(crate) use admin::*;
pub(crate) use anthropic::*;
pub(crate) use attachments::*;
pub(crate) use audio::*;
pub(crate) use chats::*;
pub(crate) use hf::*;
pub(crate) use openai::*;
