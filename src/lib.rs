//! Distributed LLM inference analysis. See README.md for units and the JSON API.
pub type Result<T> = std::result::Result<T, String>;
pub mod analysis;
pub mod api;
pub mod backend;
pub mod config;
pub mod graph;
pub mod inference;
pub mod network;
pub mod unit;
