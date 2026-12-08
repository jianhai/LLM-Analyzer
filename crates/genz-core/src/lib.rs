//! In-memory LLM inference analysis over resolved configurations.
pub type Result<T> = std::result::Result<T, String>;
pub mod analysis;
pub mod config;
pub mod deployment;
pub mod graph;
pub mod network;
mod schema;
pub mod timing;
pub mod unit;
