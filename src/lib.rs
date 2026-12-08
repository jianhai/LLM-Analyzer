//! Distributed LLM inference analysis. See README.md for units and the JSON API.
pub use genz_core::{Result, unit};
mod adapters;
pub mod analysis;
pub mod api;
pub mod backend;
pub mod config;
mod deployment;
pub mod graph;
pub mod inference;
pub mod network;
mod presets;
mod registry;
