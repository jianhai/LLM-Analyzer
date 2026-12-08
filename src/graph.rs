//! Name-based graph constructors for the public application API.
use crate::{
    Result,
    config::{Model, Request},
};
pub use genz_core::graph::{EmbeddingRow, Layer, embedding_rows, read_csv, write_csv};

pub fn generate(r: &Request, scope: &str) -> Result<Vec<Layer>> {
    Ok(generate_with_stage_ends(r, scope)?.0)
}

pub(crate) fn generate_with_stage_ends(
    r: &Request,
    scope: &str,
) -> Result<(Vec<Layer>, Vec<usize>)> {
    r.validate()?;
    let model = Model::resolve(&r.model)?;
    genz_core::graph::generate_with_stage_ends(&model.into(), &r.graph_options(), scope)
}

pub fn component(r: &Request, name: &str) -> Result<Vec<Layer>> {
    r.validate()?;
    component_for_model(&Model::resolve(&r.model)?, r, name)
}

pub fn component_for_model(m: &Model, r: &Request, name: &str) -> Result<Vec<Layer>> {
    genz_core::graph::component_for_model(&m.clone().into(), &r.graph_options(), name)
}
