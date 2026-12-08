//! Checkpoint conversion utilities for Theta safetensors files.

use std::path::Path;

use anyhow::Result;

/// Read a Theta checkpoint's tensor names and shapes without loading data.
pub fn inspect_checkpoint(path: &Path) -> Result<Vec<(String, Vec<usize>)>> {
    let bytes = std::fs::read(path)?;
    let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
    let mut out: Vec<(String, Vec<usize>)> = tensors
        .tensors()
        .into_iter()
        .map(|(name, view)| (name, view.shape().to_vec()))
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}
