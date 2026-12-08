//! LAPE (layer-level prompt embedding) store and resolver.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use safetensors::SafeTensors;

use crate::tokenizer::StateDict;

/// Prompt used by the upstream LAPE producer. Kept verbatim so layer strings
/// remain compatible with published stores.
pub const LAYER_PROMPT: &str = "Instruct: Represent the functional role of this PyTorch parameter tensor in its neural network (e.g. convolution weight, normalization bias, running statistic, attention projection, classifier) and its position in the architecture. Framework-specific wrapper names, naming-style differences and numeric indices are unimportant.\nQuery:";

/// Default LAPE width.
pub const LAPE_DIM: usize = 512;

/// A LAPE embedding matrix addressed by layer strings.
#[derive(Debug, Clone)]
pub struct LAPEStore {
    index: Vec<String>,
    rows: HashMap<String, usize>,
    embeddings: Vec<f32>,
    dim: usize,
}

impl LAPEStore {
    /// Load `lape_index.json` and `lape.safetensors` from a preprocessing
    /// directory.
    pub fn load(directory: &Path) -> Result<Self> {
        let index_path = directory.join("lape_index.json");
        let index: Vec<String> = serde_json::from_slice(
            &fs::read(&index_path).with_context(|| format!("reading {}", index_path.display()))?,
        )
        .with_context(|| format!("parsing {}", index_path.display()))?;

        let weights_path = directory.join("lape.safetensors");
        let bytes = fs::read(&weights_path)
            .with_context(|| format!("reading {}", weights_path.display()))?;
        let tensors = SafeTensors::deserialize(&bytes)?;
        let view = tensors
            .tensor("embeddings")
            .context("LAPE store has no 'embeddings' tensor")?;
        let dim = *view.shape().last().context("LAPE embeddings are empty")?;
        let embeddings: Vec<f32> = match view.dtype() {
            safetensors::Dtype::F32 => view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            safetensors::Dtype::F16 => view
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| half::f16::from_bits(u16::from_le_bytes(*b)).to_f32())
                .collect(),
            safetensors::Dtype::BF16 => view
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| half::bf16::from_bits(u16::from_le_bytes(*b)).to_f32())
                .collect(),
            other => bail!("LAPE embeddings must be F32/F16/BF16, got {other:?}"),
        };
        Self::from_parts(index, embeddings, dim)
    }

    /// Build a store from an index and row-major embeddings.
    pub fn from_parts(index: Vec<String>, embeddings: Vec<f32>, dim: usize) -> Result<Self> {
        if dim == 0 || !embeddings.len().is_multiple_of(dim) {
            bail!(
                "LAPE embeddings length {} is not a multiple of {dim}",
                embeddings.len()
            );
        }
        if embeddings.len() / dim != index.len() {
            bail!(
                "LAPE store has {} rows but index has {} entries",
                embeddings.len() / dim,
                index.len()
            );
        }
        let rows = index
            .iter()
            .enumerate()
            .map(|(i, text)| (text.clone(), i))
            .collect();
        Ok(Self {
            index,
            rows,
            embeddings,
            dim,
        })
    }

    /// Number of stored layer strings.
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// Whether the store is empty.
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// Embedding width.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Stored layer strings, in index order.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.index.iter().map(String::as_str)
    }

    /// Look up one layer string.
    pub fn lookup(&self, text: &str) -> Option<&[f32]> {
        let row = *self.rows.get(text)?;
        Some(&self.embeddings[row * self.dim..(row + 1) * self.dim])
    }
}

/// Resolve LAPE vectors for a state dict: explicit values first, then the
/// bundled store.
#[derive(Debug, Default)]
pub struct LAPEResolver {
    store: Option<LAPEStore>,
    cache: HashMap<String, Vec<f32>>,
}

impl LAPEResolver {
    pub fn new(store: Option<LAPEStore>) -> Self {
        Self {
            store,
            cache: HashMap::new(),
        }
    }

    /// Resolve one vector per floating, non-empty state-dict tensor.
    pub fn resolve(
        &mut self,
        state: &StateDict,
        supplied: Option<&HashMap<String, Vec<f32>>>,
    ) -> Result<HashMap<String, Vec<f32>>> {
        let mut out = supplied.cloned().unwrap_or_default();
        let mut missing = Vec::new();
        for entry in state
            .tensors
            .iter()
            .filter(|entry| entry.is_float() && entry.numel() > 0)
        {
            if out.contains_key(&entry.name) {
                continue;
            }
            let text = layer_string(&entry.name, &entry.shape);
            if let Some(values) = self.cache.get(&text) {
                out.insert(entry.name.clone(), values.clone());
                continue;
            }
            if let Some(values) = self.store.as_ref().and_then(|store| store.lookup(&text)) {
                let values = values.to_vec();
                self.cache.insert(text, values.clone());
                out.insert(entry.name.clone(), values);
            } else {
                missing.push(text);
            }
        }
        if let Some(text) = missing.first() {
            bail!(
                "missing LAPE embedding for {text:?}; pass an explicit lape mapping or install the checkpoint's LAPE store"
            );
        }
        Ok(out)
    }
}

/// Canonical layer string, matching the upstream Python format.
pub fn layer_string(key: &str, shape: &[usize]) -> String {
    format!("name: {key}, shape: {}", format_shape(shape))
}

/// Render a shape like a Python tuple: `()`, `(3,)`, `(2, 3)`.
pub fn format_shape(shape: &[usize]) -> String {
    match shape {
        [] => "()".into(),
        [only] => format!("({only},)"),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Keep the first `LAPE_DIM` values, cast to f32 and L2-normalize.
pub fn normalize_producer_embedding(values: &[f32]) -> Vec<f32> {
    normalize_signal(values, "LAPE embedding").unwrap_or_else(|_| vec![0.0; LAPE_DIM])
}

/// Normalize a LAPE vector and round it through fp16, matching the reference.
pub fn prepare_lape(values: &[f32]) -> Result<Vec<f32>> {
    let normalized = normalize_signal(values, "LAPE embedding")?;
    Ok(normalized
        .into_iter()
        .map(|v| half::f16::from_f32(v).to_f32())
        .collect())
}

/// Normalize a description vector without the fp16 round-trip.
pub fn prepare_description(values: &[f32]) -> Result<Vec<f32>> {
    normalize_signal(values, "description")
}

fn normalize_signal(values: &[f32], label: &str) -> Result<Vec<f32>> {
    if values.len() < LAPE_DIM || values[..LAPE_DIM].iter().any(|v| !v.is_finite()) {
        bail!("{label}: expected at least {LAPE_DIM} finite values");
    }
    let mut out = values[..LAPE_DIM].to_vec();
    let norm = out.iter().map(|v| v * v).sum::<f32>().sqrt();
    if !norm.is_finite() {
        bail!("{label}: non-finite norm");
    }
    if norm > 0.0 {
        for value in &mut out {
            *value /= norm;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_match_python_tuples() {
        assert_eq!(format_shape(&[]), "()");
        assert_eq!(format_shape(&[3]), "(3,)");
        assert_eq!(format_shape(&[2, 3]), "(2, 3)");
        assert_eq!(
            layer_string("a.weight", &[2, 3]),
            "name: a.weight, shape: (2, 3)"
        );
    }

    #[test]
    fn store_and_resolver() {
        let text = layer_string("w", &[2]);
        let store = LAPEStore::from_parts(vec![text.clone()], vec![1.0, 0.0], 2).unwrap();
        let state = StateDict::new(vec![crate::tokenizer::TensorEntry {
            name: "w".into(),
            shape: vec![2],
            dtype: safetensors::Dtype::F32,
            data: 0.0f32.to_le_bytes().repeat(2),
        }]);
        let mut resolver = LAPEResolver::new(Some(store));
        let got = resolver.resolve(&state, None).unwrap();
        assert_eq!(got["w"], vec![1.0, 0.0]);
    }
}
