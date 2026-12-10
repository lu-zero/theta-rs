//! Weight tokenization: a state dict becomes fixed-width tokens plus
//! `(layer, row, col)` positions, and back.

use std::cmp::Ordering;

use anyhow::{Result, bail, ensure};
use half::{bf16, f16};
use safetensors::Dtype;

/// One state-dict tensor, kept as raw little-endian bytes.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorEntry {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
    pub data: Vec<u8>,
}

impl TensorEntry {
    /// Number of elements.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub(crate) fn is_float(&self) -> bool {
        matches!(
            self.dtype,
            Dtype::F32 | Dtype::F16 | Dtype::BF16 | Dtype::F64
        )
    }

    /// Floating values in row-major order.
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        let values: Vec<f32> = match self.dtype {
            Dtype::F32 => self
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            Dtype::F16 => self
                .data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f16::from_bits(u16::from_le_bytes(*b)).to_f32())
                .collect(),
            Dtype::BF16 => self
                .data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16::from_bits(u16::from_le_bytes(*b)).to_f32())
                .collect(),
            Dtype::F64 => self
                .data
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| f64::from_le_bytes(*b) as f32)
                .collect(),
            other => bail!("{}: unsupported floating dtype {other:?}", self.name),
        };
        ensure!(
            values.len() == self.numel(),
            "{}: {} values for {} elements",
            self.name,
            values.len(),
            self.numel()
        );
        Ok(values)
    }

    fn with_f32(&self, values: &[f32]) -> Result<Self> {
        ensure!(
            values.len() == self.numel(),
            "{}: {} values for {} elements",
            self.name,
            values.len(),
            self.numel()
        );
        let data = match self.dtype {
            Dtype::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            Dtype::F16 => values
                .iter()
                .flat_map(|v| f16::from_f32(*v).to_bits().to_le_bytes())
                .collect(),
            Dtype::BF16 => values
                .iter()
                .flat_map(|v| bf16::from_f32(*v).to_bits().to_le_bytes())
                .collect(),
            Dtype::F64 => values
                .iter()
                .flat_map(|v| (*v as f64).to_le_bytes())
                .collect(),
            other => bail!("{}: unsupported floating dtype {other:?}", self.name),
        };
        Ok(Self {
            name: self.name.clone(),
            shape: self.shape.clone(),
            dtype: self.dtype,
            data,
        })
    }
}

/// An insertion-ordered state dict.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct StateDict {
    pub tensors: Vec<TensorEntry>,
}

impl StateDict {
    pub fn new(tensors: Vec<TensorEntry>) -> Self {
        Self { tensors }
    }

    /// Look up one tensor by name.
    pub fn get(&self, name: &str) -> Option<&TensorEntry> {
        self.tensors.iter().find(|entry| entry.name == name)
    }

    /// The tokenizer's layer domain: floating, non-empty tensors in order.
    pub fn layers(&self) -> impl Iterator<Item = &TensorEntry> {
        self.tensors
            .iter()
            .filter(|entry| entry.is_float() && entry.numel() > 0)
    }
}

/// Tokenized weights in row-major `[tokens, 256]` form.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenizedWeights {
    pub tokens: Vec<f32>,
    pub mask: Vec<bool>,
    /// `(layer, row, col)` per token.
    pub positions: Vec<[i32; 3]>,
    pub width: usize,
}

impl TokenizedWeights {
    /// Number of tokens.
    pub fn rows(&self) -> usize {
        self.positions.len()
    }

    /// Token rows that contain at least one real value.
    pub fn valid_rows(&self) -> Vec<bool> {
        self.mask
            .chunks_exact(self.width)
            .map(|row| row.iter().any(|v| *v))
            .collect()
    }
}

/// Theta's weight tokenizer.
#[derive(Debug, Clone, Copy)]
pub struct ThetaTokenizer {
    pub token_width: usize,
    /// Row widths at or below this are packed as one flat stream.
    pub pack_max_row_width: usize,
}

impl Default for ThetaTokenizer {
    fn default() -> Self {
        Self {
            token_width: 256,
            pack_max_row_width: 2,
        }
    }
}

#[derive(Debug)]
struct LayerSlice {
    tokens: Vec<f32>,
    mask: Vec<bool>,
    structure: Vec<[i32; 4]>,
}

impl ThetaTokenizer {
    pub fn tokenize(&self, state: &StateDict) -> Result<TokenizedWeights> {
        let slices = self.slice_state(state)?;
        let mut tokens = Vec::new();
        let mut mask = Vec::new();
        let mut positions = Vec::new();
        for slice in slices {
            tokens.extend(slice.tokens);
            mask.extend(slice.mask);
            positions.extend(slice.structure.iter().map(|s| [s[1], s[2], s[3]]));
        }
        Ok(TokenizedWeights {
            tokens,
            mask,
            positions,
            width: self.token_width,
        })
    }

    /// Rebuild a state dict from model tokens. Non-floating and empty entries
    /// are copied unchanged from `reference`.
    pub fn detokenize(
        &self,
        tokens: &[f32],
        mask: &[bool],
        positions: &[[i32; 3]],
        reference: &StateDict,
    ) -> Result<StateDict> {
        let reference_slices = self.slice_state(reference)?;
        let structure: Vec<[i32; 4]> = reference_slices
            .iter()
            .flat_map(|s| s.structure.iter().copied())
            .collect();
        ensure!(
            tokens.len() == mask.len() && mask.len() == structure.len() * self.token_width,
            "token/mask size mismatch"
        );
        ensure!(
            positions.len() == structure.len(),
            "{} positions for {} reference tokens",
            positions.len(),
            structure.len()
        );
        for (pos, s) in positions.iter().zip(&structure) {
            ensure!(
                *pos == [s[1], s[2], s[3]],
                "positions do not follow the reference structure"
            );
        }

        let mut per_layer: Vec<Vec<f32>> = vec![Vec::new(); reference_slices.len()];
        let mut order: Vec<usize> = (0..structure.len()).collect();
        order.sort_by(|a, b| cmp_structure(structure[*a], structure[*b]));

        for idx in order {
            let s = structure[idx];
            let layer = s[1] as usize;
            let base = idx * self.token_width;
            for j in 0..self.token_width {
                if mask[base + j] {
                    per_layer[layer].push(tokens[base + j]);
                }
            }
        }

        let mut out = reference.clone();
        let mut layers = per_layer.iter();
        for entry in out
            .tensors
            .iter_mut()
            .filter(|entry| entry.is_float() && entry.numel() > 0)
        {
            let values = layers.next().expect("layer domain desynchronized");
            ensure!(
                values.len() == entry.numel(),
                "{}: rebuilt {} values for {} elements",
                entry.name,
                values.len(),
                entry.numel()
            );
            *entry = entry.with_f32(values)?;
        }
        debug_assert!(layers.next().is_none(), "more layers than float tensors");
        Ok(out)
    }

    fn slice_state(&self, state: &StateDict) -> Result<Vec<LayerSlice>> {
        let mut out = Vec::new();
        let mut global = 0i32;
        for (layer, entry) in state.layers().enumerate() {
            let layer = layer as i32;
            let values = entry.to_f32()?;
            let rows = if entry.shape.len() <= 1 {
                1
            } else {
                entry.shape[0]
            };
            ensure!(rows > 0, "{}: empty first dimension", entry.name);
            let cols = values.len() / rows;
            let slice = if cols <= self.pack_max_row_width {
                self.slice_packed(&values, layer, global)
            } else {
                self.slice_wide(rows, cols, &values, layer, global)?
            };
            global += slice.structure.len() as i32;
            out.push(slice);
        }
        if out.is_empty() {
            bail!("state dict contains no non-empty floating tensors");
        }
        Ok(out)
    }

    fn slice_wide(
        &self,
        channels: usize,
        features: usize,
        values: &[f32],
        layer: i32,
        global: i32,
    ) -> Result<LayerSlice> {
        let per_channel = features.div_ceil(self.token_width);
        let mut tokens = Vec::with_capacity(channels * per_channel * self.token_width);
        let mut mask = Vec::with_capacity(tokens.capacity());
        let mut structure = Vec::with_capacity(channels * per_channel);
        let mut idx = global;
        for channel in 0..channels {
            let row = &values[channel * features..(channel + 1) * features];
            for t in 0..per_channel {
                let start = t * self.token_width;
                let take = (features - start).min(self.token_width);
                tokens.extend_from_slice(&row[start..start + take]);
                tokens.resize(tokens.len() + self.token_width - take, 0.0);
                mask.extend((0..self.token_width).map(|j| j < take));
                structure.push([idx, layer, channel as i32, t as i32]);
                idx += 1;
            }
        }
        Ok(LayerSlice {
            tokens,
            mask,
            structure,
        })
    }

    fn slice_packed(&self, values: &[f32], layer: i32, global: i32) -> LayerSlice {
        let n_tokens = values.len().div_ceil(self.token_width);
        let mut tokens = Vec::with_capacity(n_tokens * self.token_width);
        let mut mask = Vec::with_capacity(tokens.capacity());
        let mut structure = Vec::with_capacity(n_tokens);
        for t in 0..n_tokens {
            let start = t * self.token_width;
            let take = (values.len() - start).min(self.token_width);
            tokens.extend_from_slice(&values[start..start + take]);
            tokens.resize(tokens.len() + self.token_width - take, 0.0);
            mask.extend((0..self.token_width).map(|j| j < take));
            structure.push([global + t as i32, layer, t as i32, 0]);
        }
        LayerSlice {
            tokens,
            mask,
            structure,
        }
    }
}

fn cmp_structure(a: [i32; 4], b: [i32; 4]) -> Ordering {
    a[1].cmp(&b[1])
        .then(a[2].cmp(&b[2]))
        .then(a[3].cmp(&b[3]))
        .then(a[0].cmp(&b[0]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_entry(name: &str, shape: &[usize], values: &[f32]) -> TensorEntry {
        TensorEntry {
            name: name.into(),
            shape: shape.to_vec(),
            dtype: Dtype::F32,
            data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    #[test]
    fn wide_and_packed_round_trip() {
        let weight: Vec<f32> = (0..6).map(|i| i as f32).collect();
        let bias = vec![1.5f32, -2.0];
        let state = StateDict::new(vec![
            f32_entry("w", &[2, 3], &weight),
            f32_entry("b", &[2], &bias),
        ]);
        let tok = ThetaTokenizer::default();
        let encoded = tok.tokenize(&state).unwrap();
        assert_eq!(encoded.rows(), 3);
        let decoded = tok
            .detokenize(&encoded.tokens, &encoded.mask, &encoded.positions, &state)
            .unwrap();
        assert_eq!(decoded, state);
    }

    #[test]
    fn non_float_and_empty_tensors_stay_out_of_the_layer_domain() {
        let mut i8_entry = f32_entry("i8", &[2], &[]);
        i8_entry.dtype = Dtype::I8;
        i8_entry.data = vec![7, 9];
        let state = StateDict::new(vec![
            f32_entry("w", &[1, 2], &[1.0, 2.0]),
            i8_entry,
            f32_entry("empty", &[0], &[]),
        ]);
        let tok = ThetaTokenizer::default();
        let encoded = tok.tokenize(&state).unwrap();
        assert_eq!(encoded.rows(), 1);
        let decoded = tok
            .detokenize(&encoded.tokens, &encoded.mask, &encoded.positions, &state)
            .unwrap();
        assert_eq!(decoded, state);
    }

    #[test]
    fn scalar_and_long_bias_round_trip() {
        let state = StateDict::new(vec![
            f32_entry("s", &[], &[3.0]),
            f32_entry("b", &[300], &(0..300).map(|i| i as f32).collect::<Vec<_>>()),
        ]);
        let tok = ThetaTokenizer::default();
        let encoded = tok.tokenize(&state).unwrap();
        let decoded = tok
            .detokenize(&encoded.tokens, &encoded.mask, &encoded.positions, &state)
            .unwrap();
        assert_eq!(decoded, state);
    }
}
