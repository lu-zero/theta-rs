//! End-to-end Theta pipeline: weights -> tokens -> latent -> tokens -> weights.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use burn_tensor::{Device, Tensor, TensorData};

use crate::{
    checkpoint::load_checkpoint,
    config::ThetaConfig,
    lape::{LAPEResolver, LAPEStore, prepare_lape},
    model::autoencoder::ThetaAutoEncoder,
    tokenizer::{StateDict, ThetaTokenizer, TokenizedWeights},
    windowing::{TokenWindow, make_windows, stitch_windows},
};

/// Released Theta pipelines use 2048-token windows.
pub const WINDOW_SIZE: usize = 2048;

/// Prepared tensors for one encode/decode window.
pub struct PreparedThetaInput {
    pub tokenized: TokenizedWeights,
    pub tokens: Tensor<3>,
    pub positions: Tensor<3>,
    pub lape: Tensor<3>,
}

/// A checkpoint-backed Theta encoder/decoder.
pub struct ThetaPipeline {
    pub config: ThetaConfig,
    pub model: ThetaAutoEncoder,
    pub tokenizer: ThetaTokenizer,
    pub resolver: LAPEResolver,
    pub device: Device,
    /// Token window used by [`Self::prepare_windows`].
    pub window_size: usize,
}

impl ThetaPipeline {
    /// Load `model/config.json`, `model/model.safetensors` and, if present,
    /// the LAPE store from `preprocessing/`.
    pub fn from_checkpoint(directory: &Path, device: &Device) -> Result<Self> {
        Self::from_checkpoint_inner(directory, device, true)
    }

    /// Load a checkpoint without touching its LAPE store.
    pub fn from_checkpoint_without_lape(directory: &Path, device: &Device) -> Result<Self> {
        Self::from_checkpoint_inner(directory, device, false)
    }

    fn from_checkpoint_inner(directory: &Path, device: &Device, load_lape: bool) -> Result<Self> {
        let checkpoint = load_checkpoint(directory)?;
        let model =
            ThetaAutoEncoder::from_state_dict(&checkpoint.config, &checkpoint.state, device)?;
        let preprocessing = directory.join("preprocessing");
        let store = if load_lape
            && preprocessing.join("lape_index.json").is_file()
            && preprocessing.join("lape.safetensors").is_file()
        {
            Some(LAPEStore::load(&preprocessing)?)
        } else {
            None
        };
        Ok(Self {
            config: checkpoint.config,
            model,
            tokenizer: ThetaTokenizer::default(),
            resolver: LAPEResolver::new(store),
            device: device.clone(),
            window_size: WINDOW_SIZE,
        })
    }

    /// Override the token window size (useful for cheaper refinement).
    pub fn with_window_size(mut self, window_size: usize) -> Self {
        self.window_size = window_size.max(1);
        self
    }

    /// Tokenize a state dict, split it into windows and resolve LAPE vectors.
    pub fn prepare_windows(
        &mut self,
        state: &StateDict,
        lape: Option<&HashMap<String, Vec<f32>>>,
    ) -> Result<Vec<PreparedThetaInput>> {
        let tokenized = self.tokenizer.tokenize(state)?;
        let windows = make_windows(&tokenized, self.window_size);
        let lape_by_key = self.resolver.resolve(state, lape)?;
        let mut normalized: HashMap<String, Vec<f32>> = HashMap::new();
        for (name, values) in lape_by_key {
            let values =
                prepare_lape(&values).with_context(|| format!("normalizing LAPE for {name}"))?;
            normalized.insert(name, values);
        }
        let layer_names: Vec<&str> = state
            .tensors
            .iter()
            .filter(|entry| entry.is_float() && entry.numel() > 0)
            .map(|entry| entry.name.as_str())
            .collect();

        let mut out = Vec::with_capacity(windows.len());
        for window in windows {
            let rows = window.positions.len();
            let mut lape_values = Vec::with_capacity(rows * 512);
            let mut position_values = Vec::with_capacity(rows * 3);
            for (row, position) in window.positions.iter().enumerate() {
                let layer = position[0] as usize;
                let name = layer_names.get(layer).copied().ok_or_else(|| {
                    anyhow::anyhow!("token row {row}: layer {layer} has no tensor")
                })?;
                let vector = normalized
                    .get(name)
                    .ok_or_else(|| anyhow::anyhow!("missing LAPE vector for {name}"))?;
                lape_values.extend_from_slice(vector);
                position_values.extend(position.iter().map(|v| *v as f32));
            }

            let width = self.tokenizer.token_width;
            let tokens = Tensor::<3>::from_data(
                TensorData::new(window.tokens.clone(), [1, rows, width]),
                &self.device,
            );
            let positions = Tensor::<3>::from_data(
                TensorData::new(position_values, [1, rows, 3]),
                &self.device,
            );
            let lape =
                Tensor::<3>::from_data(TensorData::new(lape_values, [1, rows, 512]), &self.device);
            out.push(PreparedThetaInput {
                tokenized: TokenizedWeights {
                    tokens: window.tokens,
                    mask: window.mask,
                    positions: window.positions,
                    width,
                },
                tokens,
                positions,
                lape,
            });
        }
        Ok(out)
    }

    /// Encode one prepared window to `[1, tokens, 128]` latents.
    pub fn encode(&self, input: &PreparedThetaInput) -> Tensor<3> {
        self.model.encode(
            input.tokens.clone(),
            input.positions.clone(),
            input.lape.clone(),
        )
    }

    /// Decode one window's latents back to weight tokens.
    pub fn decode(
        &self,
        latents: Tensor<3>,
        input: &PreparedThetaInput,
        description: Option<Tensor<3>>,
    ) -> Tensor<3> {
        self.model.decode(
            latents,
            input.positions.clone(),
            input.lape.clone(),
            description,
        )
    }

    /// Encode and decode every window, then rebuild the state dict.
    pub fn roundtrip(
        &mut self,
        state: &StateDict,
        lape: Option<&HashMap<String, Vec<f32>>>,
    ) -> Result<StateDict> {
        let prepared = self.prepare_windows(state, lape)?;
        let mut decoded_windows = Vec::with_capacity(prepared.len());
        for input in &prepared {
            let latents = self.encode(input);
            let decoded = self.decode(latents, input, None);
            let values: Vec<f32> = decoded.into_data().try_to_vec()?;
            if values.len() != input.tokenized.tokens.len() {
                bail!(
                    "decoded {} values for {} input values",
                    values.len(),
                    input.tokenized.tokens.len()
                );
            }
            decoded_windows.push(TokenWindow {
                tokens: values,
                mask: input.tokenized.mask.clone(),
                positions: input.tokenized.positions.clone(),
            });
        }
        let stitched = stitch_windows(&decoded_windows, self.tokenizer.token_width);
        self.tokenizer
            .detokenize(&stitched.tokens, &stitched.mask, &stitched.positions, state)
    }
}
