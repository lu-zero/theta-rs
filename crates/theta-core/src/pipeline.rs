//! End-to-end Theta pipeline: weights -> tokens -> latent -> tokens -> weights.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Result, bail};
use burn_tensor::{Device, Tensor, TensorData};

use crate::{
    checkpoint::load_checkpoint,
    config::ThetaConfig,
    lape::{LAPEResolver, LAPEStore},
    model::autoencoder::ThetaAutoEncoder,
    tokenizer::{StateDict, ThetaTokenizer, TokenizedWeights},
};

/// Prepared tensors for one encode/decode pass.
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
}

impl ThetaPipeline {
    /// Load `model/config.json`, `model/model.safetensors` and, if present,
    /// the LAPE store from `preprocessing/`.
    pub fn from_checkpoint(directory: &Path, device: &Device) -> Result<Self> {
        let checkpoint = load_checkpoint(directory)?;
        let model =
            ThetaAutoEncoder::from_state_dict(&checkpoint.config, &checkpoint.state, device)?;
        let preprocessing = directory.join("preprocessing");
        let store = if preprocessing.join("lape_index.json").is_file()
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
        })
    }

    /// Tokenize a state dict and resolve its per-token LAPE vectors.
    pub fn prepare(
        &mut self,
        state: &StateDict,
        lape: Option<&HashMap<String, Vec<f32>>>,
    ) -> Result<PreparedThetaInput> {
        let tokenized = self.tokenizer.tokenize(state)?;
        let lape_by_key = self.resolver.resolve(state, lape)?;
        let layer_names: Vec<&str> = state
            .tensors
            .iter()
            .filter(|entry| entry.is_float() && entry.numel() > 0)
            .map(|entry| entry.name.as_str())
            .collect();

        let rows = tokenized.rows();
        let mut lape_values = Vec::with_capacity(rows * 512);
        let mut position_values = Vec::with_capacity(rows * 3);
        for (row, position) in tokenized.positions.iter().enumerate() {
            let layer = position[0] as usize;
            let name = layer_names
                .get(layer)
                .copied()
                .ok_or_else(|| anyhow::anyhow!("token row {row}: layer {layer} has no tensor"))?;
            let vector = lape_by_key
                .get(name)
                .ok_or_else(|| anyhow::anyhow!("missing LAPE vector for {name}"))?;
            if vector.len() != 512 {
                bail!("LAPE for {name} has width {}, expected 512", vector.len());
            }
            lape_values.extend_from_slice(vector);
            position_values.extend(position.iter().map(|v| *v as f32));
        }

        let tokens = Tensor::<3>::from_data(
            TensorData::new(
                tokenized.tokens.clone(),
                [1, rows, self.tokenizer.token_width],
            ),
            &self.device,
        );
        let positions =
            Tensor::<3>::from_data(TensorData::new(position_values, [1, rows, 3]), &self.device);
        let lape =
            Tensor::<3>::from_data(TensorData::new(lape_values, [1, rows, 512]), &self.device);
        Ok(PreparedThetaInput {
            tokenized,
            tokens,
            positions,
            lape,
        })
    }

    /// Encode a prepared input to `[1, tokens, 128]` latents.
    pub fn encode(&self, input: &PreparedThetaInput) -> Tensor<3> {
        self.model.encode(
            input.tokens.clone(),
            input.positions.clone(),
            input.lape.clone(),
        )
    }

    /// Decode latents back to weight tokens.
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

    /// Encode and decode, then rebuild the state dict from the reference.
    pub fn roundtrip(
        &mut self,
        state: &StateDict,
        lape: Option<&HashMap<String, Vec<f32>>>,
    ) -> Result<StateDict> {
        let input = self.prepare(state, lape)?;
        let latents = self.encode(&input);
        let decoded = self.decode(latents, &input, None);
        let values: Vec<f32> = decoded.into_data().try_to_vec()?;
        self.tokenizer.detokenize(
            &values,
            &input.tokenized.mask,
            &input.tokenized.positions,
            state,
        )
    }
}
