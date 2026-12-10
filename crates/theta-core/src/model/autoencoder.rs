//! The learned Theta encoder/decoder pair and its conditioning modules.

use anyhow::{Context, Result};
use burn_tensor::{Device, Tensor, TensorData};

use crate::{
    config::{HEAD_DIM, ThetaConfig},
    tokenizer::{StateDict, TensorEntry},
};

use super::{
    attention::SelfAttention,
    block::{Block, Mlp},
    conditioning::{AdaLNHead, ConditionEmbedder},
    layers::{LayerNorm, Linear, RmsNorm},
    position::ProjectedSinusoidalPositionEmbeddings,
    sampler::NormalGaussianSampler,
    transformer::{GPTTransformer, ThetaTransformer},
};

/// Signal projections routed into the encoder and decoder.
#[derive(Debug, Clone)]
pub struct SignalModules {
    pub encoder_lape: Linear,
    pub decoder_lape: Linear,
    pub decoder_description: ConditionEmbedder,
}

/// Learned null vectors used when a conditioning signal is dropped.
#[derive(Debug, Clone)]
pub struct LearnedNullSignals {
    pub description: Tensor<1>,
}

/// The full Theta weight-space autoencoder.
#[derive(Debug, Clone)]
pub struct ThetaAutoEncoder {
    pub encoder: ThetaTransformer,
    pub decoder: ThetaTransformer,
    pub sampler: NormalGaussianSampler,
    pub signals: SignalModules,
    pub nulls: LearnedNullSignals,
}

impl ThetaAutoEncoder {
    /// Encode `[batch, seq, 256]` weight tokens to `[batch, seq, 128]`.
    pub fn encode(&self, tokens: Tensor<3>, positions: Tensor<3>, lape: Tensor<3>) -> Tensor<3> {
        let lape = self.signals.encoder_lape.forward(lape);
        let z = self.encoder.forward(tokens, positions, vec![lape], None);
        self.sampler.forward(z)
    }

    /// Decode `[batch, seq, 128]` latents back to `[batch, seq, 256]`.
    pub fn decode(
        &self,
        latents: Tensor<3>,
        positions: Tensor<3>,
        lape: Tensor<3>,
        description: Option<Tensor<3>>,
    ) -> Tensor<3> {
        let seq = latents.dims()[1];
        let lape = self.signals.decoder_lape.forward(lape);
        let description = match description {
            Some(description) => description,
            None => self.nulls.description.clone().reshape([1, 1, 512]),
        };
        let description = if description.dims()[1] == 1 && seq > 1 {
            description.repeat_dim(1, seq)
        } else {
            description
        };
        let condition = self.signals.decoder_description.forward(description);
        self.decoder
            .forward(latents, positions, vec![lape], Some(condition))
    }

    /// Build the released Theta architecture from a safetensors state dict.
    pub fn from_state_dict(
        config: &ThetaConfig,
        state: &StateDict,
        device: &Device,
    ) -> Result<Self> {
        let encoder_blocks = (0..config.num_layers)
            .map(|index| block_from_state(state, index, BlockRole::Encoder, config, device))
            .collect::<Result<Vec<_>>>()?;
        let decoder_blocks = (0..config.num_layers)
            .map(|index| block_from_state(state, index, BlockRole::Decoder, config, device))
            .collect::<Result<Vec<_>>>()?;

        let encoder = ThetaTransformer {
            input_layer: linear(state, "autoencoder.encoder.input_layer", device)?,
            position_embedding: position_embedding(
                state,
                "autoencoder.encoder.position_embedding",
                device,
            )?,
            transformer: GPTTransformer {
                blocks: encoder_blocks,
                ln_f: None,
                final_adaln: None,
            },
            output_layer: linear(state, "autoencoder.encoder.output_layer", device)?,
        };
        let decoder = ThetaTransformer {
            input_layer: linear(state, "autoencoder.decoder.input_layer", device)?,
            position_embedding: position_embedding(
                state,
                "autoencoder.decoder.position_embedding",
                device,
            )?,
            transformer: GPTTransformer {
                blocks: decoder_blocks,
                ln_f: Some(LayerNorm {
                    weight: None,
                    bias: None,
                    eps: 1e-6,
                }),
                final_adaln: Some(AdaLNHead {
                    linear: linear(
                        state,
                        "autoencoder.decoder.transformer.final_adaln.linear",
                        device,
                    )?,
                    n: 2,
                }),
            },
            output_layer: linear(state, "autoencoder.decoder.output_layer", device)?,
        };

        Ok(Self {
            encoder,
            decoder,
            sampler: NormalGaussianSampler {
                fc_mean: linear(state, "autoencoder.sampler.fc_mean", device)?,
                fc_std: linear(state, "autoencoder.sampler.fc_std", device)?,
            },
            signals: SignalModules {
                encoder_lape: linear(
                    state,
                    "autoencoder.signal_modules.encoder.position_encoding_concat.lape",
                    device,
                )?,
                decoder_lape: linear(
                    state,
                    "autoencoder.signal_modules.decoder.position_encoding_concat.lape",
                    device,
                )?,
                decoder_description: ConditionEmbedder {
                    first: linear(
                        state,
                        "autoencoder.signal_modules.decoder.adaln.description.bottleneck.0",
                        device,
                    )?,
                    second: linear(
                        state,
                        "autoencoder.signal_modules.decoder.adaln.description.bottleneck.2",
                        device,
                    )?,
                    norm: layer_norm_affine(
                        state,
                        "autoencoder.signal_modules.decoder.adaln.description.bottleneck.3",
                        device,
                    )?,
                },
            },
            nulls: LearnedNullSignals {
                description: t1(
                    get(state, "autoencoder.conditioning_dropout.nulls.description")?,
                    device,
                ),
            },
        })
    }
}

/// Which half of the autoencoder a block belongs to.
#[derive(Clone, Copy)]
enum BlockRole {
    Encoder,
    Decoder,
}

impl BlockRole {
    fn side(self) -> &'static str {
        match self {
            Self::Encoder => "encoder",
            Self::Decoder => "decoder",
        }
    }

    fn ln(self, state: &StateDict, prefix: &str, device: &Device) -> Result<LayerNorm> {
        match self {
            Self::Encoder => layer_norm_affine(state, prefix, device),
            Self::Decoder => Ok(LayerNorm {
                weight: None,
                bias: None,
                eps: 1e-6,
            }),
        }
    }
}

fn block_from_state(
    state: &StateDict,
    index: usize,
    role: BlockRole,
    config: &ThetaConfig,
    device: &Device,
) -> Result<Block> {
    let prefix = format!(
        "autoencoder.{}.transformer.transformer.{index}",
        role.side()
    );
    let attn_prefix = format!("{prefix}.attn");
    let mlp_prefix = format!("{prefix}.mlp");
    Ok(Block {
        ln_1: role.ln(state, &format!("{prefix}.ln_1"), device)?,
        attn: SelfAttention {
            c_attn: linear(state, &format!("{attn_prefix}.c_attn"), device)?,
            c_proj: linear(state, &format!("{attn_prefix}.c_proj"), device)?,
            q_norm: rms_norm(state, &format!("{attn_prefix}.q_norm"), device)?,
            k_norm: rms_norm(state, &format!("{attn_prefix}.k_norm"), device)?,
            n_head: config.n_head(),
            head_dim: HEAD_DIM,
        },
        ln_2: role.ln(state, &format!("{prefix}.ln_2"), device)?,
        mlp: Mlp {
            c_fc: linear(state, &format!("{mlp_prefix}.c_fc"), device)?,
            c_proj: linear(state, &format!("{mlp_prefix}.c_proj"), device)?,
        },
        adaln: match role {
            BlockRole::Decoder => Some(AdaLNHead {
                linear: linear(state, &format!("{prefix}.adaln.linear"), device)?,
                n: 6,
            }),
            BlockRole::Encoder => None,
        },
    })
}

fn position_embedding(
    state: &StateDict,
    prefix: &str,
    device: &Device,
) -> Result<ProjectedSinusoidalPositionEmbeddings> {
    Ok(ProjectedSinusoidalPositionEmbeddings {
        mix: linear(state, &format!("{prefix}.mix"), device)?,
        div_term: t1(get(state, &format!("{prefix}.div_term"))?, device),
        pos_columns: vec![1, 2],
    })
}

fn get<'a>(state: &'a StateDict, name: &str) -> Result<&'a TensorEntry> {
    state
        .get(name)
        .with_context(|| format!("missing tensor {name}"))
}

fn t1(entry: &TensorEntry, device: &Device) -> Tensor<1> {
    let values = entry.to_f32().expect("floating tensor");
    Tensor::<1>::from_data(TensorData::new(values, entry.shape.clone()), device)
}

fn t2(entry: &TensorEntry, device: &Device) -> Tensor<2> {
    let values = entry.to_f32().expect("floating tensor");
    Tensor::<2>::from_data(TensorData::new(values, entry.shape.clone()), device)
}

/// Load a PyTorch `nn.Linear` into Burn's `[in, out]` layout.
fn linear(state: &StateDict, prefix: &str, device: &Device) -> Result<Linear> {
    let weight = t2(get(state, &format!("{prefix}.weight"))?, device).transpose();
    let bias = state
        .get(&format!("{prefix}.bias"))
        .map(|entry| t1(entry, device));
    Ok(Linear { weight, bias })
}

fn rms_norm(state: &StateDict, prefix: &str, device: &Device) -> Result<RmsNorm> {
    Ok(RmsNorm {
        weight: t1(get(state, &format!("{prefix}.weight"))?, device),
        eps: 1e-6,
    })
}

fn layer_norm_affine(state: &StateDict, prefix: &str, device: &Device) -> Result<LayerNorm> {
    Ok(LayerNorm {
        weight: Some(t1(get(state, &format!("{prefix}.weight"))?, device)),
        bias: state
            .get(&format!("{prefix}.bias"))
            .map(|entry| t1(entry, device)),
        eps: 1e-6,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::Dtype;

    fn f32_entry(name: &str, values: &[f32]) -> TensorEntry {
        TensorEntry {
            name: name.into(),
            shape: vec![values.len()],
            dtype: Dtype::F32,
            data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    #[test]
    fn block_role_selects_affine_or_parameterless_ln() {
        let device = Device::flex();
        let state = StateDict::new(vec![
            f32_entry("p.ln_1.weight", &[1.0, 2.0]),
            f32_entry("p.ln_1.bias", &[0.0, 0.0]),
        ]);
        let encoder = BlockRole::Encoder.ln(&state, "p.ln_1", &device).unwrap();
        assert!(encoder.weight.is_some() && encoder.bias.is_some());
        let decoder = BlockRole::Decoder.ln(&state, "p.ln_1", &device).unwrap();
        assert!(decoder.weight.is_none() && decoder.bias.is_none());
    }
}
