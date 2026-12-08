//! Pre-norm Transformer block, optionally modulated by AdaLN-Zero.

use burn_tensor::{Tensor, activation};

use super::{
    attention::SelfAttention,
    conditioning::AdaLNHead,
    layers::{LayerNorm, Linear},
};

/// GELU feed-forward network with 4x expansion.
#[derive(Debug, Clone)]
pub struct Mlp {
    pub c_fc: Linear,
    pub c_proj: Linear,
}

impl Mlp {
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        self.c_proj.forward(activation::gelu(self.c_fc.forward(x)))
    }
}

/// One Theta Transformer block.
#[derive(Debug, Clone)]
pub struct Block {
    pub ln_1: LayerNorm,
    pub attn: SelfAttention,
    pub ln_2: LayerNorm,
    pub mlp: Mlp,
    pub adaln: Option<AdaLNHead>,
}

impl Block {
    pub fn forward(&self, x: Tensor<3>, condition: Option<Tensor<3>>) -> Tensor<3> {
        match (&self.adaln, condition) {
            (Some(adaln), Some(condition)) => {
                let mods = adaln.forward(condition);
                let h = self
                    .ln_1
                    .forward(x.clone())
                    .mul(mods[1].clone().add_scalar(1.0))
                    .add(mods[0].clone());
                let x = x.add(self.attn.forward(h).mul(mods[2].clone()));
                let h = self
                    .ln_2
                    .forward(x.clone())
                    .mul(mods[4].clone().add_scalar(1.0))
                    .add(mods[3].clone());
                x.add(self.mlp.forward(h).mul(mods[5].clone()))
            }
            _ => {
                let x = x
                    .clone()
                    .add(self.attn.forward(self.ln_1.forward(x.clone())));
                x.clone().add(self.mlp.forward(self.ln_2.forward(x)))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use burn_tensor::Device;

    use super::*;
    use crate::model::{
        attention::SelfAttention,
        layers::{Linear, RmsNorm},
    };

    #[test]
    fn unconditioned_block_shape() {
        let device = Device::flex();
        let dim = 8;
        let block = Block {
            ln_1: LayerNorm {
                weight: Some(Tensor::<1>::ones([dim], &device)),
                bias: None,
                eps: 1e-6,
            },
            attn: SelfAttention {
                c_attn: Linear {
                    weight: Tensor::<2>::ones([dim, 3 * dim], &device),
                    bias: None,
                },
                c_proj: Linear {
                    weight: Tensor::<2>::ones([dim, dim], &device),
                    bias: None,
                },
                q_norm: RmsNorm {
                    weight: Tensor::<1>::ones([2], &device),
                    eps: 1e-6,
                },
                k_norm: RmsNorm {
                    weight: Tensor::<1>::ones([2], &device),
                    eps: 1e-6,
                },
                n_head: 4,
                head_dim: 2,
            },
            ln_2: LayerNorm {
                weight: Some(Tensor::<1>::ones([dim], &device)),
                bias: None,
                eps: 1e-6,
            },
            mlp: Mlp {
                c_fc: Linear {
                    weight: Tensor::<2>::ones([dim, 4 * dim], &device),
                    bias: None,
                },
                c_proj: Linear {
                    weight: Tensor::<2>::ones([4 * dim, dim], &device),
                    bias: None,
                },
            },
            adaln: None,
        };
        let x = Tensor::<3>::ones([2, 5, dim], &device);
        assert_eq!(block.forward(x, None).dims(), [2, 5, dim]);
    }
}
