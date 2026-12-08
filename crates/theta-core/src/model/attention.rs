//! Non-causal multi-head self-attention with per-head QK RMSNorm.

use burn_tensor::{Tensor, module::attention, ops::AttentionModuleOptions};

use super::layers::{Linear, RmsNorm};

/// Theta's bidirectional attention block.
#[derive(Debug, Clone)]
pub struct SelfAttention {
    pub c_attn: Linear,
    pub c_proj: Linear,
    pub q_norm: RmsNorm,
    pub k_norm: RmsNorm,
    pub n_head: usize,
    pub head_dim: usize,
}

impl SelfAttention {
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [batch, seq, dim] = x.dims();
        let qkv = self.c_attn.forward(x);
        let parts = qkv.split(dim, 2);
        let shape = [batch, seq, self.n_head, self.head_dim];
        let heads = |t: Tensor<3>| t.reshape(shape).permute([0, 2, 1, 3]);
        let q = self.q_norm.forward(heads(parts[0].clone()));
        let k = self.k_norm.forward(heads(parts[1].clone()));
        let v = heads(parts[2].clone());

        let out = attention(q, k, v, None, None, None, AttentionModuleOptions::default());
        let merged = out.permute([0, 2, 1, 3]).reshape([batch, seq, dim]);
        self.c_proj.forward(merged)
    }
}

#[cfg(test)]
mod tests {
    use burn_tensor::Device;

    use super::*;

    #[test]
    fn bidirectional_attention_shape() {
        let device = Device::flex();
        let dim = 8;
        let attn = SelfAttention {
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
        };
        let x = Tensor::<3>::ones([2, 5, dim], &device);
        assert_eq!(attn.forward(x).dims(), [2, 5, dim]);
    }
}
