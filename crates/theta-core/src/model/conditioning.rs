//! AdaLN conditioning heads and signal embedders.

use burn_tensor::{Tensor, activation};

use super::layers::{LayerNorm, Linear};

/// Map a condition vector to `n` chunks of per-token modulation parameters.
#[derive(Debug, Clone)]
pub struct AdaLNHead {
    pub linear: Linear,
    pub n: usize,
}

impl AdaLNHead {
    pub fn forward(&self, condition: Tensor<3>) -> Vec<Tensor<3>> {
        let projected = self.linear.forward(activation::silu(condition));
        let width = projected.dims()[2] / self.n;
        (0..self.n)
            .map(|i| projected.clone().narrow(2, i * width, width))
            .collect()
    }
}

/// The description signal: `Linear -> SiLU -> Linear -> LayerNorm`.
#[derive(Debug, Clone)]
pub struct ConditionEmbedder {
    pub first: Linear,
    pub second: Linear,
    pub norm: LayerNorm,
}

impl ConditionEmbedder {
    pub fn forward(&self, signal: Tensor<3>) -> Tensor<3> {
        let x = activation::silu(self.first.forward(signal));
        self.norm.forward(self.second.forward(x))
    }
}
