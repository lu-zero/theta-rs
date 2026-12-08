//! VAE sampler used by released Theta checkpoints.

use burn_tensor::Tensor;

use super::layers::Linear;

/// Gaussian sampler. Released checkpoints are deterministic at inference:
/// only the posterior mean is returned (`fc_std` is loaded but unused).
#[derive(Debug, Clone)]
pub struct NormalGaussianSampler {
    pub fc_mean: Linear,
    pub fc_std: Linear,
}

impl NormalGaussianSampler {
    pub fn forward(&self, z: Tensor<3>) -> Tensor<3> {
        self.fc_mean.forward(z)
    }
}
