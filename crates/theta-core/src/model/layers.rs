//! Minimal tensor layers shared by the Theta encoder and decoder.

use burn_tensor::{Tensor, module};

/// Affine map `y = x W + b`, with Burn's `[in, out]` weight layout.
#[derive(Debug, Clone)]
pub struct Linear {
    pub weight: Tensor<2>,
    pub bias: Option<Tensor<1>>,
}

impl Linear {
    pub fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        module::linear(x, self.weight.clone(), self.bias.clone())
    }
}

/// RMSNorm over the last dimension.
#[derive(Debug, Clone)]
pub struct RmsNorm {
    pub weight: Tensor<1>,
    pub eps: f64,
}

impl RmsNorm {
    pub fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        let rms = x
            .clone()
            .powf_scalar(2.0)
            .mean_dim(D - 1)
            .add_scalar(self.eps)
            .sqrt();
        let mut shape = [1usize; D];
        shape[D - 1] = self.weight.dims()[0];
        x.div(rms).mul(self.weight.clone().reshape(shape))
    }
}

/// LayerNorm over the last dimension. `weight = None` is the paper's
/// elementwise-affine-free form.
#[derive(Debug, Clone)]
pub struct LayerNorm {
    pub weight: Option<Tensor<1>>,
    pub bias: Option<Tensor<1>>,
    pub eps: f64,
}

impl LayerNorm {
    pub fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        if let Some(weight) = &self.weight {
            return module::layer_norm(x, weight.clone(), self.bias.clone(), self.eps);
        }
        let mean = x.clone().mean_dim(D - 1);
        let centered = x.sub(mean);
        let var = centered.clone().powf_scalar(2.0).mean_dim(D - 1);
        let out = centered.div(var.add_scalar(self.eps).sqrt());
        match &self.bias {
            Some(bias) => {
                let mut shape = [1usize; D];
                shape[D - 1] = bias.dims()[0];
                out.add(bias.clone().reshape(shape))
            }
            None => out,
        }
    }
}

#[cfg(test)]
mod tests {
    use burn_tensor::Device;

    use super::*;

    #[test]
    fn linear_and_norms_preserve_shape() {
        let device = Device::flex();
        let linear = Linear {
            weight: Tensor::<2>::ones([4, 7], &device),
            bias: Some(Tensor::<1>::zeros([7], &device)),
        };
        let x = Tensor::<3>::ones([2, 3, 4], &device);
        assert_eq!(linear.forward(x.clone()).dims(), [2, 3, 7]);

        let rms = RmsNorm {
            weight: Tensor::<1>::ones([4], &device),
            eps: 1e-6,
        };
        assert_eq!(rms.forward(x.clone()).dims(), [2, 3, 4]);

        let ln = LayerNorm {
            weight: None,
            bias: None,
            eps: 1e-6,
        };
        assert_eq!(ln.forward(x).dims(), [2, 3, 4]);
    }
}
