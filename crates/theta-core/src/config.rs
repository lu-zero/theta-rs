//! Theta model configuration.
//!
//! The public checkpoint only stores `d_model` and `num_layers`; the rest of
//! the architecture is fixed by the released implementation.

use serde::{Deserialize, Serialize};

/// Fixed head width used by Theta checkpoints.
pub const HEAD_DIM: usize = 128;
/// Width of one weight token.
pub const TOKEN_DIM: usize = 256;
/// Width of the VAE latent.
pub const LATENT_DIM: usize = 128;
/// Width of the AdaLN conditioning vector.
pub const CONDITION_DIM: usize = 128;
/// Width of the LAPE and description signals.
pub const SIGNAL_DIM: usize = 512;

/// Configuration stored in `model/config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThetaConfig {
    /// Transformer width.
    pub d_model: usize,
    /// Number of encoder and decoder Transformer layers.
    pub num_layers: usize,
}

impl ThetaConfig {
    /// Build a config.
    pub fn new(d_model: usize, num_layers: usize) -> Self {
        Self {
            d_model,
            num_layers,
        }
    }

    /// Number of attention heads.
    pub fn n_head(&self) -> usize {
        self.d_model / HEAD_DIM
    }

    /// Check the invariants needed by the checkpoint architecture.
    pub fn validate(&self) -> Result<(), String> {
        if self.d_model == 0 || !self.d_model.is_multiple_of(HEAD_DIM) {
            return Err(format!(
                "d_model ({}) must be a non-zero multiple of {HEAD_DIM}",
                self.d_model
            ));
        }
        if self.num_layers == 0 {
            return Err("num_layers must be non-zero".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn theta_200m_shape() {
        let config = ThetaConfig::new(1024, 8);
        assert_eq!(config.n_head(), 8);
    }

    #[test]
    fn head_width_must_divide_model_width() {
        assert!(ThetaConfig::new(1000, 8).validate().is_err());
    }
}
