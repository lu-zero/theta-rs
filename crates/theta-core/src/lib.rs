//! Rust implementation of a Theta-compatible weight-space autoencoder.
//!
//! Theta encodes a model's state dict into a compact latent space and decodes
//! it back into weights. See `README.md` and `docs/` for the porting notes.

pub mod checkpoint;
pub mod config;
pub mod lape;
pub mod model;
pub mod pipeline;
#[cfg(feature = "autodiff")]
pub mod refine;
pub mod tokenizer;
pub mod windowing;

pub use config::ThetaConfig;
