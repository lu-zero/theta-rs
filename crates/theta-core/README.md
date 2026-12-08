# theta-core

Rust implementation of a Theta-compatible weight-space autoencoder: tokenize a
model state dict, encode it into latents, decode it back into weights, and
optionally refine the latents with Burn autodiff.

The workspace README covers the checkpoint format, CLI and measured results:

<https://github.com/lu-zero/theta-rs>

Licensed MIT OR Apache-2.0.
