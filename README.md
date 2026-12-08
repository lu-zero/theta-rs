# theta-rs

A Rust implementation of a **Theta-compatible weight-space autoencoder**:
encode a model's state dict into a compact latent space, then decode it back
into weights.

Theta treats neural network weights as data. This port follows the architecture
described by [weightspacelabs/theta](https://github.com/weightspacelabs/theta)
(MIT) and is built on the same Burn `0.23.0-pre` stack as our PHOTON work. It is
an independent implementation, not affiliated with Weight Space Labs.

## What it does

- Tokenizes arbitrary PyTorch-style state dicts into fixed-width weight tokens.
- Runs a non-causal Transformer VAE with AdaLN-Zero conditioning and LAPE
  (layer-level prompt embeddings).
- Decodes latents back into a state dict with the original keys, shapes and
  floating dtypes.
- Supports 2048-token windows, so large checkpoints can be processed in pieces.
- Can refine latents with Burn autodiff while the model weights stay frozen.

## Status

Checkpoint-compatible inference for `weightspacelabs/theta-200M` works at the
plumbing level.

| Area | State |
| --- | --- |
| θ-200M safetensors load | working |
| Weight tokenizer | upstream parity on the fixture |
| Real LAPE store | working (1,589,944 × 512) |
| Windowed encode/decode | working (2048-token windows) |
| Latent refinement | working (Burn autodiff, latent leaf only) |
| Full weight training / fine-tuning | not implemented |
| Backends | Burn `flex` tested; CubeCL features declared |

This is not a quality reproduction. The upstream model's reconstruction
benchmarks are theirs, not ours; our smoke tests only verify that loading and
the full tokenize → encode → decode → detokenize path run correctly.

## Quick start

```sh
cargo test --workspace
cargo run -p theta-cli
```

Download a checkpoint (`model/config.json`, `model/model.safetensors`, and
optionally the `preprocessing/` LAPE files) from
`weightspacelabs/theta-200M` on Hugging Face.

## CLI

```sh
# Inspect tokenization of a safetensors state dict.
theta-cli tokenize state.safetensors

# Load and summarize the LAPE store.
theta-cli lape-stats /path/to/theta-200M

# Encode and decode a state dict through the model.
theta-cli roundtrip /path/to/theta-200M state.safetensors

# Same, but skip the LAPE store and use zero vectors.
theta-cli roundtrip --zero-lape /path/to/theta-200M state.safetensors

# Refine the latent for one window with Adam.
theta-cli refine /path/to/theta-200M state.safetensors \
  --steps 20 --lr 0.01 --window 256
```

## Measured smoke tests

θ-200M (`d_model = 1024`, 8 layers), tiny four-tensor MLP, zero LAPE, 2048-token
window padding:

```text
loaded Theta: d_model=1024 layers=8
input: 4 tensors
roundtrip: max|diff|=0.144282 mean|diff|=0.053072 values=26
```

Other verified results:

- Real LAPE store: 1,589,944 entries at width 512, used in a one-tensor
  θ-200M roundtrip.
- Tokenizer parity against the upstream Python implementation: **0 mismatches**
  over 2048 token values, the mask, and all `(layer, row, col)` positions.
- One Adam refinement step at window 64: masked token MSE
  **0.010294 → 0.004261**.

These are plumbing checks, not reconstruction-quality claims.

## Architecture

The released θ-200M checkpoint uses:

- 256-value weight tokens and a 128-wide VAE latent;
- `d_model = 1024`, 8 encoder and 8 decoder Transformer layers;
- 8 attention heads of width 128;
- non-causal self-attention with per-head QK RMSNorm;
- GELU MLP with 4× expansion;
- AdaLN-Zero conditioning on the decoder;
- projected sinusoidal `(row, col)` positions mixed with LAPE;
- a deterministic sampler returning the posterior mean at inference.

The encoder maps `[batch, tokens, 256]` to `[batch, tokens, 128]`; the decoder
maps that back to 256-value tokens.

## Layout

```text
crates/theta-core     tokenizer, Transformer, AdaLN, LAPE, VAE, checkpoints, pipeline
crates/theta-cli      command line: tokenize, lape-stats, roundtrip, refine
crates/theta-convert  safetensors checkpoint inspection/conversion
docs/tutorial.md      end-to-end walkthrough with expected outputs
```

## Development

The default feature is Burn's pure-Rust `flex` CPU backend. CubeCL runtimes are
opt-in with `--features cpu`, `cuda` or `wgpu`.

On aarch64 hosts, Burn's `gemm-f16` dependency needs the `fp16` target feature;
this workspace enables it in `.cargo/config.toml` for aarch64.

Before committing:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
```

## Limitations

- Only `flex` has been exercised.
- No full weight training or fine-tuning; refinement optimizes latents only.
- No Python API compatibility layer.
- The checkpoint is 216.2M parameters and needs roughly 825 MiB for weights;
  the LAPE store adds about 1.6 GiB.
- Windowing pads to the configured size, so a one-token state dict still runs a
  full window unless `--window` is lowered for refinement.

## License

MIT OR Apache-2.0 for this implementation.

The upstream Theta code and the `weightspacelabs/theta-*` checkpoints retain
their own MIT terms and model-card notices.
