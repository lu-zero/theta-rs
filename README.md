# theta-rs

A Rust implementation of a Theta-compatible **weight-space autoencoder**:
encode a model's state dict into a compact latent space and decode it back
into weights.

This is a port of the architecture described by
[weightspacelabs/theta](https://github.com/weightspacelabs/theta) (MIT), built
on the same Burn `0.23.0-pre` stack as our PHOTON work.

## Status

Checkpoint-compatible inference for `weightspacelabs/theta-200M` is working at
the plumbing level:

- weight tokenizer: wide and packed layouts, element masks, `(layer, row,
  col)` positions, stable detokenization;
- LAPE store and resolver (explicit vectors first, bundled store second);
- safetensors checkpoint loader that preserves the file's tensor order;
- non-causal Transformer blocks with per-head QK RMSNorm, GELU MLP and
  AdaLN-Zero conditioning;
- projected sinusoidal `(row, col)` positions;
- deterministic VAE sampler (posterior mean);
- encoder/decoder autoencoder and end-to-end pipeline;
- CLI roundtrip.

Smoke test against θ-200M with a tiny four-tensor MLP, zero LAPE vectors and
2048-token window padding:

```text
loaded Theta: d_model=1024 layers=8
input: 4 tensors
roundtrip: max|diff|=0.144282 mean|diff|=0.053072 values=26
```

This verifies loading and the full windowed tokenize -> encode -> decode ->
detokenize path. It is not a quality claim.

Other verified pieces:

- the real LAPE store loads (1,589,944 entries at width 512) and was used for
  a one-tensor θ-200M roundtrip;
- tokenizer parity against the upstream Python implementation on the same
  fixture: 0 mismatches over 2048 token values, the mask, and all positions.

Latent refinement is available with Burn autodiff:

```sh
cargo run -p theta-cli -- refine /path/to/theta-200M state.safetensors \
  --steps 20 --lr 0.01 --window 256
```

On θ-200M, one Adam step at window 64 reduced the masked token MSE from
`0.010294` to `0.004261`.

Known gaps:

- no full weight training or fine-tuning; only latent refinement;
- only Burn's `flex` backend is tested.

## Layout

```text
crates/theta-core     tokenizer, Transformer, AdaLN, LAPE, VAE, checkpoints, pipeline
crates/theta-cli      encode/decode command line
crates/theta-convert  safetensors checkpoint inspection/conversion
```

## Build

```sh
cargo test --workspace
cargo run -p theta-cli
```

The default feature is Burn's pure-Rust `flex` CPU backend. CubeCL runtimes
are opt-in with `--features cpu`, `cuda` or `wgpu`.

## Checkpoint roundtrip

```sh
cargo run -p theta-cli -- roundtrip \
  /path/to/theta-200M \
  /path/to/state.safetensors
```

Add `--zero-lape` to supply zero LAPE vectors when the model's LAPE store does
not cover the input tensor names.

## Checkpoints

The reference checkpoints are `weightspacelabs/theta-200M`, `theta-1B` and
`theta-3B` on Hugging Face. The 200M checkpoint stores `d_model = 1024` and
`num_layers = 8`, with a 216.2M-parameter F32 safetensors model plus a separate
LAPE embedding store.

## License

MIT OR Apache-2.0.
