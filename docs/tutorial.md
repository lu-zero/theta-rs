# Tutorial: encode and decode a model with theta-rs

This walks through the CLI and the library on a tiny state dict, then against
the real θ-200M checkpoint. The numbers below were measured with the `flex`
backend on this workspace.

## 1. Prerequisites

- Rust 1.95 or newer.
- A Theta checkpoint directory containing `model/config.json`,
  `model/model.safetensors` and `preprocessing/` (the LAPE store).
  The files come from `weightspacelabs/theta-200M` on Hugging Face.
- Roughly 2 GB of disk and 5-6 GB of RAM if you load the LAPE store.

```sh
export THETA_MODEL=/path/to/theta-200M
mkdir -p /tmp/theta-tutorial
```

## 2. Build and test

```sh
cd theta-rs
cargo test --workspace
cargo build -p theta-cli
```

## 3. Make a tiny safetensors fixture

Save this as `/tmp/theta-tutorial/make_fixture.py` and run it with
`python3`. It uses only the standard library.

```python
import json
import struct


def write_state(path, entries):
    header = {}
    payload = bytearray()
    offset = 0
    for name, shape, values in entries:
        data = struct.pack(f"<{len(values)}f", *values)
        header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [offset, offset + len(data)],
        }
        offset += len(data)
        payload.extend(data)
    head = json.dumps(header, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(head)))
        f.write(head)
        f.write(payload)


write_state(
    "/tmp/theta-tutorial/tiny-mlp.safetensors",
    [
        ("fc1.weight", [4, 3], [0.1 * (i + 1) for i in range(12)]),
        ("fc1.bias", [4], [0.05 * (i + 1) for i in range(4)]),
        ("fc2.weight", [2, 4], [0.02 * (i + 1) for i in range(8)]),
        ("fc2.bias", [2], [-0.1, 0.1]),
    ],
)
```

## 4. Tokenize

```sh
cargo run -p theta-cli -- tokenize \
  /tmp/theta-tutorial/tiny-mlp.safetensors > /tmp/theta-tutorial/tokens.json
python3 - <<'PY'
import json
d = json.load(open("/tmp/theta-tutorial/tokens.json"))
print("width", d["width"], "rows", len(d["positions"]),
      "mask true", sum(d["mask"]))
PY
```

Expected:

```text
width 256 rows 8 mask true 26
```

Four tensors become eight 256-value tokens. The mask marks the 26 real values.

## 5. Inspect the LAPE store

```sh
cargo run --release -p theta-cli -- lape-stats "$THETA_MODEL"
```

Expected on θ-200M:

```text
LAPE entries=1589944 dim=512
first key: name: act.halting_projections.bias, shape: (1,)
first vector norm: 0.999999
```

This loads the 1.6 GB LAPE matrix into RAM.

## 6. Roundtrip with zero LAPE

`--zero-lape` skips the LAPE store and supplies zero vectors, which is the
fastest smoke test.

```sh
cargo run --release -p theta-cli -- roundtrip --zero-lape \
  "$THETA_MODEL" /tmp/theta-tutorial/tiny-mlp.safetensors
```

Expected:

```text
loaded Theta: d_model=1024 layers=8
input: 4 tensors
roundtrip: max|diff|=0.144282 mean|diff|=0.053072 values=26
```

The input is padded to one 2048-token window. This checks loading and the full
tokenize -> encode -> decode -> detokenize path; it is not a reconstruction
quality claim.

## 7. Roundtrip with the real LAPE store

Create a one-tensor fixture whose layer string exists in the θ-200M store:

```python
import json
import struct

name = "act.halting_projections.bias"
data = struct.pack("<f", 0.5)
head = json.dumps(
    {name: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
    separators=(",", ":"),
).encode()
head += b" " * (-len(head) % 8)
with open("/tmp/theta-tutorial/lape-fixture.safetensors", "wb") as f:
    f.write(struct.pack("<Q", len(head)))
    f.write(head)
    f.write(data)
```

Run without `--zero-lape`:

```sh
cargo run --release -p theta-cli -- roundtrip \
  "$THETA_MODEL" /tmp/theta-tutorial/lape-fixture.safetensors
```

Expected:

```text
roundtrip: max|diff|=0.346037 mean|diff|=0.346037 values=1
```

## 8. Refine the latent

Refinement runs the decoder with Burn autodiff and optimizes only the latent.

```sh
cargo run --release -p theta-cli -- refine \
  "$THETA_MODEL" /tmp/theta-tutorial/tiny-mlp.safetensors \
  --steps 1 --lr 0.01 --window 64 --zero-lape
```

Expected:

```text
refine: initial=0.010294 final=0.004261 best=0.004261
history: [0.010293539, 0.00426097]
```

More steps:

```sh
cargo run --release -p theta-cli -- refine \
  "$THETA_MODEL" /tmp/theta-tutorial/tiny-mlp.safetensors \
  --steps 20 --lr 0.01 --window 256
```

## 9. Use it from Rust

```toml
[dependencies]
theta-core = "0.1.0"
burn-tensor = { version = "=0.23.0-pre.3", features = ["std", "flex"] }
anyhow = "1"
```

```rust
use std::{collections::HashMap, path::Path};

use burn_tensor::Device;
use theta_core::{checkpoint::load_state_dict, pipeline::ThetaPipeline};

fn main() -> anyhow::Result<()> {
    let device = Device::flex();
    let mut pipeline =
        ThetaPipeline::from_checkpoint(Path::new("/path/to/theta-200M"), &device)?;
    let state = load_state_dict(Path::new("/tmp/theta-tutorial/tiny-mlp.safetensors"))?;
    let zero_lape: HashMap<String, Vec<f32>> = state
        .tensors
        .iter()
        .map(|t| (t.name.clone(), vec![0.0; 512]))
        .collect();
    let rebuilt = pipeline.roundtrip(&state, Some(&zero_lape))?;
    println!("{} tensors rebuilt", rebuilt.tensors.len());
    Ok(())
}
```

## 10. Troubleshooting

- **Missing LAPE embedding:** pass `--zero-lape`, or provide an explicit
  `HashMap<String, Vec<f32>>` for every floating tensor.
- **Out of memory:** skip the LAPE store, or use a smaller refinement window.
- **Too slow:** always use `--release` for the real checkpoint.
- **Position mismatch:** the reference state dict must contain the same
  floating tensors in the same order as the tokens being decoded.
- **aarch64 build error in `gemm-f16`:** this workspace already enables the
  `fp16` target feature in `.cargo/config.toml`.

Current limits: only the `flex` backend is exercised, there is no full weight
training, and reconstruction quality is the upstream checkpoint's, not
something this project has independently benchmarked.
