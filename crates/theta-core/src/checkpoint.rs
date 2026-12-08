//! Loading Theta checkpoints from safetensors.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use safetensors::SafeTensors;

use crate::config::ThetaConfig;
use crate::tokenizer::{StateDict, TensorEntry};

/// A Theta model directory: `model/config.json` plus
/// `model/model.safetensors`.
#[derive(Debug, Clone)]
pub struct ThetaCheckpoint {
    pub config: ThetaConfig,
    pub state: StateDict,
}

/// Load a Theta checkpoint directory.
pub fn load_checkpoint(directory: &Path) -> Result<ThetaCheckpoint> {
    let config_path = directory.join("model/config.json");
    let config: ThetaConfig = serde_json::from_slice(
        &fs::read(&config_path).with_context(|| format!("reading {}", config_path.display()))?,
    )
    .with_context(|| format!("parsing {}", config_path.display()))?;
    config.validate().map_err(anyhow::Error::msg)?;
    let state = load_state_dict(&directory.join("model/model.safetensors"))?;
    Ok(ThetaCheckpoint { config, state })
}

/// Load every tensor from a safetensors file, in the file's data order.
///
/// The safetensors crate exposes tensors through a hash map, so the header is
/// parsed once more to recover the deterministic on-disk order.
pub fn load_state_dict(path: &Path) -> Result<StateDict> {
    let file = fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mmap = unsafe { Mmap::map(&file)? };
    let bytes: &[u8] = &mmap;
    ensure!(
        bytes.len() >= 8,
        "safetensors file is shorter than its header"
    );

    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header_end = 8usize
        .checked_add(header_len)
        .context("safetensors header length overflow")?;
    ensure!(header_end <= bytes.len(), "truncated safetensors header");
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..header_end])?;
    let mut ordered: Vec<(usize, String)> = header
        .as_object()
        .context("safetensors header is not a JSON object")?
        .iter()
        .filter(|(name, _)| name.as_str() != "__metadata__")
        .map(|(name, info)| {
            let offset = info["data_offsets"][0]
                .as_u64()
                .with_context(|| format!("{name}: missing data offset"))?
                as usize;
            Ok((offset, name.clone()))
        })
        .collect::<Result<_>>()?;
    ordered.sort_by_key(|(offset, _)| *offset);

    let tensors = SafeTensors::deserialize(bytes)?;
    let mut out = Vec::with_capacity(ordered.len());
    for (_, name) in ordered {
        let view = tensors
            .tensor(&name)
            .with_context(|| format!("tensor {name} missing from safetensors"))?;
        out.push(TensorEntry {
            name,
            shape: view.shape().to_vec(),
            dtype: view.dtype(),
            data: view.data().to_vec(),
        });
    }
    Ok(StateDict::new(out))
}
