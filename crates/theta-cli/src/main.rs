use std::collections::HashMap;
use std::env;
use std::path::Path;

use anyhow::{Context, Result, bail};
use burn_tensor::Device;
use theta_core::{
    ThetaConfig,
    checkpoint::load_state_dict,
    lape::LAPEStore,
    pipeline::ThetaPipeline,
    refine::{RefineConfig, refine_window},
    tokenizer::{StateDict, ThetaTokenizer},
};

fn main() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.as_slice() {
        [] => {
            let config = ThetaConfig::new(1024, 8);
            println!(
                "Theta draft: d_model={} layers={} heads={}",
                config.d_model,
                config.num_layers,
                config.n_head()
            );
            println!("usage:");
            println!("  theta-cli tokenize <state.safetensors>");
            println!("  theta-cli lape-stats <theta-model-dir>");
            println!("  theta-cli roundtrip [--zero-lape] <theta-model-dir> <state.safetensors>");
            println!(
                "  theta-cli refine <theta-model-dir> <state.safetensors> [--steps N] [--lr X] [--window W] [--zero-lape]"
            );
            Ok(())
        }
        [command, directory] if command == "lape-stats" => {
            let store = LAPEStore::load(&Path::new(directory).join("preprocessing"))?;
            println!("LAPE entries={} dim={}", store.len(), store.dim());
            if let Some(key) = store.keys().next() {
                let values = store.lookup(key).unwrap();
                let norm = values.iter().map(|v| v * v).sum::<f32>().sqrt();
                println!("first key: {key}");
                println!("first vector norm: {norm:.6}");
            }
            Ok(())
        }
        [command, input] if command == "tokenize" => {
            let state = load_state_dict(Path::new(input))?;
            let tokenized = ThetaTokenizer::default().tokenize(&state)?;
            println!(
                "{}",
                serde_json::json!({
                    "width": tokenized.width,
                    "tokens": tokenized.tokens,
                    "mask": tokenized.mask,
                    "positions": tokenized.positions,
                })
            );
            Ok(())
        }
        [command, checkpoint, input] if command == "roundtrip" => {
            roundtrip(checkpoint, input, false)
        }
        [command, flag, checkpoint, input] if command == "roundtrip" && flag == "--zero-lape" => {
            roundtrip(checkpoint, input, true)
        }
        [command, checkpoint, input, rest @ ..] if command == "refine" => {
            refine(checkpoint, input, RefineArgs::parse(rest)?)
        }
        _ => {
            bail!("usage: theta-cli roundtrip [--zero-lape] <theta-model-dir> <state.safetensors>")
        }
    }
}

/// Options that change how a checkpoint and its LAPE data are loaded.
struct LoadOptions {
    zero_lape: bool,
}

impl LoadOptions {
    fn pipeline(&self, checkpoint: &str, device: &Device) -> Result<ThetaPipeline> {
        if self.zero_lape {
            ThetaPipeline::from_checkpoint_without_lape(Path::new(checkpoint), device)
        } else {
            ThetaPipeline::from_checkpoint(Path::new(checkpoint), device)
        }
    }

    fn lape_map(&self, state: &StateDict) -> Option<HashMap<String, Vec<f32>>> {
        self.zero_lape.then(|| {
            state
                .tensors
                .iter()
                .map(|entry| (entry.name.clone(), vec![0.0; 512]))
                .collect()
        })
    }
}

/// Options accepted after `refine <checkpoint> <state>`.
struct RefineArgs {
    steps: usize,
    lr: f32,
    window: usize,
    zero_lape: bool,
}

impl RefineArgs {
    fn parse(rest: &[String]) -> Result<Self> {
        let mut args = Self {
            steps: 5,
            lr: 1e-2,
            window: 256,
            zero_lape: false,
        };
        let mut i = 0;
        while i < rest.len() {
            match rest[i].as_str() {
                "--steps" => {
                    args.steps = rest.get(i + 1).context("--steps needs a value")?.parse()?;
                    i += 2;
                }
                "--lr" => {
                    args.lr = rest.get(i + 1).context("--lr needs a value")?.parse()?;
                    i += 2;
                }
                "--window" => {
                    args.window = rest.get(i + 1).context("--window needs a value")?.parse()?;
                    i += 2;
                }
                "--zero-lape" => {
                    args.zero_lape = true;
                    i += 1;
                }
                other => bail!("unknown refine option {other:?}"),
            }
        }
        Ok(args)
    }
}

fn refine(checkpoint: &str, input: &str, args: RefineArgs) -> Result<()> {
    let device = Device::flex().autodiff();
    let options = LoadOptions {
        zero_lape: args.zero_lape,
    };
    let mut pipeline = options
        .pipeline(checkpoint, &device)?
        .with_window_size(args.window);
    let state = load_state_dict(Path::new(input))?;
    let lape = options.lape_map(&state);
    let prepared = pipeline.prepare_windows(&state, lape.as_ref())?;
    let first = prepared.first().context("no windows to refine")?;
    let report = refine_window(
        &pipeline,
        first,
        &RefineConfig {
            steps: args.steps,
            lr: args.lr,
            ..Default::default()
        },
    )?;
    println!(
        "refine: initial={:.6} final={:.6} best={:.6}",
        report.initial_loss, report.final_loss, report.best_loss
    );
    println!("history: {:?}", report.history);
    Ok(())
}

fn roundtrip(checkpoint: &str, input: &str, zero_lape: bool) -> Result<()> {
    let device = Device::flex();
    let options = LoadOptions { zero_lape };
    let mut pipeline = options.pipeline(checkpoint, &device)?;
    eprintln!(
        "loaded Theta: d_model={} layers={}",
        pipeline.config.d_model, pipeline.config.num_layers
    );
    let state = load_state_dict(Path::new(input))?;
    eprintln!("input: {} tensors", state.tensors.len());
    let lape = options.lape_map(&state);
    let decoded = pipeline.roundtrip(&state, lape.as_ref())?;

    let mut max = 0.0f32;
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for (reference, rebuilt) in state.tensors.iter().zip(&decoded.tensors) {
        if reference.name != rebuilt.name {
            bail!(
                "tensor order changed: {} vs {}",
                reference.name,
                rebuilt.name
            );
        }
        let Ok(a) = reference.to_f32() else {
            continue;
        };
        let b = rebuilt.to_f32()?;
        for (x, y) in a.iter().zip(&b) {
            let diff = (x - y).abs();
            max = max.max(diff);
            sum += diff as f64;
            count += 1;
        }
    }
    println!(
        "roundtrip: max|diff|={max:.6} mean|diff|={:.6} values={count}",
        sum / count.max(1) as f64
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<RefineArgs> {
        let args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        RefineArgs::parse(&args)
    }

    #[test]
    fn refine_args_defaults_and_overrides() {
        let defaults = parse(&[]).unwrap();
        assert_eq!(
            (defaults.steps, defaults.window, defaults.zero_lape),
            (5, 256, false)
        );
        assert!((defaults.lr - 1e-2).abs() < 1e-9);

        let set = parse(&[
            "--steps",
            "3",
            "--lr",
            "0.5",
            "--window",
            "8",
            "--zero-lape",
        ])
        .unwrap();
        assert_eq!((set.steps, set.window, set.zero_lape), (3, 8, true));
        assert!((set.lr - 0.5).abs() < 1e-9);

        assert_eq!(parse(&["--steps", "3", "--steps", "4"]).unwrap().steps, 4);
    }

    #[test]
    fn refine_args_reject_bad_input() {
        assert!(parse(&["--steps"]).is_err());
        assert!(parse(&["--nope"]).is_err());
        assert!(parse(&["--steps", "x"]).is_err());
    }
}
