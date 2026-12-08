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
    tokenizer::ThetaTokenizer,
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
            let mut steps = 5usize;
            let mut lr = 1e-2f32;
            let mut window = 256usize;
            let mut zero_lape = false;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--steps" => {
                        steps = rest.get(i + 1).context("--steps needs a value")?.parse()?;
                        i += 2;
                    }
                    "--lr" => {
                        lr = rest.get(i + 1).context("--lr needs a value")?.parse()?;
                        i += 2;
                    }
                    "--window" => {
                        window = rest.get(i + 1).context("--window needs a value")?.parse()?;
                        i += 2;
                    }
                    "--zero-lape" => {
                        zero_lape = true;
                        i += 1;
                    }
                    other => bail!("unknown refine option {other:?}"),
                }
            }
            refine(checkpoint, input, steps, lr, window, zero_lape)
        }
        _ => {
            bail!("usage: theta-cli roundtrip [--zero-lape] <theta-model-dir> <state.safetensors>")
        }
    }
}

fn refine(
    checkpoint: &str,
    input: &str,
    steps: usize,
    lr: f32,
    window: usize,
    zero_lape: bool,
) -> Result<()> {
    let device = Device::flex().autodiff();
    let mut pipeline = if zero_lape {
        ThetaPipeline::from_checkpoint_without_lape(Path::new(checkpoint), &device)?
    } else {
        ThetaPipeline::from_checkpoint(Path::new(checkpoint), &device)?
    }
    .with_window_size(window);
    let state = load_state_dict(Path::new(input))?;
    let lape: Option<HashMap<String, Vec<f32>>> = zero_lape.then(|| {
        state
            .tensors
            .iter()
            .map(|entry| (entry.name.clone(), vec![0.0; 512]))
            .collect()
    });
    let prepared = pipeline.prepare_windows(&state, lape.as_ref())?;
    let first = prepared.first().context("no windows to refine")?;
    let report = refine_window(
        &pipeline,
        first,
        &RefineConfig {
            steps,
            lr,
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
    let mut pipeline = if zero_lape {
        ThetaPipeline::from_checkpoint_without_lape(Path::new(checkpoint), &device)?
    } else {
        ThetaPipeline::from_checkpoint(Path::new(checkpoint), &device)?
    };
    eprintln!(
        "loaded Theta: d_model={} layers={}",
        pipeline.config.d_model, pipeline.config.num_layers
    );
    let state = load_state_dict(Path::new(input))?;
    eprintln!("input: {} tensors", state.tensors.len());
    let lape: Option<HashMap<String, Vec<f32>>> = zero_lape.then(|| {
        state
            .tensors
            .iter()
            .map(|entry| (entry.name.clone(), vec![0.0; 512]))
            .collect()
    });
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
