//! Minimal latent refinement with Burn autodiff.

use anyhow::{Context, Result};
use burn_tensor::{Bool, Device, Tensor, TensorData};

use crate::pipeline::{PreparedThetaInput, ThetaPipeline};

/// Refinement hyperparameters.
#[derive(Debug, Clone, Copy)]
pub struct RefineConfig {
    pub steps: usize,
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub eval_every: usize,
}

impl RefineConfig {
    /// Evaluation cadence; zero means every step.
    fn eval_step(&self) -> usize {
        self.eval_every.max(1)
    }
}

impl Default for RefineConfig {
    fn default() -> Self {
        Self {
            steps: 20,
            lr: 1e-2,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            eval_every: 5,
        }
    }
}

/// Refinement outcome.
pub struct RefineReport {
    pub initial_loss: f32,
    /// Last evaluated loss. The final step always evaluates, so this is the
    /// loss at `steps`, or `initial_loss` when `steps == 0`.
    pub final_loss: f32,
    pub best_loss: f32,
    pub latents: Tensor<3>,
    pub history: Vec<f32>,
}

struct Adam {
    m: Tensor<3>,
    v: Tensor<3>,
    t: i32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
}

impl Adam {
    fn new(shape: [usize; 3], device: &Device, config: &RefineConfig) -> Self {
        Self {
            m: Tensor::zeros(shape, device),
            v: Tensor::zeros(shape, device),
            t: 0,
            lr: config.lr,
            beta1: config.beta1,
            beta2: config.beta2,
            eps: config.eps,
        }
    }

    fn step(&mut self, parameter: Tensor<3>, gradient: Tensor<3>) -> Tensor<3> {
        self.t += 1;
        self.m = self
            .m
            .clone()
            .mul_scalar(self.beta1)
            .add(gradient.clone().mul_scalar(1.0 - self.beta1));
        self.v = self.v.clone().mul_scalar(self.beta2).add(
            gradient
                .clone()
                .powf_scalar(2.0)
                .mul_scalar(1.0 - self.beta2),
        );
        let m_hat = self.m.clone().div_scalar(1.0 - self.beta1.powi(self.t));
        let v_hat = self.v.clone().div_scalar(1.0 - self.beta2.powi(self.t));
        parameter.sub(
            m_hat
                .div(v_hat.sqrt().add_scalar(self.eps))
                .mul_scalar(self.lr),
        )
    }
}

/// Refine one prepared window, keeping every model weight frozen.
pub fn refine_window(
    pipeline: &ThetaPipeline,
    input: &PreparedThetaInput,
    config: &RefineConfig,
) -> Result<RefineReport> {
    let [_, rows, width] = input.tokens.dims();
    let mask = Tensor::<3, Bool>::from_data(
        TensorData::new(input.tokenized.mask.clone(), [1, rows, width]),
        &pipeline.device,
    );
    let valid = input.tokenized.mask.iter().filter(|v| **v).count() as f32;
    let target = input.tokens.clone();

    let mut latents = pipeline.encode(input).without_autodiff();
    let mut adam = Adam::new(latents.dims(), &latents.device(), config);
    let initial_loss = evaluate(pipeline, input, &latents, &target, &mask, valid)?;
    let mut best_loss = initial_loss;
    let mut best = latents.clone();
    let mut history = vec![initial_loss];

    for step in 1..=config.steps {
        let leaf = latents.clone().autodiff().require_grad();
        let decoded = pipeline.model.decode(
            leaf.clone(),
            input.positions.clone(),
            input.lape.clone(),
            None,
        );
        let loss = masked_mse(decoded, target.clone(), mask.clone(), valid);
        let mut gradients = loss.backward();
        let gradient = leaf
            .grad_remove(&mut gradients)
            .context("latent leaf missing from gradients")?;
        latents = adam.step(latents, gradient);

        if step % config.eval_step() == 0 || step == config.steps {
            let loss = evaluate(pipeline, input, &latents, &target, &mask, valid)?;
            history.push(loss);
            if loss < best_loss {
                best_loss = loss;
                best = latents.clone();
            }
        }
    }

    Ok(RefineReport {
        initial_loss,
        final_loss: *history.last().unwrap(),
        best_loss,
        latents: best,
        history,
    })
}

fn evaluate(
    pipeline: &ThetaPipeline,
    input: &PreparedThetaInput,
    latents: &Tensor<3>,
    target: &Tensor<3>,
    mask: &Tensor<3, Bool>,
    valid: f32,
) -> Result<f32> {
    let decoded = pipeline.decode(latents.clone(), input, None);
    let loss = masked_mse(decoded, target.clone(), mask.clone(), valid);
    Ok(loss.into_scalar::<f32>())
}

fn masked_mse(
    decoded: Tensor<3>,
    target: Tensor<3>,
    mask: Tensor<3, Bool>,
    valid: f32,
) -> Tensor<1> {
    let diff = decoded.sub(target);
    let squared = diff.clone().mul(diff);
    squared.mul(mask.float()).sum().div_scalar(valid.max(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_eval_cadence_means_every_step() {
        let config = RefineConfig {
            eval_every: 0,
            ..Default::default()
        };
        assert_eq!(config.eval_step(), 1);
        let config = RefineConfig {
            eval_every: 5,
            ..Default::default()
        };
        assert_eq!(config.eval_step(), 5);
    }
}
