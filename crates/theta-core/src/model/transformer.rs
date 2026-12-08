//! Theta Transformer stacks: unconditioned encoder and AdaLN decoder.

use burn_tensor::Tensor;

use super::{
    block::Block,
    conditioning::AdaLNHead,
    layers::{LayerNorm, Linear},
    position::ProjectedSinusoidalPositionEmbeddings,
};

/// Stack of Theta blocks with the optional final AdaLN modulation.
#[derive(Debug, Clone)]
pub struct GPTTransformer {
    pub blocks: Vec<Block>,
    pub ln_f: Option<LayerNorm>,
    pub final_adaln: Option<AdaLNHead>,
}

impl GPTTransformer {
    pub fn forward(&self, x: Tensor<3>, condition: Option<Tensor<3>>) -> Tensor<3> {
        let mut x = x;
        for block in &self.blocks {
            x = block.forward(x, condition.clone());
        }
        match (&self.ln_f, &self.final_adaln, condition) {
            (Some(ln), Some(adaln), Some(condition)) => {
                let mods = adaln.forward(condition);
                ln.forward(x)
                    .mul(mods[1].clone().add_scalar(1.0))
                    .add(mods[0].clone())
            }
            (Some(ln), _, _) => ln.forward(x),
            _ => x,
        }
    }
}

/// One Theta encoder or decoder Transformer.
#[derive(Debug, Clone)]
pub struct ThetaTransformer {
    pub input_layer: Linear,
    pub position_embedding: ProjectedSinusoidalPositionEmbeddings,
    pub transformer: GPTTransformer,
    pub output_layer: Linear,
}

impl ThetaTransformer {
    pub fn forward(
        &self,
        x: Tensor<3>,
        pos: Tensor<3>,
        position_extra: Vec<Tensor<3>>,
        adaln_condition: Option<Tensor<3>>,
    ) -> Tensor<3> {
        let x = self.input_layer.forward(x);
        let x = self.position_embedding.forward(x, pos, position_extra);
        let x = self.transformer.forward(x, adaln_condition);
        self.output_layer.forward(x)
    }
}
