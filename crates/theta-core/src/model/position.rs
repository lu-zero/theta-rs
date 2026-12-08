//! Projected sinusoidal position mixing for `(row, col)` coordinates.

use burn_tensor::Tensor;

use super::layers::Linear;

/// Adds a learned mix of sinusoidal row/column positions and extra signals.
#[derive(Debug, Clone)]
pub struct ProjectedSinusoidalPositionEmbeddings {
    pub mix: Linear,
    pub div_term: Tensor<1>,
    pub pos_columns: Vec<usize>,
}

impl ProjectedSinusoidalPositionEmbeddings {
    pub fn forward(&self, x: Tensor<3>, pos: Tensor<3>, extra: Vec<Tensor<3>>) -> Tensor<3> {
        let [batch, seq, dim] = x.dims();
        let half = self.div_term.dims()[0];
        let div_term = self.div_term.clone().reshape([1, 1, half]);
        let mut columns = Vec::with_capacity(self.pos_columns.len());
        for &column in &self.pos_columns {
            let angle = pos.clone().narrow(2, column, 1).mul(div_term.clone());
            let sin = angle.clone().sin();
            let cos = angle.cos();
            let stacked: Tensor<4> = Tensor::stack(vec![sin, cos], 3);
            let stacked = stacked.reshape([batch, seq, dim]);
            columns.push(stacked);
        }
        let pos_emb = Tensor::cat(columns, 2);
        let mut parts = extra;
        parts.push(pos_emb);
        let mixed = self.mix.forward(Tensor::cat(parts, 2));
        x.add(mixed)
    }
}

#[cfg(test)]
mod tests {
    use burn_tensor::Device;

    use super::*;

    #[test]
    fn mixes_positions_and_extra_signals() {
        let device = Device::flex();
        let dim = 8;
        let pos = ProjectedSinusoidalPositionEmbeddings {
            mix: Linear {
                weight: Tensor::<2>::ones([3 * dim, dim], &device),
                bias: Some(Tensor::<1>::zeros([dim], &device)),
            },
            div_term: Tensor::<1>::ones([dim / 2], &device),
            pos_columns: vec![1, 2],
        };
        let x = Tensor::<3>::zeros([2, 5, dim], &device);
        let positions = Tensor::<3>::zeros([2, 5, 3], &device);
        let extra = Tensor::<3>::zeros([2, 5, dim], &device);
        assert_eq!(pos.forward(x, positions, vec![extra]).dims(), [2, 5, dim]);
    }
}
