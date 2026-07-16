use crate::tensor::{TensorNum, d1::Tensor1D};

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor2D<const COLS: usize, const ROWS: usize>(pub [Tensor1D<COLS>; ROWS]);

impl<const COLS: usize, const ROWS: usize> Tensor2D<COLS, ROWS> {
    pub fn zero() -> Tensor2D<COLS, ROWS> {
        Tensor2D(core::array::repeat::<Tensor1D<COLS>, ROWS>(Tensor1D::zero()))
    }
    pub fn relu(&self) -> Tensor2D<COLS, ROWS> {
        Tensor2D(
            self.0
                .iter()
                .map(|x| x.relu())
                .collect::<Vec<Tensor1D<COLS>>>()
                .try_into()
                .unwrap(),
        )
    }
    pub fn dot(&self, rhs: &Tensor2D<COLS, ROWS>) -> TensorNum {
        self.0
            .iter()
            .enumerate()
            .map(|(i, x)| x.dot(&rhs[i]))
            .fold(0.0, |a, b| a + b)
    }
    pub fn matmul<const N: usize>(&self, rhs: &Tensor2D<N, COLS>) -> Tensor2D<N, ROWS> {
        let mut sums = Tensor2D::zero();

        for (row_i, row) in self.0.iter().enumerate() {
            for n_i in 0..N {
                sums[row_i][n_i] = row
                    .0
                    .iter()
                    .enumerate()
                    .map(|(col_i, x)| x * rhs[col_i][n_i])
                    .fold(0.0, |a, b| a + b);
            }
        }

        sums
    }
}

impl<const COLS: usize, const ROWS: usize> std::ops::Index<usize> for Tensor2D<COLS, ROWS> {
    type Output = Tensor1D<COLS>;
    fn index(&self, index: usize) -> &Self::Output {
        &self.0[index]
    }
}

impl<const COLS: usize, const ROWS: usize> std::ops::IndexMut<usize> for Tensor2D<COLS, ROWS> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.0[index]
    }
}
