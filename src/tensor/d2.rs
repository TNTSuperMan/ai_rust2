use crate::tensor::{TensorNum, d1::Tensor1D};

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor2D<const COLS: usize, const ROWS: usize> {
    pub rows: [Tensor1D<COLS>; ROWS],
}

impl<const COLS: usize, const ROWS: usize> Tensor2D<COLS, ROWS> {
    pub fn relu(&self) -> Tensor2D<COLS, ROWS> {
        Tensor2D {
            rows: self
                .rows
                .iter()
                .map(|x| x.relu())
                .collect::<Vec<Tensor1D<COLS>>>()
                .try_into()
                .unwrap(),
        }
    }
    pub fn dot(&self, rhs: &Tensor2D<COLS, ROWS>) -> TensorNum {
        self.rows
            .iter()
            .enumerate()
            .map(|(i, x)| x.dot(&rhs[i]))
            .fold(0.0, |a, b| a + b)
    }
}

impl<const COLS: usize, const ROWS: usize> std::ops::Index<usize> for Tensor2D<COLS, ROWS> {
    type Output = Tensor1D<COLS>;
    fn index(&self, index: usize) -> &Self::Output {
        &self.rows[index]
    }
}

impl<const COLS: usize, const ROWS: usize> std::ops::IndexMut<usize> for Tensor2D<COLS, ROWS> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.rows[index]
    }
}
