use crate::tensor::{TensorNum, d2::Tensor2D};

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor1D<const COLS: usize>(pub [TensorNum; COLS]);

impl<const COLS: usize> Tensor1D<COLS> {
    pub fn zero() -> Tensor1D<COLS> {
        Tensor1D([0.0; COLS])
    }
    pub fn relu(&self) -> Tensor1D<COLS> {
        Tensor1D(
            self.0
                .iter()
                .map(|x| x.max(0.0))
                .collect::<Vec<TensorNum>>()
                .try_into()
                .unwrap(),
        )
    }
    pub fn dot(&self, rhs: &Tensor1D<COLS>) -> TensorNum {
        self.0
            .iter()
            .enumerate()
            .map(|(i, x)| x * rhs[i])
            .fold(0.0, |a, b| a + b)
    }
    pub fn matmul<const N: usize>(&self, rhs: &Tensor2D<N, COLS>) -> Tensor1D<N> {
        let mut sums = Tensor1D::zero();

        for n_i in 0..N {
            sums[n_i] = self
                .0
                .iter()
                .enumerate()
                .map(|(col_i, x)| x * rhs[col_i][n_i])
                .fold(0.0, |a, b| a + b);
        }

        sums
    }
    pub fn softmax(&self) -> Tensor1D<COLS> {
        let max = self.0.iter().cloned().fold(TensorNum::MAX, TensorNum::max);
        let exps: [TensorNum; COLS] = (0..COLS)
            .map(|i| (self.0[i] - max).exp())
            .collect::<Vec<TensorNum>>()
            .try_into()
            .unwrap();

        let sum: TensorNum = exps.iter().sum();

        Tensor1D(
            exps.iter()
                .enumerate()
                .map(|(i, x)| x / sum)
                .collect::<Vec<TensorNum>>()
                .try_into()
                .unwrap(),
        )
    }
}

impl<const COLS: usize> std::ops::Index<usize> for Tensor1D<COLS> {
    type Output = TensorNum;
    fn index(&self, index: usize) -> &Self::Output {
        &self.0[index]
    }
}

impl<const COLS: usize> std::ops::IndexMut<usize> for Tensor1D<COLS> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.0[index]
    }
}

impl<const COLS: usize> std::ops::Add<&Tensor1D<COLS>> for &Tensor1D<COLS> {
    type Output = Tensor1D<COLS>;
    fn add(self, rhs: &Tensor1D<COLS>) -> Self::Output {
        Tensor1D(
            self.0
                .iter()
                .enumerate()
                .map(|(i, x)| x + rhs[i])
                .collect::<Vec<TensorNum>>()
                .try_into()
                .unwrap(),
        )
    }
}

impl<const COLS: usize> std::ops::Sub<&Tensor1D<COLS>> for &Tensor1D<COLS> {
    type Output = Tensor1D<COLS>;
    fn sub(self, rhs: &Tensor1D<COLS>) -> Self::Output {
        Tensor1D(
            self.0
                .iter()
                .enumerate()
                .map(|(i, x)| x - rhs[i])
                .collect::<Vec<TensorNum>>()
                .try_into()
                .unwrap(),
        )
    }
}

impl<const COLS: usize> std::ops::Mul<&Tensor1D<COLS>> for &Tensor1D<COLS> {
    type Output = Tensor1D<COLS>;
    fn mul(self, rhs: &Tensor1D<COLS>) -> Self::Output {
        Tensor1D(
            self.0
                .iter()
                .enumerate()
                .map(|(i, x)| x * rhs[i])
                .collect::<Vec<TensorNum>>()
                .try_into()
                .unwrap(),
        )
    }
}

impl<const COLS: usize> std::ops::Div<&Tensor1D<COLS>> for &Tensor1D<COLS> {
    type Output = Tensor1D<COLS>;
    fn div(self, rhs: &Tensor1D<COLS>) -> Self::Output {
        Tensor1D(
            self.0
                .iter()
                .enumerate()
                .map(|(i, x)| x / rhs[i])
                .collect::<Vec<TensorNum>>()
                .try_into()
                .unwrap(),
        )
    }
}
