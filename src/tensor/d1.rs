use crate::tensor::TensorNum;

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor1D<const COLS: usize> {
    pub row: [TensorNum; COLS],
}

impl<const COLS: usize> Tensor1D<COLS> {
    pub fn relu(&self) -> Tensor1D<COLS> {
        Tensor1D {
            row: self
                .row
                .iter()
                .map(|x| x.max(0.0))
                .collect::<Vec<TensorNum>>()
                .try_into()
                .unwrap(),
        }
    }
    pub fn dot(&self, rhs: &Tensor1D<COLS>) -> TensorNum {
        self.row
            .iter()
            .enumerate()
            .map(|(i, x)| x * rhs.row[i])
            .fold(0.0, |a, b| a + b)
    }
}

impl<const COLS: usize> std::ops::Index<usize> for Tensor1D<COLS> {
    type Output = TensorNum;
    fn index(&self, index: usize) -> &Self::Output {
        &self.row[index]
    }
}

impl<const COLS: usize> std::ops::IndexMut<usize> for Tensor1D<COLS> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.row[index]
    }
}

impl<const COLS: usize> std::ops::Add<&Tensor1D<COLS>> for &Tensor1D<COLS> {
    type Output = Tensor1D<COLS>;
    fn add(self, rhs: &Tensor1D<COLS>) -> Self::Output {
        Tensor1D {
            row: self
                .row
                .iter()
                .enumerate()
                .map(|(i, x)| x + rhs.row[i])
                .collect::<Vec<TensorNum>>()
                .try_into()
                .unwrap(),
        }
    }
}

impl<const COLS: usize> std::ops::Sub<&Tensor1D<COLS>> for &Tensor1D<COLS> {
    type Output = Tensor1D<COLS>;
    fn sub(self, rhs: &Tensor1D<COLS>) -> Self::Output {
        Tensor1D {
            row: self
                .row
                .iter()
                .enumerate()
                .map(|(i, x)| x - rhs.row[i])
                .collect::<Vec<TensorNum>>()
                .try_into()
                .unwrap(),
        }
    }
}

impl<const COLS: usize> std::ops::Mul<&Tensor1D<COLS>> for &Tensor1D<COLS> {
    type Output = Tensor1D<COLS>;
    fn mul(self, rhs: &Tensor1D<COLS>) -> Self::Output {
        Tensor1D {
            row: self
                .row
                .iter()
                .enumerate()
                .map(|(i, x)| x * rhs.row[i])
                .collect::<Vec<TensorNum>>()
                .try_into()
                .unwrap(),
        }
    }
}

impl<const COLS: usize> std::ops::Div<&Tensor1D<COLS>> for &Tensor1D<COLS> {
    type Output = Tensor1D<COLS>;
    fn div(self, rhs: &Tensor1D<COLS>) -> Self::Output {
        Tensor1D {
            row: self
                .row
                .iter()
                .enumerate()
                .map(|(i, x)| x / rhs.row[i])
                .collect::<Vec<TensorNum>>()
                .try_into()
                .unwrap(),
        }
    }
}
