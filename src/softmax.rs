use crate::tensor::TensorNum;

pub fn softmax(data: &[TensorNum]) -> Vec<TensorNum> {
    let max = data
        .iter()
        .cloned()
        .fold(TensorNum::NEG_INFINITY, TensorNum::max);
    let exps: Vec<TensorNum> = data
        .iter()
        .map(|x| (x - max).exp())
        .collect::<Vec<TensorNum>>()
        .try_into()
        .unwrap();

    let sum: TensorNum = exps.iter().sum();

    exps.iter().map(|x| x / sum).collect()
}
