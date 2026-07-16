use crate::tensor::{d1::Tensor1D, d2::Tensor2D};

pub struct Transformer<const EMBS: usize, const HIDDEN: usize, const ATTEN: usize, const FFN: usize>
{
    pub embed: Tensor2D<HIDDEN, EMBS>,
    pub query: Tensor2D<ATTEN, HIDDEN>,
    pub key: Tensor2D<ATTEN, HIDDEN>,
    pub value: Tensor2D<HIDDEN, HIDDEN>,
    pub ffn_expand: Tensor2D<FFN, HIDDEN>,
    pub ffn_compress: Tensor2D<HIDDEN, FFN>,
    pub unembed: Tensor2D<EMBS, HIDDEN>,
}

impl<const EMBS: usize, const HIDDEN: usize, const ATTEN: usize, const FFN: usize>
    Transformer<EMBS, HIDDEN, ATTEN, FFN>
{
    pub fn embedding(&self, tokens: Vec<usize>) -> Vec<Tensor1D<HIDDEN>> {
        tokens
            .iter()
            .map(|tok| {
                let mut t = Tensor1D::zero();
                t[*tok] = 1.0;
                t.matmul(&self.embed)
            })
            .collect()
    }
}
