use crate::{
    softmax::softmax,
    tensor::{TensorNum, d1::Tensor1D, d2::Tensor2D},
};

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
    fn embedding(&self, tokens: &[usize]) -> Vec<Tensor1D<HIDDEN>> {
        tokens
            .iter()
            .map(|tok| {
                let mut t = Tensor1D::zero();
                t[*tok] = 1.0; // TODO: position encoding
                t.matmul(&self.embed)
            })
            .collect()
    }
    fn attention(&self, embeds: &[Tensor1D<HIDDEN>]) -> Vec<Tensor1D<HIDDEN>> {
        let queries: Vec<Tensor1D<ATTEN>> =
            embeds.iter().map(|emb| emb.matmul(&self.query)).collect();
        let keys: Vec<Tensor1D<ATTEN>> = embeds.iter().map(|emb| emb.matmul(&self.key)).collect();
        let values: Vec<Tensor1D<HIDDEN>> =
            embeds.iter().map(|emb| emb.matmul(&self.value)).collect();

        // TODO: mask
        let attention_pattern = queries.iter().map(|query| {
            let pattern_line_raw: Vec<TensorNum> = keys.iter().map(|key| query.dot(key)).collect();
            softmax(&pattern_line_raw)
        });

        let mut new_embeds = embeds.to_vec();

        for (q, line) in attention_pattern.enumerate() {
            for (k, p) in line.iter().enumerate() {
                new_embeds[q] = &new_embeds[q] + &(&values[k] * *p);
            }
        }

        new_embeds
    }
    fn ffn(&self, embeds: &[Tensor1D<HIDDEN>]) -> Vec<Tensor1D<HIDDEN>> {
        embeds
            .iter()
            .map(|emb| {
                emb.matmul(&self.ffn_expand)
                    .relu()
                    .matmul(&self.ffn_compress)
            })
            .collect()
    }
    fn unembedding(&self, hidden: &Tensor1D<HIDDEN>) -> Tensor1D<EMBS> {
        hidden.matmul(&self.unembed).softmax()
    }

    pub fn compute_next_prob(&self, tokens: &[usize]) -> Tensor1D<EMBS> {
        let embs = self.embedding(tokens);
        let attended = self.attention(&embs);
        let ffn_passed = self.ffn(&attended);
        self.unembedding(ffn_passed.last().unwrap())
    }
}
