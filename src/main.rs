use rand::{RngExt, rngs::ThreadRng};

use crate::{tensor::d2::Tensor2D, transformer::Transformer};

mod softmax;
mod tensor;
mod transformer;

fn rand_tensor<const COLS: usize, const ROWS: usize>(rng: &mut ThreadRng) -> Tensor2D<COLS, ROWS> {
    let mut tensor = Tensor2D::zero();
    for t1d in tensor.0.iter_mut() {
        for t in t1d.0.iter_mut() {
            *t = rng.random_range(-1.0..1.0);
        }
    }
    tensor
}

fn main() {
    println!("Hello, world!");

    let mut rng = ThreadRng::default();

    let transformer: Transformer<10, 4, 2, 8> = Transformer {
        embed: rand_tensor(&mut rng),
        query: rand_tensor(&mut rng),
        key: rand_tensor(&mut rng),
        value: rand_tensor(&mut rng),
        ffn_expand: rand_tensor(&mut rng),
        ffn_compress: rand_tensor(&mut rng),
        unembed: rand_tensor(&mut rng),
    };

    let p = transformer.compute_next_prob(&[1, 2, 3, 4]);
    for (i, prob) in p.0.iter().enumerate() {
        println!("{i}: {:.2}%", prob * 100.0);
    }
}
