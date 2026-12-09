//! Texel tuning: fit the evaluation weights to game results by logistic regression.
//!
//! Each training position carries the result of the game it came from (1, 0.5 or 0 for White). The evaluation e
//! is turned into a predicted score sigmoid(K e / 400), and the weights are adjusted (with Adam) to minimise the mean
//! squared error against the results. K is fitted first, with the starting weights, and then held fixed so the
//! weights keep their centipawn scale.

use crate::board::Board;
use crate::eval::{phase, terms, Params, N, PHASE_MAX};

pub struct Sample {
    /// (feature index, white-minus-black count)
    feats: Vec<(u16, i16)>,
    /// phase / 24: the middlegame share
    mg: f32,
    result: f32,
}

pub fn sample(b: &Board, white_result: f64) -> Sample {
    let mut feats = vec![];
    terms(b, |i, v| feats.push((i as u16, v as i16)));
    Sample { feats, mg: phase(b) as f32 / PHASE_MAX as f32, result: white_result as f32 }
}

fn eval_white(s: &Sample, w: &[f64]) -> f64 {
    let (mut mg, mut eg) = (0.0, 0.0);
    for &(i, v) in &s.feats {
        mg += v as f64 * w[i as usize];
        eg += v as f64 * w[N + i as usize];
    }
    mg * s.mg as f64 + eg * (1.0 - s.mg as f64)
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

pub fn mse(samples: &[Sample], w: &[f64], k: f64) -> f64 {
    samples.iter().map(|s| (s.result as f64 - sigmoid(k * eval_white(s, w) / 400.0 * std::f64::consts::LN_10)).powi(2)).sum::<f64>() / samples.len() as f64
}

/// The K that best maps the given weights' evaluations to results (golden-section search).
pub fn fit_k(samples: &[Sample], w: &[f64]) -> f64 {
    let (mut a, mut b) = (0.1, 4.0);
    let g = (5f64.sqrt() - 1.0) / 2.0;
    for _ in 0..40 {
        let c = b - g * (b - a);
        let d = a + g * (b - a);
        if mse(samples, w, c) < mse(samples, w, d) {
            b = d;
        } else {
            a = c;
        }
    }
    (a + b) / 2.0
}

pub struct TuneLog {
    pub k: f64,
    pub train_mse: Vec<f64>,
    pub valid_mse: Vec<f64>,
}

/// Adam on the full batch. The king's material weight is irrelevant (always cancels) and stays at zero.
pub fn tune(train: &[Sample], valid: &[Sample], start: &Params, epochs: usize, lr: f64) -> (Params, TuneLog) {
    let k = fit_k(train, &start.w);
    let mut w = start.w.clone();
    let (mut m, mut v) = (vec![0.0; 2 * N], vec![0.0; 2 * N]);
    let (b1, b2, eps) = (0.9, 0.999, 1e-8);
    let c = k * std::f64::consts::LN_10 / 400.0;
    let mut log = TuneLog { k, train_mse: vec![mse(train, &w, k)], valid_mse: vec![mse(valid, &w, k)] };
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    for epoch in 1..=epochs {
        // gradient of the mean squared error, computed in parallel chunks
        let chunk = train.len().div_ceil(threads);
        let grads: Vec<Vec<f64>> = std::thread::scope(|sc| {
            let handles: Vec<_> = train
                .chunks(chunk)
                .map(|part| {
                    let w = &w;
                    sc.spawn(move || {
                        let mut g = vec![0.0; 2 * N];
                        for s in part {
                            let p = sigmoid(c * eval_white(s, w));
                            let d = -2.0 * (s.result as f64 - p) * p * (1.0 - p) * c;
                            for &(i, val) in &s.feats {
                                g[i as usize] += d * val as f64 * s.mg as f64;
                                g[N + i as usize] += d * val as f64 * (1.0 - s.mg as f64);
                            }
                        }
                        g
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let n = train.len() as f64;
        for j in 0..2 * N {
            let g: f64 = grads.iter().map(|x| x[j]).sum::<f64>() / n;
            m[j] = b1 * m[j] + (1.0 - b1) * g;
            v[j] = b2 * v[j] + (1.0 - b2) * g * g;
            let mh = m[j] / (1.0 - b1.powi(epoch as i32));
            let vh = v[j] / (1.0 - b2.powi(epoch as i32));
            w[j] -= lr * mh / (vh.sqrt() + eps);
        }
        w[5] = 0.0;
        w[N + 5] = 0.0;
        if epoch % 25 == 0 || epoch == epochs {
            log.train_mse.push(mse(train, &w, k));
            log.valid_mse.push(mse(valid, &w, k));
        }
    }
    (Params { w }, log)
}
