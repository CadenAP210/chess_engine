//! A bitboard chess engine: move generation (`board`, `attacks`), evaluation (`eval`), search (`search`),
//! engine-vs-engine matches (`games`) and evaluation tuning (`tune`).

pub mod attacks;
pub mod board;
pub mod eval;
pub mod games;
pub mod search;
pub mod tune;

/// Weights produced by `cargo run --release --bin experiments` (Texel tuning on self-play games), if present.
pub const TUNED: Option<&str> = None;

/// The evaluation weights the engine plays with: the tuned ones when available.
pub fn default_params() -> eval::Params {
    TUNED.and_then(eval::Params::from_text).unwrap_or_else(eval::Params::default_hand)
}
