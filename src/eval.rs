//! Static evaluation: a weighted sum of features, blended between middlegame and endgame weights by how much
//! material is left ("tapered" evaluation).
//!
//! Every term is linear in the weights, so the weights can be fitted to game results by logistic regression
//! (Texel tuning; see `tune`). `terms` lists each feature as (index, white count minus black count), and both the
//! search and the tuner use it, so they can never disagree.

use crate::attacks::{self, Bb, FILE_A};
use crate::board::*;

// feature layout (the same for the middlegame and endgame halves)
pub const MAT: usize = 0; // 6: material per piece type
pub const RANK: usize = 6; // 6 x 8: piece on relative rank r
pub const FILE: usize = 54; // 6 x 8: piece on file f
pub const MOB: usize = 102; // 4: squares attacked by N, B, R, Q (not occupied by own pieces)
pub const PASSED: usize = 106; // 8: passed pawn on relative rank r
pub const DOUBLED: usize = 114;
pub const ISOLATED: usize = 115;
pub const BISHOP_PAIR: usize = 116;
pub const ROOK_OPEN: usize = 117;
pub const ROOK_SEMI: usize = 118;
pub const SHIELD: usize = 119; // own pawns directly in front of the king
pub const N: usize = 120;

pub const PHASE_MAX: i32 = 24;

#[derive(Clone)]
pub struct Params {
    /// weights[..N] middlegame, weights[N..] endgame, in centipawns
    pub w: Vec<f64>,
}

impl Params {
    /// Hand-chosen starting weights.
    pub fn default_hand() -> Params {
        let mut mg = vec![0.0; N];
        let mut eg = vec![0.0; N];
        let set = |v: &mut Vec<f64>, base: usize, vals: &[f64]| {
            for (i, x) in vals.iter().enumerate() {
                v[base + i] = *x;
            }
        };
        set(&mut mg, MAT, &[82.0, 337.0, 365.0, 477.0, 1025.0, 0.0]);
        set(&mut eg, MAT, &[94.0, 281.0, 297.0, 512.0, 936.0, 0.0]);
        let rank_mg: [[f64; 8]; 6] = [
            [0.0, 0.0, 5.0, 10.0, 20.0, 35.0, 60.0, 0.0],
            [-20.0, -5.0, 5.0, 10.0, 15.0, 15.0, 5.0, -20.0],
            [-5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 0.0, -10.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 20.0, 5.0],
            [0.0; 8],
            [20.0, 0.0, -20.0, -30.0, -40.0, -40.0, -40.0, -40.0],
        ];
        let rank_eg: [[f64; 8]; 6] = [
            [0.0, 0.0, 5.0, 15.0, 30.0, 50.0, 80.0, 0.0],
            [-20.0, -5.0, 5.0, 10.0, 10.0, 10.0, 0.0, -20.0],
            [-5.0, 0.0, 5.0, 5.0, 5.0, 5.0, 0.0, -5.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 10.0, 5.0],
            [-10.0, -5.0, 0.0, 5.0, 5.0, 5.0, 5.0, 0.0],
            [-30.0, -10.0, 0.0, 10.0, 15.0, 15.0, 10.0, -10.0],
        ];
        let file_mg: [[f64; 8]; 6] = [
            [0.0, 0.0, 0.0, 5.0, 5.0, 0.0, 0.0, 0.0],
            [-15.0, -5.0, 0.0, 5.0, 5.0, 0.0, -5.0, -15.0],
            [-5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -5.0],
            [0.0, 0.0, 5.0, 10.0, 10.0, 5.0, 0.0, 0.0],
            [-5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -5.0],
            [10.0, 20.0, 0.0, -10.0, -10.0, 0.0, 20.0, 10.0],
        ];
        let file_eg: [[f64; 8]; 6] = [
            [0.0; 8],
            [-15.0, -5.0, 0.0, 5.0, 5.0, 0.0, -5.0, -15.0],
            [-5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -5.0],
            [0.0; 8],
            [-5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -5.0],
            [-20.0, -5.0, 5.0, 10.0, 10.0, 5.0, -5.0, -20.0],
        ];
        for p in 0..6 {
            set(&mut mg, RANK + 8 * p, &rank_mg[p]);
            set(&mut eg, RANK + 8 * p, &rank_eg[p]);
            set(&mut mg, FILE + 8 * p, &file_mg[p]);
            set(&mut eg, FILE + 8 * p, &file_eg[p]);
        }
        set(&mut mg, MOB, &[4.0, 5.0, 2.0, 1.0]);
        set(&mut eg, MOB, &[4.0, 5.0, 4.0, 2.0]);
        set(&mut mg, PASSED, &[0.0, 5.0, 5.0, 10.0, 20.0, 35.0, 60.0, 0.0]);
        set(&mut eg, PASSED, &[0.0, 10.0, 15.0, 25.0, 45.0, 70.0, 110.0, 0.0]);
        mg[DOUBLED] = -10.0;
        eg[DOUBLED] = -20.0;
        mg[ISOLATED] = -10.0;
        eg[ISOLATED] = -10.0;
        mg[BISHOP_PAIR] = 30.0;
        eg[BISHOP_PAIR] = 50.0;
        mg[ROOK_OPEN] = 25.0;
        eg[ROOK_OPEN] = 10.0;
        mg[ROOK_SEMI] = 10.0;
        eg[ROOK_SEMI] = 5.0;
        mg[SHIELD] = 10.0;
        mg.extend(eg);
        Params { w: mg }
    }

    /// Material only (for the strength ladder).
    pub fn material_only() -> Params {
        let h = Params::default_hand();
        let mut w = vec![0.0; 2 * N];
        for i in 0..6 {
            w[MAT + i] = h.w[MAT + i];
            w[N + MAT + i] = h.w[N + MAT + i];
        }
        Params { w }
    }

    pub fn to_text(&self) -> String {
        self.w.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>().join(" ")
    }

    pub fn from_text(s: &str) -> Option<Params> {
        let w: Vec<f64> = s.split_whitespace().map(|x| x.parse().ok()).collect::<Option<_>>()?;
        if w.len() == 2 * N { Some(Params { w }) } else { None }
    }
}

/// Game phase: 24 with all pieces on the board, 0 with only kings and pawns.
pub fn phase(b: &Board) -> i32 {
    let mut p = 0;
    for c in 0..2 {
        p += (b.pieces[c][KNIGHT] | b.pieces[c][BISHOP]).count_ones() as i32;
        p += 2 * b.pieces[c][ROOK].count_ones() as i32;
        p += 4 * b.pieces[c][QUEEN].count_ones() as i32;
    }
    p.min(PHASE_MAX)
}

fn file_mask(f: usize) -> Bb {
    FILE_A << f
}

/// Squares in front of a pawn on its file and the two neighbouring files (for passed pawns).
fn front_span(color: usize, sq: usize) -> Bb {
    let f = sq % 8;
    let mut files = file_mask(f);
    if f > 0 {
        files |= file_mask(f - 1);
    }
    if f < 7 {
        files |= file_mask(f + 1);
    }
    let r = sq / 8;
    let ahead = if color == WHITE { if r == 7 { 0 } else { !0u64 << (8 * (r + 1)) } } else { (1u64 << (8 * r)) - 1 };
    files & ahead
}

/// Emit every feature as (index, white count - black count).
#[inline]
pub fn terms<F: FnMut(usize, i32)>(b: &Board, mut sink: F) {
    let occ = b.occupied();
    let mut counts = [0i32; N];
    let a = &mut counts;
    for c in 0..2 {
        let s = if c == WHITE { 1 } else { -1 };
        let own = b.occ[c];
        let own_pawns = b.pieces[c][PAWN];
        let opp_pawns = b.pieces[1 - c][PAWN];
        for p in 0..6 {
            let mut bb = b.pieces[c][p];
            while bb != 0 {
                let sq = bb.trailing_zeros() as usize;
                bb &= bb - 1;
                let rel_rank = if c == WHITE { sq / 8 } else { 7 - sq / 8 };
                a[MAT + p] += s;
                a[RANK + 8 * p + rel_rank] += s;
                a[FILE + 8 * p + sq % 8] += s;
                match p {
                    KNIGHT => a[MOB] += s * (attacks::knight(sq) & !own).count_ones() as i32,
                    BISHOP => a[MOB + 1] += s * (attacks::bishop(sq, occ) & !own).count_ones() as i32,
                    ROOK => {
                        a[MOB + 2] += s * (attacks::rook(sq, occ) & !own).count_ones() as i32;
                        let fm = file_mask(sq % 8);
                        if fm & own_pawns == 0 {
                            a[if fm & opp_pawns == 0 { ROOK_OPEN } else { ROOK_SEMI }] += s;
                        }
                    }
                    QUEEN => a[MOB + 3] += s * (attacks::queen(sq, occ) & !own).count_ones() as i32,
                    PAWN => {
                        if front_span(c, sq) & opp_pawns == 0 {
                            a[PASSED + rel_rank] += s;
                        }
                        let f = sq % 8;
                        let mut adj = 0;
                        if f > 0 {
                            adj |= file_mask(f - 1);
                        }
                        if f < 7 {
                            adj |= file_mask(f + 1);
                        }
                        if adj & own_pawns == 0 {
                            a[ISOLATED] += s;
                        }
                    }
                    KING => {
                        let shield = if c == WHITE { attacks::king(sq) & !(!0u64 >> (63 - sq)) } else { attacks::king(sq) & ((1u64 << sq) - 1) };
                        let shield = shield & !(attacks::RANK_1 << (8 * (sq / 8)));
                        a[SHIELD] += s * (shield & own_pawns).count_ones() as i32;
                    }
                    _ => {}
                }
            }
        }
        for f in 0..8 {
            let n = (own_pawns & file_mask(f)).count_ones() as i32;
            if n > 1 {
                a[DOUBLED] += s * (n - 1);
            }
        }
        if b.pieces[c][BISHOP].count_ones() >= 2 {
            a[BISHOP_PAIR] += s;
        }
    }
    for (i, &v) in a.iter().enumerate() {
        if v != 0 {
            sink(i, v);
        }
    }
}

/// Evaluation in centipawns from the side to move's point of view.
pub fn evaluate(b: &Board, p: &Params) -> i32 {
    let (mut mg, mut eg) = (0.0, 0.0);
    terms(b, |i, v| {
        mg += v as f64 * p.w[i];
        eg += v as f64 * p.w[N + i];
    });
    let ph = phase(b) as f64;
    let score = (mg * ph + eg * (PHASE_MAX as f64 - ph)) / PHASE_MAX as f64;
    let s = score.round() as i32;
    if b.side == WHITE { s } else { -s }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mirror(fen: &str) -> String {
        // flip the board vertically and swap colours
        let parts: Vec<&str> = fen.split_whitespace().collect();
        let ranks: Vec<String> = parts[0]
            .split('/')
            .rev()
            .map(|r| r.chars().map(|c| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() }).collect())
            .collect();
        let side = if parts[1] == "w" { "b" } else { "w" };
        let castle: String = parts[2].chars().map(|c| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() }).collect();
        format!("{} {} {} - 0 1", ranks.join("/"), side, castle)
    }

    #[test]
    fn evaluation_is_colour_symmetric() {
        let p = Params::default_hand();
        for fen in [
            START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        ] {
            let a = evaluate(&Board::from_fen(fen).unwrap(), &p);
            let b = evaluate(&Board::from_fen(&mirror(fen)).unwrap(), &p);
            assert_eq!(a, b, "{fen}");
        }
        assert_eq!(evaluate(&Board::start(), &p), 0);
    }

    #[test]
    fn material_matters() {
        let p = Params::default_hand();
        let up_a_queen = Board::from_fen("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap();
        assert!(evaluate(&up_a_queen, &p) > 800);
    }

    #[test]
    fn text_round_trip() {
        let p = Params::default_hand();
        assert_eq!(Params::from_text(&p.to_text()).unwrap().w, p.w);
    }
}
