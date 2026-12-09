//! Alpha-beta search: iterative deepening, principal variation search, a transposition table, quiescence search,
//! move ordering (hash move, MVV-LVA captures, killers, history), null-move pruning, late move reductions and check
//! extensions. Each enhancement can be switched off to measure what it is worth.

use crate::board::*;
use crate::eval::{evaluate, Params};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub const INF: i32 = 32000;
pub const MATE: i32 = 31000;
const MAX_PLY: usize = 128;

#[derive(Clone, Copy, Debug)]
pub struct Features {
    pub alpha_beta: bool,
    pub quiescence: bool,
    pub tt: bool,
    pub ordering: bool, // MVV-LVA, killers and history
    pub null_move: bool,
    pub lmr: bool,
    pub pvs: bool,
}

impl Features {
    pub const ALL: Features =
        Features { alpha_beta: true, quiescence: true, tt: true, ordering: true, null_move: true, lmr: true, pvs: true };
}

#[derive(Clone, Copy, Default)]
struct Entry {
    key: u64,
    mv: Move,
    score: i16,
    depth: i8,
    bound: u8, // 1 exact, 2 lower, 3 upper
}

pub struct Tt {
    table: Vec<Entry>,
    mask: usize,
}

impl Tt {
    pub fn new(mb: usize) -> Tt {
        let n = (mb * 1024 * 1024 / std::mem::size_of::<Entry>()).next_power_of_two() / 2;
        Tt { table: vec![Entry::default(); n.max(1024)], mask: n.max(1024) - 1 }
    }
    pub fn clear(&mut self) {
        self.table.iter_mut().for_each(|e| *e = Entry::default());
    }
    fn probe(&self, key: u64) -> Option<Entry> {
        let e = self.table[key as usize & self.mask];
        if e.key == key && e.bound != 0 { Some(e) } else { None }
    }
    fn store(&mut self, key: u64, mv: Move, score: i32, depth: i32, bound: u8) {
        let slot = &mut self.table[key as usize & self.mask];
        if slot.key != key || depth as i8 >= slot.depth || bound == 1 {
            let mv = if mv.is_null() && slot.key == key { slot.mv } else { mv };
            *slot = Entry { key, mv, score: score as i16, depth: depth as i8, bound };
        }
    }
}

pub struct Limits {
    pub depth: i32,
    pub nodes: u64,
    pub time_ms: u64,
}

impl Limits {
    pub fn depth(d: i32) -> Limits {
        Limits { depth: d, nodes: u64::MAX, time_ms: u64::MAX }
    }
    pub fn nodes(n: u64) -> Limits {
        Limits { depth: MAX_PLY as i32 - 1, nodes: n, time_ms: u64::MAX }
    }
    pub fn time(ms: u64) -> Limits {
        Limits { depth: MAX_PLY as i32 - 1, nodes: u64::MAX, time_ms: ms }
    }
}

pub struct SearchResult {
    pub best: Move,
    pub score: i32,
    pub depth: i32,
    pub nodes: u64,
    pub pv: Vec<Move>,
}

pub struct Searcher {
    pub params: Params,
    pub features: Features,
    pub tt: Tt,
    pub stop: Arc<AtomicBool>,
    killers: [[Move; 2]; MAX_PLY],
    history: Box<[[[i32; 64]; 64]; 2]>,
    nodes: u64,
    limits: Limits,
    start: Instant,
    aborted: bool,
    /// Hashes of positions earlier in the game and on the current search path, for repetition detection.
    pub game_history: Vec<u64>,
    path: Vec<u64>,
    pv_table: Vec<Vec<Move>>,
    pub verbose: bool,
}

const PIECE_VALUE: [i32; 6] = [100, 320, 330, 500, 900, 20000];

impl Searcher {
    pub fn new(params: Params, features: Features, tt_mb: usize) -> Searcher {
        Searcher {
            params,
            features,
            tt: Tt::new(tt_mb),
            stop: Arc::new(AtomicBool::new(false)),
            killers: [[Move::NULL; 2]; MAX_PLY],
            history: Box::new([[[0; 64]; 64]; 2]),
            nodes: 0,
            limits: Limits::depth(1),
            start: Instant::now(),
            aborted: false,
            game_history: vec![],
            path: Vec::with_capacity(MAX_PLY),
            pv_table: vec![vec![]; MAX_PLY + 1],
            verbose: false,
        }
    }

    pub fn new_game(&mut self) {
        self.tt.clear();
        self.history.iter_mut().for_each(|h| h.iter_mut().for_each(|r| r.fill(0)));
        self.game_history.clear();
    }

    fn time_up(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        if self.nodes >= self.limits.nodes
            || (self.nodes & 1023 == 0
                && (self.stop.load(Ordering::Relaxed) || self.start.elapsed().as_millis() as u64 >= self.limits.time_ms))
        {
            self.aborted = true;
        }
        self.aborted
    }

    fn is_repetition(&self, b: &Board) -> bool {
        // positions can only repeat within the last `halfmove` plies, every other ply
        let h = b.hash;
        let n = b.halfmove as usize;
        let path_len = self.path.len();
        let mut k = 2;
        while k <= n {
            let idx = path_len as isize - k as isize;
            let prev = if idx >= 0 {
                self.path[idx as usize]
            } else {
                let gi = self.game_history.len() as isize + idx;
                if gi < 0 {
                    break;
                }
                self.game_history[gi as usize]
            };
            if prev == h {
                return true;
            }
            k += 2;
        }
        false
    }

    fn score_moves(&self, b: &Board, moves: &[Move], hash_move: Move, ply: usize) -> Vec<i32> {
        moves
            .iter()
            .map(|&m| {
                if m == hash_move {
                    return 1_000_000;
                }
                if !self.features.ordering {
                    return 0;
                }
                if m.is_capture() {
                    let victim = if m.flags() == EN_PASSANT { PAWN } else { b.piece_at(m.to()).unwrap().1 };
                    let attacker = b.piece_at(m.from()).unwrap().1;
                    return 100_000 + 10 * PIECE_VALUE[victim] - PIECE_VALUE[attacker] / 10;
                }
                if m.is_promotion() {
                    return 90_000 + m.promo_piece() as i32;
                }
                if ply < MAX_PLY && (m == self.killers[ply][0] || m == self.killers[ply][1]) {
                    return 80_000 + (m == self.killers[ply][0]) as i32;
                }
                self.history[b.side][m.from()][m.to()]
            })
            .collect()
    }

    fn quiesce(&mut self, b: &Board, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.nodes += 1;
        if self.time_up() {
            return 0;
        }
        let stand = evaluate(b, &self.params);
        if ply >= MAX_PLY - 1 {
            return stand;
        }
        if stand >= beta {
            return stand;
        }
        if stand > alpha {
            alpha = stand;
        }
        let mut moves = Vec::with_capacity(32);
        b.pseudo_moves(&mut moves, true);
        let scores = self.score_moves(b, &moves, Move::NULL, MAX_PLY);
        let mut order: Vec<usize> = (0..moves.len()).collect();
        order.sort_unstable_by_key(|&i| -scores[i]);
        let mut best = stand;
        for i in order {
            let Some(child) = b.make(moves[i]) else { continue };
            let s = -self.quiesce(&child, -beta, -alpha, ply + 1);
            if self.aborted {
                return 0;
            }
            if s > best {
                best = s;
                if s > alpha {
                    alpha = s;
                    if s >= beta {
                        break;
                    }
                }
            }
        }
        best
    }

    fn negamax(&mut self, b: &Board, mut depth: i32, mut alpha: i32, mut beta: i32, ply: usize, allow_null: bool) -> i32 {
        self.pv_table[ply].clear();
        let in_check = b.in_check();
        if in_check {
            depth += 1; // check extension
        }
        if depth <= 0 {
            return if self.features.quiescence { self.quiesce(b, alpha, beta, ply) } else {
                self.nodes += 1;
                evaluate(b, &self.params)
            };
        }
        self.nodes += 1;
        if self.time_up() {
            return 0;
        }
        if ply > 0 && (b.halfmove >= 100 || self.is_repetition(b) || b.insufficient_material()) {
            return 0;
        }
        if ply >= MAX_PLY - 1 {
            return evaluate(b, &self.params);
        }
        let pv_node = beta - alpha > 1;
        // mate distance pruning
        if ply > 0 {
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32);
            if alpha >= beta {
                return alpha;
            }
        }

        let mut hash_move = Move::NULL;
        if self.features.tt {
            if let Some(e) = self.tt.probe(b.hash) {
                hash_move = e.mv;
                if ply > 0 && e.depth as i32 >= depth && !pv_node {
                    let s = from_tt(e.score as i32, ply);
                    match e.bound {
                        1 => return s,
                        2 if s >= beta => return s,
                        3 if s <= alpha => return s,
                        _ => {}
                    }
                }
            }
        }

        // null move: if passing still beats beta, a real move surely would
        if self.features.null_move && allow_null && !in_check && !pv_node && depth >= 3 && ply > 0 {
            let us = b.side;
            let big = b.pieces[us][KNIGHT] | b.pieces[us][BISHOP] | b.pieces[us][ROOK] | b.pieces[us][QUEEN];
            if big != 0 && evaluate(b, &self.params) >= beta {
                let r = 2 + depth / 4;
                let child = b.make_null();
                self.path.push(b.hash);
                let s = -self.negamax(&child, depth - 1 - r, -beta, -beta + 1, ply + 1, false);
                self.path.pop();
                if self.aborted {
                    return 0;
                }
                if s >= beta && s < MATE - MAX_PLY as i32 {
                    return beta;
                }
            }
        }

        let mut moves = Vec::with_capacity(64);
        b.pseudo_moves(&mut moves, false);
        let scores = self.score_moves(b, &moves, hash_move, ply);
        let mut order: Vec<usize> = (0..moves.len()).collect();
        order.sort_unstable_by_key(|&i| -scores[i]);

        let orig_alpha = alpha;
        let mut best = -INF;
        let mut best_move = Move::NULL;
        let mut legal = 0;
        self.path.push(b.hash);
        for &i in &order {
            let m = moves[i];
            let Some(child) = b.make(m) else { continue };
            legal += 1;
            let quiet = !m.is_capture() && !m.is_promotion();
            let gives_check = child.in_check();
            let mut s;
            if legal == 1 || !self.features.pvs {
                s = -self.negamax(&child, depth - 1, if self.features.alpha_beta { -beta } else { -INF }, if self.features.alpha_beta { -alpha } else { INF }, ply + 1, true);
            } else {
                // late move reductions for quiet moves searched late
                let mut r = 0;
                if self.features.lmr && depth >= 3 && legal > 3 && quiet && !in_check && !gives_check {
                    r = (0.75 + (depth as f64).ln() * (legal as f64).ln() / 2.25) as i32;
                    r = r.clamp(0, depth - 2);
                }
                s = -self.negamax(&child, depth - 1 - r, -alpha - 1, -alpha, ply + 1, true);
                if s > alpha && r > 0 {
                    s = -self.negamax(&child, depth - 1, -alpha - 1, -alpha, ply + 1, true);
                }
                if s > alpha && s < beta {
                    s = -self.negamax(&child, depth - 1, -beta, -alpha, ply + 1, true);
                }
            }
            if self.aborted {
                self.path.pop();
                return 0;
            }
            if s > best {
                best = s;
                best_move = m;
                if s > alpha {
                    alpha = s;
                    let mut line = vec![m];
                    line.extend_from_slice(&self.pv_table[ply + 1]);
                    self.pv_table[ply] = line;
                    if self.features.alpha_beta && s >= beta {
                        if quiet && self.features.ordering {
                            if self.killers[ply][0] != m {
                                self.killers[ply][1] = self.killers[ply][0];
                                self.killers[ply][0] = m;
                            }
                            let h = &mut self.history[b.side][m.from()][m.to()];
                            *h += depth * depth;
                            if *h > 60_000 {
                                self.history.iter_mut().for_each(|x| x.iter_mut().for_each(|r| r.iter_mut().for_each(|v| *v /= 2)));
                            }
                        }
                        break;
                    }
                }
            }
        }
        self.path.pop();
        if legal == 0 {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }
        if self.features.tt {
            let bound = if best >= beta { 2 } else if best > orig_alpha { 1 } else { 3 };
            self.tt.store(b.hash, best_move, to_tt(best, ply), depth, bound);
        }
        best
    }

    /// Quiescence-search value of a position (captures only), from the side to move's point of view.
    pub fn qsearch(&mut self, b: &Board) -> i32 {
        self.limits = Limits::depth(1);
        self.aborted = false;
        self.start = Instant::now();
        self.quiesce(b, -INF, INF, 0)
    }

    /// Search `b` within the limits and return the best move found.
    pub fn search(&mut self, b: &Board, limits: Limits) -> SearchResult {
        self.limits = limits;
        self.nodes = 0;
        self.start = Instant::now();
        self.aborted = false;
        self.stop.store(false, Ordering::Relaxed);
        self.killers = [[Move::NULL; 2]; MAX_PLY];
        self.path.clear();
        let legal = b.legal_moves();
        let mut result = SearchResult { best: legal.first().copied().unwrap_or(Move::NULL), score: 0, depth: 0, nodes: 0, pv: vec![] };
        if legal.len() <= 1 {
            return result;
        }
        let mut prev = 0;
        for depth in 1..=self.limits.depth {
            // aspiration window around the previous score
            let mut window = 40;
            let (mut lo, mut hi) = if depth >= 4 && self.features.alpha_beta { (prev - window, prev + window) } else { (-INF, INF) };
            let score = loop {
                let s = self.negamax(b, depth, lo, hi, 0, false);
                if self.aborted {
                    break s;
                }
                if s <= lo {
                    lo = (lo - window).max(-INF);
                } else if s >= hi {
                    hi = (hi + window).min(INF);
                } else {
                    break s;
                }
                window *= 2;
            };
            if self.aborted && depth > 1 {
                break;
            }
            prev = score;
            if let Some(&m) = self.pv_table[0].first() {
                result = SearchResult { best: m, score, depth, nodes: self.nodes, pv: self.pv_table[0].clone() };
            }
            if self.verbose {
                let ms = self.start.elapsed().as_millis().max(1) as u64;
                let sc = if score.abs() > MATE - 200 {
                    let n = (MATE - score.abs() + 1) / 2;
                    format!("mate {}", if score > 0 { n } else { -n })
                } else {
                    format!("cp {score}")
                };
                let pv: Vec<String> = result.pv.iter().map(|m| m.uci()).collect();
                println!("info depth {depth} score {sc} nodes {} nps {} time {ms} pv {}", self.nodes, self.nodes * 1000 / ms, pv.join(" "));
            }
            if score.abs() > MATE - depth {
                break; // found a forced mate within the horizon
            }
            if self.aborted {
                break;
            }
        }
        result.nodes = self.nodes;
        result
    }
}

fn to_tt(s: i32, ply: usize) -> i32 {
    if s > MATE - 1000 { s + ply as i32 } else if s < -MATE + 1000 { s - ply as i32 } else { s }
}

fn from_tt(s: i32, ply: usize) -> i32 {
    if s > MATE - 1000 { s - ply as i32 } else if s < -MATE + 1000 { s + ply as i32 } else { s }
}
