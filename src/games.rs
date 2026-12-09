//! Engine-vs-engine games, matches and Elo estimates.

use crate::board::*;
use crate::eval::Params;
use crate::search::{Features, Limits, Searcher};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    WhiteWins,
    BlackWins,
    Draw,
}

impl Outcome {
    /// 1, 0.5 or 0 from White's point of view.
    pub fn white_score(self) -> f64 {
        match self {
            Outcome::WhiteWins => 1.0,
            Outcome::BlackWins => 0.0,
            Outcome::Draw => 0.5,
        }
    }
}

/// A player: an engine configuration plus a per-move budget.
#[derive(Clone)]
pub struct Player {
    pub name: String,
    pub params: Params,
    pub features: Features,
    pub nodes: u64,
    /// Plays a random legal move instead of searching.
    pub random: bool,
}

pub struct Game {
    pub outcome: Outcome,
    /// Every position reached (after the opening), with the side-to-move-relative search score.
    pub positions: Vec<(Board, i32)>,
    pub plies: usize,
}

fn xorshift(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

/// A random opening: `plies` random legal moves from the start, rejected if it ends the game or leaves a big
/// material imbalance (judged by a quick search).
pub fn random_opening(plies: usize, seed: u64) -> Board {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut judge = Searcher::new(Params::default_hand(), Features::ALL, 1);
    loop {
        let mut b = Board::start();
        let mut ok = true;
        for _ in 0..plies {
            let moves = b.legal_moves();
            if moves.is_empty() {
                ok = false;
                break;
            }
            b = b.make(moves[(xorshift(&mut s) % moves.len() as u64) as usize]).unwrap();
        }
        if ok && !b.legal_moves().is_empty() && judge.search(&b, Limits::depth(4)).score.abs() < 100 {
            return b;
        }
    }
}

/// Play one game. Draws by repetition, the fifty-move rule, insufficient material or a 300-ply limit; a game is
/// also adjudicated once both engines agree for 8 plies that one side is ahead by more than 10 pawns.
pub fn play(white: &Player, black: &Player, start: &Board, seed: u64) -> Game {
    let mut engines: Vec<Searcher> = [white, black].iter().map(|p| Searcher::new(p.params.clone(), p.features, 16)).collect();
    let mut rng = seed | 1;
    let mut b = start.clone();
    let mut history = vec![b.hash];
    let mut positions = vec![];
    let mut big_streak = 0;
    let mut streak_white = true;
    for ply in 0..300 {
        let moves = b.legal_moves();
        if moves.is_empty() {
            let outcome = if b.in_check() {
                if b.side == WHITE { Outcome::BlackWins } else { Outcome::WhiteWins }
            } else {
                Outcome::Draw
            };
            return Game { outcome, positions, plies: ply };
        }
        if b.halfmove >= 100 || b.insufficient_material() || history.iter().filter(|&&h| h == b.hash).count() >= 3 {
            return Game { outcome: Outcome::Draw, positions, plies: ply };
        }
        let side = b.side;
        let player = if side == WHITE { white } else { black };
        let (mv, score) = if player.random {
            (moves[(xorshift(&mut rng) % moves.len() as u64) as usize], 0)
        } else {
            let e = &mut engines[side];
            e.game_history = history[..history.len() - 1].to_vec();
            let r = e.search(&b, Limits::nodes(player.nodes));
            (r.best, r.score)
        };
        positions.push((b.clone(), score));
        let white_ahead = (score > 0) == (side == WHITE);
        if !player.random && score.abs() > 1000 && (big_streak == 0 || white_ahead == streak_white) {
            big_streak += 1;
            streak_white = white_ahead;
            if big_streak >= 8 {
                return Game { outcome: if white_ahead { Outcome::WhiteWins } else { Outcome::BlackWins }, positions, plies: ply };
            }
        } else {
            big_streak = 0;
        }
        b = b.make(mv).expect("engine played an illegal move");
        history.push(b.hash);
    }
    Game { outcome: Outcome::Draw, positions, plies: 300 }
}

pub struct MatchResult {
    pub wins: u32,
    pub draws: u32,
    pub losses: u32,
}

impl MatchResult {
    pub fn games(&self) -> u32 {
        self.wins + self.draws + self.losses
    }
    pub fn score(&self) -> f64 {
        (self.wins as f64 + 0.5 * self.draws as f64) / self.games() as f64
    }
    /// Elo difference and the half-width of its 95% confidence interval.
    pub fn elo(&self) -> (f64, f64) {
        let n = self.games() as f64;
        let s = self.score().clamp(1e-3, 1.0 - 1e-3);
        let elo = -400.0 * (1.0 / s - 1.0).log10();
        let var = (self.wins as f64 * (1.0 - s).powi(2) + self.draws as f64 * (0.5 - s).powi(2) + self.losses as f64 * s * s) / n;
        let se = (var / n).sqrt();
        let slope = 400.0 / (std::f64::consts::LN_10 * s * (1.0 - s));
        (elo, 1.96 * se * slope)
    }
}

/// Play `pairs` openings twice each (colours swapped) between `a` and `b`, in parallel. Result is from a's side.
pub fn run_match(a: &Player, b: &Player, pairs: usize, seed: u64) -> MatchResult {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results = std::sync::Mutex::new(MatchResult { wins: 0, draws: 0, losses: 0 });
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= pairs {
                    break;
                }
                let opening = random_opening(8, seed + i as u64);
                for swap in [false, true] {
                    let (w, bl) = if swap { (b, a) } else { (a, b) };
                    let g = play(w, bl, &opening, seed ^ (i as u64 * 2 + swap as u64));
                    let a_score = if swap { 1.0 - g.outcome.white_score() } else { g.outcome.white_score() };
                    let mut r = results.lock().unwrap();
                    if a_score == 1.0 {
                        r.wins += 1;
                    } else if a_score == 0.0 {
                        r.losses += 1;
                    } else {
                        r.draws += 1;
                    }
                }
            });
        }
    });
    results.into_inner().unwrap()
}
