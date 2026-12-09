//! Search correctness: pruning must not change the answer, and mates must be found at the right distance.

use chess_engine::board::*;
use chess_engine::eval::Params;
use chess_engine::games::{self, Player};
use chess_engine::search::{Features, Limits, Searcher, MATE};

const PLAIN: Features = Features { alpha_beta: false, quiescence: true, tt: false, ordering: false, null_move: false, lmr: false, pvs: false };

fn score(fen: &str, f: Features, depth: i32) -> i32 {
    let b = Board::from_fen(fen).unwrap();
    Searcher::new(Params::default_hand(), f, 8).search(&b, Limits::depth(depth)).score
}

#[test]
fn alpha_beta_and_pvs_give_exactly_the_minimax_score() {
    let positions: Vec<Board> = (0..6).map(|i| games::random_opening(10, 50 + i)).collect();
    for b in positions {
        let fen = b.to_fen();
        for depth in 1..=3 {
            let mm = score(&fen, PLAIN, depth);
            let ab = score(&fen, Features { alpha_beta: true, ..PLAIN }, depth);
            let ord = score(&fen, Features { alpha_beta: true, ordering: true, ..PLAIN }, depth);
            let pvs = score(&fen, Features { alpha_beta: true, ordering: true, pvs: true, ..PLAIN }, depth);
            assert_eq!(mm, ab, "{fen} depth {depth}");
            assert_eq!(mm, ord, "{fen} depth {depth}");
            assert_eq!(mm, pvs, "{fen} depth {depth}");
        }
    }
}

/// Shortest forced mate for the side to move within `max` moves, by brute force.
fn brute_mate(b: &Board, max: u32) -> Option<u32> {
    fn wins(b: &Board, n: u32) -> bool {
        // side to move can force mate in n
        for m in b.legal_moves() {
            let c = b.make(m).unwrap();
            let replies = c.legal_moves();
            if replies.is_empty() {
                if c.in_check() {
                    return true;
                }
                continue;
            }
            if n > 1 && replies.iter().all(|&r| wins(&c.make(r).unwrap(), n - 1)) {
                return true;
            }
        }
        false
    }
    (1..=max).find(|&n| wins(b, n))
}

#[test]
fn finds_mates_at_the_brute_force_distance() {
    for fen in [
        "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1",
        "k7/8/2K5/8/8/8/8/7R w - - 0 1",
        "7k/8/6K1/8/8/8/8/1Q6 w - - 0 1",
        "1r4k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1",
    ] {
        let b = Board::from_fen(fen).unwrap();
        let n = brute_mate(&b, 3).unwrap_or_else(|| panic!("{fen} should be a mate in 3 or less"));
        let s = Searcher::new(Params::default_hand(), Features::ALL, 8).search(&b, Limits::depth(8)).score;
        assert_eq!(s, MATE - (2 * n as i32 - 1), "{fen}: brute force says mate in {n}, engine score {s}");
    }
}

#[test]
fn takes_a_free_queen_and_avoids_stalemate() {
    let b = Board::from_fen("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1").unwrap();
    let r = Searcher::new(Params::default_hand(), Features::ALL, 8).search(&b, Limits::depth(6));
    assert_eq!(r.best.uci(), "d1d5");
    // K+Q vs K: Qb6?? would be stalemate; the engine must keep the game going
    let b = Board::from_fen("k7/8/2K5/8/8/8/8/1Q6 w - - 0 1").unwrap();
    let r = Searcher::new(Params::default_hand(), Features::ALL, 8).search(&b, Limits::depth(6));
    let c = b.make(r.best).unwrap();
    assert!(!c.legal_moves().is_empty() || c.in_check());
    assert!(r.score > 500);
}

#[test]
fn engine_games_are_legal_and_beat_a_random_mover() {
    let me = Player { name: "e".into(), params: Params::default_hand(), features: Features::ALL, nodes: 2000, random: false };
    let mut rnd = me.clone();
    rnd.random = true;
    let r = games::run_match(&me, &rnd, 10, 3);
    assert!(r.wins >= 18, "+{} ={} -{}", r.wins, r.draws, r.losses);
}
