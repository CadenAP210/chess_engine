//! Perft: count every legal move sequence to a fixed depth and compare with the published totals
//! (chessprogramming.org/Perft_Results). Any move generation bug shows up as a wrong count.

use chess_engine::board::{perft, Board, START_FEN};

pub const POSITIONS: [(&str, &[u64]); 6] = [
    (START_FEN, &[20, 400, 8902, 197281, 4865609]),
    ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", &[48, 2039, 97862, 4085603]),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", &[14, 191, 2812, 43238, 674624]),
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", &[6, 264, 9467, 422333]),
    ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", &[44, 1486, 62379, 2103487]),
    ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", &[46, 2079, 89890, 3894594]),
];

#[test]
fn perft_matches_published_counts() {
    for (fen, counts) in POSITIONS {
        let b = Board::from_fen(fen).unwrap();
        for (d, &want) in counts.iter().enumerate() {
            assert_eq!(perft(&b, d as u32 + 1), want, "{fen} depth {}", d + 1);
        }
    }
}

#[test]
fn fen_round_trips() {
    for (fen, _) in POSITIONS {
        assert_eq!(Board::from_fen(fen).unwrap().to_fen(), fen);
    }
}

#[test]
fn incremental_hash_matches_recomputed() {
    fn walk(b: &Board, depth: u32) {
        assert!(b.verify_hash());
        if depth == 0 {
            return;
        }
        for m in b.legal_moves() {
            walk(&b.make(m).unwrap(), depth - 1);
        }
    }
    for (fen, _) in POSITIONS {
        walk(&Board::from_fen(fen).unwrap(), 3);
    }
}
