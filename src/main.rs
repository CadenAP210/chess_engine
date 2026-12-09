//! UCI front end, so the engine can be used from any chess GUI (Cute Chess, Arena, BanksiaGUI...).
//! Also: `chess_engine perft <depth> [fen]` and `chess_engine bench`.

use chess_engine::board::{perft, Board};
use chess_engine::search::{Features, Limits, Searcher};
use std::io::BufRead;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("perft") {
        let depth: u32 = args.get(2).and_then(|d| d.parse().ok()).unwrap_or(5);
        let fen = if args.len() > 3 { args[3..].join(" ") } else { chess_engine::board::START_FEN.to_string() };
        let b = Board::from_fen(&fen).expect("bad FEN");
        let t = Instant::now();
        let n = perft(&b, depth);
        let s = t.elapsed().as_secs_f64();
        println!("perft {depth}: {n} nodes in {s:.2} s ({:.1} M nodes/s)", n as f64 / s / 1e6);
        return;
    }
    let mut engine = Searcher::new(chess_engine::default_params(), Features::ALL, 64);
    engine.verbose = true;
    let mut board = Board::start();
    let mut history: Vec<u64> = vec![];
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        let tok: Vec<&str> = line.split_whitespace().collect();
        match tok.first().copied() {
            Some("uci") => {
                println!("id name chess_engine 0.1");
                println!("id author Caden Pitcher");
                println!("uciok");
            }
            Some("isready") => println!("readyok"),
            Some("ucinewgame") => {
                engine.new_game();
                board = Board::start();
                history.clear();
            }
            Some("position") => {
                let moves_at = tok.iter().position(|&t| t == "moves");
                board = if tok.get(1) == Some(&"fen") {
                    let end = moves_at.unwrap_or(tok.len());
                    Board::from_fen(&tok[2..end].join(" ")).unwrap_or_else(|_| Board::start())
                } else {
                    Board::start()
                };
                history.clear();
                if let Some(i) = moves_at {
                    for m in &tok[i + 1..] {
                        if let Some(mv) = board.parse_move(m) {
                            history.push(board.hash);
                            board = board.make(mv).unwrap();
                        }
                    }
                }
            }
            Some("go") => {
                let get = |k: &str| tok.iter().position(|&t| t == k).and_then(|i| tok.get(i + 1)).and_then(|v| v.parse::<u64>().ok());
                let limits = if let Some(d) = get("depth") {
                    Limits::depth(d as i32)
                } else if let Some(n) = get("nodes") {
                    Limits::nodes(n)
                } else if let Some(t) = get("movetime") {
                    Limits::time(t)
                } else {
                    let (time, inc) = if board.side == 0 { (get("wtime"), get("winc")) } else { (get("btime"), get("binc")) };
                    match time {
                        Some(t) => {
                            let moves_left = get("movestogo").unwrap_or(30).max(1);
                            Limits::time((t / moves_left + inc.unwrap_or(0) * 3 / 4).min(t.saturating_sub(50)).max(10))
                        }
                        None => Limits::depth(64),
                    }
                };
                engine.game_history = history.clone();
                let r = engine.search(&board, limits);
                println!("bestmove {}", r.best.uci());
            }
            Some("d") => println!("{board}"),
            Some("quit") => break,
            _ => {}
        }
    }
}
