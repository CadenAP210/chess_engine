//! Reproduces every number in the README:
//!
//!     cargo run --release --bin experiments
//!
//! Perft speed, search efficiency of each enhancement, a strength ladder of engine versions measured by self-play
//! matches, and Texel tuning of the evaluation on self-play games. Writes results/results.json and
//! results/tuned_params.txt. Takes about 20 minutes on 8 cores.

use chess_engine::board::*;
use chess_engine::eval::{evaluate, Params};
use chess_engine::games::{self, Player};
use chess_engine::search::{Features, Limits, Searcher};
use chess_engine::tune;
use std::fmt::Write as _;
use std::time::Instant;

const PERFT: [(&str, &str, u32, u64); 6] = [
    ("start position", START_FEN, 6, 119060324),
    ("Kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 5, 193690690),
    ("position 3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 6, 11030083),
    ("position 4", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 5, 15833292),
    ("position 5", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 5, 89941194),
    ("position 6", "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 5, 164075551),
];

const NONE: Features = Features { alpha_beta: false, quiescence: true, tt: false, ordering: false, null_move: false, lmr: false, pvs: false };

fn perft_table(json: &mut String) {
    println!("== Perft ==");
    json.push_str("\"perft\": [");
    let mut total = (0u64, 0f64);
    for (k, (name, fen, depth, want)) in PERFT.iter().enumerate() {
        let b = Board::from_fen(fen).unwrap();
        let t = Instant::now();
        let n = perft(&b, *depth);
        let s = t.elapsed().as_secs_f64();
        total.0 += n;
        total.1 += s;
        println!("  {name:15} depth {depth}: {n:>11} (published {want:>11}) {}  {:.1} M nodes/s", if n == *want { "ok" } else { "WRONG" }, n as f64 / s / 1e6);
        let _ = write!(json, "{}{{\"name\": \"{name}\", \"depth\": {depth}, \"nodes\": {n}, \"published\": {want}, \"seconds\": {s}}}", if k > 0 { ", " } else { "" });
    }
    println!("  overall {:.1} M nodes/s on one core", total.0 as f64 / total.1 / 1e6);
    let _ = write!(json, "], \"perft_mnps\": {},\n", total.0 as f64 / total.1 / 1e6);
}

fn search_efficiency(json: &mut String) {
    println!("\n== Nodes searched to reach a fixed depth (sum over 20 positions, no quiescence) ==");
    let positions: Vec<Board> = (0..20).map(|i| games::random_opening(14, 7000 + i)).collect();
    // quiescence off throughout, so the counts measure only the fixed-depth tree
    let q = Features { quiescence: false, ..NONE };
    let configs: [(&str, Features); 6] = [
        ("minimax", q),
        ("+ alpha-beta", Features { alpha_beta: true, ..q }),
        ("+ move ordering", Features { alpha_beta: true, ordering: true, ..q }),
        ("+ transposition table", Features { alpha_beta: true, ordering: true, tt: true, ..q }),
        ("+ principal variation search", Features { alpha_beta: true, ordering: true, tt: true, pvs: true, ..q }),
        ("+ null move and LMR", Features { quiescence: false, ..Features::ALL }),
    ];
    json.push_str("\"efficiency\": [");
    for (k, (name, f)) in configs.iter().enumerate() {
        let mut row = vec![];
        for depth in [4, 6, 8] {
            // plain minimax only to depth 4, and alpha-beta without move ordering only to depth 6
            if (!f.alpha_beta && depth > 4) || (!f.ordering && depth > 6) {
                row.push(None);
                continue;
            }
            let t = Instant::now();
            let nodes: u64 = std::thread::scope(|sc| {
                let hs: Vec<_> = positions
                    .iter()
                    .map(|b| sc.spawn(move || Searcher::new(Params::default_hand(), *f, 32).search(b, Limits::depth(depth)).nodes))
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).sum()
            });
            row.push(Some((nodes, t.elapsed().as_secs_f64())));
        }
        let cells: Vec<String> = row.iter().map(|r| r.map_or("-".into(), |(n, _)| format!("{n}"))).collect();
        println!("  {name:24} depth 4: {:>12}  depth 6: {:>12}  depth 8: {:>12}", cells[0], cells[1], cells[2]);
        let j: Vec<String> = row.iter().map(|r| r.map_or("null".into(), |(n, s)| format!("{{\"nodes\": {n}, \"seconds\": {s}}}"))).collect();
        let _ = write!(json, "{}{{\"config\": \"{name}\", \"depth4\": {}, \"depth6\": {}, \"depth8\": {}}}", if k > 0 { ", " } else { "" }, j[0], j[1], j[2]);
    }
    json.push_str("],\n");
}

fn player(name: &str, params: Params, features: Features, nodes: u64) -> Player {
    Player { name: name.into(), params, features, nodes, random: false }
}

fn report_match(json: &mut String, label: &str, a: &Player, b: &Player, pairs: usize, seed: u64, first: bool) {
    let t = Instant::now();
    let r = games::run_match(a, b, pairs, seed);
    let (elo, ci) = r.elo();
    println!(
        "  {label:44} +{} ={} -{}  score {:.1}%  Elo {elo:+.0} +- {ci:.0}  ({:.0} s)",
        r.wins, r.draws, r.losses, 100.0 * r.score(), t.elapsed().as_secs_f64()
    );
    let _ = write!(json, "{}{{\"match\": \"{label}\", \"a\": \"{}\", \"b\": \"{}\", \"wins\": {}, \"draws\": {}, \"losses\": {}, \"elo\": {elo}, \"ci95\": {ci}}}",
                   if first { "" } else { ", " }, a.name, b.name, r.wins, r.draws, r.losses);
}

fn ladder(json: &mut String, tuned: &Params) {
    println!("\n== Strength ladder: each version against the one before, 4000 nodes per move ==");
    let nodes = 4000;
    let hand = Params::default_hand();
    let mut random = player("random mover", hand.clone(), NONE, 1);
    random.random = true;
    let ab_only = Features { alpha_beta: true, quiescence: false, ..NONE };
    let v1 = player("material, alpha-beta", Params::material_only(), ab_only, nodes);
    let v2 = player("+ quiescence", Params::material_only(), Features { alpha_beta: true, ..NONE }, nodes);
    let v3 = player("+ positional evaluation", hand.clone(), Features { alpha_beta: true, ..NONE }, nodes);
    let v4 = player("+ ordering and TT", hand.clone(), Features { alpha_beta: true, ordering: true, tt: true, ..NONE }, nodes);
    let v5 = player("+ PVS, null move, LMR", hand.clone(), Features::ALL, nodes);
    let v6 = player("+ tuned evaluation", tuned.clone(), Features::ALL, nodes);
    json.push_str("\"ladder\": [");
    let pairs = 1000;
    report_match(json, "material, alpha-beta vs random mover", &v1, &random, 100, 1, true);
    report_match(json, "+ quiescence vs previous", &v2, &v1, pairs, 2, false);
    report_match(json, "+ positional evaluation vs previous", &v3, &v2, pairs, 3, false);
    report_match(json, "+ move ordering and TT vs previous", &v4, &v3, pairs, 4, false);
    report_match(json, "+ PVS, null move, LMR vs previous", &v5, &v4, pairs, 5, false);
    report_match(json, "+ Texel-tuned evaluation vs previous", &v6, &v5, 2000, 6, false);
    json.push_str("],\n\"scaling\": [");
    println!("\n== Doubling the search budget (full engine, tuned evaluation) ==");
    let v6b = player("tuned, 8000 nodes", tuned.clone(), Features::ALL, 2 * nodes);
    report_match(json, "8000 vs 4000 nodes per move", &v6b, &v6, 1000, 7, true);
    json.push_str("],\n");
}

fn texel(json: &mut String) -> Params {
    println!("\n== Texel tuning on self-play games ==");
    let hand = Params::default_hand();
    let me = player("hand", hand.clone(), Features::ALL, 3000);
    let n_games = 20000;
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let data = std::sync::Mutex::new(Vec::new());
    let t = Instant::now();
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                let mut q = Searcher::new(hand.clone(), Features::ALL, 1);
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= n_games {
                        break;
                    }
                    let opening = games::random_opening(8, 100_000 + i as u64);
                    let g = games::play(&me, &me, &opening, i as u64);
                    let res = g.outcome.white_score();
                    let mut keep = vec![];
                    for (ply, (b, _)) in g.positions.iter().enumerate() {
                        // quiet positions only: not in check, and no capture sequence changes the evaluation
                        if ply < 4 || b.in_check() || q.qsearch(b) != evaluate(b, &hand) {
                            continue;
                        }
                        keep.push(tune::sample(b, res));
                    }
                    data.lock().unwrap().push((i, keep));
                }
            });
        }
    });
    let mut games_data = data.into_inner().unwrap();
    games_data.sort_by_key(|g| g.0);
    let gen_s = t.elapsed().as_secs_f64();
    // split by game, 90% train / 10% validation
    let (mut train, mut valid) = (vec![], vec![]);
    for (i, s) in games_data {
        if i % 10 == 0 { valid.extend(s) } else { train.extend(s) }
    }
    println!("  {n_games} games in {gen_s:.0} s -> {} training and {} validation positions", train.len(), valid.len());
    let t = Instant::now();
    let (tuned, log) = tune::tune(&train, &valid, &hand, 1000, 1.0);
    println!(
        "  K = {:.3}; mean squared error train {:.5} -> {:.5}, validation {:.5} -> {:.5}  ({:.0} s)",
        log.k, log.train_mse[0], log.train_mse.last().unwrap(), log.valid_mse[0], log.valid_mse.last().unwrap(), t.elapsed().as_secs_f64()
    );
    let names = ["pawn", "knight", "bishop", "rook", "queen"];
    let mat: Vec<String> = (0..5).map(|i| format!("{} {:.0}/{:.0}", names[i], tuned.w[i], tuned.w[chess_engine::eval::N + i])).collect();
    println!("  tuned material (middlegame/endgame): {}", mat.join(", "));
    std::fs::write("results/tuned_params.txt", tuned.to_text() + "\n").unwrap();
    let _ = write!(json, "\"texel\": {{\"games\": {n_games}, \"train\": {}, \"valid\": {}, \"k\": {}, \"train_mse\": {:?}, \"valid_mse\": {:?}, \"material_mg\": {:?}, \"material_eg\": {:?}}},\n",
                   train.len(), valid.len(), log.k, log.train_mse, log.valid_mse, &tuned.w[0..5], &tuned.w[chess_engine::eval::N..chess_engine::eval::N + 5]);
    tuned
}

fn main() {
    std::fs::create_dir_all("results").unwrap();
    let start = Instant::now();
    let mut json = String::from("{\n");
    perft_table(&mut json);
    search_efficiency(&mut json);
    let tuned = texel(&mut json);
    ladder(&mut json, &tuned);
    let _ = writeln!(json, "\"seconds\": {}\n}}", start.elapsed().as_secs_f64());
    std::fs::write("results/results.json", json).unwrap();
    println!("\ndone in {:.0} s", start.elapsed().as_secs_f64());
}
