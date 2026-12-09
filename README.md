# Chess Engine

A UCI chess engine written from scratch in Rust, with no dependencies. The README measures what
each search technique buys: how many nodes it saves and how many Elo points it adds in thousands
of self-play games.

## Build and play

```bash
cargo build --release
./target/release/chess_engine          # speaks UCI; load it in any chess GUI (Cute Chess, Arena, ...)
```

It also works from the terminal:

```
position startpos moves e2e4 e7e5
go movetime 1000
d                      # print the board
perft 5                # count legal move sequences to depth 5
```

`cargo test --release` runs the move generator and search tests. `cargo run --release --bin
experiments` reproduces every number below (about 10 minutes on 8 cores) and writes
`results/results.json`.

## What's inside

| File | Contents |
|---|---|
| `src/attacks.rs` | Magic bitboards for sliding pieces; lookup tables for knights, kings and pawns |
| `src/board.rs` | Board, FEN, move generation (castling, en passant, promotion), copy-make, Zobrist hashing, perft |
| `src/eval.rs` | Tapered evaluation: material, piece placement by rank and file, mobility, pawn structure, bishop pair, rooks on open files, king shelter |
| `src/search.rs` | Iterative deepening negamax with every technique in the table below, each switchable for experiments |
| `src/tune.rs` | Texel tuning: fits the evaluation weights to game results with Adam |
| `src/games.rs` | Self-play matches from random balanced openings, with Elo and 95% confidence intervals |

The search uses alpha-beta, principal variation search, a transposition table, quiescence search,
move ordering (hash move, captures by MVV-LVA, killer moves, history), null-move pruning,
late move reductions, check extensions, aspiration windows and mate-distance scoring.

## Results

### Move generator: perft

Perft counts every legal move sequence to a given depth. It is the standard test for a move
generator, because a single bug in castling, en passant, pins or promotions changes the count.

| Position | Depth | Nodes | Matches published count |
|---|---|---|---|
| Start position | 6 | 119,060,324 | yes |
| Kiwipete | 5 | 193,690,690 | yes |
| Position 3 | 6 | 11,030,083 | yes |
| Position 4 | 5 | 15,833,292 | yes |
| Position 5 | 5 | 89,941,194 | yes |
| Position 6 | 5 | 164,075,551 | yes |

Speed: 53.6 million positions per second on one core (Apple Silicon).

### What each search technique saves

These are the nodes needed to reach a fixed depth, summed over 20 middlegame positions. Each row
adds one technique to the row above it.

| Search | Depth 4 | Depth 6 | Depth 8 |
|---|---|---|---|
| Minimax | 25,509,473 | – | – |
| + Alpha-beta | 1,098,206 | 200,719,908 | – |
| + Move ordering | 285,275 | 12,363,595 | 421,917,806 |
| + Transposition table | 249,876 | 9,845,296 | 364,184,068 |
| + Principal variation search | 134,244 | 4,330,272 | 120,167,248 |
| + Null move and late move reductions | 38,485 | 325,921 | 2,099,134 |

Alpha-beta and move ordering return exactly the same score as minimax (the tests check this);
they just skip lines that can't change the answer. Null move and LMR are different: they cut
200× at depth 8 by guessing which lines are bad, and that can occasionally miss something. The
strength ladder below shows the guesses pay off.

### Strength ladder

Each version plays the one before it with a budget of 4,000 nodes per move. Games start from
random balanced openings and are played in pairs with colours swapped, 2,000 games per row.

| Version | vs previous: W / D / L | Score | Elo gain |
|---|---|---|---|
| Material only, alpha-beta, vs random moves | 197 / 3 / 0 | 99.2% | (+849 ± 197) |
| + Quiescence search | 555 / 1254 / 191 | 59.1% | +64 ± 9 |
| + Positional evaluation | 1233 / 616 / 151 | 77.0% | +210 ± 14 |
| + Move ordering and transposition table | 1924 / 32 / 44 | 97.0% | +604 ± 41 |
| + PVS, null move, LMR | 1102 / 304 / 594 | 62.7% | +90 ± 14 |
| + Texel-tuned evaluation | 1670 / 674 / 1656 | 50.2% | +1 ± 10 |

Doubling the budget to 8,000 nodes per move is worth +205 ± 15 Elo (1325 / 409 / 266).

At a fixed node budget, move ordering is the biggest single gain, because it lets the same number
of nodes reach several plies deeper. Quiescence search wins mainly by avoiding blunders: without
it, the engine stops searching in the middle of a capture sequence.

### Texel tuning: a negative result

The tuner fitted all 240 evaluation weights to 1.2 million quiet positions from 20,000 self-play
games. Each position is labelled with the final game result, and the error is held out by game
(10% for validation). It lowered the prediction error a little (validation MSE 0.1179 → 0.1168)
and found sensible piece values: pawn 69/104, knight 317/282, bishop 328/292, rook 426/520,
queen 1278/803 (middlegame/endgame). But it gained nothing in play: +1 ± 10 Elo against the
hand-set weights. The games came from the hand-tuned engine itself at a low node count, so they
likely carry too little information to improve on the weights that produced them. The engine
therefore ships with the hand-set evaluation. The tuned weights are in
`results/tuned_params.txt`, and setting `TUNED` in `src/lib.rs` switches to them.

## Tests

- Perft on the six standard positions, FEN round trips, and incremental hashes checked against
  hashes recomputed from scratch.
- Alpha-beta, move ordering and PVS return the same score as plain minimax on many positions.
- Mate scores match a brute-force mate solver.
- The engine takes a free queen, avoids stalemating when winning, and beats a random mover.

## License

MIT. See [LICENSE](LICENSE).
