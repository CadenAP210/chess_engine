//! Board representation (bitboards plus a square-indexed mailbox), FEN, Zobrist hashing, move generation and
//! make-move. Squares are numbered a1 = 0, b1 = 1, ..., h8 = 63.

use crate::attacks::{self, Bb, bit};
use std::fmt;

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;
pub const PAWN: usize = 0;
pub const KNIGHT: usize = 1;
pub const BISHOP: usize = 2;
pub const ROOK: usize = 3;
pub const QUEEN: usize = 4;
pub const KING: usize = 5;
pub const NONE: u8 = 12;

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

// castling rights bits
const WK: u8 = 1;
const WQ: u8 = 2;
const BK: u8 = 4;
const BQ: u8 = 8;

/// A move packed into 16 bits: from (6), to (6), flags (4).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Move(pub u16);

pub const QUIET: u16 = 0;
pub const DOUBLE_PUSH: u16 = 1;
pub const CASTLE_K: u16 = 2;
pub const CASTLE_Q: u16 = 3;
pub const CAPTURE: u16 = 4;
pub const EN_PASSANT: u16 = 5;
pub const PROMO: u16 = 8; // + piece - 1 (knight 8, bishop 9, rook 10, queen 11); +4 for captures

impl Move {
    pub const NULL: Move = Move(0);
    pub fn new(from: usize, to: usize, flags: u16) -> Move {
        Move(from as u16 | (to as u16) << 6 | flags << 12)
    }
    pub fn from(self) -> usize {
        (self.0 & 63) as usize
    }
    pub fn to(self) -> usize {
        ((self.0 >> 6) & 63) as usize
    }
    pub fn flags(self) -> u16 {
        self.0 >> 12
    }
    pub fn is_capture(self) -> bool {
        self.flags() & CAPTURE != 0
    }
    pub fn is_promotion(self) -> bool {
        self.flags() & PROMO != 0
    }
    pub fn promo_piece(self) -> usize {
        ((self.flags() & 3) + 1) as usize
    }
    pub fn is_null(self) -> bool {
        self.0 == 0
    }
    pub fn uci(self) -> String {
        let mut s = format!("{}{}", square_name(self.from()), square_name(self.to()));
        if self.is_promotion() {
            s.push(['n', 'b', 'r', 'q'][(self.flags() & 3) as usize]);
        }
        s
    }
}

impl fmt::Debug for Move {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", self.uci())
    }
}

pub fn square_name(sq: usize) -> String {
    format!("{}{}", (b'a' + (sq % 8) as u8) as char, sq / 8 + 1)
}

pub fn parse_square(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.len() != 2 || !(b'a'..=b'h').contains(&b[0]) || !(b'1'..=b'8').contains(&b[1]) {
        return None;
    }
    Some((b[1] - b'1') as usize * 8 + (b[0] - b'a') as usize)
}

/// Fixed pseudo-random Zobrist keys.
struct Keys {
    piece: [[u64; 64]; 12],
    castle: [u64; 16],
    ep: [u64; 8],
    side: u64,
}

fn keys() -> &'static Keys {
    static K: std::sync::OnceLock<Keys> = std::sync::OnceLock::new();
    K.get_or_init(|| {
        let mut s = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            // splitmix64
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let mut k = Keys { piece: [[0; 64]; 12], castle: [0; 16], ep: [0; 8], side: 0 };
        for p in k.piece.iter_mut() {
            for x in p.iter_mut() {
                *x = next();
            }
        }
        for x in k.castle.iter_mut() {
            *x = next();
        }
        for x in k.ep.iter_mut() {
            *x = next();
        }
        k.side = next();
        k
    })
}

#[derive(Clone)]
pub struct Board {
    pub pieces: [[Bb; 6]; 2],
    pub occ: [Bb; 2],
    /// piece code per square: color * 6 + piece, or NONE
    pub mailbox: [u8; 64],
    pub side: usize,
    pub castling: u8,
    pub ep: Option<usize>,
    pub halfmove: u32,
    pub fullmove: u32,
    pub hash: u64,
}

/// How each square's move strips castling rights (a rook or king leaving or being captured).
fn castle_mask(sq: usize) -> u8 {
    match sq {
        0 => !WQ,
        7 => !WK,
        4 => !(WK | WQ),
        56 => !BQ,
        63 => !BK,
        60 => !(BK | BQ),
        _ => 0xFF,
    }
}

impl Board {
    pub fn start() -> Board {
        Board::from_fen(START_FEN).unwrap()
    }

    pub fn from_fen(fen: &str) -> Result<Board, String> {
        attacks::init();
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 {
            return Err(format!("bad FEN: {fen}"));
        }
        let mut b = Board {
            pieces: [[0; 6]; 2],
            occ: [0; 2],
            mailbox: [NONE; 64],
            side: WHITE,
            castling: 0,
            ep: None,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
        };
        let (mut rank, mut file) = (7i32, 0i32);
        for c in parts[0].chars() {
            match c {
                '/' => {
                    rank -= 1;
                    file = 0;
                }
                '1'..='8' => file += c as i32 - '0' as i32,
                _ => {
                    let color = if c.is_ascii_uppercase() { WHITE } else { BLACK };
                    let piece = "pnbrqk".find(c.to_ascii_lowercase()).ok_or(format!("bad piece {c}"))?;
                    if !(0..8).contains(&rank) || !(0..8).contains(&file) {
                        return Err("bad board".into());
                    }
                    b.put(color, piece, (rank * 8 + file) as usize);
                    file += 1;
                }
            }
        }
        b.side = if parts[1] == "b" { BLACK } else { WHITE };
        for c in parts[2].chars() {
            b.castling |= match c {
                'K' => WK,
                'Q' => WQ,
                'k' => BK,
                'q' => BQ,
                _ => 0,
            };
        }
        b.ep = parse_square(parts[3]);
        b.halfmove = parts.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
        b.fullmove = parts.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);
        b.hash = b.compute_hash();
        Ok(b)
    }

    pub fn to_fen(&self) -> String {
        let mut s = String::new();
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                let p = self.mailbox[rank * 8 + file];
                if p == NONE {
                    empty += 1;
                } else {
                    if empty > 0 {
                        s.push_str(&empty.to_string());
                        empty = 0;
                    }
                    let c = b"pnbrqk"[(p % 6) as usize] as char;
                    s.push(if p < 6 { c.to_ascii_uppercase() } else { c });
                }
            }
            if empty > 0 {
                s.push_str(&empty.to_string());
            }
            if rank > 0 {
                s.push('/');
            }
        }
        s.push_str(if self.side == WHITE { " w " } else { " b " });
        let mut c = String::new();
        for (f, ch) in [(WK, 'K'), (WQ, 'Q'), (BK, 'k'), (BQ, 'q')] {
            if self.castling & f != 0 {
                c.push(ch);
            }
        }
        s.push_str(if c.is_empty() { "-" } else { &c });
        s.push(' ');
        s.push_str(&self.ep.map_or("-".to_string(), square_name));
        s.push_str(&format!(" {} {}", self.halfmove, self.fullmove));
        s
    }

    fn compute_hash(&self) -> u64 {
        let k = keys();
        let mut h = 0;
        for sq in 0..64 {
            if self.mailbox[sq] != NONE {
                h ^= k.piece[self.mailbox[sq] as usize][sq];
            }
        }
        h ^= k.castle[self.castling as usize];
        if let Some(e) = self.ep {
            h ^= k.ep[e % 8];
        }
        if self.side == BLACK {
            h ^= k.side;
        }
        h
    }

    #[inline]
    fn put(&mut self, color: usize, piece: usize, sq: usize) {
        self.pieces[color][piece] |= bit(sq);
        self.occ[color] |= bit(sq);
        self.mailbox[sq] = (color * 6 + piece) as u8;
        self.hash ^= keys().piece[color * 6 + piece][sq];
    }

    #[inline]
    fn remove(&mut self, color: usize, piece: usize, sq: usize) {
        self.pieces[color][piece] &= !bit(sq);
        self.occ[color] &= !bit(sq);
        self.mailbox[sq] = NONE;
        self.hash ^= keys().piece[color * 6 + piece][sq];
    }

    #[inline]
    pub fn occupied(&self) -> Bb {
        self.occ[0] | self.occ[1]
    }

    #[inline]
    pub fn piece_at(&self, sq: usize) -> Option<(usize, usize)> {
        let p = self.mailbox[sq];
        if p == NONE { None } else { Some(((p / 6) as usize, (p % 6) as usize)) }
    }

    #[inline]
    pub fn king_sq(&self, color: usize) -> usize {
        self.pieces[color][KING].trailing_zeros() as usize
    }

    /// Pieces of `by` attacking `sq`, given occupancy `occ`.
    #[inline]
    pub fn attackers(&self, sq: usize, by: usize, occ: Bb) -> Bb {
        let p = &self.pieces[by];
        (attacks::pawn(1 - by, sq) & p[PAWN])
            | (attacks::knight(sq) & p[KNIGHT])
            | (attacks::king(sq) & p[KING])
            | (attacks::bishop(sq, occ) & (p[BISHOP] | p[QUEEN]))
            | (attacks::rook(sq, occ) & (p[ROOK] | p[QUEEN]))
    }

    #[inline]
    pub fn is_attacked(&self, sq: usize, by: usize) -> bool {
        self.attackers(sq, by, self.occupied()) != 0
    }

    #[inline]
    pub fn in_check(&self) -> bool {
        self.is_attacked(self.king_sq(self.side), 1 - self.side)
    }

    /// All pseudo-legal moves (may leave the king in check). `captures_only` for quiescence search.
    pub fn pseudo_moves(&self, list: &mut Vec<Move>, captures_only: bool) {
        let us = self.side;
        let them = 1 - us;
        let own = self.occ[us];
        let enemy = self.occ[them];
        let occ = own | enemy;
        let targets = if captures_only { enemy } else { !own };
        let add = |from: usize, mut tos: Bb, list: &mut Vec<Move>| {
            while tos != 0 {
                let to = tos.trailing_zeros() as usize;
                tos &= tos - 1;
                let f = if enemy & bit(to) != 0 { CAPTURE } else { QUIET };
                list.push(Move::new(from, to, f));
            }
        };
        for (piece, f) in [(KNIGHT, 0), (BISHOP, 1), (ROOK, 2), (QUEEN, 3), (KING, 4)] {
            let mut bb = self.pieces[us][piece];
            while bb != 0 {
                let from = bb.trailing_zeros() as usize;
                bb &= bb - 1;
                let att = match f {
                    0 => attacks::knight(from),
                    1 => attacks::bishop(from, occ),
                    2 => attacks::rook(from, occ),
                    3 => attacks::queen(from, occ),
                    _ => attacks::king(from),
                };
                add(from, att & targets, list);
            }
        }
        // pawns
        let pawns = self.pieces[us][PAWN];
        let (up, start_rank, promo_rank): (i32, Bb, Bb) =
            if us == WHITE { (8, attacks::RANK_1 << 8, attacks::RANK_8) } else { (-8, attacks::RANK_8 >> 8, attacks::RANK_1) };
        let push = |b: Bb| if us == WHITE { b << 8 } else { b >> 8 };
        let add_pawn = |from: usize, to: usize, capture: bool, list: &mut Vec<Move>| {
            let cap = if capture { CAPTURE } else { 0 };
            if promo_rank & bit(to) != 0 {
                for p in [3u16, 0, 2, 1] {
                    list.push(Move::new(from, to, PROMO | cap | p));
                }
            } else {
                list.push(Move::new(from, to, cap));
            }
        };
        let single = push(pawns) & !occ;
        let mut s1 = if captures_only { single & promo_rank } else { single };
        while s1 != 0 {
            let to = s1.trailing_zeros() as usize;
            s1 &= s1 - 1;
            add_pawn((to as i32 - up) as usize, to, false, list);
        }
        if !captures_only {
            let mut s2 = push(push(pawns & start_rank) & !occ) & !occ;
            while s2 != 0 {
                let to = s2.trailing_zeros() as usize;
                s2 &= s2 - 1;
                list.push(Move::new((to as i32 - 2 * up) as usize, to, DOUBLE_PUSH));
            }
        }
        let mut pb = pawns;
        while pb != 0 {
            let from = pb.trailing_zeros() as usize;
            pb &= pb - 1;
            let att = attacks::pawn(us, from);
            let mut caps = att & enemy;
            while caps != 0 {
                let to = caps.trailing_zeros() as usize;
                caps &= caps - 1;
                add_pawn(from, to, true, list);
            }
            if let Some(ep) = self.ep {
                if att & bit(ep) != 0 {
                    list.push(Move::new(from, ep, EN_PASSANT));
                }
            }
        }
        // castling: the king may not start in, pass through or land in check
        if !captures_only {
            let (k_bit, q_bit, rank) = if us == WHITE { (WK, WQ, 0) } else { (BK, BQ, 56) };
            if self.castling & k_bit != 0
                && occ & (bit(rank + 5) | bit(rank + 6)) == 0
                && !self.is_attacked(rank + 4, them)
                && !self.is_attacked(rank + 5, them)
                && !self.is_attacked(rank + 6, them)
            {
                list.push(Move::new(rank + 4, rank + 6, CASTLE_K));
            }
            if self.castling & q_bit != 0
                && occ & (bit(rank + 1) | bit(rank + 2) | bit(rank + 3)) == 0
                && !self.is_attacked(rank + 4, them)
                && !self.is_attacked(rank + 3, them)
                && !self.is_attacked(rank + 2, them)
            {
                list.push(Move::new(rank + 4, rank + 2, CASTLE_Q));
            }
        }
    }

    /// Play a move, returning the new position, or None if it would leave the mover's king in check.
    pub fn make(&self, m: Move) -> Option<Board> {
        let mut b = self.clone();
        let k = keys();
        let us = self.side;
        let them = 1 - us;
        let (from, to, flags) = (m.from(), m.to(), m.flags());
        let piece = (self.mailbox[from] % 6) as usize;
        b.hash ^= k.castle[b.castling as usize];
        if let Some(e) = b.ep {
            b.hash ^= k.ep[e % 8];
        }
        b.ep = None;
        b.halfmove += 1;
        if flags == EN_PASSANT {
            let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
            b.remove(them, PAWN, cap_sq);
        } else if m.is_capture() {
            let victim = (self.mailbox[to] % 6) as usize;
            b.remove(them, victim, to);
        }
        if m.is_capture() || piece == PAWN {
            b.halfmove = 0;
        }
        b.remove(us, piece, from);
        b.put(us, if m.is_promotion() { m.promo_piece() } else { piece }, to);
        match flags {
            DOUBLE_PUSH => {
                let ep = (from + to) / 2;
                // only record en passant when a capture is actually possible (keeps hashes canonical)
                if attacks::pawn(us, ep) & self.pieces[them][PAWN] != 0 {
                    b.ep = Some(ep);
                }
            }
            CASTLE_K => {
                b.remove(us, ROOK, to + 1);
                b.put(us, ROOK, to - 1);
            }
            CASTLE_Q => {
                b.remove(us, ROOK, to - 2);
                b.put(us, ROOK, to + 1);
            }
            _ => {}
        }
        b.castling &= castle_mask(from) & castle_mask(to);
        b.hash ^= k.castle[b.castling as usize];
        if let Some(e) = b.ep {
            b.hash ^= k.ep[e % 8];
        }
        if b.is_attacked(b.king_sq(us), them) {
            return None;
        }
        b.side = them;
        b.hash ^= k.side;
        if us == BLACK {
            b.fullmove += 1;
        }
        Some(b)
    }

    /// Pass the turn (for null-move pruning). Only valid when not in check.
    pub fn make_null(&self) -> Board {
        let mut b = self.clone();
        let k = keys();
        if let Some(e) = b.ep {
            b.hash ^= k.ep[e % 8];
        }
        b.ep = None;
        b.side = 1 - b.side;
        b.hash ^= k.side;
        b.halfmove += 1;
        b
    }

    pub fn legal_moves(&self) -> Vec<Move> {
        let mut list = Vec::with_capacity(64);
        self.pseudo_moves(&mut list, false);
        list.retain(|&m| self.make(m).is_some());
        list
    }

    /// Parse a move in UCI notation (e2e4, e7e8q) against the legal moves.
    pub fn parse_move(&self, s: &str) -> Option<Move> {
        self.legal_moves().into_iter().find(|m| m.uci() == s)
    }

    pub fn insufficient_material(&self) -> bool {
        let p = &self.pieces;
        if (p[0][PAWN] | p[1][PAWN] | p[0][ROOK] | p[1][ROOK] | p[0][QUEEN] | p[1][QUEEN]) != 0 {
            return false;
        }
        let minors = (p[0][KNIGHT] | p[1][KNIGHT] | p[0][BISHOP] | p[1][BISHOP]).count_ones();
        minors <= 1
    }

    pub fn verify_hash(&self) -> bool {
        self.hash == self.compute_hash()
    }
}

impl fmt::Display for Board {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        for rank in (0..8).rev() {
            let row: String = (0..8)
                .map(|file| {
                    let p = self.mailbox[rank * 8 + file];
                    if p == NONE {
                        '.'
                    } else {
                        let c = b"pnbrqk"[(p % 6) as usize] as char;
                        if p < 6 { c.to_ascii_uppercase() } else { c }
                    }
                })
                .collect();
            writeln!(f, "{} {}", rank + 1, row)?;
        }
        write!(f, "  abcdefgh   {}", self.to_fen())
    }
}

/// Count leaf nodes of the legal move tree: the standard correctness test for move generators.
pub fn perft(b: &Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut list = Vec::with_capacity(64);
    b.pseudo_moves(&mut list, false);
    let mut n = 0;
    for m in list {
        if let Some(c) = b.make(m) {
            n += if depth == 1 { 1 } else { perft(&c, depth - 1) };
        }
    }
    n
}
