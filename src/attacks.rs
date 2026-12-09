//! Attack tables. Knights, kings and pawns use lookup tables; sliding pieces use magic bitboards, whose magic
//! numbers are found by random search the first time they are needed.

use std::sync::OnceLock;

pub type Bb = u64;

pub const FILE_A: Bb = 0x0101_0101_0101_0101;
pub const FILE_H: Bb = FILE_A << 7;
pub const RANK_1: Bb = 0xFF;
pub const RANK_8: Bb = RANK_1 << 56;

pub fn bit(sq: usize) -> Bb {
    1u64 << sq
}

struct Magic {
    mask: Bb,
    magic: u64,
    shift: u32,
    offset: usize,
}

struct Tables {
    knight: [Bb; 64],
    king: [Bb; 64],
    pawn: [[Bb; 64]; 2],
    rook: Vec<Magic>,
    bishop: Vec<Magic>,
    table: Vec<Bb>,
    between: Vec<Bb>, // squares strictly between two aligned squares, 64 * 64
    line: Vec<Bb>,    // the full line through two aligned squares, 64 * 64
}

static TABLES: OnceLock<Tables> = OnceLock::new();

fn tables() -> &'static Tables {
    TABLES.get_or_init(build)
}

/// Build all tables now (otherwise the first move generation pays for it).
pub fn init() {
    tables();
}

fn step_attacks(sq: usize, steps: &[(i32, i32)]) -> Bb {
    let (r, f) = ((sq / 8) as i32, (sq % 8) as i32);
    let mut b = 0;
    for &(dr, df) in steps {
        let (nr, nf) = (r + dr, f + df);
        if (0..8).contains(&nr) && (0..8).contains(&nf) {
            b |= bit((nr * 8 + nf) as usize);
        }
    }
    b
}

const ROOK_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

/// Slow reference: walk each ray until a blocker.
pub fn slide_slow(sq: usize, occ: Bb, dirs: &[(i32, i32)]) -> Bb {
    let (r, f) = ((sq / 8) as i32, (sq % 8) as i32);
    let mut b = 0;
    for &(dr, df) in dirs {
        let (mut nr, mut nf) = (r + dr, f + df);
        while (0..8).contains(&nr) && (0..8).contains(&nf) {
            let s = (nr * 8 + nf) as usize;
            b |= bit(s);
            if occ & bit(s) != 0 {
                break;
            }
            nr += dr;
            nf += df;
        }
    }
    b
}

fn relevant_mask(sq: usize, dirs: &[(i32, i32)]) -> Bb {
    // the squares whose occupancy matters: each ray without its last square
    let (r, f) = ((sq / 8) as i32, (sq % 8) as i32);
    let mut b = 0;
    for &(dr, df) in dirs {
        let (mut nr, mut nf) = (r + dr, f + df);
        while (0..8).contains(&(nr + dr)) && (0..8).contains(&(nf + df)) {
            b |= bit((nr * 8 + nf) as usize);
            nr += dr;
            nf += df;
        }
    }
    b
}

fn find_magics(dirs: &[(i32, i32)], table: &mut Vec<Bb>, rng: &mut u64) -> Vec<Magic> {
    let mut out = Vec::with_capacity(64);
    for sq in 0..64 {
        let mask = relevant_mask(sq, dirs);
        let bits = mask.count_ones();
        let n = 1usize << bits;
        // enumerate every subset of the mask (Carry-Rippler)
        let mut occs = Vec::with_capacity(n);
        let mut atts = Vec::with_capacity(n);
        let mut sub: Bb = 0;
        loop {
            occs.push(sub);
            atts.push(slide_slow(sq, sub, dirs));
            sub = sub.wrapping_sub(mask) & mask;
            if sub == 0 {
                break;
            }
        }
        let shift = 64 - bits;
        let mut used = vec![0u64; n];
        let mut epoch = vec![0u32; n];
        let mut tries = 0u32;
        let magic = loop {
            tries += 1;
            // sparse random numbers make good magics
            let mut next = || {
                *rng ^= *rng << 13;
                *rng ^= *rng >> 7;
                *rng ^= *rng << 17;
                *rng
            };
            let m = next() & next() & next();
            if (mask.wrapping_mul(m) >> 56).count_ones() < 6 {
                continue;
            }
            let mut ok = true;
            for i in 0..n {
                let idx = (occs[i].wrapping_mul(m) >> shift) as usize;
                if epoch[idx] != tries {
                    epoch[idx] = tries;
                    used[idx] = atts[i];
                } else if used[idx] != atts[i] {
                    ok = false;
                    break;
                }
            }
            if ok {
                break m;
            }
        };
        let offset = table.len();
        table.resize(offset + n, 0);
        for i in 0..n {
            table[offset + (occs[i].wrapping_mul(magic) >> shift) as usize] = atts[i];
        }
        out.push(Magic { mask, magic, shift, offset });
    }
    out
}

fn build() -> Tables {
    let mut knight = [0; 64];
    let mut king = [0; 64];
    let mut pawn = [[0; 64]; 2];
    for sq in 0..64 {
        knight[sq] = step_attacks(sq, &[(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]);
        king[sq] = step_attacks(sq, &[(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]);
        pawn[0][sq] = step_attacks(sq, &[(1, -1), (1, 1)]);
        pawn[1][sq] = step_attacks(sq, &[(-1, -1), (-1, 1)]);
    }
    let mut table = Vec::new();
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let rook = find_magics(&ROOK_DIRS, &mut table, &mut rng);
    let bishop = find_magics(&BISHOP_DIRS, &mut table, &mut rng);
    let mut between = vec![0; 64 * 64];
    let mut line = vec![0; 64 * 64];
    for a in 0..64 {
        for dirs in [&ROOK_DIRS[..], &BISHOP_DIRS[..]] {
            for &d in dirs {
                let ray = slide_slow(a, 0, &[d]);
                let back = slide_slow(a, 0, &[(-d.0, -d.1)]);
                for b in 0..64 {
                    if ray & bit(b) != 0 {
                        between[a * 64 + b] = slide_slow(a, bit(b), &[d]) & !bit(b);
                        line[a * 64 + b] = ray | back | bit(a);
                    }
                }
            }
        }
    }
    Tables { knight, king, pawn, rook, bishop, table, between, line }
}

#[inline]
pub fn knight(sq: usize) -> Bb {
    tables().knight[sq]
}
#[inline]
pub fn king(sq: usize) -> Bb {
    tables().king[sq]
}
/// Squares attacked by a pawn of `color` standing on `sq`.
#[inline]
pub fn pawn(color: usize, sq: usize) -> Bb {
    tables().pawn[color][sq]
}
#[inline]
pub fn rook(sq: usize, occ: Bb) -> Bb {
    let t = tables();
    let m = &t.rook[sq];
    t.table[m.offset + ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize]
}
#[inline]
pub fn bishop(sq: usize, occ: Bb) -> Bb {
    let t = tables();
    let m = &t.bishop[sq];
    t.table[m.offset + ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize]
}
#[inline]
pub fn queen(sq: usize, occ: Bb) -> Bb {
    rook(sq, occ) | bishop(sq, occ)
}
/// Squares strictly between a and b if they share a rank, file or diagonal, else 0.
#[inline]
pub fn between(a: usize, b: usize) -> Bb {
    tables().between[a * 64 + b]
}
/// The whole line through a and b if aligned, else 0.
#[inline]
pub fn line(a: usize, b: usize) -> Bb {
    tables().line[a * 64 + b]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn magics_match_slow_slider() {
        let mut s = 12345u64;
        for _ in 0..20000 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let occ = s & (s >> 3);
            let sq = (s >> 58) as usize;
            assert_eq!(rook(sq, occ), slide_slow(sq, occ, &ROOK_DIRS));
            assert_eq!(bishop(sq, occ), slide_slow(sq, occ, &BISHOP_DIRS));
        }
    }

    #[test]
    fn leaper_counts() {
        assert_eq!(knight(0).count_ones(), 2);
        assert_eq!(knight(27).count_ones(), 8);
        assert_eq!(king(0).count_ones(), 3);
        assert_eq!(pawn(0, 8), bit(17));
        assert_eq!(between(0, 63).count_ones(), 6);
        assert_eq!(between(0, 17), 0);
    }
}
