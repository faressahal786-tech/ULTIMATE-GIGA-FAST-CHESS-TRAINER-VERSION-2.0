//! Precomputed attack tables for all piece types.
//!
//! Knight/king/pawn attacks are tiny leaper tables. Sliding attacks use BMI2
//! `pext` when the CPU supports it, with a classic magic-bitboard fallback
//! generated at startup. Every table (including the magic constants) is
//! generated at runtime from `crate::rng`; no published tables are borrowed.

use super::bitboard::{bb, Bitboard};
use crate::rng::Rng;
use std::sync::LazyLock;

const ROOK_DIRS: [(i8, i8); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

const KNIGHT_DELTAS: [(i8, i8); 8] = [
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
];
const KING_DELTAS: [(i8, i8); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];
const WHITE_PAWN_DELTAS: [(i8, i8); 2] = [(1, 1), (-1, 1)];
const BLACK_PAWN_DELTAS: [(i8, i8); 2] = [(1, -1), (-1, -1)];

#[inline]
fn on_board(file: i8, rank: i8) -> bool {
    (0..8).contains(&file) && (0..8).contains(&rank)
}

#[inline]
fn sq_of(file: i8, rank: i8) -> u8 {
    (rank * 8 + file) as u8
}

/// Attacks of a leaping piece (knight, king, pawn) from `sq`.
fn leaper_attacks(sq: u8, deltas: &[(i8, i8)]) -> Bitboard {
    let file = (sq & 7) as i8;
    let rank = (sq >> 3) as i8;
    let mut attacks = 0;
    for &(df, dr) in deltas {
        let (f, r) = (file + df, rank + dr);
        if on_board(f, r) {
            attacks |= bb(sq_of(f, r));
        }
    }
    attacks
}

/// Sliding attacks from `sq` for the given directions, blocked by `occ`.
fn sliding_attacks(sq: u8, occ: Bitboard, dirs: &[(i8, i8); 4]) -> Bitboard {
    let file = (sq & 7) as i8;
    let rank = (sq >> 3) as i8;
    let mut attacks = 0;
    for &(df, dr) in dirs {
        let (mut f, mut r) = (file + df, rank + dr);
        while on_board(f, r) {
            let s = sq_of(f, r);
            attacks |= bb(s);
            if occ & bb(s) != 0 {
                break;
            }
            f += df;
            r += dr;
        }
    }
    attacks
}

/// Relevant occupancy mask: the squares on `sq`'s rays that can change its
/// attacks. Edge squares are excluded because a blocker there does not hide
/// anything beyond it.
fn relevant_mask(sq: u8, dirs: &[(i8, i8); 4]) -> Bitboard {
    let file = (sq & 7) as i8;
    let rank = (sq >> 3) as i8;
    let mut mask = 0;
    for &(df, dr) in dirs {
        let (mut f, mut r) = (file + df, rank + dr);
        while on_board(f + df, r + dr) {
            mask |= bb(sq_of(f, r));
            f += df;
            r += dr;
        }
    }
    mask
}

/// Parallel bit extract, used only when BMI2 has been detected at runtime
/// (or on non-x86 targets, where the portable implementation is the only one).
#[inline]
fn pext_u64(val: u64, mask: u64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: this is only called on the pext path, which is selected
        // after `is_x86_feature_detected!("bmi2")` returned true.
        unsafe { std::arch::x86_64::_pext_u64(val, mask) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut result = 0u64;
        let mut bit = 1u64;
        let mut m = mask;
        while m != 0 {
            let lowest = m & m.wrapping_neg();
            if val & lowest != 0 {
                result |= bit;
            }
            m &= m - 1;
            bit <<= 1;
        }
        result
    }
}

#[inline]
fn bmi2_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("bmi2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Sliding attack tables: either pext-indexed or magic-indexed.
struct Slider {
    masks: [Bitboard; 64],
    offsets: [u32; 64],
    magics: [u64; 64],
    shifts: [u8; 64],
    table: Vec<Bitboard>,
    pext: bool,
}

impl Slider {
    #[inline]
    fn attacks(&self, sq: u8, occ: Bitboard) -> Bitboard {
        let s = sq as usize;
        let index = if self.pext {
            pext_u64(occ, self.masks[s]) as usize
        } else {
            ((occ & self.masks[s]).wrapping_mul(self.magics[s]) >> self.shifts[s]) as usize
        };
        self.table[self.offsets[s] as usize + index]
    }

    fn build(dirs: &[(i8, i8); 4], seed: u64, use_pext: bool) -> Slider {
        let mut masks = [0u64; 64];
        let mut offsets = [0u32; 64];
        let mut shifts = [0u8; 64];
        let mut total = 0usize;
        for sq in 0..64 {
            let mask = relevant_mask(sq as u8, dirs);
            masks[sq] = mask;
            shifts[sq] = 64 - mask.count_ones() as u8;
            offsets[sq] = total as u32;
            total += 1usize << mask.count_ones();
        }
        let mut magics = [0u64; 64];
        let mut table = vec![0u64; total];

        if use_pext {
            for sq in 0..64 {
                let mask = masks[sq];
                let base = offsets[sq] as usize;
                let mut subset = 0u64;
                loop {
                    table[base + pext_u64(subset, mask) as usize] =
                        sliding_attacks(sq as u8, subset, dirs);
                    subset = subset.wrapping_sub(mask) & mask;
                    if subset == 0 {
                        break;
                    }
                }
            }
        } else {
            let mut rng = Rng::new(seed);
            let mut occupancy = vec![0u64; 4096];
            let mut reference = vec![0u64; 4096];
            let mut epoch = vec![0u32; 4096];
            let mut values = vec![0u64; 4096];
            let mut current_epoch = 0u32;
            for sq in 0..64 {
                let mask = masks[sq];
                let bits = mask.count_ones();
                let n = 1usize << bits;
                let shift = shifts[sq];
                let base = offsets[sq] as usize;
                let mut subset = 0u64;
                for i in 0..n {
                    occupancy[i] = subset;
                    reference[i] = sliding_attacks(sq as u8, subset, dirs);
                    subset = subset.wrapping_sub(mask) & mask;
                }
                'search: loop {
                    let magic = rng.sparse_u64();
                    // Cheap filter: a good magic spreads the high bits well.
                    if ((mask.wrapping_mul(magic)) >> 56).count_ones() < 6 {
                        continue;
                    }
                    current_epoch += 1;
                    for i in 0..n {
                        let index = (occupancy[i].wrapping_mul(magic) >> shift) as usize;
                        if epoch[index] != current_epoch {
                            epoch[index] = current_epoch;
                            values[index] = reference[i];
                        } else if values[index] != reference[i] {
                            continue 'search;
                        }
                    }
                    magics[sq] = magic;
                    for i in 0..n {
                        let index = (occupancy[i].wrapping_mul(magic) >> shift) as usize;
                        table[base + index] = reference[i];
                    }
                    break;
                }
            }
        }

        Slider {
            masks,
            offsets,
            magics,
            shifts,
            table,
            pext: use_pext,
        }
    }
}

/// All attack tables, built once on first use.
struct AttackTables {
    knight: [Bitboard; 64],
    king: [Bitboard; 64],
    /// `pawn[color][sq]`: squares attacked by a pawn of `color` on `sq`.
    pawn: [[Bitboard; 64]; 2],
    rook: Slider,
    bishop: Slider,
}

static TABLES: LazyLock<AttackTables> = LazyLock::new(|| {
    let mut knight = [0u64; 64];
    let mut king = [0u64; 64];
    let mut pawn = [[0u64; 64]; 2];
    for sq in 0..64 {
        knight[sq] = leaper_attacks(sq as u8, &KNIGHT_DELTAS);
        king[sq] = leaper_attacks(sq as u8, &KING_DELTAS);
        pawn[0][sq] = leaper_attacks(sq as u8, &WHITE_PAWN_DELTAS);
        pawn[1][sq] = leaper_attacks(sq as u8, &BLACK_PAWN_DELTAS);
    }
    let use_pext = bmi2_available();
    let rook = Slider::build(&ROOK_DIRS, 0x50_57_4E_53_54_4F_52_4D, use_pext);
    let bishop = Slider::build(&BISHOP_DIRS, 0x9E_37_79_B9_7F_4A_7C_15, use_pext);
    AttackTables {
        knight,
        king,
        pawn,
        rook,
        bishop,
    }
});

/// One-time table initialization; idempotent and thread safe.
pub fn init() {
    let _ = &*TABLES;
}

#[inline]
pub fn knight_attacks(sq: u8) -> Bitboard {
    TABLES.knight[sq as usize]
}

#[inline]
pub fn king_attacks(sq: u8) -> Bitboard {
    TABLES.king[sq as usize]
}

/// Squares attacked by a pawn of `color` standing on `sq`.
#[inline]
pub fn pawn_attacks(color: usize, sq: u8) -> Bitboard {
    TABLES.pawn[color][sq as usize]
}

#[inline]
pub fn rook_attacks(sq: u8, occ: Bitboard) -> Bitboard {
    TABLES.rook.attacks(sq, occ)
}

#[inline]
pub fn bishop_attacks(sq: u8, occ: Bitboard) -> Bitboard {
    TABLES.bishop.attacks(sq, occ)
}

#[inline]
pub fn queen_attacks(sq: u8, occ: Bitboard) -> Bitboard {
    rook_attacks(sq, occ) | bishop_attacks(sq, occ)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::bitboard::{make_square, FILE_A, RANK_1};

    #[test]
    fn init_is_idempotent() {
        init();
        init();
        assert_eq!(knight_attacks(0), bb(17) | bb(10));
    }

    #[test]
    fn leaper_tables() {
        // Knight on a1 reaches b3 and c2 only.
        assert_eq!(knight_attacks(0), bb(17) | bb(10));
        // King in the corner reaches three squares.
        assert_eq!(king_attacks(0), bb(1) | bb(8) | bb(9));
        // White pawn on e4 attacks d5 and f5; black one attacks d3 and f3.
        let e4 = make_square(4, 3);
        assert_eq!(pawn_attacks(0, e4), bb(make_square(3, 4)) | bb(make_square(5, 4)));
        assert_eq!(pawn_attacks(1, e4), bb(make_square(3, 2)) | bb(make_square(5, 2)));
        // A pawn on the a-file only attacks one square.
        assert_eq!(pawn_attacks(0, 0), bb(9));
        assert_eq!(pawn_attacks(1, 63), bb(54));
    }

    #[test]
    fn slider_tables() {
        // Empty board: rook on a1 covers the a-file and rank 1.
        assert_eq!(rook_attacks(0, 0), (FILE_A | RANK_1) & !bb(0));
        // Bishop on a1 covers the long diagonal.
        let mut diag = 0;
        for i in 0..8 {
            diag |= bb(make_square(i, i));
        }
        assert_eq!(bishop_attacks(0, 0), diag & !bb(0));
        // A blocker on c3 stops the bishop there.
        let c3 = make_square(2, 2);
        assert_eq!(bishop_attacks(0, bb(c3)), bb(make_square(1, 1)) | bb(c3));
        // Rook in the middle of an empty board.
        let d4 = make_square(3, 3);
        assert_eq!(rook_attacks(d4, 0).count_ones(), 14);
        // Queens combine both.
        assert_eq!(queen_attacks(d4, 0), rook_attacks(d4, 0) | bishop_attacks(d4, 0));
    }

    #[test]
    fn full_occupancy_slider_attacks_are_short() {
        // With every square occupied, a rook only reaches its neighbours.
        let occ = u64::MAX;
        let d4 = make_square(3, 3);
        let att = rook_attacks(d4, occ);
        assert_eq!(att.count_ones(), 4);
        assert!(att & bb(d4 + 1) != 0 && att & bb(d4 - 1) != 0);
        assert!(att & bb(d4 + 8) != 0 && att & bb(d4 - 8) != 0);
    }
}
