//! Precomputed attack tables for all piece types.
//!
//! Knight/king/pawn attacks are tiny leaper tables. Sliding attacks use BMI2
//! `pext` when the build targets a CPU that has it (or when it is detected at
//! runtime), with a classic magic-bitboard fallback generated at startup.
//! Every table (including the magic constants) is generated at runtime from
//! `crate::rng`; no published tables are borrowed.
//!
//! Hot callers can grab `tables()` once and index the arrays directly, which
//! keeps the `LazyLock` check out of per-square loops.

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

/// Squares strictly between `a` and `b` when they share a rank, file or
/// diagonal (empty otherwise). Used once at startup to fill the between table.
fn between_squares(a: u8, b: u8) -> Bitboard {
    let (fa, ra) = ((a & 7) as i8, (a >> 3) as i8);
    let (fb, rb) = ((b & 7) as i8, (b >> 3) as i8);
    let (df, dr) = (fb - fa, rb - ra);
    if !(df == 0 || dr == 0 || df.abs() == dr.abs()) {
        return 0;
    }
    let (sf, sr) = (df.signum(), dr.signum());
    let mut mask = 0;
    let (mut f, mut r) = (fa + sf, ra + sr);
    while (f, r) != (fb, rb) {
        mask |= bb((r * 8 + f) as u8);
        f += sf;
        r += sr;
    }
    mask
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

/// Parallel bit extract, used only when BMI2 is available (at compile time
/// via `target-cpu`, or detected at runtime for non-native builds).
#[inline(always)]
fn pext_u64(val: u64, mask: u64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: this is only called on the pext path, which is selected
        // after the CPU proved it supports BMI2 (compile-time target feature
        // or `is_x86_feature_detected!`).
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

/// Per-square data for one sliding piece table. Kept at 16 bytes with the
/// pext path's inputs first, so a lookup touches one entry cache line.
#[derive(Clone, Copy)]
struct SliderEntry {
    mask: Bitboard,
    offset: u32,
}

/// Sliding attack tables: either pext-indexed or magic-indexed.
pub(crate) struct Slider {
    entries: [SliderEntry; 64],
    /// Magic constants and shifts, only read on the magic fallback path
    /// (and by the table-consistency test).
    #[allow(dead_code)]
    magics: [u64; 64],
    #[allow(dead_code)]
    shifts: [u8; 64],
    table: Vec<Bitboard>,
    pext: bool,
}

impl Slider {
    #[inline(always)]
    pub(crate) fn attacks(&self, sq: u8, occ: Bitboard) -> Bitboard {
        let s = (sq & 63) as usize;
        let e = &self.entries[s];
        // Dispatch is decided once at table build time; with a native
        // `target-cpu` the pext branch is resolved at compile time.
        #[cfg(target_feature = "bmi2")]
        let index = {
            debug_assert!(self.pext);
            pext_u64(occ, e.mask) as usize
        };
        #[cfg(not(target_feature = "bmi2"))]
        let index = if self.pext {
            pext_u64(occ, e.mask) as usize
        } else {
            ((occ & e.mask).wrapping_mul(self.magics[s]) >> self.shifts[s]) as usize
        };
        debug_assert!(e.offset as usize + index < self.table.len());
        // SAFETY: `offset` is the start of this square's slice and `index` is
        // below the slice length (2^bits), which is how the table was sized.
        unsafe { *self.table.get_unchecked(e.offset as usize + index) }
    }

    fn build(dirs: &[(i8, i8); 4], seed: u64, use_pext: bool) -> Slider {
        let mut entries = [SliderEntry {
            mask: 0,
            offset: 0,
        }; 64];
        let mut magics = [0u64; 64];
        let mut shifts = [0u8; 64];
        let mut total = 0usize;
        for sq in 0..64 {
            let mask = relevant_mask(sq as u8, dirs);
            let bits = mask.count_ones();
            entries[sq].mask = mask;
            shifts[sq] = (64 - bits) as u8;
            entries[sq].offset = total as u32;
            total += 1usize << bits;
        }
        let mut table = vec![0u64; total];

        if use_pext {
            for sq in 0..64 {
                let mask = entries[sq].mask;
                let base = entries[sq].offset as usize;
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
                let mask = entries[sq].mask;
                let bits = mask.count_ones();
                let n = 1usize << bits;
                let shift = shifts[sq];
                let base = entries[sq].offset as usize;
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
            entries,
            magics,
            shifts,
            table,
            pext: use_pext,
        }
    }
}

/// All attack tables, built once on first use.
pub(crate) struct AttackTables {
    pub(crate) knight: [Bitboard; 64],
    pub(crate) king: [Bitboard; 64],
    /// `pawn[color][sq]`: squares attacked by a pawn of `color` on `sq`.
    pub(crate) pawn: [[Bitboard; 64]; 2],
    /// `between[a << 6 | b]`: squares strictly between `a` and `b` when they
    /// share a rank, file or diagonal (0 otherwise). Indexed in movegen for
    /// pin lines and check masks.
    pub(crate) between: [Bitboard; 4096],
    /// Empty-board sliding attacks from every square, used by the pin scanner.
    pub(crate) rook_empty: [Bitboard; 64],
    pub(crate) bishop_empty: [Bitboard; 64],
    /// `zone_rook[k]` / `zone_bishop[k]` / `zone_knight[k]`: union of the
    /// rook / bishop / knight attacks from every square of the king danger
    /// zone around `k` (the king's neighbourhood plus the castling path on
    /// the home squares). A piece outside these masks cannot attack the zone,
    /// so movegen can skip its attack lookup.
    pub(crate) zone_rook: [Bitboard; 64],
    pub(crate) zone_bishop: [Bitboard; 64],
    pub(crate) zone_knight: [Bitboard; 64],
    pub(crate) rook: Slider,
    pub(crate) bishop: Slider,
}

static TABLES: LazyLock<AttackTables> = LazyLock::new(|| {
    let mut knight = [0u64; 64];
    let mut king = [0u64; 64];
    let mut pawn = [[0u64; 64]; 2];
    let mut between = [0u64; 4096];
    for a in 0..64u8 {
        for b in 0..64u8 {
            between[(a as usize) << 6 | b as usize] = between_squares(a, b);
        }
    }
    for sq in 0..64 {
        knight[sq] = leaper_attacks(sq as u8, &KNIGHT_DELTAS);
        king[sq] = leaper_attacks(sq as u8, &KING_DELTAS);
        pawn[0][sq] = leaper_attacks(sq as u8, &WHITE_PAWN_DELTAS);
        pawn[1][sq] = leaper_attacks(sq as u8, &BLACK_PAWN_DELTAS);
    }
    let mut zone_rook = [0u64; 64];
    let mut zone_bishop = [0u64; 64];
    let mut zone_knight = [0u64; 64];
    let mut rook_empty = [0u64; 64];
    let mut bishop_empty = [0u64; 64];
    for k in 0..64u8 {
        rook_empty[k as usize] = sliding_attacks(k, 0, &ROOK_DIRS);
        bishop_empty[k as usize] = sliding_attacks(k, 0, &BISHOP_DIRS);
        let mut zone = king[k as usize] | bb(k);
        // Castling transit and destination squares must be included: the
        // castling legality test reads the danger map there.
        if k == 4 {
            zone |= bb(2) | bb(3) | bb(5) | bb(6);
        } else if k == 60 {
            zone |= bb(58) | bb(59) | bb(61) | bb(62);
        }
        let mut z = zone;
        while z != 0 {
            let s = crate::board::bitboard::pop_lsb(&mut z);
            zone_rook[k as usize] |= sliding_attacks(s, 0, &ROOK_DIRS);
            zone_bishop[k as usize] |= sliding_attacks(s, 0, &BISHOP_DIRS);
            zone_knight[k as usize] |= leaper_attacks(s, &KNIGHT_DELTAS);
        }
    }
    // Keep the table layout consistent with the compiled attack path: if the
    // build enables BMI2, pext tables are always used.
    let use_pext = cfg!(target_feature = "bmi2") || bmi2_available();
    let rook = Slider::build(&ROOK_DIRS, 0x50_57_4E_53_54_4F_52_4D, use_pext);
    let bishop = Slider::build(&BISHOP_DIRS, 0x9E_37_79_B9_7F_4A_7C_15, use_pext);
    AttackTables {
        knight,
        king,
        pawn,
        between,
        zone_rook,
        zone_bishop,
        zone_knight,
        rook_empty,
        bishop_empty,
        rook,
        bishop,
    }
});

/// Direct access to the initialized tables, for hot loops that would
/// otherwise pay a `LazyLock` check per lookup.
#[inline]
pub(crate) fn tables() -> &'static AttackTables {
    &TABLES
}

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
    fn empty_rays_match_slider_attacks() {
        for sq in 0..64u8 {
            assert_eq!(TABLES.rook_empty[sq as usize], rook_attacks(sq, 0));
            assert_eq!(TABLES.bishop_empty[sq as usize], bishop_attacks(sq, 0));
        }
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

    #[test]
    fn pext_and_magic_tables_agree() {
        // Both indexing schemes must produce identical attacks; compare them
        // over deterministic random occupancies for every square. The magic
        // side is indexed by hand so the test is independent of which path
        // the build dispatches to.
        let mut rng = Rng::new(0xDEAD_BEEF_CAFE_F00D);
        let rook_pext = Slider::build(&ROOK_DIRS, 1, true);
        let rook_magic = Slider::build(&ROOK_DIRS, 1, false);
        let bishop_pext = Slider::build(&BISHOP_DIRS, 2, true);
        let bishop_magic = Slider::build(&BISHOP_DIRS, 2, false);
        for sq in 0..64u8 {
            for _ in 0..64 {
                let occ = rng.next_u64() & rng.next_u64();
                let rook_expected = sliding_attacks(sq, occ, &ROOK_DIRS);
                let bishop_expected = sliding_attacks(sq, occ, &BISHOP_DIRS);
                assert_eq!(rook_pext.attacks(sq, occ), rook_expected);
                assert_eq!(bishop_pext.attacks(sq, occ), bishop_expected);

                let e = &rook_magic.entries[sq as usize];
                let index =
                    ((occ & e.mask).wrapping_mul(rook_magic.magics[sq as usize]) >> rook_magic.shifts[sq as usize]) as usize;
                assert_eq!(rook_magic.table[e.offset as usize + index], rook_expected);
                let e = &bishop_magic.entries[sq as usize];
                let index = ((occ & e.mask).wrapping_mul(bishop_magic.magics[sq as usize])
                    >> bishop_magic.shifts[sq as usize]) as usize;
                assert_eq!(bishop_magic.table[e.offset as usize + index], bishop_expected);
            }
        }
    }
}
