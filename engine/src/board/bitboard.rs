//! Bitboard primitives. Square indexing: a1 = 0, b1 = 1, ..., h8 = 63
//! (little-endian rank-file mapping).

pub type Bitboard = u64;

pub const EMPTY: Bitboard = 0;
pub const FULL: Bitboard = u64::MAX;

pub const FILE_A: Bitboard = 0x0101_0101_0101_0101;
pub const FILE_H: Bitboard = FILE_A << 7;
pub const RANK_1: Bitboard = 0xFF;
pub const RANK_8: Bitboard = RANK_1 << 56;

#[inline(always)]
pub const fn bb(sq: u8) -> Bitboard {
    1u64 << sq
}

#[inline(always)]
pub const fn file_of(sq: u8) -> u8 {
    sq & 7
}

#[inline(always)]
pub const fn rank_of(sq: u8) -> u8 {
    sq >> 3
}

#[inline(always)]
pub const fn make_square(file: u8, rank: u8) -> u8 {
    (rank << 3) | file
}

#[inline(always)]
pub const fn lsb(x: Bitboard) -> u8 {
    x.trailing_zeros() as u8
}

/// Pops and returns the least significant set bit.
#[inline(always)]
pub fn pop_lsb(x: &mut Bitboard) -> u8 {
    let sq = x.trailing_zeros() as u8;
    *x &= *x - 1;
    sq
}

#[inline(always)]
pub const fn count(x: Bitboard) -> u32 {
    x.count_ones()
}

/// True if `sq` is set in `x`.
#[inline(always)]
pub const fn contains(x: Bitboard, sq: u8) -> bool {
    x & bb(sq) != 0
}

/// Shifts a bitboard one rank toward rank 8.
#[inline(always)]
pub const fn north(x: Bitboard) -> Bitboard {
    x << 8
}

/// Shifts a bitboard one rank toward rank 1.
#[inline(always)]
pub const fn south(x: Bitboard) -> Bitboard {
    x >> 8
}

#[inline(always)]
pub const fn east(x: Bitboard) -> Bitboard {
    (x & !FILE_H) << 1
}

#[inline(always)]
pub const fn west(x: Bitboard) -> Bitboard {
    (x & !FILE_A) >> 1
}
