//! Transposition table and shared search constants.

use crate::board::Move;

pub const MATE_SCORE: i32 = 32_000;
pub const MATE_THRESHOLD: i32 = MATE_SCORE - 256;
pub const MAX_PLY: usize = 128;

pub const BOUND_EXACT: u8 = 1;
pub const BOUND_LOWER: u8 = 2;
pub const BOUND_UPPER: u8 = 3;

#[derive(Clone, Copy, Default)]
pub struct TtEntry {
    pub key: u64,
    pub mv: u16,
    pub score: i16,
    pub depth: u8,
    pub bound: u8,
}

/// Fixed-size transposition table, indexed by the low bits of the zobrist key.
pub struct TranspositionTable {
    entries: Vec<TtEntry>,
    mask: usize,
}

impl TranspositionTable {
    pub fn new(hash_mb: usize) -> TranspositionTable {
        let bytes = hash_mb.max(1) * 1024 * 1024;
        let target = bytes / std::mem::size_of::<TtEntry>();
        let count = 1usize << target.ilog2();
        TranspositionTable {
            entries: vec![TtEntry::default(); count],
            mask: count - 1,
        }
    }

    pub fn clear(&mut self) {
        self.entries.fill(TtEntry::default());
    }

    pub fn capacity_entries(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn probe(&self, key: u64) -> Option<TtEntry> {
        let e = &self.entries[(key as usize) & self.mask];
        if e.key == key && e.bound != 0 {
            Some(*e)
        } else {
            None
        }
    }

    #[inline]
    pub fn store(&mut self, key: u64, mv: Move, score: i32, depth: u8, bound: u8) {
        let e = &mut self.entries[(key as usize) & self.mask];
        if e.key == key || e.bound == 0 || depth as i32 >= e.depth as i32 {
            *e = TtEntry {
                key,
                mv: mv.raw(),
                score: score.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                depth,
                bound,
            };
        }
    }

    /// Permille of entries in use (for UCI info).
    pub fn hashfull(&self) -> u32 {
        let sample = self.entries.len().min(1000);
        let used = self.entries[..sample].iter().filter(|e| e.bound != 0).count();
        (used as u32 * 1000) / sample.max(1) as u32
    }
}

impl Default for TranspositionTable {
    fn default() -> Self {
        Self::new(64)
    }
}

/// Converts a search score to the value stored in the TT (mate scores are
/// relative to the current ply).
#[inline]
pub fn score_to_tt(score: i32, ply: i32) -> i32 {
    if score > MATE_THRESHOLD {
        score + ply
    } else if score < -MATE_THRESHOLD {
        score - ply
    } else {
        score
    }
}

#[inline]
pub fn score_from_tt(score: i32, ply: i32) -> i32 {
    if score > MATE_THRESHOLD {
        score - ply
    } else if score < -MATE_THRESHOLD {
        score + ply
    } else {
        score
    }
}
