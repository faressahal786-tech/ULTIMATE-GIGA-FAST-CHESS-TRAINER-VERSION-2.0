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
    /// Search generation the entry was written in (aging).
    pub gen: u8,
}

/// Fixed-size transposition table, indexed by the low bits of the zobrist key.
pub struct TranspositionTable {
    entries: Vec<TtEntry>,
    mask: usize,
    generation: u8,
}

impl TranspositionTable {
    pub fn new(hash_mb: usize) -> TranspositionTable {
        let bytes = hash_mb.max(1) * 1024 * 1024;
        let target = bytes / std::mem::size_of::<TtEntry>();
        let count = 1usize << target.ilog2();
        TranspositionTable {
            entries: vec![TtEntry::default(); count],
            mask: count - 1,
            generation: 0,
        }
    }

    pub fn clear(&mut self) {
        self.entries.fill(TtEntry::default());
        self.generation = 0;
    }

    /// Starts a new search: entries from older searches become stale and are
    /// replaced first, so a fresh search is not polluted by old ones.
    pub fn new_search(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            // Generation wrapped: relabel everything as stale rather than
            // letting 255-search-old entries look fresh again.
            for e in &mut self.entries {
                e.gen = 0;
            }
            self.generation = 1;
        }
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

    /// Prefetches the cache line holding `key`'s entry. Called right after a
    /// move is made so the child node's probe finds the entry in cache.
    #[inline]
    pub fn prefetch(&self, key: u64) {
        let _ = key;
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let idx = (key as usize) & self.mask;
            // SAFETY: idx is a valid index into the table; prefetch of a
            // mapped address is a no-op hint that cannot fault.
            unsafe {
                _mm_prefetch(self.entries.as_ptr().add(idx) as *const i8, _MM_HINT_T0);
            }
        }
    }

    #[inline]
    pub fn store(&mut self, key: u64, mv: Move, score: i32, depth: u8, bound: u8) {
        let e = &mut self.entries[(key as usize) & self.mask];
        // Replacement policy: empty slot, stale generation, same position at
        // comparable depth, or at least as deep as what is already there.
        // A deep entry for the same position is not thrown away by a shallow
        // re-search.
        if e.bound == 0
            || e.gen != self.generation
            || (e.key == key && depth as i32 + 2 >= e.depth as i32)
            || depth as i32 >= e.depth as i32
        {
            *e = TtEntry {
                key,
                mv: mv.raw(),
                score: score.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                depth,
                bound,
                gen: self.generation,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_stays_compact() {
        // The table is sized by this; adding a generation field must not
        // grow the entry (16 bytes keeps the 1 << n entry count exact).
        assert!(std::mem::size_of::<TtEntry>() <= 16);
    }

    #[test]
    fn mate_scores_roundtrip() {
        for ply in 0..40 {
            for score in [MATE_SCORE - 3, -MATE_SCORE + 5, 123, -456] {
                assert_eq!(score_from_tt(score_to_tt(score, ply), ply), score);
            }
        }
    }

    #[test]
    fn probe_returns_stored_entries() {
        let mut tt = TranspositionTable::new(1);
        tt.new_search();
        tt.store(0x1234_5678_9abc, Move::new(12, 28), 42, 7, BOUND_EXACT);
        let e = tt.probe(0x1234_5678_9abc).expect("entry");
        assert_eq!(e.score, 42);
        assert_eq!(e.depth, 7);
        assert_eq!(e.bound, BOUND_EXACT);
        assert!(tt.probe(0x1234_5678_9abd).is_none());
    }

    #[test]
    fn stale_generation_is_replaced_even_if_deeper() {
        let mut tt = TranspositionTable::new(1);
        tt.new_search();
        let key = 0xdead_beefu64;
        tt.store(key, Move::new(0, 1), 10, 20, BOUND_EXACT);
        tt.new_search();
        tt.store(key, Move::new(2, 3), 20, 3, BOUND_LOWER);
        let e = tt.probe(key).expect("entry");
        assert_eq!(e.depth, 3);
        assert_eq!(e.score, 20);
    }

    #[test]
    fn same_generation_keeps_deeper_entry() {
        let mut tt = TranspositionTable::new(1);
        tt.new_search();
        let key = 0xfeed_faceu64;
        tt.store(key, Move::new(0, 1), 10, 20, BOUND_EXACT);
        tt.store(key, Move::new(2, 3), 20, 3, BOUND_LOWER);
        let e = tt.probe(key).expect("entry");
        assert_eq!(e.depth, 20);
        assert_eq!(e.score, 10);
    }
}
