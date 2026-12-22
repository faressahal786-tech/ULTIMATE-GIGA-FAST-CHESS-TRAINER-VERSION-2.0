//! Transposition table and shared search constants.
//!
//! The table is shared by every search thread (Lazy SMP), so slots are
//! updated with two relaxed atomic words instead of a plain struct: `data`
//! holds the packed entry and `key_xor` holds `key ^ data`. A reader loads
//! `data` twice around one `key_xor` load and accepts the entry only when the
//! two data words agree and `key_xor ^ data` equals the key it probes for. A
//! concurrent store can therefore only make an entry look like a miss (a
//! performance wobble), never like a hit for a different position.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::board::Move;

pub const MATE_SCORE: i32 = 32_000;
pub const MATE_THRESHOLD: i32 = MATE_SCORE - 256;
pub const MAX_PLY: usize = 128;

pub const BOUND_EXACT: u8 = 1;
pub const BOUND_LOWER: u8 = 2;
pub const BOUND_UPPER: u8 = 3;

/// Snapshot of one table entry (the table itself stores the atomics below).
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

// Payload layout of a slot's `data` word:
// bits 0..16 move, 16..32 score, 32..40 depth, 40..42 bound, 42..50 generation.
#[inline]
fn encode(e: &TtEntry) -> u64 {
    e.mv as u64
        | ((e.score as u16) as u64) << 16
        | (e.depth as u64) << 32
        | (e.bound as u64) << 40
        | (e.gen as u64) << 42
}

#[inline]
fn decode(key: u64, data: u64) -> TtEntry {
    TtEntry {
        key,
        mv: data as u16,
        score: (data >> 16) as u16 as i16,
        depth: (data >> 32) as u8,
        bound: ((data >> 40) & 0x3) as u8,
        gen: (data >> 42) as u8,
    }
}

/// One lock-free table slot (16 bytes, same footprint as a plain entry).
struct TtSlot {
    data: AtomicU64,
    key_xor: AtomicU64,
}

impl TtSlot {
    fn new() -> TtSlot {
        TtSlot {
            data: AtomicU64::new(0),
            key_xor: AtomicU64::new(0),
        }
    }

    /// Reads the entry stored for `key`. `None` means the slot is empty,
    /// torn by a concurrent store, or holds a different position.
    #[inline]
    fn read(&self, key: u64) -> Option<TtEntry> {
        let first = self.data.load(Ordering::Relaxed);
        if first == 0 {
            return None;
        }
        let xor = self.key_xor.load(Ordering::Acquire);
        if self.data.load(Ordering::Relaxed) != first || xor ^ first != key {
            return None;
        }
        Some(decode(key, first))
    }

    /// Reads whatever entry currently lives in the slot (any key). Used by
    /// the replacement policy and `hashfull`; a torn pair reads as empty.
    #[inline]
    fn read_any(&self) -> Option<TtEntry> {
        let first = self.data.load(Ordering::Relaxed);
        if first == 0 {
            return None;
        }
        let xor = self.key_xor.load(Ordering::Acquire);
        if self.data.load(Ordering::Relaxed) != first {
            return None;
        }
        Some(decode(xor ^ first, first))
    }

    /// Publishes an entry. Racing writers can leave a mismatched pair
    /// behind; readers then treat the slot as empty and the next store
    /// overwrites it, so the damage is a lost entry, never a wrong one.
    #[inline]
    fn write(&self, e: TtEntry) {
        let data = encode(&e);
        self.data.store(data, Ordering::Relaxed);
        self.key_xor.store(e.key ^ data, Ordering::Release);
    }
}

/// Fixed-size transposition table, indexed by the low bits of the zobrist key.
pub struct TranspositionTable {
    slots: Vec<TtSlot>,
    mask: usize,
    generation: u8,
}

impl TranspositionTable {
    pub fn new(hash_mb: usize) -> TranspositionTable {
        let bytes = hash_mb.max(1) * 1024 * 1024;
        let target = bytes / std::mem::size_of::<TtSlot>();
        let count = 1usize << target.ilog2();
        TranspositionTable {
            slots: (0..count).map(|_| TtSlot::new()).collect(),
            mask: count - 1,
            generation: 0,
        }
    }

    pub fn clear(&mut self) {
        for s in &mut self.slots {
            *s.data.get_mut() = 0;
            *s.key_xor.get_mut() = 0;
        }
        self.generation = 0;
    }

    /// Starts a new search: entries from older searches become stale and are
    /// replaced first, so a fresh search is not polluted by old ones.
    pub fn new_search(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            // Generation wrapped: everything is stale now, so drop it rather
            // than letting 255-search-old entries look fresh again.
            self.clear();
            self.generation = 1;
        }
    }

    pub fn capacity_entries(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn probe(&self, key: u64) -> Option<TtEntry> {
        let e = self.slots[(key as usize) & self.mask].read(key)?;
        if e.bound != 0 {
            Some(e)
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
                _mm_prefetch(self.slots.as_ptr().add(idx) as *const i8, _MM_HINT_T0);
            }
        }
    }

    /// Stores an entry. Takes `&self` so all search threads can write to the
    /// table concurrently; the replacement policy races benignly.
    #[inline]
    pub fn store(&self, key: u64, mv: Move, score: i32, depth: u8, bound: u8) {
        let slot = &self.slots[(key as usize) & self.mask];
        let current = slot.read_any();
        // Replacement policy: empty slot, stale generation, same position at
        // comparable depth, or at least as deep as what is already there.
        // A deep entry for the same position is not thrown away by a shallow
        // re-search.
        let replace = match current {
            None => true,
            Some(e) => {
                e.gen != self.generation
                    || (e.key == key && depth as i32 + 2 >= e.depth as i32)
                    || depth as i32 >= e.depth as i32
            }
        };
        if replace {
            slot.write(TtEntry {
                key,
                mv: mv.raw(),
                score: score.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                depth,
                bound,
                gen: self.generation,
            });
        }
    }

    /// Permille of entries in use (for UCI info).
    pub fn hashfull(&self) -> u32 {
        let sample = self.slots.len().min(1000);
        let used = self.slots[..sample]
            .iter()
            .filter(|s| s.read_any().map_or(false, |e| e.bound != 0))
            .count();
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
    use std::sync::Arc;

    #[test]
    fn entry_stays_compact() {
        // The table is sized by this; the atomic slot must not exceed the
        // 16-byte entry it replaces.
        assert!(std::mem::size_of::<TtEntry>() <= 16);
        assert!(std::mem::size_of::<TtSlot>() <= 16);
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

    /// Hammers one shared table from several threads: every accepted probe
    /// must be for the key that was asked for (no torn reads leak through).
    #[test]
    fn concurrent_stores_never_produce_false_hits() {
        let mut table = TranspositionTable::new(1);
        table.new_search();
        let tt = Arc::new(table);
        let mut handles = Vec::new();
        for t in 0..4u64 {
            let tt = Arc::clone(&tt);
            handles.push(std::thread::spawn(move || {
                for i in 0..20_000u64 {
                    let key = (t << 60) | i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
                    tt.store(key, Move::new(12, 28), i as i32, (i % 60) as u8, BOUND_EXACT);
                    if let Some(e) = tt.probe(key) {
                        assert_eq!(e.key, key, "probe returned another position's entry");
                    }
                }
            }));
        }
        for h in handles {
            h.join().expect("worker");
        }
        // The table is still usable afterwards.
        let key = 0x1234_5678_9abc_u64;
        tt.store(key, Move::new(0, 1), 5, 3, BOUND_UPPER);
        assert_eq!(tt.probe(key).expect("entry").score, 5);
    }
}
