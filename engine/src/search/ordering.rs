//! Move ordering state: killer moves, history heuristic, capture ordering.

use super::tt::MAX_PLY;
use crate::board::{Move, Position};

/// Scores used to order moves (higher searched first).
pub const SCORE_TT: i32 = 1_000_000;
pub const SCORE_CAPTURE: i32 = 100_000;
pub const SCORE_KILLER: i32 = 90_000;
pub const SCORE_HISTORY_MAX: i32 = 80_000;

pub struct MoveOrderer {
    pub killers: [[Move; 2]; MAX_PLY],
    pub history: [[[i32; 64]; 64]; 2],
}

impl MoveOrderer {
    pub fn new() -> MoveOrderer {
        MoveOrderer {
            killers: [[Move::NONE; 2]; MAX_PLY],
            history: [[[0; 64]; 64]; 2],
        }
    }

    pub fn clear(&mut self) {
        self.killers = [[Move::NONE; 2]; MAX_PLY];
        self.history = [[[0; 64]; 64]; 2];
    }

    /// Halves history scores so stale entries cannot dominate forever.
    pub fn age(&mut self) {
        for c in 0..2 {
            for f in 0..64 {
                for t in 0..64 {
                    self.history[c][f][t] /= 2;
                }
            }
        }
    }

    /// Ordering score for `mv` at the given ply.
    pub fn score(&self, pos: &Position, mv: Move, tt_move: Move, ply: usize) -> i32 {
        if mv == tt_move {
            return SCORE_TT;
        }
        if pos.is_capture(mv) {
            // MVV-LVA: most valuable victim, least valuable attacker.
            let victim = pos.piece_at(mv.to());
            let attacker = pos.piece_at(mv.from());
            let victim_val = if victim != 0 { crate::board::piece_type(victim) as i32 } else { 1 };
            let attacker_val = crate::board::piece_type(attacker) as i32;
            return SCORE_CAPTURE + victim_val * 32 - attacker_val;
        }
        if self.killers[ply][0] == mv {
            return SCORE_KILLER + 1;
        }
        if self.killers[ply][1] == mv {
            return SCORE_KILLER;
        }
        let side = pos.side as usize;
        SCORE_HISTORY_MAX.min(self.history[side][mv.from() as usize][mv.to() as usize])
    }

    /// Records a quiet move that caused a beta cutoff.
    pub fn on_cutoff(&mut self, pos: &Position, mv: Move, ply: usize, depth: i32) {
        if pos.is_capture(mv) {
            return;
        }
        if self.killers[ply][0] != mv {
            self.killers[ply][1] = self.killers[ply][0];
            self.killers[ply][0] = mv;
        }
        let side = pos.side as usize;
        let h = &mut self.history[side][mv.from() as usize][mv.to() as usize];
        *h += depth * depth;
        // Keep values bounded so `age` stays meaningful.
        if *h > 1_000_000 {
            *h /= 2;
        }
    }
}

impl Default for MoveOrderer {
    fn default() -> Self {
        Self::new()
    }
}
