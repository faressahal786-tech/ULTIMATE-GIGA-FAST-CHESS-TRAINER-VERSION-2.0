//! Move ordering state: killer moves, history heuristic, counter moves and
//! static exchange evaluation (SEE) for capture ordering/pruning.

use super::tt::MAX_PLY;
use crate::board::{lsb, Bitboard, Move, Position, KING, PAWN};

/// Scores used to order moves (higher searched first).
pub const SCORE_TT: i32 = 1_000_000;
pub const SCORE_CAPTURE: i32 = 100_000;
pub const SCORE_KILLER: i32 = 90_000;
pub const SCORE_COUNTER: i32 = 85_000;
pub const SCORE_HISTORY_MAX: i32 = 80_000;

/// Rough material values used by SEE (indexed by piece type; king is huge so
/// it is never picked as a cheap attacker by accident).
pub const SEE_VALUE: [i32; 7] = [0, 100, 320, 330, 500, 900, 20_000];

pub struct MoveOrderer {
    pub killers: [[Move; 2]; MAX_PLY],
    pub history: [[[i32; 64]; 64]; 2],
    /// Counter moves: reply that most often refuted the opponent's last move,
    /// indexed by that move's (from, to).
    pub counter: [[Move; 64]; 64],
}

impl MoveOrderer {
    pub fn new() -> MoveOrderer {
        MoveOrderer {
            killers: [[Move::NONE; 2]; MAX_PLY],
            history: [[[0; 64]; 64]; 2],
            counter: [[Move::NONE; 64]; 64],
        }
    }

    pub fn clear(&mut self) {
        self.killers = [[Move::NONE; 2]; MAX_PLY];
        self.history = [[[0; 64]; 64]; 2];
        self.counter = [[Move::NONE; 64]; 64];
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

    /// Ordering score for `mv` at the given ply. `prev` is the move that led
    /// to this position (for the counter-move heuristic).
    #[inline]
    pub fn score(&self, pos: &Position, mv: Move, tt_move: Move, ply: usize, prev: Move) -> i32 {
        if mv == tt_move {
            return SCORE_TT;
        }
        if pos.is_capture(mv) || mv.promo() != 0 {
            // MVV-LVA: most valuable victim, least valuable attacker, plus
            // the value of a promotion.
            let victim = pos.piece_at(mv.to());
            let attacker = pos.piece_at(mv.from());
            let victim_val = if victim != 0 {
                SEE_VALUE[crate::board::piece_type(victim)]
            } else if pos.is_capture(mv) {
                SEE_VALUE[PAWN]
            } else {
                0
            };
            let attacker_val = SEE_VALUE[crate::board::piece_type(attacker)];
            let promo = if mv.promo() != 0 {
                SEE_VALUE[mv.promo() as usize]
            } else {
                0
            };
            return SCORE_CAPTURE + victim_val * 16 - attacker_val + promo;
        }
        if self.killers[ply][0] == mv {
            return SCORE_KILLER + 1;
        }
        if self.killers[ply][1] == mv {
            return SCORE_KILLER;
        }
        if !prev.is_none() && self.counter[prev.from() as usize][prev.to() as usize] == mv {
            return SCORE_COUNTER;
        }
        let side = pos.side as usize;
        SCORE_HISTORY_MAX
            .min(self.history[side][mv.from() as usize][mv.to() as usize])
            .max(-800_000)
    }

    /// Records a quiet move that caused a beta cutoff.
    pub fn on_cutoff(&mut self, pos: &Position, mv: Move, ply: usize, depth: i32, prev: Move) {
        if pos.is_capture(mv) || mv.promo() != 0 {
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
        if !prev.is_none() {
            self.counter[prev.from() as usize][prev.to() as usize] = mv;
        }
    }

    /// Penalizes a quiet move that failed to raise alpha (history malus).
    pub fn on_fail_low(&mut self, pos: &Position, mv: Move, depth: i32) {
        if pos.is_capture(mv) || mv.promo() != 0 {
            return;
        }
        let side = pos.side as usize;
        let h = &mut self.history[side][mv.from() as usize][mv.to() as usize];
        *h -= depth * depth;
        if *h < -1_000_000 {
            *h /= 2;
        }
    }
}

impl Default for MoveOrderer {
    fn default() -> Self {
        Self::new()
    }
}

/// Static exchange evaluation: the material gain (in centipawns, from the
/// side to move) of playing `mv` and then the best sequence of captures on
/// the destination square. Negative means the capture loses material.
pub fn see(pos: &Position, mv: Move) -> i32 {
    const MAX_D: usize = 32;
    let mut gain = [0i32; MAX_D];
    let to = mv.to();
    let from = mv.from();
    let us = pos.side as usize;

    let mut occ = pos.occupancy();
    let mut victim_val = 0;
    if pos.piece_at(to) != 0 {
        victim_val = SEE_VALUE[crate::board::piece_type(pos.piece_at(to))];
    } else if pos.is_capture(mv) {
        // En passant: the victim pawn does not stand on `to`.
        victim_val = SEE_VALUE[PAWN];
        let cap_sq = if us == crate::board::WHITE { to - 8 } else { to + 8 };
        occ &= !(1u64 << cap_sq);
    }
    gain[0] = victim_val;
    if mv.promo() != 0 {
        gain[0] += SEE_VALUE[mv.promo() as usize] - SEE_VALUE[PAWN];
    }

    // Value of the piece now standing on `to` (the next victim).
    let mut on_to = if mv.promo() != 0 {
        SEE_VALUE[mv.promo() as usize]
    } else {
        SEE_VALUE[crate::board::piece_type(pos.piece_at(from))]
    };

    occ &= !(1u64 << from);
    let mut attackers = pos.attackers_to(to, occ) & occ;
    let mut side = us ^ 1;
    let mut d = 0usize;

    loop {
        let side_attackers = attackers & pos.colors[side];
        if side_attackers == 0 {
            break;
        }
        let (sq, pt) = least_valuable_attacker(pos, side_attackers);
        let king = pt == KING;
        if king && attackers & pos.colors[side ^ 1] != 0 {
            // A king may not capture a defended piece: the side declines.
            break;
        }
        if d + 2 >= MAX_D {
            break;
        }
        d += 1;
        gain[d] = on_to - gain[d - 1];
        on_to = SEE_VALUE[pt];
        if king {
            // No piece may recapture a king; the exchange ends here.
            break;
        }
        occ &= !(1u64 << sq);
        attackers = pos.attackers_to(to, occ) & occ;
        side ^= 1;
    }

    while d > 0 {
        gain[d - 1] = -(-gain[d - 1]).max(gain[d]);
        d -= 1;
    }
    gain[0]
}

/// Least valuable piece of `side` inside `attackers`, as (square, piece type).
#[inline]
fn least_valuable_attacker(pos: &Position, attackers: Bitboard) -> (u8, usize) {
    for pt in PAWN..=KING {
        let b = attackers & pos.pieces[pt - 1];
        if b != 0 {
            return (lsb(b), pt);
        }
    }
    // `attackers` only contains occupied squares, so this is unreachable.
    (lsb(attackers), PAWN)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{Move, Position};

    fn fen(f: &str) -> Position {
        Position::from_fen(f).expect("valid fen")
    }

    #[test]
    fn see_free_capture_is_full_value() {
        // Rook can take an undefended queen on d5.
        let pos = fen("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1");
        let mv = Move::new(3, 35); // d1d5
        assert_eq!(see(&pos, mv), 900);
    }

    #[test]
    fn see_defended_capture_is_losing() {
        // Queen takes a pawn on d5 defended by a pawn on e6.
        let pos = fen("4k3/8/4p3/3p4/8/8/8/3QK3 w - - 0 1");
        let mv = Move::new(3, 35); // d1d5
        assert_eq!(see(&pos, mv), 100 - 900);
    }

    #[test]
    fn see_counts_recapture_by_king() {
        // cxd5 wins the queen, the black king recaptures the pawn.
        let pos = fen("8/8/3k4/3q4/2P5/8/8/4K3 w - - 0 1");
        let mv = Move::new(26, 35); // c4d5
        assert_eq!(see(&pos, mv), 900 - 100);
    }

    #[test]
    fn see_king_cannot_recapture_defended_pawn() {
        // cxd5 wins the queen; the d6 king would recapture but the pawn is
        // defended by e4, so the recapture is not counted.
        let pos = fen("8/8/3k4/3q4/2P1P3/8/8/4K3 w - - 0 1");
        let mv = Move::new(26, 35); // c4d5
        assert_eq!(see(&pos, mv), 900);
    }

    #[test]
    fn see_en_passant() {
        // exd6 e.p. wins a pawn for free.
        let pos = fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1");
        let mv = Move::new(36, 43); // e5d6
        assert_eq!(see(&pos, mv), 100);
    }

    #[test]
    fn see_promotion_capture() {
        // gxh8=Q wins a rook and promotes; the queen on h8 is not attacked.
        let pos = fen("4k2r/6P1/8/8/8/8/8/4K3 w - - 0 1");
        let mv = Move::with_promo(54, 63, 5); // g7h8=Q
        assert_eq!(see(&pos, mv), 500 + 900 - 100);
    }

    #[test]
    fn see_quiet_promotion() {
        // g8=Q with no capture: purely the promotion gain.
        let pos = fen("4k3/6P1/8/8/8/8/8/4K3 w - - 0 1");
        let mv = Move::with_promo(54, 62, 5); // g7g8=Q
        assert_eq!(see(&pos, mv), 900 - 100);
    }
}
