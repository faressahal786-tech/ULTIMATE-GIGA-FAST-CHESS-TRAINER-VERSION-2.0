//! Bootstrap handcrafted evaluation: material + simple center-based piece
//! square tables. This exists so the engine can play before the NNUE is
//! trained; the trained network replaces it.

use super::Evaluator;
use crate::board::{
    bitboard::pop_lsb, piece_color, piece_type, Position, BISHOP, KING, KNIGHT, PAWN, QUEEN, ROOK,
    WHITE,
};
use std::sync::LazyLock;

const MATERIAL: [i32; 6] = [100, 320, 330, 500, 900, 0];

static PST: LazyLock<[[i32; 64]; 6]> = LazyLock::new(|| {
    let mut t = [[0i32; 64]; 6];
    for sq in 0..64usize {
        let file = (sq & 7) as i32;
        let rank = (sq >> 3) as i32;
        // Manhattan distance to the center, 0 (center) .. 6 (corner).
        let dist = (2 * file - 7).abs() + (2 * rank - 7).abs();
        let centrality = 6 - dist; // 0..6
        let _ = dist;
        t[PAWN - 1][sq] = centrality * 2;
        t[KNIGHT - 1][sq] = centrality * 6;
        t[BISHOP - 1][sq] = centrality * 3;
        t[ROOK - 1][sq] = centrality;
        t[QUEEN - 1][sq] = centrality * 2;
        t[KING - 1][sq] = -centrality * 4;
    }
    t
});

#[derive(Default, Clone, Copy)]
pub struct ClassicalEval;

impl Evaluator for ClassicalEval {
    fn evaluate(&self, pos: &Position) -> i32 {
        let mut score = 0;
        for color in 0..2 {
            let sign = if color == 0 { 1 } else { -1 };
            let mut bb = pos.colors[color];
            while bb != 0 {
                let sq = pop_lsb(&mut bb);
                let pc = pos.mailbox[sq as usize];
                debug_assert_eq!(piece_color(pc), color);
                let pt = piece_type(pc);
                let psq = if color == WHITE { sq } else { sq ^ 56 };
                score += sign * (MATERIAL[pt - 1] + PST[pt - 1][psq as usize]);
            }
        }
        // Small tempo bonus for the side to move.
        score + 10
    }
}
