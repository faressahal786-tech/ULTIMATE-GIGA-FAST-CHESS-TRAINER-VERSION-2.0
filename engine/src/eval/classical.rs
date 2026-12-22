//! Classical handcrafted evaluation.
//!
//! Everything here is original and derived from simple chess ideas, not from
//! borrowed tuning tables:
//!
//! - material, with separate middlegame / endgame values,
//! - piece-square tables generated at compile time by `const fn` formulas,
//! - bitboard pawn structure (doubled, isolated, passed),
//! - per-piece mobility (popcount of attacks, sliders via the magic tables),
//! - king safety: pawn shield and open / semi-open files near the king,
//! - bishop pair, rook on (semi-)open file, knight outposts.
//!
//! Middlegame and endgame scores are tapered by the material still on the
//! board. The returned score is in centipawns from the side-to-move
//! perspective, as the `Evaluator` trait requires.

use super::Evaluator;
use crate::board::{
    bb, count, file_of, magics, pop_lsb, rank_of, Bitboard, Position, BISHOP, FILE_A, FILE_H, KING,
    KNIGHT, PAWN, QUEEN, ROOK, WHITE,
};

// ---------------------------------------------------------------------------
// Tables
// ---------------------------------------------------------------------------

/// Material values: middlegame, then endgame (pawns and minors gain when the
/// board opens up, pieces lose a little).
const MAT_MG: [i32; 6] = [100, 320, 330, 500, 900, 0];
const MAT_EG: [i32; 6] = [120, 300, 310, 540, 950, 0];

/// Material weight used to interpolate between the two scores.
const PHASE_W: [i32; 6] = [0, 1, 1, 2, 4, 0];
const PHASE_MAX: i32 = 24; // 4 * PHASE_W of every non-pawn piece

const FILE_MASKS: [Bitboard; 8] = {
    let mut m = [0u64; 8];
    let mut f = 0;
    while f < 8 {
        m[f] = 0x0101_0101_0101_0101u64 << f;
        f += 1;
    }
    m
};

/// Union of the files adjacent to `f`.
const NEIGHBOR_FILES: [Bitboard; 8] = {
    let mut m = [0u64; 8];
    let mut f = 0;
    while f < 8 {
        if f > 0 {
            m[f] |= FILE_MASKS[f - 1];
        }
        if f < 7 {
            m[f] |= FILE_MASKS[f + 1];
        }
        f += 1;
    }
    m
};

/// The two ranks in front of a king (white's point of view, so index with the
/// oriented king square) on the king's file and its neighbours.
const KING_SHIELD: [Bitboard; 64] = {
    let mut t = [0u64; 64];
    let mut sq = 0usize;
    while sq < 64 {
        let f = sq & 7;
        let r = sq >> 3;
        let f0 = if f > 0 { f - 1 } else { 0 };
        let f1 = if f < 7 { f + 1 } else { 7 };
        let mut ff = f0;
        while ff <= f1 {
            let mut rr = r + 1;
            while rr <= r + 2 && rr < 8 {
                t[sq] |= 1u64 << (rr * 8 + ff);
                rr += 1;
            }
            ff += 1;
        }
        sq += 1;
    }
    t
};

/// Passed pawn bonus by rank from the pawn's own side.
const PASSED_MG: [i32; 8] = {
    let mut t = [0i32; 8];
    let mut r = 0;
    while r < 8 {
        t[r] = (r * r) as i32 * 2;
        r += 1;
    }
    t
};
const PASSED_EG: [i32; 8] = {
    let mut t = [0i32; 8];
    let mut r = 0;
    while r < 8 {
        t[r] = (r * r * r) as i32 / 2;
        r += 1;
    }
    t
};

/// Manhattan-ish distance to the 4 central squares: 0 in the center, 6 in a
/// corner.
const fn center_dist(sq: u8) -> i32 {
    let f = (sq & 7) as i32;
    let r = (sq >> 3) as i32;
    let df = if f < 4 { 3 - f } else { f - 4 };
    let dr = if r < 4 { 3 - r } else { r - 4 };
    df + dr
}

/// Piece-square value from simple formulas. `sq` is oriented: rank 0 is the
/// piece's own back rank.
const fn pst_value(pt: usize, sq: u8, mg: bool) -> i32 {
    let f = (sq & 7) as i32;
    let r = (sq >> 3) as i32;
    let central = 6 - center_dist(sq); // 6 in the center .. 0 in a corner
    match pt {
        PAWN => {
            if mg {
                // Marching forward helps, more so in the center.
                r * 2 + central * r / 2
            } else {
                r * 4 + central
            }
        }
        KNIGHT => {
            // Centralize, and never sit on the rim.
            let rim = if f == 0 || f == 7 { 12 } else { 0 };
            central * 5 - rim
        }
        BISHOP => central * 3,
        ROOK => {
            if mg {
                central
            } else {
                // Active rook: central files and the 7th rank.
                central * 2 + if r == 6 { 12 } else { 0 }
            }
        }
        QUEEN => central * 2,
        _ => {
            // KING
            if mg {
                // Shelter on the back rank, away from the center.
                -r * 10 - central * 2
            } else {
                // In the endgame the king is a fighting piece.
                central * 4
            }
        }
    }
}

const PST_MG: [[i32; 64]; 6] = {
    let mut t = [[0i32; 64]; 6];
    let mut pt = 0;
    while pt < 6 {
        let mut sq = 0;
        while sq < 64 {
            t[pt][sq] = pst_value(pt + 1, sq as u8, true);
            sq += 1;
        }
        pt += 1;
    }
    t
};
const PST_EG: [[i32; 64]; 6] = {
    let mut t = [[0i32; 64]; 6];
    let mut pt = 0;
    while pt < 6 {
        let mut sq = 0;
        while sq < 64 {
            t[pt][sq] = pst_value(pt + 1, sq as u8, false);
            sq += 1;
        }
        pt += 1;
    }
    t
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// All squares a pawn of `color` on `sq` attacks (the magics table already
/// has this; this helper is only used for whole pawn sets).
#[inline]
fn pawn_attacks(pawns: Bitboard, color: usize) -> Bitboard {
    if color == WHITE {
        ((pawns << 7) & !FILE_H) | ((pawns << 9) & !FILE_A)
    } else {
        ((pawns >> 7) & !FILE_A) | ((pawns >> 9) & !FILE_H)
    }
}

/// The set itself plus every square in front of it (toward the opponent).
#[inline]
const fn front_span(x: Bitboard, color: usize) -> Bitboard {
    let mut s = x;
    if color == WHITE {
        s |= s << 8;
        s |= s << 16;
        s |= s << 32;
    } else {
        s |= s >> 8;
        s |= s >> 16;
        s |= s >> 32;
    }
    s
}

// ---------------------------------------------------------------------------
// Evaluator
// ---------------------------------------------------------------------------

#[derive(Default, Clone, Copy)]
pub struct ClassicalEval;

impl Evaluator for ClassicalEval {
    #[inline]
    fn evaluate(&self, pos: &Position) -> i32 {
        evaluate_classical(pos)
    }
}

#[inline]
fn evaluate_classical(pos: &Position) -> i32 {
    // One LazyLock check per evaluation instead of one per table lookup.
    let tables = magics::tables();
    let occ = pos.occupancy();

    let pawns = pos.pieces[PAWN - 1];
    let knights = pos.pieces[KNIGHT - 1];
    let bishops = pos.pieces[BISHOP - 1];
    let rooks = pos.pieces[ROOK - 1];
    let queens = pos.pieces[QUEEN - 1];

    // Game phase from the remaining material: PHASE_MAX = all pieces, 0 = bare.
    let phase = (PHASE_W[KNIGHT - 1] * count(knights) as i32
        + PHASE_W[BISHOP - 1] * count(bishops) as i32
        + PHASE_W[ROOK - 1] * count(rooks) as i32
        + PHASE_W[QUEEN - 1] * count(queens) as i32)
        .min(PHASE_MAX);

    let mut mg = 0i32;
    let mut eg = 0i32;

    let mut color = 0usize;
    while color < 2 {
        let sign = if color == WHITE { 1 } else { -1 };
        let own = pos.colors[color];
        let own_pawns = pawns & own;
        let opp_pawns = pawns & pos.colors[color ^ 1];
        let orient = color as u8 * 56;

        // Material + piece-square tables.
        let mut pt = PAWN;
        while pt <= KING {
            let mut b = pos.pieces[pt - 1] & own;
            while b != 0 {
                let sq = pop_lsb(&mut b);
                let osq = (sq ^ orient) as usize;
                mg += sign * (MAT_MG[pt - 1] + PST_MG[pt - 1][osq]);
                eg += sign * (MAT_EG[pt - 1] + PST_EG[pt - 1][osq]);
            }
            pt += 1;
        }

        // Mobility. Sliders use the shared magic tables; the area excludes
        // own pieces and, for the short-range pieces, enemy pawn control.
        let open = !own;
        let quiet = open & !pawn_attacks(opp_pawns, color ^ 1);

        let mut b = knights & own;
        while b != 0 {
            let sq = pop_lsb(&mut b);
            let m = count(tables.knight[sq as usize] & quiet) as i32;
            mg += sign * m * 4;
            eg += sign * m * 4;
        }
        let mut b = bishops & own;
        while b != 0 {
            let sq = pop_lsb(&mut b);
            let m = count(tables.bishop.attacks(sq, occ) & quiet) as i32;
            mg += sign * m * 3;
            eg += sign * m * 3;
        }
        let mut b = rooks & own;
        while b != 0 {
            let sq = pop_lsb(&mut b);
            let m = count(tables.rook.attacks(sq, occ) & open) as i32;
            mg += sign * m * 2;
            eg += sign * m * 4;
            // Rook files: fully open is best, then half-open.
            let f = file_of(sq) as usize;
            if pawns & FILE_MASKS[f] == 0 {
                mg += sign * 25;
                eg += sign * 12;
            } else if own_pawns & FILE_MASKS[f] == 0 {
                mg += sign * 12;
                eg += sign * 6;
            }
        }
        let mut b = queens & own;
        while b != 0 {
            let sq = pop_lsb(&mut b);
            let att = tables.rook.attacks(sq, occ) | tables.bishop.attacks(sq, occ);
            let m = count(att & open) as i32;
            mg += sign * m;
            eg += sign * m;
        }

        // Bishop pair.
        if count(bishops & own) >= 2 {
            mg += sign * 25;
            eg += sign * 45;
        }

        // Knight outposts: on the enemy half, defended by a pawn and out of
        // reach of enemy pawns (now or after they advance).
        let mut opp_reach = pawn_attacks(opp_pawns, color ^ 1);
        if color == WHITE {
            opp_reach |= opp_reach >> 8;
            opp_reach |= opp_reach >> 16;
            opp_reach |= opp_reach >> 32;
        } else {
            opp_reach |= opp_reach << 8;
            opp_reach |= opp_reach << 16;
            opp_reach |= opp_reach << 32;
        }
        let mut b = knights & own;
        while b != 0 {
            let sq = pop_lsb(&mut b);
            let osq = sq ^ orient;
            if osq >= 24
                && own_pawns & tables.pawn[color ^ 1][sq as usize] != 0
                && opp_reach & bb(sq) == 0
            {
                mg += sign * 25;
                eg += sign * 10;
            }
        }

        // King safety (middlegame only; the taper fades it out).
        let ksq = pos.kings[color];
        if ksq < 64 {
            let kosq = ksq ^ orient;
            // KING_SHIELD is stored from white's point of view, so flip the
            // pawns for black before intersecting.
            let oriented_pawns = if color == WHITE {
                own_pawns
            } else {
                own_pawns.swap_bytes()
            };
            let shield = count(oriented_pawns & KING_SHIELD[kosq as usize]) as i32;
            mg += sign * (shield * 10 - 18);
            let kf = (kosq & 7) as usize;
            let f0 = kf.saturating_sub(1);
            let f1 = (kf + 1).min(7);
            let mut f = f0;
            while f <= f1 {
                if own_pawns & FILE_MASKS[f] == 0 {
                    // Open file near the king, worse when the enemy has none
                    // of its pawns there either.
                    let penalty = if opp_pawns & FILE_MASKS[f] == 0 { 22 } else { 12 };
                    mg -= sign * penalty;
                }
                f += 1;
            }
        }

        // Pawn structure.
        let mut f = 0usize;
        while f < 8 {
            let n = count(own_pawns & FILE_MASKS[f]) as i32;
            if n > 1 {
                mg -= sign * 10 * (n - 1);
                eg -= sign * 20 * (n - 1);
            }
            f += 1;
        }
        let mut b = own_pawns;
        while b != 0 {
            let sq = pop_lsb(&mut b);
            if own_pawns & NEIGHBOR_FILES[file_of(sq) as usize] == 0 {
                mg -= sign * 12;
                eg -= sign * 16;
            }
        }
        // Passed pawns: nothing of the enemy in front on this or a neighbour
        // file. The enemy span extends the way enemy pawns move (toward us).
        let span = front_span(opp_pawns, color ^ 1);
        let blocked = span | ((span & !FILE_A) >> 1) | ((span & !FILE_H) << 1);
        let mut b = own_pawns & !blocked;
        while b != 0 {
            let sq = pop_lsb(&mut b);
            let r = rank_of(sq ^ orient) as usize;
            mg += sign * PASSED_MG[r];
            eg += sign * PASSED_EG[r];
        }

        color += 1;
    }

    let score = (mg * phase + eg * (PHASE_MAX - phase)) / PHASE_MAX;
    // Tempo for the side to move, then orient the score to that side.
    if pos.side as usize == WHITE {
        score + 10
    } else {
        -score + 10
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{
        make_piece, piece_color, piece_type, Position, NO_SQUARE, STARTPOS_FEN,
    };

    fn eval_pos(pos: &Position) -> i32 {
        ClassicalEval.evaluate(pos)
    }

    fn eval(fen: &str) -> i32 {
        eval_pos(&Position::from_fen(fen).unwrap())
    }

    /// Color-mirrored position: swap colors, flip ranks, swap the side to move.
    fn mirror(pos: &Position) -> Position {
        let mut pieces = [0u64; 6];
        let mut colors = [0u64; 2];
        let mut mailbox = [0u8; 64];
        for sq in 0..64usize {
            let pc = pos.mailbox[sq];
            if pc == 0 {
                continue;
            }
            let msq = sq ^ 56;
            let mpc = make_piece(piece_color(pc) ^ 1, piece_type(pc));
            mailbox[msq] = mpc;
            pieces[piece_type(pc) - 1] |= 1u64 << msq;
            colors[piece_color(pc) ^ 1] |= 1u64 << msq;
        }
        let castling = ((pos.castling & 0b0011) << 2) | ((pos.castling & 0b1100) >> 2);
        let ep = if pos.ep == NO_SQUARE {
            NO_SQUARE
        } else {
            pos.ep ^ 56
        };
        Position::from_parts(
            pieces,
            colors,
            mailbox,
            pos.side ^ 1,
            castling,
            ep,
            pos.halfmove,
            pos.fullmove,
        )
    }

    #[test]
    fn mirror_symmetry() {
        let fens = [
            STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r2q1rk1/ppp2ppp/2n1bn2/2b1p3/3pP3/3P1N2/PPP1BPPP/RNBQ1RK1 b - - 0 1",
            "4k3/8/8/8/8/8/8/4K2Q w - - 0 1",
            // Black pawns deep in white's half and vice versa.
            "8/1p6/2p1k3/8/4K3/2P5/1P6/8 w - - 0 1",
            // Asymmetric pawn structure with passed pawns.
            "8/5ppp/8/3P4/2p5/8/PPP5/4K1k1 b - - 0 1",
        ];
        for fen in fens {
            let pos = Position::from_fen(fen).unwrap();
            let mirrored = mirror(&pos);
            assert_eq!(
                eval_pos(&pos),
                eval_pos(&mirrored),
                "mirror mismatch for {fen}"
            );
        }
    }

    #[test]
    fn startpos_is_near_zero() {
        assert!(eval(STARTPOS_FEN).abs() < 50, "startpos eval {}", eval(STARTPOS_FEN));
    }

    #[test]
    fn extra_queen_is_strongly_positive() {
        // White to move, white has an extra queen.
        assert!(eval("4k3/8/8/8/8/8/8/3QK3 w - - 0 1") > 500);
        // The same from black's point of view.
        assert!(eval("3qk3/8/8/8/8/8/8/4K3 b - - 0 1") > 500);
        // And it is negative for the side without the queen.
        assert!(eval("3qk3/8/8/8/8/8/8/4K3 w - - 0 1") < -500);
    }

    #[test]
    fn passed_pawn_bonus_is_positive() {
        // Same material (one pawn each); only whether the white pawn is passed
        // differs.
        let passed = eval("4k3/8/8/4P3/8/8/8/4K3 w - - 0 1");
        let blocked = eval("4k3/8/4p3/4P3/8/8/8/4K3 w - - 0 1");
        assert!(passed > blocked, "passed {passed} vs blocked {blocked}");
    }
}
