//! Board representation: bitboards + mailbox, make/unmake with zobrist keys.
//! This module owns the `Position` API; move generation lives in `movegen`.

pub mod bitboard;
pub mod fen;
pub mod magics;
pub mod movegen;

pub use bitboard::*;
pub use movegen::{generate_legal, perft, MoveList};

use crate::rng::Rng;
use std::fmt;
use std::sync::LazyLock;

pub const NO_SQUARE: u8 = 64;

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;

pub const PAWN: usize = 1;
pub const KNIGHT: usize = 2;
pub const BISHOP: usize = 3;
pub const ROOK: usize = 4;
pub const QUEEN: usize = 5;
pub const KING: usize = 6;

pub const CASTLE_WK: u8 = 1;
pub const CASTLE_WQ: u8 = 2;
pub const CASTLE_BK: u8 = 4;
pub const CASTLE_BQ: u8 = 8;

/// Mailbox piece encoding: `(color << 3) | piece_type`, 0 = empty.
#[inline]
pub const fn make_piece(color: usize, pt: usize) -> u8 {
    ((color as u8) << 3) | pt as u8
}

#[inline]
pub const fn piece_type(p: u8) -> usize {
    (p & 7) as usize
}

#[inline]
pub const fn piece_color(p: u8) -> usize {
    (p >> 3) as usize
}

#[inline]
fn zobrist_piece_index(p: u8) -> usize {
    piece_color(p) * 6 + piece_type(p) - 1
}

/// A chess move packed in 16 bits: from (6) | to (6) | promotion piece type (4).
/// Castling / en passant / double push are inferred from the board when making
/// the move, so no flag bits are needed.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Move(u16);

impl Move {
    pub const NONE: Move = Move(0);

    #[inline]
    pub const fn new(from: u8, to: u8) -> Move {
        Move(from as u16 | (to as u16) << 6)
    }

    #[inline]
    pub const fn with_promo(from: u8, to: u8, promo: u8) -> Move {
        Move(from as u16 | (to as u16) << 6 | (promo as u16) << 12)
    }

    #[inline]
    pub const fn from(self) -> u8 {
        (self.0 & 63) as u8
    }

    #[inline]
    pub const fn to(self) -> u8 {
        ((self.0 >> 6) & 63) as u8
    }

    /// 0 when not a promotion, otherwise the promoted piece type (2..=5).
    #[inline]
    pub const fn promo(self) -> u8 {
        (self.0 >> 12) as u8
    }

    #[inline]
    pub const fn raw(self) -> u16 {
        self.0
    }

    #[inline]
    pub const fn from_raw(v: u16) -> Move {
        Move(v)
    }

    #[inline]
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }
}

impl fmt::Debug for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let sq = |s: u8| {
            let file = (b'a' + (s & 7)) as char;
            let rank = (b'1' + (s >> 3)) as char;
            format!("{file}{rank}")
        };
        write!(f, "{}{}", sq(self.from()), sq(self.to()))?;
        match self.promo() {
            2 => write!(f, "n"),
            3 => write!(f, "b"),
            4 => write!(f, "r"),
            5 => write!(f, "q"),
            _ => Ok(()),
        }
    }
}

/// State needed to undo a move.
#[derive(Clone, Copy, Debug)]
pub struct Undo {
    pub captured: u8,
    pub castling: u8,
    pub ep: u8,
    pub halfmove: u16,
    pub key: u64,
}

/// State needed to undo a null move.
#[derive(Clone, Copy, Debug)]
pub struct NullUndo {
    pub ep: u8,
    pub halfmove: u16,
    pub key: u64,
}

/// Full chess position.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Position {
    /// Piece-type occupancies (index 0..6 = pawn..king).
    pub pieces: [Bitboard; 6],
    /// Color occupancies (white, black).
    pub colors: [Bitboard; 2],
    pub mailbox: [u8; 64],
    pub side: u8,
    pub castling: u8,
    pub ep: u8,
    pub halfmove: u16,
    pub fullmove: u16,
    pub key: u64,
    pub kings: [u8; 2],
}

struct Zobrist {
    pieces: [[u64; 64]; 12],
    side: u64,
    castling: [u64; 16],
    ep: [u64; 8],
}

static ZOBRIST: LazyLock<Zobrist> = LazyLock::new(|| {
    let mut rng = Rng::new(0x50_57_4E_53_54_4F_52_4D); // "PWNSTORM"
    let mut z = Zobrist {
        pieces: [[0; 64]; 12],
        side: rng.next_u64(),
        castling: [0; 16],
        ep: [0; 8],
    };
    for p in 0..12 {
        for s in 0..64 {
            z.pieces[p][s] = rng.next_u64();
        }
    }
    for c in 1..16 {
        z.castling[c] = rng.next_u64();
    }
    for f in 0..8 {
        z.ep[f] = rng.next_u64();
    }
    z
});

/// Computes the zobrist key of the position from scratch.
fn compute_key(pos: &Position) -> u64 {
    let mut key = 0u64;
    for sq in 0..64 {
        let p = pos.mailbox[sq];
        if p != 0 {
            key ^= ZOBRIST.pieces[zobrist_piece_index(p)][sq];
        }
    }
    if pos.side as usize == BLACK {
        key ^= ZOBRIST.side;
    }
    key ^= ZOBRIST.castling[pos.castling as usize];
    if pos.ep != NO_SQUARE {
        key ^= ZOBRIST.ep[file_of(pos.ep) as usize];
    }
    key
}

pub const STARTPOS_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

impl Position {
    pub fn empty() -> Position {
        Position {
            pieces: [0; 6],
            colors: [0; 2],
            mailbox: [0; 64],
            side: WHITE as u8,
            castling: 0,
            ep: NO_SQUARE,
            halfmove: 0,
            fullmove: 1,
            key: 0,
            kings: [NO_SQUARE; 2],
        }
    }

    pub fn startpos() -> Position {
        Position::from_fen(STARTPOS_FEN).expect("startpos fen is valid")
    }

    pub fn from_fen(fen: &str) -> Result<Position, String> {
        fen::parse_fen(fen)
    }

    pub fn to_fen(&self) -> String {
        fen::format_fen(self)
    }

    /// Builds a position from raw parts, recomputing the zobrist key and kings.
    pub fn from_parts(
        pieces: [Bitboard; 6],
        colors: [Bitboard; 2],
        mailbox: [u8; 64],
        side: u8,
        castling: u8,
        ep: u8,
        halfmove: u16,
        fullmove: u16,
    ) -> Position {
        let mut pos = Position {
            pieces,
            colors,
            mailbox,
            side,
            castling,
            ep,
            halfmove,
            fullmove,
            key: 0,
            kings: [NO_SQUARE; 2],
        };
        for sq in 0..64 {
            if mailbox[sq] != 0 && piece_type(mailbox[sq]) == KING {
                pos.kings[piece_color(mailbox[sq])] = sq as u8;
            }
        }
        pos.key = compute_key(&pos);
        pos
    }

    #[inline]
    pub fn piece_at(&self, sq: u8) -> u8 {
        self.mailbox[sq as usize]
    }

    #[inline]
    pub fn side_to_move(&self) -> usize {
        self.side as usize
    }

    #[inline]
    pub fn occupancy(&self) -> Bitboard {
        self.colors[0] | self.colors[1]
    }

    #[inline]
    pub fn king_sq(&self, color: usize) -> u8 {
        self.kings[color]
    }

    #[inline]
    pub fn in_check(&self) -> bool {
        self.king_attacked(self.side as usize)
    }

    #[inline]
    pub fn king_attacked(&self, color: usize) -> bool {
        let sq = self.kings[color];
        (self.attackers_to(sq, self.occupancy()) & self.colors[color ^ 1]) != 0
    }

    /// All pieces (of either color) attacking `sq` given occupancy `occ`.
    #[inline]
    pub fn attackers_to(&self, sq: u8, occ: Bitboard) -> Bitboard {
        (magics::pawn_attacks(WHITE, sq) & self.pieces[PAWN - 1] & self.colors[BLACK])
            | (magics::pawn_attacks(BLACK, sq) & self.pieces[PAWN - 1] & self.colors[WHITE])
            | (magics::knight_attacks(sq) & self.pieces[KNIGHT - 1])
            | (magics::king_attacks(sq) & self.pieces[KING - 1])
            | (magics::bishop_attacks(sq, occ) & (self.pieces[BISHOP - 1] | self.pieces[QUEEN - 1]))
            | (magics::rook_attacks(sq, occ) & (self.pieces[ROOK - 1] | self.pieces[QUEEN - 1]))
    }

    #[inline]
    pub fn is_capture(&self, mv: Move) -> bool {
        let pc = self.mailbox[mv.from() as usize];
        self.mailbox[mv.to() as usize] != 0
            || (piece_type(pc) == PAWN && mv.to() == self.ep)
    }

    #[inline]
    fn add_piece(&mut self, sq: usize, pc: u8) {
        let pt = piece_type(pc);
        let c = piece_color(pc);
        debug_assert_eq!(self.mailbox[sq], 0);
        self.mailbox[sq] = pc;
        self.pieces[pt - 1] |= 1u64 << sq;
        self.colors[c] |= 1u64 << sq;
    }

    #[inline]
    fn remove_piece(&mut self, sq: usize, pc: u8) {
        let pt = piece_type(pc);
        let c = piece_color(pc);
        debug_assert_eq!(self.mailbox[sq], pc);
        self.mailbox[sq] = 0;
        self.pieces[pt - 1] &= !(1u64 << sq);
        self.colors[c] &= !(1u64 << sq);
    }

    /// Plays `mv` on the board and returns the state needed to undo it.
    pub fn make_move(&mut self, mv: Move) -> Undo {
        let from = mv.from() as usize;
        let to = mv.to() as usize;
        let us = self.side as usize;
        let them = us ^ 1;
        let pc = self.mailbox[from];
        debug_assert_ne!(pc, 0, "make_move on empty square");
        let pt = piece_type(pc);

        let mut undo = Undo {
            captured: 0,
            castling: self.castling,
            ep: self.ep,
            halfmove: self.halfmove,
            key: self.key,
        };
        let mut key = self.key;

        if self.ep != NO_SQUARE {
            key ^= ZOBRIST.ep[file_of(self.ep) as usize];
        }
        key ^= ZOBRIST.castling[self.castling as usize];

        // Captures (including en passant).
        let cap_sq = if pt == PAWN && to == self.ep as usize {
            if us == WHITE {
                to - 8
            } else {
                to + 8
            }
        } else {
            to
        };
        let cap = self.mailbox[cap_sq];
        if cap != 0 {
            undo.captured = cap;
            self.remove_piece(cap_sq, cap);
            key ^= ZOBRIST.pieces[zobrist_piece_index(cap)][cap_sq];
        }

        // Move the piece (with promotion).
        self.remove_piece(from, pc);
        key ^= ZOBRIST.pieces[zobrist_piece_index(pc)][from];
        let mut new_pc = pc;
        if pt == PAWN && mv.promo() != 0 {
            new_pc = make_piece(us, mv.promo() as usize);
        }
        self.add_piece(to, new_pc);
        key ^= ZOBRIST.pieces[zobrist_piece_index(new_pc)][to];

        // Castling: move the rook as well.
        if pt == KING && (to as isize - from as isize).abs() == 2 {
            let (rf, rt) = match to {
                62 => (63, 61), // e1g1
                58 => (56, 59), // e1c1
                6 => (7, 5),    // e8g8
                2 => (0, 3),    // e8c8
                _ => unreachable!("illegal castling destination"),
            };
            let rook = self.mailbox[rf];
            self.remove_piece(rf, rook);
            self.add_piece(rt, rook);
            key ^= ZOBRIST.pieces[zobrist_piece_index(rook)][rf]
                ^ ZOBRIST.pieces[zobrist_piece_index(rook)][rt];
        }

        // Castling rights.
        let mut cr = self.castling;
        if pt == KING {
            cr &= if us == WHITE {
                !(CASTLE_WK | CASTLE_WQ)
            } else {
                !(CASTLE_BK | CASTLE_BQ)
            };
        }
        if pt == ROOK {
            cr &= !match from {
                0 => CASTLE_WQ,
                7 => CASTLE_WK,
                56 => CASTLE_BQ,
                63 => CASTLE_BK,
                _ => 0,
            };
        }
        if cap != 0 && piece_type(cap) == ROOK {
            cr &= !match cap_sq {
                0 => CASTLE_WQ,
                7 => CASTLE_WK,
                56 => CASTLE_BQ,
                63 => CASTLE_BK,
                _ => 0,
            };
        }
        self.castling = cr;
        key ^= ZOBRIST.castling[cr as usize];

        // En passant square.
        self.ep = NO_SQUARE;
        if pt == PAWN && (to as isize - from as isize).abs() == 16 {
            self.ep = ((from + to) / 2) as u8;
            key ^= ZOBRIST.ep[file_of(self.ep) as usize];
        }

        if pt == PAWN || cap != 0 {
            self.halfmove = 0;
        } else {
            self.halfmove += 1;
        }
        if us == BLACK {
            self.fullmove += 1;
        }
        if pt == KING {
            self.kings[us] = to as u8;
        }

        self.side = them as u8;
        key ^= ZOBRIST.side;
        self.key = key;
        undo
    }

    /// Undoes `mv` played by `make_move(mv)` that returned `undo`.
    pub fn unmake_move(&mut self, mv: Move, undo: Undo) {
        self.side ^= 1;
        let us = self.side as usize;
        if us == BLACK {
            self.fullmove -= 1;
        }
        let from = mv.from() as usize;
        let to = mv.to() as usize;
        let pc = self.mailbox[to];
        let pt = piece_type(pc);

        // Castling rook back.
        if pt == KING && (to as isize - from as isize).abs() == 2 {
            let (rf, rt) = match to {
                62 => (63, 61),
                58 => (56, 59),
                6 => (7, 5),
                2 => (0, 3),
                _ => unreachable!(),
            };
            let rook = self.mailbox[rt];
            self.remove_piece(rt, rook);
            self.add_piece(rf, rook);
        }

        // Move the piece back (undo promotion).
        let orig = if mv.promo() != 0 {
            make_piece(us, PAWN)
        } else {
            pc
        };
        self.remove_piece(to, pc);
        self.add_piece(from, orig);

        // Restore captured piece.
        if undo.captured != 0 {
            let cap_sq = if piece_type(orig) == PAWN
                && to == undo.ep as usize
                && file_of(from as u8) != file_of(to as u8)
            {
                if us == WHITE {
                    to - 8
                } else {
                    to + 8
                }
            } else {
                to
            };
            self.add_piece(cap_sq, undo.captured);
        }

        if pt == KING {
            self.kings[us] = from as u8;
        }
        self.castling = undo.castling;
        self.ep = undo.ep;
        self.halfmove = undo.halfmove;
        self.key = undo.key;
    }

    /// True if the current side to move has any legal move.
    pub fn has_legal_move(&self) -> bool {
        let mut list = MoveList::new();
        generate_legal(self, &mut list);
        list.len() > 0
    }

    /// Plays a "null move" (passes the turn), used by null-move pruning.
    pub fn make_null(&mut self) -> NullUndo {
        let undo = NullUndo {
            ep: self.ep,
            key: self.key,
            halfmove: self.halfmove,
        };
        if self.ep != NO_SQUARE {
            self.key ^= ZOBRIST.ep[file_of(self.ep) as usize];
        }
        self.ep = NO_SQUARE;
        self.side ^= 1;
        self.key ^= ZOBRIST.side;
        self.halfmove += 1;
        undo
    }

    /// Undoes a null move.
    pub fn unmake_null(&mut self, undo: NullUndo) {
        self.side ^= 1;
        self.ep = undo.ep;
        self.key = undo.key;
        self.halfmove = undo.halfmove;
    }
}

impl fmt::Display for Position {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for rank in (0..8).rev() {
            for file in 0..8 {
                let sq = make_square(file, rank);
                let pc = self.mailbox[sq as usize];
                if pc == 0 {
                    write!(f, ".")?;
                } else {
                    let ch = match piece_type(pc) {
                        PAWN => 'p',
                        KNIGHT => 'n',
                        BISHOP => 'b',
                        ROOK => 'r',
                        QUEEN => 'q',
                        KING => 'k',
                        _ => '?',
                    };
                    let ch = if piece_color(pc) == WHITE {
                        ch.to_ascii_uppercase()
                    } else {
                        ch
                    };
                    write!(f, "{ch}")?;
                }
                if file == 7 {
                    writeln!(f)?;
                }
            }
        }
        write!(
            f,
            "{} to move, castling {:04b}, ep {}, halfmove {}, fullmove {}",
            if self.side as usize == WHITE { "white" } else { "black" },
            self.castling,
            self.ep,
            self.halfmove,
            self.fullmove
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startpos_roundtrip() {
        let pos = Position::startpos();
        assert_eq!(pos.to_fen(), STARTPOS_FEN);
        assert_eq!(pos.key, compute_key(&pos));
        assert_eq!(pos.king_sq(WHITE), 4);
        assert_eq!(pos.king_sq(BLACK), 60);
    }

    #[test]
    fn make_unmake_restores_state() {
        let mut pos = Position::startpos();
        let original = pos;
        for mv in [
            Move::new(12, 28), // e2e4
            Move::new(52, 36), // e7e5
            Move::new(6, 21),  // Ng1f3
        ] {
            let undo = pos.make_move(mv);
            pos.unmake_move(mv, undo);
            assert_eq!(pos, original, "unmake failed for {mv:?}");
        }
    }

    #[test]
    fn key_matches_after_moves() {
        let mut pos = Position::startpos();
        let seq = [(12u8, 28u8), (52, 36), (6, 21), (57, 42), (5, 26), (62, 45)];
        for (from, to) in seq {
            pos.make_move(Move::new(from, to));
            assert_eq!(pos.key, compute_key(&pos));
        }
    }
}
