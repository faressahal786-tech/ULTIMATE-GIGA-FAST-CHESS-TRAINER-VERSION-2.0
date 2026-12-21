//! Board representation: bitboards + mailbox, make/unmake with zobrist keys.
//! This module owns the `Position` API; move generation lives in `movegen`.

pub mod bitboard;
pub mod fen;
pub mod magics;
pub mod movegen;

pub use bitboard::*;
pub use movegen::{generate_legal, generate_noisy, perft, MoveList};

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

// Compile-time leaper attack tables. These are tiny and hot in attackers_to,
// where going through magics' lazily initialized tables would cost an atomic
// load per lookup.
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

const fn leaper_attacks(sq: u8, deltas: &[(i8, i8)]) -> Bitboard {
    let file = (sq & 7) as i8;
    let rank = (sq >> 3) as i8;
    let mut attacks = 0u64;
    let mut i = 0;
    while i < deltas.len() {
        let f = file + deltas[i].0;
        let r = rank + deltas[i].1;
        if f >= 0 && f < 8 && r >= 0 && r < 8 {
            attacks |= 1u64 << ((r * 8 + f) as u8);
        }
        i += 1;
    }
    attacks
}

const fn leaper_table(deltas: &[(i8, i8)]) -> [Bitboard; 64] {
    let mut table = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        table[sq] = leaper_attacks(sq as u8, deltas);
        sq += 1;
    }
    table
}

const KNIGHT_ATTACKS: [Bitboard; 64] = leaper_table(&KNIGHT_DELTAS);
const KING_ATTACKS: [Bitboard; 64] = leaper_table(&KING_DELTAS);
const WHITE_PAWN_ATTACKS: [Bitboard; 64] = leaper_table(&WHITE_PAWN_DELTAS);
const BLACK_PAWN_ATTACKS: [Bitboard; 64] = leaper_table(&BLACK_PAWN_DELTAS);

/// Castling rights that survive a piece leaving or landing on a square.
/// Any move off (or capture on) a castling home square invalidates the
/// matching right, so make_move can update rights with two table lookups.
const CASTLE_MASK: [u8; 64] = {
    let mut m = [CASTLE_WK | CASTLE_WQ | CASTLE_BK | CASTLE_BQ; 64];
    m[0] = m[0] & !CASTLE_WQ; // a1
    m[4] = m[4] & !(CASTLE_WK | CASTLE_WQ); // e1
    m[7] = m[7] & !CASTLE_WK; // h1
    m[56] = m[56] & !CASTLE_BQ; // a8
    m[60] = m[60] & !(CASTLE_BK | CASTLE_BQ); // e8
    m[63] = m[63] & !CASTLE_BK; // h8
    m
};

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
        let s = sq as usize;
        (WHITE_PAWN_ATTACKS[s] & self.pieces[PAWN - 1] & self.colors[BLACK])
            | (BLACK_PAWN_ATTACKS[s] & self.pieces[PAWN - 1] & self.colors[WHITE])
            | (KNIGHT_ATTACKS[s] & self.pieces[KNIGHT - 1])
            | (KING_ATTACKS[s] & self.pieces[KING - 1])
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
        debug_assert_eq!(self.mailbox[sq], 0);
        let bit = 1u64 << sq;
        self.mailbox[sq] = pc;
        self.pieces[piece_type(pc) - 1] |= bit;
        self.colors[piece_color(pc)] |= bit;
    }

    #[inline]
    fn remove_piece(&mut self, sq: usize, pc: u8) {
        debug_assert_eq!(self.mailbox[sq], pc);
        let bit = 1u64 << sq;
        self.mailbox[sq] = 0;
        self.pieces[piece_type(pc) - 1] &= !bit;
        self.colors[piece_color(pc)] &= !bit;
    }

    /// Plays `mv` on the board and returns the state needed to undo it.
    pub fn make_move(&mut self, mv: Move) -> Undo {
        let from = mv.from() as usize;
        let to = mv.to() as usize;
        let us = self.side as usize;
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
        // One deref of the lazily built tables per move instead of one per key update.
        let z = &*ZOBRIST;
        let mut key = self.key;

        let from_bb = 1u64 << from;
        let to_bb = 1u64 << to;

        // Captures (including en passant, where the victim sits behind `to`).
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
            let cap_bb = 1u64 << cap_sq;
            self.mailbox[cap_sq] = 0;
            self.pieces[piece_type(cap) - 1] &= !cap_bb;
            self.colors[piece_color(cap)] &= !cap_bb;
            key ^= z.pieces[zobrist_piece_index(cap)][cap_sq];
        }

        // Move the piece (promoting when a pawn reaches the last rank).
        self.mailbox[from] = 0;
        let promo = mv.promo();
        let new_pc = if pt == PAWN && promo != 0 {
            make_piece(us, promo as usize)
        } else {
            pc
        };
        self.mailbox[to] = new_pc;
        if new_pc != pc {
            self.pieces[pt - 1] &= !from_bb;
            self.pieces[piece_type(new_pc) - 1] |= to_bb;
        } else {
            self.pieces[pt - 1] = (self.pieces[pt - 1] ^ from_bb) | to_bb;
        }
        let c = piece_color(pc);
        let cnew = piece_color(new_pc);
        if c == cnew {
            self.colors[c] = (self.colors[c] ^ from_bb) | to_bb;
        } else {
            self.colors[c] &= !from_bb;
            self.colors[cnew] |= to_bb;
        }
        key ^= z.pieces[zobrist_piece_index(pc)][from]
            ^ z.pieces[zobrist_piece_index(new_pc)][to];

        // Castling: the rook jumps over the king.
        if pt == KING && from.abs_diff(to) == 2 {
            let (rf, rt) = match to {
                62 => (63, 61), // e8g8
                58 => (56, 59), // e8c8
                6 => (7, 5),    // e1g1
                2 => (0, 3),    // e1c1
                _ => unreachable!("illegal castling destination"),
            };
            let rook = self.mailbox[rf];
            self.remove_piece(rf, rook);
            self.add_piece(rt, rook);
            key ^= z.pieces[zobrist_piece_index(rook)][rf]
                ^ z.pieces[zobrist_piece_index(rook)][rt];
        }

        // Castling rights: a move from or to a home square can only clear them.
        let cr = self.castling & CASTLE_MASK[from] & CASTLE_MASK[to];
        if cr != self.castling {
            key ^= z.castling[self.castling as usize] ^ z.castling[cr as usize];
            self.castling = cr;
        }

        // En passant square.
        let new_ep = if pt == PAWN && from.abs_diff(to) == 16 {
            ((from + to) / 2) as u8
        } else {
            NO_SQUARE
        };
        if new_ep != self.ep {
            if self.ep != NO_SQUARE {
                key ^= z.ep[file_of(self.ep) as usize];
            }
            if new_ep != NO_SQUARE {
                key ^= z.ep[file_of(new_ep) as usize];
            }
            self.ep = new_ep;
        }

        if pt == PAWN || cap != 0 {
            self.halfmove = 0;
        } else {
            self.halfmove += 1;
        }
        self.fullmove += (us == BLACK) as u16;
        if pt == KING {
            self.kings[us] = to as u8;
        }

        self.side ^= 1;
        key ^= z.side;
        self.key = key;
        undo
    }

    /// Undoes `mv` played by `make_move(mv)` that returned `undo`.
    pub fn unmake_move(&mut self, mv: Move, undo: Undo) {
        self.side ^= 1;
        let us = self.side as usize;
        self.fullmove -= (us == BLACK) as u16;
        let from = mv.from() as usize;
        let to = mv.to() as usize;
        let pc = self.mailbox[to];
        let pt = piece_type(pc);

        // Castling rook back to its corner.
        if pt == KING && from.abs_diff(to) == 2 {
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

        let from_bb = 1u64 << from;
        let to_bb = 1u64 << to;

        // Move the piece back (undoing promotion).
        let promo = mv.promo();
        let orig = if promo != 0 { make_piece(us, PAWN) } else { pc };
        self.mailbox[to] = 0;
        self.mailbox[from] = orig;
        if promo != 0 {
            self.pieces[pt - 1] &= !to_bb;
            self.pieces[PAWN - 1] |= from_bb;
        } else {
            self.pieces[pt - 1] = (self.pieces[pt - 1] ^ to_bb) | from_bb;
        }
        let c = piece_color(pc);
        let corig = piece_color(orig);
        if c == corig {
            self.colors[c] = (self.colors[c] ^ to_bb) | from_bb;
        } else {
            self.colors[c] &= !to_bb;
            self.colors[corig] |= from_bb;
        }

        // Restore captured piece (the en passant victim is behind `to`).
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

    #[test]
    fn const_leaper_tables_match_magics() {
        for sq in 0..64u8 {
            assert_eq!(KNIGHT_ATTACKS[sq as usize], magics::knight_attacks(sq));
            assert_eq!(KING_ATTACKS[sq as usize], magics::king_attacks(sq));
            assert_eq!(WHITE_PAWN_ATTACKS[sq as usize], magics::pawn_attacks(WHITE, sq));
            assert_eq!(BLACK_PAWN_ATTACKS[sq as usize], magics::pawn_attacks(BLACK, sq));
        }
    }

    #[test]
    #[ignore = "perf micro-benchmark: cargo test --release -- --ignored --nocapture make_unmake"]
    fn make_unmake_microbench() {
        use std::time::Instant;
        let fens = [
            STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
        ];
        let mut cases: Vec<(Position, Vec<Move>)> = fens
            .iter()
            .map(|fen| {
                let pos = Position::from_fen(fen).unwrap();
                let mut list = MoveList::new();
                generate_legal(&pos, &mut list);
                (pos, list.iter().collect())
            })
            .collect();
        let originals: Vec<Position> = cases.iter().map(|(p, _)| *p).collect();
        let reps = 20_000u64;
        let mut pairs = 0u64;
        let start = Instant::now();
        for _ in 0..reps {
            for (pos, list) in cases.iter_mut() {
                for &mv in list.iter() {
                    let undo = pos.make_move(mv);
                    pos.unmake_move(mv, undo);
                    pairs += 1;
                }
            }
        }
        let secs = start.elapsed().as_secs_f64();
        for (i, (pos, _)) in cases.iter().enumerate() {
            assert_eq!(*pos, originals[i], "unmake did not restore position");
        }
        println!(
            "make/unmake: {pairs} pairs in {secs:.3}s = {:.2} M pairs/s",
            pairs as f64 / secs / 1e6
        );
    }
}
