//! Legal move generation and perft.
//!
//! `generate_legal` produces fully legal moves during generation: pinned
//! pieces are restricted to their pin line, a single check is resolved with a
//! check mask, double check only allows king moves, en-passant discovered
//! checks are verified on the resulting occupancy and castling requires an
//! unattacked path.
//!
//! `generate_noisy` emits exactly the legal captures and promotions (the
//! quiescence counterpart of `generate_legal`, including evasions that are
//! captures or promotions when in check), and `perft` recursively makes and
//! unmakes legal moves, counting leaves.

use super::bitboard::{bb, lsb, pop_lsb, rank_of, Bitboard, FILE_A, FILE_H, RANK_1, RANK_8};
use super::magics;
use super::{
    make_piece, piece_color, piece_type, Move, Position, BISHOP, BLACK, CASTLE_BK, CASTLE_BQ,
    CASTLE_WK, CASTLE_WQ, KING, KNIGHT, NO_SQUARE, PAWN, QUEEN, ROOK, WHITE,
};
use std::mem::MaybeUninit;

pub const MAX_MOVES: usize = 256;

const RANK_3: Bitboard = 0xFF << 16;
const RANK_6: Bitboard = 0xFF << 40;

/// Fixed-capacity move list (no heap allocation in the search hot path).
///
/// Entries past `len` stay uninitialized, which keeps `MoveList::new` free of
/// a 512-byte memset on every node.
pub struct MoveList {
    moves: [MaybeUninit<Move>; MAX_MOVES],
    len: usize,
}

impl MoveList {
    #[inline]
    pub fn new() -> MoveList {
        MoveList {
            moves: [MaybeUninit::uninit(); MAX_MOVES],
            len: 0,
        }
    }

    #[inline]
    pub fn push(&mut self, mv: Move) {
        debug_assert!(self.len < MAX_MOVES);
        if self.len < MAX_MOVES {
            self.moves[self.len].write(mv);
            self.len += 1;
        }
    }

    /// `push` without the capacity branch, for callers that can prove the
    /// list never exceeds `MAX_MOVES` (fully legal move lists hold at most
    /// 218 moves).
    #[inline(always)]
    fn push_unchecked(&mut self, mv: Move) {
        debug_assert!(self.len < MAX_MOVES);
        // SAFETY: the array has MAX_MOVES slots and the caller guarantees
        // len < MAX_MOVES.
        unsafe { self.moves.get_unchecked_mut(self.len).write(mv) };
        self.len += 1;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn get(&self, i: usize) -> Move {
        if i < self.len {
            // SAFETY: the first `len` entries are initialized.
            unsafe { self.moves.get_unchecked(i).assume_init() }
        } else {
            Move::NONE
        }
    }

    /// Like `get`, but the caller guarantees `i < len`.
    #[inline]
    fn get_unchecked(&self, i: usize) -> Move {
        debug_assert!(i < self.len);
        // SAFETY: the caller guarantees i < len and the first len entries are
        // initialized.
        unsafe { self.moves.get_unchecked(i).assume_init() }
    }

    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = Move> + '_ {
        // SAFETY: only the first `len` entries are ever handed out.
        self.moves[..self.len].iter().map(|m| unsafe { m.assume_init() })
    }

    #[inline]
    pub fn contains(&self, mv: Move) -> bool {
        (0..self.len).any(|i| self.get_unchecked(i) == mv)
    }

    /// Swaps the move at `i` with the best move found by `score` (selection sort step).
    #[inline]
    pub fn pick_best<F: Fn(Move) -> i32>(&mut self, i: usize, score: F) {
        let mut best = i;
        let mut best_score = score(self.get_unchecked(i));
        for j in i + 1..self.len {
            let s = score(self.get_unchecked(j));
            if s > best_score {
                best = j;
                best_score = s;
            }
        }
        self.moves.swap(i, best);
    }

    /// Keeps only the moves for which `keep` returns true.
    #[inline]
    pub fn retain<F: FnMut(Move) -> bool>(&mut self, mut keep: F) {
        let mut n = 0;
        for i in 0..self.len {
            let mv = self.get_unchecked(i);
            if keep(mv) {
                self.moves[n].write(mv);
                n += 1;
            }
        }
        self.len = n;
    }
}

impl Default for MoveList {
    fn default() -> Self {
        Self::new()
    }
}

/// Squares strictly between `a` and `b` when they share a rank, file or
/// diagonal (empty otherwise), from the precomputed table.
#[inline(always)]
fn between(a: u8, b: u8, t: &magics::AttackTables) -> Bitboard {
    t.between[(((a & 63) as usize) << 6) | (b & 63) as usize]
}

/// All squares attacked by `them`, with sliding attacks resolved against
/// `occ`. Used to derive king safety once per position.
///
/// Slider lookups are skipped for pieces that cannot reach the king danger
/// zone (see `AttackTables::zone_rook`): every consumer of the map only reads
/// squares inside that zone.
#[inline(always)]
fn attacks_by(
    t: &magics::AttackTables,
    pos: &Position,
    them: usize,
    occ: Bitboard,
) -> Bitboard {
    let their = pos.colors[them];
    let pawns = pos.pieces[PAWN - 1] & their;
    let mut att = if them == WHITE {
        ((pawns & !FILE_H) << 9) | ((pawns & !FILE_A) << 7)
    } else {
        ((pawns & !FILE_A) >> 9) | ((pawns & !FILE_H) >> 7)
    };
    let k = (pos.kings[them ^ 1] & 63) as usize;
    let mut pieces = pos.pieces[KNIGHT - 1] & their & t.zone_knight[k];
    while pieces != 0 {
        att |= t.knight[(pop_lsb(&mut pieces) & 63) as usize];
    }
    att |= t.king[(pos.kings[them] & 63) as usize];
    let (zone_b, zone_r) = (t.zone_bishop[k], t.zone_rook[k]);
    pieces = (pos.pieces[BISHOP - 1] | pos.pieces[QUEEN - 1]) & their & zone_b;
    while pieces != 0 {
        att |= t.bishop.attacks(pop_lsb(&mut pieces), occ);
    }
    pieces = (pos.pieces[ROOK - 1] | pos.pieces[QUEEN - 1]) & their & zone_r;
    while pieces != 0 {
        att |= t.rook.attacks(pop_lsb(&mut pieces), occ);
    }
    att
}

/// All pieces of either color attacking `sq` given occupancy `occ`.
#[inline]
fn attackers_to(t: &magics::AttackTables, pos: &Position, sq: u8, occ: Bitboard) -> Bitboard {
    let s = (sq & 63) as usize;
    (t.pawn[WHITE][s] & pos.pieces[PAWN - 1] & pos.colors[BLACK])
        | (t.pawn[BLACK][s] & pos.pieces[PAWN - 1] & pos.colors[WHITE])
        | (t.knight[s] & pos.pieces[KNIGHT - 1])
        | (t.king[s] & pos.pieces[KING - 1])
        | (t.bishop.attacks(sq, occ) & (pos.pieces[BISHOP - 1] | pos.pieces[QUEEN - 1]))
        | (t.rook.attacks(sq, occ) & (pos.pieces[ROOK - 1] | pos.pieces[QUEEN - 1]))
}

/// True when castling `mv` is fully legal: rights, rook and empty path, king
/// not in check and not passing through or landing on an attacked square.
/// `danger` is the enemy attack map with the king lifted off its square.
#[inline]
fn castling_legal(pos: &Position, mv: Move, danger: Bitboard, occ: Bitboard) -> bool {
    let us = pos.side as usize;
    let from = mv.from();
    let to = mv.to();
    if from != pos.kings[us] || danger & bb(from) != 0 {
        return false;
    }
    // right, rook square, squares that must be empty, squares that must be
    // safe (transit + destination).
    let (right, rook_sq, path, danger_mask): (u8, u8, Bitboard, Bitboard) = match (us, to) {
        (WHITE, 6) => (CASTLE_WK, 7, bb(5) | bb(6), bb(5) | bb(6)),
        (WHITE, 2) => (CASTLE_WQ, 0, bb(1) | bb(2) | bb(3), bb(2) | bb(3)),
        (BLACK, 62) => (CASTLE_BK, 63, bb(61) | bb(62), bb(61) | bb(62)),
        (BLACK, 58) => (CASTLE_BQ, 56, bb(57) | bb(58) | bb(59), bb(58) | bb(59)),
        _ => return false,
    };
    if pos.castling & right == 0
        || pos.mailbox[rook_sq as usize] != make_piece(us, ROOK)
        || occ & path != 0
    {
        return false;
    }
    danger & danger_mask == 0
}

/// True when the en-passant capture `from -> to` leaves our king safe.
///
/// Both the moving pawn and the captured pawn leave the board, which can open
/// a rank, file or diagonal onto our king. The resulting occupancy is applied
/// directly; the captured pawn is also removed from the enemy occupancy
/// because leaper attacks depend on piece locations, not on occupancy.
#[inline]
fn en_passant_legal(t: &magics::AttackTables, pos: &Position, from: u8, to: u8) -> bool {
    let us = pos.side as usize;
    let them = us ^ 1;
    let ksq = pos.kings[us];
    let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
    let occ = (pos.occupancy() ^ bb(from) ^ bb(cap_sq)) | bb(to);
    let their = pos.colors[them] ^ bb(cap_sq);
    let k = (ksq & 63) as usize;
    let attackers = (t.pawn[us][k] & pos.pieces[PAWN - 1] & their)
        | (t.knight[k] & pos.pieces[KNIGHT - 1])
        | (t.king[k] & pos.pieces[KING - 1])
        | (t.bishop.attacks(ksq, occ) & (pos.pieces[BISHOP - 1] | pos.pieces[QUEEN - 1]))
        | (t.rook.attacks(ksq, occ) & (pos.pieces[ROOK - 1] | pos.pieces[QUEEN - 1]));
    attackers & their == 0
}

#[inline]
fn push_pawn_move(list: &mut MoveList, from: u8, to: u8) {
    if rank_of(to) == 0 || rank_of(to) == 7 {
        for promo in [QUEEN, ROOK, BISHOP, KNIGHT] {
            list.push_unchecked(Move::with_promo(from, to, promo as u8));
        }
    } else {
        list.push_unchecked(Move::new(from, to));
    }
}

/// Emits the legal pawn moves for a set of destinations: ordinary moves in
/// one loop, promotions (masked by `promo_mask`) expanded to four each. The
/// common path never tests a rank.
#[inline(always)]
fn push_pawn_set(list: &mut MoveList, mut tos: Bitboard, from_delta: i8, promo_mask: Bitboard) {
    let mut promo = tos & promo_mask;
    if promo != 0 {
        tos ^= promo;
    }
    while tos != 0 {
        let to = pop_lsb(&mut tos);
        list.push_unchecked(Move::new((to as i8 - from_delta) as u8, to));
    }
    while promo != 0 {
        let to = pop_lsb(&mut promo);
        let from = (to as i8 - from_delta) as u8;
        list.push_unchecked(Move::with_promo(from, to, QUEEN as u8));
        list.push_unchecked(Move::with_promo(from, to, ROOK as u8));
        list.push_unchecked(Move::with_promo(from, to, BISHOP as u8));
        list.push_unchecked(Move::with_promo(from, to, KNIGHT as u8));
    }
}

/// Pin lines for the pinned pieces of one side, indexed by square.
///
/// `lines[sq]` is only initialized for squares in `pinned` (a piece can be
/// pinned along one line at most), so the array is never zeroed: pin lookups
/// are O(1) and the common no-pin node pays nothing.
struct Pins {
    pinned: Bitboard,
    lines: [MaybeUninit<Bitboard>; 64],
}

impl Pins {
    #[inline]
    fn new() -> Pins {
        Pins {
            pinned: 0,
            lines: [MaybeUninit::uninit(); 64],
        }
    }

    #[inline]
    fn push(&mut self, sq: u8, line: Bitboard) {
        self.pinned |= bb(sq);
        self.lines[sq as usize].write(line);
    }

    /// The pin line of `sq` (only called for pinned squares).
    #[inline]
    fn line(&self, sq: u8) -> Bitboard {
        debug_assert!(self.pinned & bb(sq) != 0, "line() on an unpinned square");
        // SAFETY: every square in `pinned` got its line written by push.
        unsafe { self.lines[sq as usize].assume_init() }
    }
}

/// Generates all legal moves for the side to move.
pub fn generate_legal(pos: &Position, list: &mut MoveList) {
    generate::<false>(pos, list);
}

/// Generates legal captures and promotions only (quiescence search). This is
/// exactly `generate_legal` filtered to `is_capture || promo != 0`, including
/// in check (where only capture/promotion evasions are emitted).
pub fn generate_noisy(pos: &Position, list: &mut MoveList) {
    generate::<true>(pos, list);
}

/// Shared generator; `NOISY` restricts the output to captures and promotions.
#[inline(always)]
fn generate<const NOISY: bool>(pos: &Position, list: &mut MoveList) {
    let us = pos.side as usize;
    let them = us ^ 1;
    let ksq = pos.kings[us];
    let occ = pos.occupancy();
    let our = pos.colors[us];
    let their = pos.colors[them];
    let t = magics::tables();

    // Enemy attacks with our king lifted from the board: exactly the squares
    // a king move may not land on (slider x-rays through the king included).
    let occ_nk = occ ^ bb(ksq);
    let danger = attacks_by(t, pos, them, occ_nk);

    // King moves.
    let mut king_targets = t.king[(ksq & 63) as usize] & !our & !danger;
    if NOISY {
        king_targets &= their;
    }
    while king_targets != 0 {
        list.push_unchecked(Move::new(ksq, pop_lsb(&mut king_targets)));
    }

    // Castling (a quiet move, fully validated).
    if !NOISY && pos.castling != 0 {
        let king_home = if us == WHITE { 4u8 } else { 60u8 };
        if ksq == king_home {
            let mv = Move::new(king_home, king_home + 2);
            if castling_legal(pos, mv, danger, occ) {
                list.push_unchecked(mv);
            }
            let mv = Move::new(king_home, king_home - 2);
            if castling_legal(pos, mv, danger, occ) {
                list.push_unchecked(mv);
            }
        }
    }

    // Checkers are only needed when the king is actually attacked.
    let checkers = if danger & bb(ksq) != 0 {
        attackers_to(t, pos, ksq, occ) & their
    } else {
        0
    };
    if checkers & checkers.wrapping_sub(1) != 0 {
        // Double check: only king moves can escape.
        return;
    }
    let target = if checkers != 0 {
        between(ksq, lsb(checkers), t) | checkers
    } else {
        !our
    };

    // Pinned pieces and the line each may move along.
    let rook_queens = (pos.pieces[ROOK - 1] | pos.pieces[QUEEN - 1]) & their;
    let bishop_queens = (pos.pieces[BISHOP - 1] | pos.pieces[QUEEN - 1]) & their;
    let mut pins = Pins::new();
    let mut snipers =
        (t.rook_empty[(ksq & 63) as usize] & rook_queens) | (t.bishop_empty[(ksq & 63) as usize] & bishop_queens);
    while snipers != 0 {
        let sniper = pop_lsb(&mut snipers);
        let ray = between(ksq, sniper, t);
        let blockers = ray & occ;
        if blockers != 0 && blockers & (blockers - 1) == 0 && blockers & our != 0 {
            pins.push(lsb(blockers), ray | bb(sniper) | bb(ksq));
        }
    }
    let pinned = pins.pinned;

    // Pawns: set-wise for the unpinned ones (the common case), one by one for
    // pinned pawns, which must stay on their pin line.
    let pawns = pos.pieces[PAWN - 1] & our;
    let empty = !occ;
    let free = pawns & !pinned;
    if us == WHITE {
        push_pawn_set(list, ((free & !FILE_H) << 9) & their & target, 9, RANK_8);
        push_pawn_set(list, ((free & !FILE_A) << 7) & their & target, 7, RANK_8);
        let single_all = (free << 8) & empty;
        let double = ((single_all & RANK_3) << 8) & empty & target;
        let single = single_all & target;
        if NOISY {
            push_pawn_set(list, single & RANK_8, 8, RANK_8);
        } else {
            push_pawn_set(list, single, 8, RANK_8);
            let mut double = double;
            while double != 0 {
                let to = pop_lsb(&mut double);
                list.push_unchecked(Move::new(to - 16, to));
            }
        }
    } else {
        push_pawn_set(list, ((free & !FILE_A) >> 9) & their & target, -9, RANK_1);
        push_pawn_set(list, ((free & !FILE_H) >> 7) & their & target, -7, RANK_1);
        let single_all = (free >> 8) & empty;
        let double = ((single_all & RANK_6) >> 8) & empty & target;
        let single = single_all & target;
        if NOISY {
            push_pawn_set(list, single & RANK_1, -8, RANK_1);
        } else {
            push_pawn_set(list, single, -8, RANK_1);
            let mut double = double;
            while double != 0 {
                let to = pop_lsb(&mut double);
                list.push_unchecked(Move::new(to + 16, to));
            }
        }
    }

    let mut pp = pawns & pinned;
    while pp != 0 {
        let from = pop_lsb(&mut pp);
        let line = pins.line(from);
        let mut caps = t.pawn[us][from as usize] & their & target & line;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            push_pawn_move(list, from, to);
        }
        if us == WHITE {
            if rank_of(from) < 7 {
                let one = from + 8;
                if bb(one) & empty & line & target != 0 {
                    if !NOISY || one >= 56 {
                        push_pawn_move(list, from, one);
                    }
                    if !NOISY && rank_of(from) == 1 {
                        let two = from + 16;
                        if bb(two) & empty & line & target != 0 {
                            list.push(Move::new(from, two));
                        }
                    }
                }
            }
        } else if rank_of(from) > 0 {
            let one = from - 8;
            if bb(one) & empty & line & target != 0 {
                if !NOISY || one < 8 {
                    push_pawn_move(list, from, one);
                }
                if !NOISY && rank_of(from) == 6 {
                    let two = from - 16;
                    if bb(two) & empty & line & target != 0 {
                        list.push(Move::new(from, two));
                    }
                }
            }
        }
    }

    // En passant (a capture, kept in both modes).
    if pos.ep != NO_SQUARE {
        let to = pos.ep;
        let mut froms = t.pawn[them][to as usize] & pawns;
        while froms != 0 {
            let from = pop_lsb(&mut froms);
            if en_passant_legal(t, pos, from, to) {
                list.push_unchecked(Move::new(from, to));
            }
        }
    }

    // Knights and sliders. Unpinned pieces skip the pin test entirely; the
    // (rare) pinned ones are emitted in a single pass over `pinned`.
    let piece_target = if NOISY { target & their } else { target };
    gen_piece(
        list,
        pos.pieces[KNIGHT - 1] & our & !pinned,
        |sq, _| t.knight[sq as usize],
        piece_target,
        occ,
    );
    gen_piece(
        list,
        pos.pieces[BISHOP - 1] & our & !pinned,
        |sq, o| t.bishop.attacks(sq, o),
        piece_target,
        occ,
    );
    gen_piece(
        list,
        pos.pieces[ROOK - 1] & our & !pinned,
        |sq, o| t.rook.attacks(sq, o),
        piece_target,
        occ,
    );
    gen_piece(
        list,
        pos.pieces[QUEEN - 1] & our & !pinned,
        |sq, o| t.rook.attacks(sq, o) | t.bishop.attacks(sq, o),
        piece_target,
        occ,
    );
    let mut pin_bb = pinned
        & (pos.pieces[KNIGHT - 1]
            | pos.pieces[BISHOP - 1]
            | pos.pieces[ROOK - 1]
            | pos.pieces[QUEEN - 1]);
    while pin_bb != 0 {
        let from = pop_lsb(&mut pin_bb);
        let line = pins.line(from);
        let mut att = match piece_type(pos.mailbox[from as usize]) {
            KNIGHT => t.knight[(from & 63) as usize],
            BISHOP => t.bishop.attacks(from, occ),
            ROOK => t.rook.attacks(from, occ),
            QUEEN => t.rook.attacks(from, occ) | t.bishop.attacks(from, occ),
            _ => continue,
        } & piece_target
            & line;
        while att != 0 {
            list.push_unchecked(Move::new(from, pop_lsb(&mut att)));
        }
    }
}

/// Counts the legal pawn moves in `tos`, where every destination that hits
/// `promo_mask` expands to four promotion moves.
#[inline(always)]
fn set_count(tos: Bitboard, promo_mask: Bitboard) -> usize {
    let promo = tos & promo_mask;
    if promo == 0 {
        tos.count_ones() as usize
    } else {
        (tos.count_ones() + 3 * promo.count_ones()) as usize
    }
}

/// Counts the legal moves of the side to move without materializing them.
///
/// This mirrors the quiet path of `generate` exactly, but every destination
/// set is counted with `popcount` instead of being pushed into a list. It is
/// used by perft at depth 1, where only the number of leaves matters.
fn count_legal(pos: &Position) -> usize {
    let us = pos.side as usize;
    let them = us ^ 1;
    let ksq = pos.kings[us];
    let occ = pos.occupancy();
    let our = pos.colors[us];
    let their = pos.colors[them];
    let t = magics::tables();

    let occ_nk = occ ^ bb(ksq);
    let danger = attacks_by(t, pos, them, occ_nk);

    let mut count = (t.king[(ksq & 63) as usize] & !our & !danger).count_ones() as usize;

    if pos.castling != 0 {
        let king_home = if us == WHITE { 4u8 } else { 60u8 };
        if ksq == king_home {
            count += castling_legal(pos, Move::new(king_home, king_home + 2), danger, occ) as usize;
            count += castling_legal(pos, Move::new(king_home, king_home - 2), danger, occ) as usize;
        }
    }

    let checkers = if danger & bb(ksq) != 0 {
        attackers_to(t, pos, ksq, occ) & their
    } else {
        0
    };
    if checkers & checkers.wrapping_sub(1) != 0 {
        return count;
    }
    let target = if checkers != 0 {
        between(ksq, lsb(checkers), t) | checkers
    } else {
        !our
    };

    let mut pins = Pins::new();
    let rook_queens = (pos.pieces[ROOK - 1] | pos.pieces[QUEEN - 1]) & their;
    let bishop_queens = (pos.pieces[BISHOP - 1] | pos.pieces[QUEEN - 1]) & their;
    let mut snipers = (t.rook_empty[(ksq & 63) as usize] & rook_queens)
        | (t.bishop_empty[(ksq & 63) as usize] & bishop_queens);
    while snipers != 0 {
        let sniper = pop_lsb(&mut snipers);
        let ray = between(ksq, sniper, t);
        let blockers = ray & occ;
        if blockers != 0 && blockers & (blockers - 1) == 0 && blockers & our != 0 {
            pins.push(lsb(blockers), ray | bb(sniper) | bb(ksq));
        }
    }
    let pinned = pins.pinned;

    // Pawns: set-wise for the unpinned ones, promotions expanded by four.
    let pawns = pos.pieces[PAWN - 1] & our;
    let empty = !occ;
    let free = pawns & !pinned;
    if us == WHITE {
        count += set_count(((free & !FILE_H) << 9) & their & target, RANK_8);
        count += set_count(((free & !FILE_A) << 7) & their & target, RANK_8);
        let single_all = (free << 8) & empty;
        count += set_count(single_all & target, RANK_8);
        count += (((single_all & RANK_3) << 8) & empty & target).count_ones() as usize;
    } else {
        count += set_count(((free & !FILE_A) >> 9) & their & target, RANK_1);
        count += set_count(((free & !FILE_H) >> 7) & their & target, RANK_1);
        let single_all = (free >> 8) & empty;
        count += set_count(single_all & target, RANK_1);
        count += (((single_all & RANK_6) >> 8) & empty & target).count_ones() as usize;
    }

    // Pinned pawns, one by one (rare).
    let mut pp = pawns & pinned;
    while pp != 0 {
        let from = pop_lsb(&mut pp);
        let line = pins.line(from);
        let mut caps = t.pawn[us][from as usize] & their & target & line;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            count += if rank_of(to) == 0 || rank_of(to) == 7 { 4 } else { 1 };
        }
        if us == WHITE {
            if rank_of(from) < 7 {
                let one = from + 8;
                if bb(one) & empty & line & target != 0 {
                    count += if one >= 56 { 4 } else { 1 };
                    if rank_of(from) == 1 {
                        let two = from + 16;
                        if bb(two) & empty & line & target != 0 {
                            count += 1;
                        }
                    }
                }
            }
        } else if rank_of(from) > 0 {
            let one = from - 8;
            if bb(one) & empty & line & target != 0 {
                count += if one < 8 { 4 } else { 1 };
                if rank_of(from) == 6 {
                    let two = from - 16;
                    if bb(two) & empty & line & target != 0 {
                        count += 1;
                    }
                }
            }
        }
    }

    // En passant.
    if pos.ep != NO_SQUARE {
        let to = pos.ep;
        let mut froms = t.pawn[them][to as usize] & pawns;
        while froms != 0 {
            let from = pop_lsb(&mut froms);
            if en_passant_legal(t, pos, from, to) {
                count += 1;
            }
        }
    }

    // Knights and sliders. Unpinned pieces skip the pin test entirely; the
    // (rare) pinned ones are resolved in a single pass over `pinned`.
    let mut from_bb = pos.pieces[KNIGHT - 1] & our & !pinned;
    while from_bb != 0 {
        let from = pop_lsb(&mut from_bb);
        count += (t.knight[(from & 63) as usize] & target).count_ones() as usize;
    }
    let mut from_bb = pos.pieces[BISHOP - 1] & our & !pinned;
    while from_bb != 0 {
        let from = pop_lsb(&mut from_bb);
        count += (t.bishop.attacks(from, occ) & target).count_ones() as usize;
    }
    let mut from_bb = pos.pieces[ROOK - 1] & our & !pinned;
    while from_bb != 0 {
        let from = pop_lsb(&mut from_bb);
        count += (t.rook.attacks(from, occ) & target).count_ones() as usize;
    }
    let mut from_bb = pos.pieces[QUEEN - 1] & our & !pinned;
    while from_bb != 0 {
        let from = pop_lsb(&mut from_bb);
        count +=
            ((t.rook.attacks(from, occ) | t.bishop.attacks(from, occ)) & target).count_ones() as usize;
    }
    let mut pin_bb = pinned & our;
    while pin_bb != 0 {
        let from = pop_lsb(&mut pin_bb);
        let line = pins.line(from);
        let att = match piece_type(pos.mailbox[from as usize]) {
            KNIGHT => t.knight[(from & 63) as usize],
            BISHOP => t.bishop.attacks(from, occ),
            ROOK => t.rook.attacks(from, occ),
            QUEEN => t.rook.attacks(from, occ) | t.bishop.attacks(from, occ),
            _ => continue,
        };
        count += (att & target & line).count_ones() as usize;
    }

    count
}

#[inline(always)]
fn gen_piece<F: Fn(u8, Bitboard) -> Bitboard>(
    list: &mut MoveList,
    mut from_bb: Bitboard,
    attacks: F,
    target: Bitboard,
    occ: Bitboard,
) {
    while from_bb != 0 {
        let from = pop_lsb(&mut from_bb);
        let mut att = attacks(from, occ) & target;
        while att != 0 {
            list.push_unchecked(Move::new(from, pop_lsb(&mut att)));
        }
    }
}

/// Generates pseudo-legal moves (may leave own king in check).
///
/// Castling is emitted only when fully legal so that filtering this list by
/// king safety alone can never accept a castle through check.
pub fn generate_pseudo_legal(pos: &Position, list: &mut MoveList) {
    let us = pos.side as usize;
    let them = us ^ 1;
    let our = pos.colors[us];
    let their = pos.colors[them];
    let occ = pos.occupancy();
    let t = magics::tables();

    // Pawns.
    let promo_rank = if us == WHITE { 7 } else { 0 };
    let start_rank = if us == WHITE { 1 } else { 6 };
    let push: i8 = if us == WHITE { 8 } else { -8 };
    let mut pawn_bb = pos.pieces[PAWN - 1] & our;
    while pawn_bb != 0 {
        let from = pop_lsb(&mut pawn_bb);
        let mut caps = t.pawn[us][from as usize] & their;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            push_pawn_move(list, from, to);
        }
        if rank_of(from) != promo_rank {
            let one = (from as i8 + push) as u8;
            if pos.mailbox[one as usize] == 0 {
                push_pawn_move(list, from, one);
                if rank_of(from) == start_rank {
                    let two = (from as i8 + 2 * push) as u8;
                    if pos.mailbox[two as usize] == 0 {
                        list.push(Move::new(from, two));
                    }
                }
            }
        }
    }

    // En passant captures (king safety is verified by the caller).
    if pos.ep != NO_SQUARE {
        let to = pos.ep;
        let mut froms = t.pawn[them][to as usize] & pos.pieces[PAWN - 1] & our;
        while froms != 0 {
            let from = pop_lsb(&mut froms);
            list.push(Move::new(from, to));
        }
    }

    // Knights and sliders.
    macro_rules! gen_sliders {
        ($pieces:expr, $attacks:expr) => {{
            let mut from_bb = $pieces & our;
            while from_bb != 0 {
                let from = pop_lsb(&mut from_bb);
                let mut att = $attacks(from, occ) & !our;
                while att != 0 {
                    list.push(Move::new(from, pop_lsb(&mut att)));
                }
            }
        }};
    }
    gen_sliders!(pos.pieces[KNIGHT - 1], |sq, _occ| t.knight[(sq & 63) as usize]);
    gen_sliders!(pos.pieces[BISHOP - 1], |sq, occ| t.bishop.attacks(sq, occ));
    gen_sliders!(pos.pieces[ROOK - 1], |sq, occ| t.rook.attacks(sq, occ));
    gen_sliders!(pos.pieces[QUEEN - 1], |sq, occ| {
        t.rook.attacks(sq, occ) | t.bishop.attacks(sq, occ)
    });

    // King.
    let ksq = pos.kings[us];
    let mut king_moves = t.king[ksq as usize] & !our;
    while king_moves != 0 {
        let to = pop_lsb(&mut king_moves);
        list.push(Move::new(ksq, to));
    }

    // Castling (fully validated, see above).
    if pos.castling != 0 {
        let danger = attacks_by(t, pos, them, occ ^ bb(ksq));
        let king_home = if us == WHITE { 4u8 } else { 60u8 };
        let mv = Move::new(king_home, king_home + 2);
        if castling_legal(pos, mv, danger, occ) {
            list.push(mv);
        }
        let mv = Move::new(king_home, king_home - 2);
        if castling_legal(pos, mv, danger, occ) {
            list.push(mv);
        }
    }
}

/// Tests whether `mv` is legal in `pos`.
pub fn is_legal(pos: &Position, mv: Move) -> bool {
    if mv.is_none() {
        return false;
    }
    let from = mv.from();
    let pc = pos.mailbox[from as usize];
    if pc == 0 || piece_color(pc) != pos.side as usize {
        return false;
    }
    // Castling moves need path checks that a make/unmake cannot express.
    if piece_type(pc) == KING && (mv.to() as i32 - from as i32).abs() == 2 {
        let t = magics::tables();
        let danger = attacks_by(t, pos, pos.side as usize ^ 1, pos.occupancy() ^ bb(from));
        return castling_legal(pos, mv, danger, pos.occupancy());
    }
    let mut pseudo = MoveList::new();
    generate_pseudo_legal(pos, &mut pseudo);
    if !pseudo.contains(mv) {
        return false;
    }
    let us = pos.side as usize;
    let mut copy = *pos;
    let undo = copy.make_move(mv);
    let legal = !copy.king_attacked(us);
    copy.unmake_move(mv, undo);
    legal
}

/// Castling rights that survive a piece leaving or landing on a square.
/// Mirrors the table in `board` (private there) so perft's lightweight
/// make_move can update rights without the full bookkeeping.
const PERFT_CASTLE_MASK: [u8; 64] = {
    let mut m = [CASTLE_WK | CASTLE_WQ | CASTLE_BK | CASTLE_BQ; 64];
    m[0] = m[0] & !CASTLE_WQ; // a1
    m[4] = m[4] & !(CASTLE_WK | CASTLE_WQ); // e1
    m[7] = m[7] & !CASTLE_WK; // h1
    m[56] = m[56] & !CASTLE_BQ; // a8
    m[60] = m[60] & !(CASTLE_BK | CASTLE_BQ); // e8
    m[63] = m[63] & !CASTLE_BK; // h8
    m
};

/// Minimal undo state for perft's make/unmake: everything count_legal reads
/// back (castling rights, en-passant square) plus the captured piece and the
/// square it came from (which differs from `to` for en passant). The zobrist
/// key, halfmove and fullmove counters are not maintained: perft never reads
/// them.
#[derive(Clone, Copy)]
struct FastUndo {
    captured: u8,
    cap_sq: u8,
    castling: u8,
    ep: u8,
}

/// `Position::make_move` without zobrist/halfmove/fullmove bookkeeping, for
/// perft. Must keep every field move generation reads up to date.
///
/// With `LEAF` the castling rights are left untouched: a leaf position is
/// only counted, and `castling_legal` re-verifies the rook, the empty path
/// and the king square, so stale rights can never accept an illegal castle.
#[inline]
fn make_move_fast<const LEAF: bool>(pos: &mut Position, mv: Move) -> FastUndo {
    let from = mv.from() as usize;
    let to = mv.to() as usize;
    let us = pos.side as usize;
    let pc = pos.mailbox[from];
    let pt = piece_type(pc);
    let from_bb = 1u64 << from;
    let to_bb = 1u64 << to;

    // Quiet non-pawn, non-king moves (the most common kind) take a
    // straight-line path: one combined XOR mask updates both bitboards.
    if pt != PAWN && pt != KING && pos.mailbox[to] == 0 {
        let prev_ep = pos.ep;
        let prev_castling = pos.castling;
        pos.mailbox[from] = 0;
        pos.mailbox[to] = pc;
        let delta = from_bb | to_bb;
        pos.pieces[pt - 1] ^= delta;
        pos.colors[us] ^= delta;
        if !LEAF && prev_castling != 0 {
            pos.castling &= PERFT_CASTLE_MASK[from] & PERFT_CASTLE_MASK[to];
        }
        if prev_ep != NO_SQUARE {
            pos.ep = NO_SQUARE;
        }
        pos.side ^= 1;
        return FastUndo {
            captured: 0,
            cap_sq: to as u8,
            castling: prev_castling,
            ep: prev_ep,
        };
    }

    let cap_sq = if pt == PAWN && to == pos.ep as usize {
        if us == WHITE {
            to - 8
        } else {
            to + 8
        }
    } else {
        to
    };
    let mut undo = FastUndo {
        captured: 0,
        cap_sq: cap_sq as u8,
        castling: pos.castling,
        ep: pos.ep,
    };
    let cap = pos.mailbox[cap_sq];
    if cap != 0 {
        undo.captured = cap;
        let cap_bb = 1u64 << cap_sq;
        pos.mailbox[cap_sq] = 0;
        pos.pieces[piece_type(cap) - 1] &= !cap_bb;
        pos.colors[piece_color(cap)] &= !cap_bb;
    }

    pos.mailbox[from] = 0;
    let promo = mv.promo();
    let new_pc = if pt == PAWN && promo != 0 {
        make_piece(us, promo as usize)
    } else {
        pc
    };
    pos.mailbox[to] = new_pc;
    if new_pc != pc {
        pos.pieces[pt - 1] &= !from_bb;
        pos.pieces[piece_type(new_pc) - 1] |= to_bb;
    } else {
        pos.pieces[pt - 1] = (pos.pieces[pt - 1] ^ from_bb) | to_bb;
    }
    // A promotion keeps the color, so the moving piece's color never changes.
    let c = piece_color(pc);
    pos.colors[c] = (pos.colors[c] ^ from_bb) | to_bb;

    if pt == KING {
        if from.abs_diff(to) == 2 {
            let (rf, rt) = match to {
                62 => (63, 61),
                58 => (56, 59),
                6 => (7, 5),
                2 => (0, 3),
                _ => unreachable!("illegal castling destination"),
            };
            let rook = pos.mailbox[rf];
            pos.mailbox[rf] = 0;
            pos.mailbox[rt] = rook;
            pos.pieces[ROOK - 1] = (pos.pieces[ROOK - 1] ^ (1u64 << rf)) | (1u64 << rt);
            pos.colors[us] = (pos.colors[us] ^ (1u64 << rf)) | (1u64 << rt);
        }
        pos.kings[us] = to as u8;
    }

    if !LEAF && pos.castling != 0 {
        pos.castling &= PERFT_CASTLE_MASK[from] & PERFT_CASTLE_MASK[to];
    }
    if pt == PAWN {
        pos.ep = if from.abs_diff(to) == 16 {
            ((from + to) / 2) as u8
        } else {
            NO_SQUARE
        };
    } else if pos.ep != NO_SQUARE {
        pos.ep = NO_SQUARE;
    }
    pos.side ^= 1;
    undo
}

/// Undoes `make_move_fast`.
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
fn unmake_move_fast(pos: &mut Position, mv: Move, undo: FastUndo) {
    pos.side ^= 1;
    let us = pos.side as usize;
    let from = mv.from() as usize;
    let to = mv.to() as usize;
    let pc = pos.mailbox[to];
    let pt = piece_type(pc);
    let from_bb = 1u64 << from;
    let to_bb = 1u64 << to;

    if pt == KING && from.abs_diff(to) == 2 {
        let (rf, rt) = match to {
            62 => (63, 61),
            58 => (56, 59),
            6 => (7, 5),
            2 => (0, 3),
            _ => unreachable!(),
        };
        let rook = pos.mailbox[rt];
        pos.mailbox[rt] = 0;
        pos.mailbox[rf] = rook;
        pos.pieces[ROOK - 1] = (pos.pieces[ROOK - 1] ^ (1u64 << rt)) | (1u64 << rf);
        pos.colors[us] = (pos.colors[us] ^ (1u64 << rt)) | (1u64 << rf);
    }

    let promo = mv.promo();
    let orig = if promo != 0 { make_piece(us, PAWN) } else { pc };
    pos.mailbox[to] = 0;
    pos.mailbox[from] = orig;
    if promo != 0 {
        pos.pieces[pt - 1] &= !to_bb;
        pos.pieces[PAWN - 1] |= from_bb;
    } else {
        pos.pieces[pt - 1] = (pos.pieces[pt - 1] ^ to_bb) | from_bb;
    }
    // A promotion keeps the color, so this is the same color as `orig`.
    let c = piece_color(pc);
    pos.colors[c] = (pos.colors[c] ^ to_bb) | from_bb;

    if undo.captured != 0 {
        let sq = undo.cap_sq as usize;
        let bit = 1u64 << sq;
        pos.mailbox[sq] = undo.captured;
        pos.pieces[piece_type(undo.captured) - 1] |= bit;
        pos.colors[piece_color(undo.captured)] |= bit;
    }
    if pt == KING {
        pos.kings[us] = from as u8;
    }
    pos.castling = undo.castling;
    pos.ep = undo.ep;
}

/// Counts leaf nodes of the legal move tree at `depth`.
pub fn perft(pos: &mut Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    if depth == 1 {
        // Bulk counting: the leaf count is the number of legal moves, and
        // count_legal gets it without building the move list.
        return count_legal(pos) as u64;
    }
    let mut list = MoveList::new();
    generate_legal(pos, &mut list);
    let mut nodes = 0;
    let mut i = 0;
    if depth == 2 {
        // The children of a depth-2 node are only read by count_legal, so a
        // stack copy of the position replaces make/unmake: no undo
        // bookkeeping and no unmake at all.
        while i < list.len() {
            let mv = list.get_unchecked(i);
            let mut child = *pos;
            make_move_fast::<true>(&mut child, mv);
            nodes += count_legal(&child) as u64;
            i += 1;
        }
        return nodes;
    }
    while i < list.len() {
        let mv = list.get_unchecked(i);
        // The child is a stack copy: `pos` itself is never mutated, so no
        // unmake is needed on the way back up.
        let mut child = *pos;
        make_move_fast::<false>(&mut child, mv);
        nodes += perft(&mut child, depth - 1);
        i += 1;
    }
    nodes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::PERFT_SUITE;
    use crate::board::STARTPOS_FEN;
    use crate::rng::Rng;

    fn perft_fen(fen: &str, depth: u32) -> u64 {
        let mut pos = Position::from_fen(fen).expect("valid fen");
        perft(&mut pos, depth)
    }

    fn sorted(list: &MoveList) -> Vec<Move> {
        let mut v: Vec<Move> = list.iter().collect();
        v.sort_by_key(|m| m.raw());
        v
    }

    /// Every legal noisy move, as produced by filtering `generate_legal`.
    fn filtered_noisy(pos: &Position) -> Vec<Move> {
        let mut legal = MoveList::new();
        generate_legal(pos, &mut legal);
        let mut v: Vec<Move> = legal
            .iter()
            .filter(|&mv| pos.is_capture(mv) || mv.promo() != 0)
            .collect();
        v.sort_by_key(|m| m.raw());
        v
    }

    fn check_noisy(pos: &Position) {
        let mut noisy = MoveList::new();
        generate_noisy(pos, &mut noisy);
        assert_eq!(sorted(&noisy), filtered_noisy(pos), "for {}", pos.to_fen());
    }

    #[test]
    fn perft_suite_matches_published_counts() {
        for &(fen, depth, expected) in PERFT_SUITE {
            assert_eq!(perft_fen(fen, depth), expected, "perft {depth} for {fen}");
        }
    }

    /// The perft make/unmake must agree with `Position::make_move` on every
    /// field move generation reads, and restore the position exactly.
    #[test]
    fn fast_make_unmake_matches_position_make() {
        let mut rng = Rng::new(0xFA57_0F_7E57);
        for _game in 0..8 {
            let mut pos = Position::startpos();
            for _ply in 0..80u32 {
                let mut list = MoveList::new();
                generate_legal(&pos, &mut list);
                if list.is_empty() {
                    break;
                }
                for mv in list.iter() {
                    let original = pos;
                    let mut reference = pos;
                    reference.make_move(mv);
                    let undo = make_move_fast::<false>(&mut pos, mv);
                    assert_eq!(pos.mailbox, reference.mailbox, "mailbox {mv:?}");
                    assert_eq!(pos.pieces, reference.pieces, "pieces {mv:?}");
                    assert_eq!(pos.colors, reference.colors, "colors {mv:?}");
                    assert_eq!(pos.kings, reference.kings, "kings {mv:?}");
                    assert_eq!(pos.castling, reference.castling, "castling {mv:?}");
                    assert_eq!(pos.ep, reference.ep, "ep {mv:?}");
                    assert_eq!(pos.side, reference.side, "side {mv:?}");
                    unmake_move_fast(&mut pos, mv, undo);
                    assert_eq!(pos, original, "unmake {mv:?}");
                }
                let mv = list.get(rng.below(list.len() as u32) as usize);
                make_move_fast::<false>(&mut pos, mv);
            }
        }
    }

    #[test]
    #[ignore = "119M nodes: run with cargo test --release -- --ignored"]
    fn perft_startpos_depth_6() {
        assert_eq!(perft_fen(STARTPOS_FEN, 6), 119_060_324);
    }

    #[test]
    fn perft_en_passant_pin() {
        // d4xe3 e.p. is illegal: both the capturing pawn and its victim
        // leave rank 4, exposing the a4 king to the h4 queen. What remains is
        // five king moves plus d4-d3.
        assert_eq!(perft_fen("8/8/8/8/k2pP2Q/8/8/4K3 b - e3 0 1", 1), 6);
    }

    #[test]
    fn perft_castling() {
        // Hand counted: 5 king moves, 2 castles, 10 rook moves from a1, 9 from h1.
        assert_eq!(perft_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", 1), 26);
    }

    #[test]
    fn perft_castling_through_check() {
        // The rook on f8 attacks f1 and f2, so kingside castling (transit f1)
        // is illegal while queenside stays legal.
        // Hand counted: 3 king moves, 1 castle, 10 rook a1, 9 rook h1.
        assert_eq!(perft_fen("r3kr2/8/8/8/8/8/8/R3K2R w KQkq - 0 1", 1), 23);
    }

    #[test]
    fn perft_promotions() {
        // Hand counted: 12 pawn moves (g2 promotes/captures both ways, the
        // h2 and f2 pawns are stuck), 6 king moves and 6 knight moves.
        assert_eq!(perft_fen("n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1", 1), 24);
    }

    #[test]
    fn is_legal_rejects_bad_moves() {
        let pos = Position::startpos();
        assert!(is_legal(&pos, Move::new(12, 28))); // e2e4
        assert!(is_legal(&pos, Move::new(1, 18))); // Nb1c3
        assert!(!is_legal(&pos, Move::new(12, 36))); // e2e5: too far
        assert!(!is_legal(&pos, Move::new(1, 17))); // Nb1b3: not a knight move
        assert!(!is_legal(&pos, Move::new(52, 36))); // e7e5: not our piece
        assert!(!is_legal(&pos, Move::new(4, 6))); // O-O without rights/path
        assert!(!is_legal(&pos, Move::NONE));
    }

    #[test]
    fn every_legal_move_keeps_the_king_safe_and_unmakes_cleanly() {
        let fens = [
            STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "8/8/8/8/k2pP2Q/8/8/4K3 b - e3 0 1",
            "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
        ];
        for fen in fens {
            let mut pos = Position::from_fen(fen).expect("valid fen");
            let original = pos;
            let us = pos.side_to_move();
            let mut list = MoveList::new();
            generate_legal(&pos, &mut list);
            assert!(list.len() > 0, "no legal moves in {fen}");
            for mv in list.iter() {
                let undo = pos.make_move(mv);
                assert!(
                    !pos.king_attacked(us),
                    "{mv:?} leaves the king in check in {fen}"
                );
                pos.unmake_move(mv, undo);
                assert_eq!(pos, original, "unmake of {mv:?} changed the position");
            }
        }
    }

    #[test]
    fn generate_noisy_matches_filtered_legal_on_suite() {
        for &(fen, _, _) in PERFT_SUITE {
            let pos = Position::from_fen(fen).expect("valid fen");
            check_noisy(&pos);
        }
        for fen in [
            "8/8/8/8/k2pP2Q/8/8/4K3 b - e3 0 1",
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
            // In check: only capture/promotion evasions are noisy.
            "4k3/8/8/8/8/8/4r3/4K3 w - - 0 1",
            "4k3/8/8/8/8/8/4r3/4K3 w - - 0 1",
            "8/8/8/8/8/5q2/6k1/7K w - - 0 1",
        ] {
            let pos = Position::from_fen(fen).expect("valid fen");
            check_noisy(&pos);
        }
    }

    #[test]
    fn generate_noisy_matches_filtered_legal_on_random_walk() {
        let mut rng = Rng::new(0x5EED_0F_7E57);
        for _game in 0..12 {
            let mut pos = Position::startpos();
            for _ply in 0..80u32 {
                check_noisy(&pos);
                let mut list = MoveList::new();
                generate_legal(&pos, &mut list);
                if list.is_empty() {
                    break;
                }
                let mv = list.get(rng.below(list.len() as u32) as usize);
                pos.make_move(mv);
            }
        }
    }
}
