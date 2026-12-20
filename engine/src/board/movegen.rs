//! Legal move generation and perft.
//!
//! `generate_legal` produces fully legal moves during generation: pinned
//! pieces are restricted to their pin line, a single check is resolved with a
//! check mask, double check only allows king moves, en-passant discovered
//! checks are verified on the resulting occupancy and castling requires an
//! unattacked path.
//!
//! `perft` recursively makes and unmakes legal moves, counting leaves.

use super::bitboard::{bb, count, lsb, pop_lsb, rank_of, Bitboard};
use super::magics;
use super::{
    make_piece, piece_color, piece_type, Move, Position, BISHOP, BLACK, CASTLE_BK, CASTLE_BQ,
    CASTLE_WK, CASTLE_WQ, KING, KNIGHT, NO_SQUARE, PAWN, QUEEN, ROOK, WHITE,
};

pub const MAX_MOVES: usize = 256;

/// Fixed-capacity move list (no heap allocation in the search hot path).
pub struct MoveList {
    moves: [Move; MAX_MOVES],
    len: usize,
}

impl MoveList {
    #[inline]
    pub fn new() -> MoveList {
        MoveList {
            moves: [Move::NONE; MAX_MOVES],
            len: 0,
        }
    }

    #[inline]
    pub fn push(&mut self, mv: Move) {
        debug_assert!(self.len < MAX_MOVES);
        self.moves[self.len] = mv;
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
        self.moves[i]
    }

    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = Move> + '_ {
        self.moves[..self.len].iter().copied()
    }

    #[inline]
    pub fn contains(&self, mv: Move) -> bool {
        self.moves[..self.len].contains(&mv)
    }

    /// Swaps the move at `i` with the best move found by `score` (selection sort step).
    #[inline]
    pub fn pick_best<F: Fn(Move) -> i32>(&mut self, i: usize, score: F) {
        let mut best = i;
        let mut best_score = score(self.moves[i]);
        for j in i + 1..self.len {
            let s = score(self.moves[j]);
            if s > best_score {
                best = j;
                best_score = s;
            }
        }
        self.moves.swap(i, best);
    }
}

impl Default for MoveList {
    fn default() -> Self {
        Self::new()
    }
}

/// Squares strictly between `a` and `b` when they share a rank, file or
/// diagonal (empty otherwise).
fn between(a: u8, b: u8) -> Bitboard {
    let (fa, ra) = ((a & 7) as i8, (a >> 3) as i8);
    let (fb, rb) = ((b & 7) as i8, (b >> 3) as i8);
    let (df, dr) = (fb - fa, rb - ra);
    if !(df == 0 || dr == 0 || df.abs() == dr.abs()) {
        return 0;
    }
    let (sf, sr) = (df.signum(), dr.signum());
    let mut mask = 0;
    let (mut f, mut r) = (fa + sf, ra + sr);
    while (f, r) != (fb, rb) {
        mask |= bb((r * 8 + f) as u8);
        f += sf;
        r += sr;
    }
    mask
}

/// True when castling `mv` is fully legal: rights, rook and empty path,
/// king not in check and not passing through or landing on an attacked square.
fn castling_legal(pos: &Position, mv: Move) -> bool {
    let us = pos.side as usize;
    let from = mv.from();
    let to = mv.to();
    if from != pos.kings[us] || pos.king_attacked(us) {
        return false;
    }
    let (right, rook_sq, transit, empties): (u8, u8, u8, &[u8]) = match (us, to) {
        (WHITE, 6) => (CASTLE_WK, 7, 5, &[5, 6]),
        (WHITE, 2) => (CASTLE_WQ, 0, 3, &[1, 2, 3]),
        (BLACK, 62) => (CASTLE_BK, 63, 61, &[61, 62]),
        (BLACK, 58) => (CASTLE_BQ, 56, 59, &[57, 58, 59]),
        _ => return false,
    };
    if pos.castling & right == 0
        || pos.mailbox[rook_sq as usize] != make_piece(us, ROOK)
        || empties.iter().any(|&s| pos.mailbox[s as usize] != 0)
    {
        return false;
    }
    // The king leaves `from`, so test attacks with it removed from occupancy.
    let occ = pos.occupancy() ^ bb(from);
    let them = pos.colors[us ^ 1];
    pos.attackers_to(transit, occ) & them == 0 && pos.attackers_to(to, occ) & them == 0
}

/// True when the en-passant capture `from -> to` leaves our king safe.
fn en_passant_legal(pos: &Position, from: u8, to: u8) -> bool {
    // Both the moving pawn and the captured pawn leave the board, which can
    // open a rank, file or diagonal onto our king. Making the move on a copy
    // and asking the board is the exact way to check it (leaper attacks do
    // not depend on occupancy, so a hand-built occupancy is not enough).
    let us = pos.side as usize;
    let mv = Move::new(from, to);
    let mut copy = *pos;
    let undo = copy.make_move(mv);
    let legal = !copy.king_attacked(us);
    copy.unmake_move(mv, undo);
    legal
}

#[inline]
fn push_pawn_move(list: &mut MoveList, from: u8, to: u8) {
    if rank_of(to) == 0 || rank_of(to) == 7 {
        for promo in [QUEEN, ROOK, BISHOP, KNIGHT] {
            list.push(Move::with_promo(from, to, promo as u8));
        }
    } else {
        list.push(Move::new(from, to));
    }
}

/// Generates all legal moves for the side to move.
pub fn generate_legal(pos: &Position, list: &mut MoveList) {
    let us = pos.side as usize;
    let them = us ^ 1;
    let ksq = pos.kings[us];
    let occ = pos.occupancy();
    let our = pos.colors[us];
    let their = pos.colors[them];
    let checkers = pos.attackers_to(ksq, occ) & their;

    // King moves: the destination must not be attacked once the king has left
    // `ksq` (a slider behind the king would otherwise look blocked).
    let occ_no_king = occ ^ bb(ksq);
    let mut targets = magics::king_attacks(ksq) & !our;
    while targets != 0 {
        let to = pop_lsb(&mut targets);
        if pos.attackers_to(to, occ_no_king) & their == 0 {
            list.push(Move::new(ksq, to));
        }
    }

    // Castling (castling_legal checks rights, path, and attacked squares).
    let king_home = if us == WHITE { 4u8 } else { 60u8 };
    if castling_legal(pos, Move::new(king_home, king_home + 2)) {
        list.push(Move::new(king_home, king_home + 2));
    }
    if castling_legal(pos, Move::new(king_home, king_home - 2)) {
        list.push(Move::new(king_home, king_home - 2));
    }

    // Double check: only king moves can escape it.
    if count(checkers) >= 2 {
        return;
    }

    // Everything a non-king move must land on: the checker square plus the
    // squares between it and the king, or simply any square not ours.
    let target = if checkers != 0 {
        between(ksq, lsb(checkers)) | checkers
    } else {
        !our
    };

    // Pinned pieces and the line each of them may move along. Snipers are
    // found with empty-board attacks: an own piece between king and slider
    // would otherwise hide the slider.
    let rook_queens = (pos.pieces[ROOK - 1] | pos.pieces[QUEEN - 1]) & their;
    let bishop_queens = (pos.pieces[BISHOP - 1] | pos.pieces[QUEEN - 1]) & their;
    let mut pinned = 0;
    let mut pin_line = [0u64; 64];
    let mut snipers =
        (magics::rook_attacks(ksq, 0) & rook_queens) | (magics::bishop_attacks(ksq, 0) & bishop_queens);
    while snipers != 0 {
        let sniper = pop_lsb(&mut snipers);
        let blockers = between(ksq, sniper) & occ;
        if blockers != 0 && count(blockers) == 1 {
            let blocker = lsb(blockers);
            pinned |= bb(blocker);
            pin_line[blocker as usize] = between(ksq, sniper) | bb(sniper) | bb(ksq);
        }
    }

    // Pawns.
    let pawns = pos.pieces[PAWN - 1] & our;
    let promo_rank = if us == WHITE { 7 } else { 0 };
    let start_rank = if us == WHITE { 1 } else { 6 };
    let push: i8 = if us == WHITE { 8 } else { -8 };
    let mut pawn_bb = pawns;
    while pawn_bb != 0 {
        let from = pop_lsb(&mut pawn_bb);
        let is_pinned = pinned & bb(from) != 0;
        let line = pin_line[from as usize];

        let mut caps = magics::pawn_attacks(us, from) & their & target;
        if is_pinned {
            caps &= line;
        }
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            push_pawn_move(list, from, to);
        }

        if rank_of(from) != promo_rank {
            let one = (from as i8 + push) as u8;
            if pos.mailbox[one as usize] == 0 {
                if bb(one) & target != 0 && (!is_pinned || line & bb(one) != 0) {
                    push_pawn_move(list, from, one);
                }
                if rank_of(from) == start_rank {
                    let two = (from as i8 + 2 * push) as u8;
                    // Only the destination has to resolve the check; the
                    // intermediate square merely has to be empty.
                    if pos.mailbox[two as usize] == 0
                        && bb(two) & target != 0
                        && (!is_pinned || (line & bb(one) != 0 && line & bb(two) != 0))
                    {
                        list.push(Move::new(from, two));
                    }
                }
            }
        }
    }

    // En passant: the captured pawn and the moving pawn both leave their
    // squares, which can expose the king, so verify the resulting occupancy.
    if pos.ep != NO_SQUARE {
        let to = pos.ep;
        let mut froms = magics::pawn_attacks(them, to) & pawns;
        while froms != 0 {
            let from = pop_lsb(&mut froms);
            if en_passant_legal(pos, from, to) {
                list.push(Move::new(from, to));
            }
        }
    }

    // Knights and sliders.
    generate_piece_moves(pos, list, KNIGHT, knight_from, target, pinned, &pin_line, occ);
    generate_piece_moves(pos, list, BISHOP, magics::bishop_attacks, target, pinned, &pin_line, occ);
    generate_piece_moves(pos, list, ROOK, magics::rook_attacks, target, pinned, &pin_line, occ);
    generate_piece_moves(pos, list, QUEEN, magics::queen_attacks, target, pinned, &pin_line, occ);
}

#[inline]
fn knight_from(sq: u8, _occ: Bitboard) -> Bitboard {
    magics::knight_attacks(sq)
}

#[allow(clippy::too_many_arguments)]
fn generate_piece_moves(
    pos: &Position,
    list: &mut MoveList,
    pt: usize,
    attacks: fn(u8, Bitboard) -> Bitboard,
    target: Bitboard,
    pinned: Bitboard,
    pin_line: &[Bitboard; 64],
    occ: Bitboard,
) {
    let us = pos.side as usize;
    let mut from_bb = pos.pieces[pt - 1] & pos.colors[us];
    while from_bb != 0 {
        let from = pop_lsb(&mut from_bb);
        let mut att = attacks(from, occ) & target;
        if pinned & bb(from) != 0 {
            att &= pin_line[from as usize];
        }
        while att != 0 {
            let to = pop_lsb(&mut att);
            list.push(Move::new(from, to));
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

    // Pawns.
    let promo_rank = if us == WHITE { 7 } else { 0 };
    let start_rank = if us == WHITE { 1 } else { 6 };
    let push: i8 = if us == WHITE { 8 } else { -8 };
    let mut pawn_bb = pos.pieces[PAWN - 1] & our;
    while pawn_bb != 0 {
        let from = pop_lsb(&mut pawn_bb);
        let mut caps = magics::pawn_attacks(us, from) & their;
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
        let mut froms = magics::pawn_attacks(them, to) & pos.pieces[PAWN - 1] & our;
        while froms != 0 {
            let from = pop_lsb(&mut froms);
            list.push(Move::new(from, to));
        }
    }

    // Knights and sliders.
    for (pt, attacks) in [
        (KNIGHT, knight_from as fn(u8, Bitboard) -> Bitboard),
        (BISHOP, magics::bishop_attacks),
        (ROOK, magics::rook_attacks),
        (QUEEN, magics::queen_attacks),
    ] {
        let mut from_bb = pos.pieces[pt - 1] & our;
        while from_bb != 0 {
            let from = pop_lsb(&mut from_bb);
            let mut att = attacks(from, occ) & !our;
            while att != 0 {
                let to = pop_lsb(&mut att);
                list.push(Move::new(from, to));
            }
        }
    }

    // King.
    let ksq = pos.kings[us];
    let mut king_moves = magics::king_attacks(ksq) & !our;
    while king_moves != 0 {
        let to = pop_lsb(&mut king_moves);
        list.push(Move::new(ksq, to));
    }

    // Castling (fully validated, see above).
    let king_home = if us == WHITE { 4u8 } else { 60u8 };
    if castling_legal(pos, Move::new(king_home, king_home + 2)) {
        list.push(Move::new(king_home, king_home + 2));
    }
    if castling_legal(pos, Move::new(king_home, king_home - 2)) {
        list.push(Move::new(king_home, king_home - 2));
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
        return castling_legal(pos, mv);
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

/// Counts leaf nodes of the legal move tree at `depth`.
pub fn perft(pos: &mut Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut list = MoveList::new();
    generate_legal(pos, &mut list);
    if depth == 1 {
        return list.len() as u64;
    }
    let mut nodes = 0;
    for i in 0..list.len() {
        let mv = list.get(i);
        let undo = pos.make_move(mv);
        nodes += perft(pos, depth - 1);
        pos.unmake_move(mv, undo);
    }
    nodes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::PERFT_SUITE;
    use crate::board::STARTPOS_FEN;

    fn perft_fen(fen: &str, depth: u32) -> u64 {
        let mut pos = Position::from_fen(fen).expect("valid fen");
        perft(&mut pos, depth)
    }

    #[test]
    fn perft_suite_matches_published_counts() {
        for &(fen, depth, expected) in PERFT_SUITE {
            assert_eq!(perft_fen(fen, depth), expected, "perft {depth} for {fen}");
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
}
