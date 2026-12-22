//! Independent brute-force cross-check of legal move generation.
//!
//! `brute_moves` tries every from/to pair, validates piece geometry by hand,
//! validates castling by hand, then filters king safety with make/unmake. It
//! shares no move-generation code with `board::movegen`.

use pawnstorm_engine::board::bitboard::{bb, file_of, rank_of, Bitboard};
use pawnstorm_engine::board::{
    magics, perft, make_piece, piece_color, piece_type, Move, Position, BISHOP, BLACK, CASTLE_BK,
    CASTLE_BQ, CASTLE_WK, CASTLE_WQ, KING, KNIGHT, PAWN, QUEEN, ROOK, WHITE,
};

fn pos(fen: &str) -> Position {
    Position::from_fen(fen).unwrap()
}

fn perft_fen(fen: &str, depth: u32) -> u64 {
    let mut p = pos(fen);
    perft(&mut p, depth)
}

/// True when every square strictly between `from` and `to` is empty.
/// `from` and `to` must be aligned (rank, file or diagonal) and distinct.
fn clear_path(from: u8, to: u8, occ: Bitboard) -> bool {
    let (ff, fr) = (file_of(from) as i8, rank_of(from) as i8);
    let (tf, tr) = (file_of(to) as i8, rank_of(to) as i8);
    let (df, dr) = ((tf - ff).signum(), (tr - fr).signum());
    let (mut f, mut r) = (ff + df, fr + dr);
    while (f, r) != (tf, tr) {
        if occ & bb((r * 8 + f) as u8) != 0 {
            return false;
        }
        f += df;
        r += dr;
    }
    true
}

/// Hand-written geometry for non-pawn moves.
fn attacks(from: u8, to: u8, occ: Bitboard, pt: usize) -> bool {
    let (ff, fr) = (file_of(from) as i8, rank_of(from) as i8);
    let (tf, tr) = (file_of(to) as i8, rank_of(to) as i8);
    let (df, dr) = ((tf - ff).abs(), (tr - fr).abs());
    match pt {
        KNIGHT => (df == 1 && dr == 2) || (df == 2 && dr == 1),
        KING => df <= 1 && dr <= 1 && (df != 0 || dr != 0),
        BISHOP => df == dr && df != 0 && clear_path(from, to, occ),
        ROOK => (df == 0) != (dr == 0) && clear_path(from, to, occ),
        QUEEN => ((df == 0) != (dr == 0) || (df == dr && df != 0)) && clear_path(from, to, occ),
        _ => false,
    }
}

/// All legal moves, generated as simply as possible.
fn brute_moves(pos: &Position) -> Vec<Move> {
    let us = pos.side as usize;
    let occ = pos.occupancy();
    let mut out = Vec::new();

    for from in 0..64u8 {
        let pc = pos.mailbox[from as usize];
        if pc == 0 || piece_color(pc) != us {
            continue;
        }
        let pt = piece_type(pc);
        for to in 0..64u8 {
            if to == from || pos.colors[us] & bb(to) != 0 {
                continue;
            }
            let empty = pos.mailbox[to as usize] == 0;
            let ok = if pt == PAWN {
                let forward: i8 = if us == WHITE { 1 } else { -1 };
                let df = file_of(to) as i8 - file_of(from) as i8;
                let dr = rank_of(to) as i8 - rank_of(from) as i8;
                if empty && df == 0 {
                    if dr == forward {
                        true
                    } else if dr == 2 * forward {
                        let start = if us == WHITE { 1 } else { 6 };
                        let mid = (from as i8 + forward * 8) as u8;
                        rank_of(from) == start && pos.mailbox[mid as usize] == 0
                    } else {
                        false
                    }
                } else if dr == forward && df.abs() == 1 {
                    !empty || to == pos.ep
                } else {
                    false
                }
            } else {
                attacks(from, to, occ, pt)
            };
            if !ok {
                continue;
            }
            if pt == PAWN && (rank_of(to) == 0 || rank_of(to) == 7) {
                for promo in [QUEEN, ROOK, BISHOP, KNIGHT] {
                    out.push(Move::with_promo(from, to, promo as u8));
                }
            } else {
                out.push(Move::new(from, to));
            }
        }
    }

    // Castling, checked by hand.
    let king_sq = pos.kings[us];
    let home = if us == WHITE { 4u8 } else { 60u8 };
    if king_sq == home {
        let occ_no_king = occ ^ bb(home);
        let options: [(u8, u8, u8, &[u8]); 2] = if us == WHITE {
            [
                (6, CASTLE_WK, 7, &[5, 6]),
                (2, CASTLE_WQ, 0, &[1, 2, 3]),
            ]
        } else {
            [
                (62, CASTLE_BK, 63, &[61, 62]),
                (58, CASTLE_BQ, 56, &[57, 58, 59]),
            ]
        };
        for (to, right, rook_sq, path) in options {
            let transit = if to > home { home + 1 } else { home - 1 };
            if pos.castling & right != 0
                && pos.mailbox[rook_sq as usize] == make_piece(us, ROOK)
                && path.iter().all(|&s| pos.mailbox[s as usize] == 0)
                && !pos.king_attacked(us)
                && pos.attackers_to(transit, occ_no_king) & pos.colors[us ^ 1] == 0
                && pos.attackers_to(to, occ_no_king) & pos.colors[us ^ 1] == 0
            {
                out.push(Move::new(home, to));
            }
        }
    }

    // Filter king safety (castling was fully validated above).
    out.retain(|&mv| {
        let pc = pos.mailbox[mv.from() as usize];
        if piece_type(pc) == KING && (mv.to() as i32 - mv.from() as i32).abs() == 2 {
            return true;
        }
        let mut copy = *pos;
        let undo = copy.make_move(mv);
        let legal = !copy.king_attacked(us);
        copy.unmake_move(mv, undo);
        legal
    });
    out
}

fn brute_perft(pos: &mut Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let moves = brute_moves(pos);
    if depth == 1 {
        return moves.len() as u64;
    }
    let mut nodes = 0;
    for mv in moves {
        let undo = pos.make_move(mv);
        nodes += brute_perft(pos, depth - 1);
        pos.unmake_move(mv, undo);
    }
    nodes
}

fn brute_perft_fen(fen: &str, depth: u32) -> u64 {
    let mut p = pos(fen);
    brute_perft(&mut p, depth)
}

const CROSS_CHECK: &[(&str, u32)] = &[
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 3),
    ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 2),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 3),
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 2),
    ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 2),
    ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 3),
    ("8/8/8/8/k2pP2Q/8/8/4K3 b - e3 0 1", 3),
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", 3),
    ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", 3),
    ("n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1", 3),
    ("8/8/8/8/8/8/6k1/4K2R w K - 0 1", 3),
    ("8/8/8/8/8/8/1k6/R3K3 w Q - 0 1", 3),
    ("4k2r/6K1/8/8/8/8/8/8 w k - 0 1", 3),
    ("8/8/8/8/8/8/2k5/4K3 w - - 0 1", 3),
    ("k7/8/8/3pP3/8/8/8/7K w - d6 0 1", 3),
    ("8/8/8/2k5/3Pp3/8/8/4K3 b - d3 0 1", 3),
];

#[test]
fn root_move_lists_match_brute_force() {
    for &(fen, _) in CROSS_CHECK {
        let p = pos(fen);
        let mut fast = pawnstorm_engine::board::MoveList::new();
        pawnstorm_engine::board::generate_legal(&p, &mut fast);
        let mut fast_moves: Vec<Move> = fast.iter().collect();
        let mut slow = brute_moves(&p);
        fast_moves.sort_by_key(|m| m.raw());
        slow.sort_by_key(|m| m.raw());
        assert_eq!(fast_moves, slow, "root move list mismatch for {fen}");
    }
}

#[test]
fn perft_matches_brute_force() {
    for &(fen, depth) in CROSS_CHECK {
        for d in 1..=depth {
            assert_eq!(
                perft_fen(fen, d),
                brute_perft_fen(fen, d),
                "perft mismatch for {fen} at depth {d}"
            );
        }
    }
}

/// Deterministic random games: every visited position must agree with the
/// brute-force generator. This exercises castling rights, en passant, pins
/// and promotions in combinations no hand-written FEN list would cover.
#[test]
fn random_walk_positions_match_brute_force() {
    use pawnstorm_engine::board::MoveList;
    use pawnstorm_engine::rng::Rng;

    let mut rng = Rng::new(0xC0FF_EE12_3456_789A);
    for _game in 0..8 {
        let mut p = pos("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        for ply in 0..60u32 {
            let mut list = MoveList::new();
            pawnstorm_engine::board::generate_legal(&p, &mut list);
            if list.is_empty() {
                break;
            }
            let mv = list.get(rng.below(list.len() as u32) as usize);
            p.make_move(mv);
            if ply % 7 == 3 {
                for depth in 1..=2 {
                    let mut fast = p;
                    let mut slow = p;
                    assert_eq!(
                        perft(&mut fast, depth),
                        brute_perft(&mut slow, depth),
                        "random walk fen {} depth {depth}",
                        p.to_fen()
                    );
                }
                // generate_noisy must be exactly the legal captures and
                // promotions, cross-checked against the hand-written brute
                // generator (independent of generate_legal).
                let mut noisy = MoveList::new();
                pawnstorm_engine::board::generate_noisy(&p, &mut noisy);
                let mut got: Vec<u16> = noisy.iter().map(|m| m.raw()).collect();
                let mut expected: Vec<u16> = brute_moves(&p)
                    .into_iter()
                    .filter(|&mv| {
                        mv.promo() != 0
                            || p.mailbox[mv.to() as usize] != 0
                            || (piece_type(p.mailbox[mv.from() as usize]) == PAWN
                                && mv.to() == p.ep)
                    })
                    .map(|m| m.raw())
                    .collect();
                got.sort_unstable();
                expected.sort_unstable();
                assert_eq!(got, expected, "generate_noisy mismatch at {}", p.to_fen());
            }
        }
    }
}
