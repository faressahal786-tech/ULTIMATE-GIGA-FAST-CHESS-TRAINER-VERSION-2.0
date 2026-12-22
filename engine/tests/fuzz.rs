//! Aggressive randomized regression suite for the engine core.
//!
//! Every test is seeded deterministically, so any failure reproduces by
//! re-running the same test. This is the safety net for concurrent changes to
//! the board, move generation, search, the training-record format and NNUE
//! incremental evaluation.
//!
//! Coverage:
//! 1. `board_fuzz_*`: make/unmake restores the exact `Position` (every field,
//!    including the zobrist key) and the incremental key equals a
//!    from-scratch rebuild after every move; null moves roundtrip too.
//! 2. `movegen_fuzz_*`: every `generate_legal` move is unique, playable and
//!    leaves the king safe; `generate_noisy` is exactly the capture/promotion
//!    subset; legal generation agrees with brute-force pseudo-legal filtering
//!    and with `perft(1)`'s bulk counter.
//! 3. `search_fuzz_*`: depth-3 search returns a legal best move, every PV
//!    move is legal in sequence and the root position is left untouched.
//! 4. `record_fuzz_*`: `Record` byte roundtrip and `RecordWriter`/
//!    `RecordReader` roundtrip preserve every position's placement.
//! 5. `nnue_fuzz_*`: incremental accumulator state equals a full refresh
//!    through random pushes/pops (skipped when `data/random.psw` is absent).

use pawnstorm_engine::board::movegen::{generate_pseudo_legal, is_legal};
use pawnstorm_engine::board::{
    generate_legal, generate_noisy, perft, piece_type, Move, MoveList, Position, Undo, KING, PAWN,
};
use pawnstorm_engine::data::{Record, RecordReader, RecordWriter};
use pawnstorm_engine::eval::{ClassicalEval, Evaluator, NnueEvaluator};
use pawnstorm_engine::rng::Rng;
use pawnstorm_engine::search::{Limits, Searcher};
use std::collections::HashSet;

// Fixed seeds: a failing case is always reproducible.
const SEED_BOARD: u64 = 0xB0A2_D5EE_D123_4567;
const SEED_MOVEGEN: u64 = 0x6E6E_5555_1234_ABCD;
const SEED_SEARCH: u64 = 0x5EA2_C123_4567_89AB;
const SEED_RECORD: u64 = 0x4EC0_D123_4567_89AB;
const SEED_NNUE: u64 = 0x6E0E_1234_5678_9ABC;

/// Starting points that reach castling, en passant, pins and promotions
/// quickly, mixed with the normal starting position.
const TRICKY_FENS: &[&str] = &[
    pawnstorm_engine::board::STARTPOS_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
    "8/8/8/8/k2pP2Q/8/8/4K3 b - e3 0 1",
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
];

fn pos(fen: &str) -> Position {
    Position::from_fen(fen).unwrap_or_else(|e| panic!("bad test fen {fen}: {e}"))
}

/// Random legal move, biased toward captures and promotions so games reach
/// sharp positions (checks, pins, promotions) quickly. Depends only on
/// `generate_legal`, so a buggy generator cannot derail the walk silently.
fn random_legal(rng: &mut Rng, p: &Position) -> Option<Move> {
    let mut legal = MoveList::new();
    generate_legal(p, &mut legal);
    if legal.is_empty() {
        return None;
    }
    if rng.below(2) == 0 {
        let mut sharp = MoveList::new();
        for mv in legal.iter() {
            if p.is_capture(mv) || mv.promo() != 0 {
                sharp.push(mv);
            }
        }
        if !sharp.is_empty() {
            return Some(sharp.get(rng.below(sharp.len() as u32) as usize));
        }
    }
    Some(legal.get(rng.below(legal.len() as u32) as usize))
}

/// Plays a random game from `start` and calls `visit` on every position,
/// including the starting one.
fn random_walk(rng: &mut Rng, start: &str, max_plies: usize, visit: &mut dyn FnMut(&Position)) {
    let mut p = pos(start);
    visit(&p);
    for _ in 0..max_plies {
        match random_legal(rng, &p) {
            Some(mv) => {
                p.make_move(mv);
                visit(&p);
            }
            None => break,
        }
    }
}

/// Rebuilds the position from its raw parts with a from-scratch zobrist key
/// and kings, and compares it with the incrementally maintained one.
fn rebuild(p: &Position) -> Position {
    Position::from_parts(
        p.pieces, p.colors, p.mailbox, p.side, p.castling, p.ep, p.halfmove, p.fullmove,
    )
}

// ---------------------------------------------------------------------------
// 1. Board fuzz: make/unmake restores the exact Position, key stays exact.
// ---------------------------------------------------------------------------

fn check_make_unmake(p: &mut Position, mv: Move) {
    let before = *p;
    let undo = p.make_move(mv);
    // The incremental zobrist key and king squares must match a from-scratch
    // rebuild (Position's == compares every field, key included).
    assert_eq!(
        rebuild(p),
        *p,
        "incremental state diverged after {mv:?} in {}",
        before.to_fen()
    );
    p.unmake_move(mv, undo);
    assert_eq!(*p, before, "unmake did not restore the position after {mv:?}");
}

#[test]
fn board_fuzz_make_unmake_and_zobrist_are_exact() {
    let mut rng = Rng::new(SEED_BOARD);
    let mut positions = 0u64;
    let mut checked_moves = 0u64;

    for game in 0..300usize {
        let mut p = pos(TRICKY_FENS[game % TRICKY_FENS.len()]);
        for ply in 0..100 {
            // FEN formatting/parsing is an independent path to the same
            // position (bitboards rebuilt from the mailbox, key recomputed).
            let reparsed = Position::from_fen(&p.to_fen()).expect("to_fen output parses");
            assert_eq!(reparsed, p, "FEN roundtrip mismatch at game {game} ply {ply}");
            positions += 1;

            // Null moves (used by search) must also roundtrip exactly.
            let mut nulled = p;
            let null_undo = nulled.make_null();
            assert_eq!(rebuild(&nulled), nulled, "null move key diverged in {}", p.to_fen());
            nulled.unmake_null(null_undo);
            assert_eq!(nulled, p, "unmake_null did not restore the position");

            let mut legal = MoveList::new();
            generate_legal(&p, &mut legal);
            if legal.is_empty() {
                break;
            }

            // Check every move in a subset of positions to bound the runtime.
            if game < 32 || ply % 5 == 0 {
                for mv in legal.iter() {
                    check_make_unmake(&mut p, mv);
                    checked_moves += 1;
                }
            }

            let mv = legal.get(rng.below(legal.len() as u32) as usize);
            check_make_unmake(&mut p, mv);
            checked_moves += 1;
            p.make_move(mv);
        }
    }

    assert!(
        positions > 5_000 && checked_moves > 20_000,
        "fuzz covered too little: {positions} positions, {checked_moves} moves"
    );
}

// ---------------------------------------------------------------------------
// 2. Movegen fuzz: legality, king safety and noisy-move exactness.
// ---------------------------------------------------------------------------

/// True when `mv` is a capture or a promotion, derived from the board alone
/// (independent of `generate_noisy` and of `Position::is_capture`).
fn noisy_by_board(p: &Position, mv: Move) -> bool {
    if mv.promo() != 0 {
        return true;
    }
    let from = mv.from() as usize;
    let to = mv.to() as usize;
    if p.mailbox[to] != 0 {
        return true;
    }
    // En passant: the victim sits behind the destination square.
    piece_type(p.mailbox[from]) == PAWN
        && mv.to() == p.ep
        && p.mailbox[if p.side as usize == 0 {
            to - 8
        } else {
            to + 8
        }] != 0
}

fn sorted_raw(list: &MoveList) -> Vec<u16> {
    let mut v: Vec<u16> = list.iter().map(|m| m.raw()).collect();
    v.sort_unstable();
    v
}

fn check_movegen(p: &Position) {
    let us = p.side as usize;
    let fen = p.to_fen();

    let mut legal = MoveList::new();
    generate_legal(p, &mut legal);

    // 2a. Every legal move is unique, playable, king-safe, never captures a
    // king, and make/unmake restores the position exactly.
    let mut seen = HashSet::new();
    for mv in legal.iter() {
        assert!(seen.insert(mv.raw()), "duplicate legal move {mv:?} in {fen}");
        let mut copy = *p;
        let undo = copy.make_move(mv);
        assert!(
            !copy.king_attacked(us),
            "legal move {mv:?} leaves the king in check in {fen}"
        );
        assert!(
            copy.pieces[KING - 1] & copy.colors[us ^ 1] != 0,
            "legal move {mv:?} captured the enemy king in {fen}"
        );
        assert_eq!(rebuild(&copy), copy, "key diverged after {mv:?} in {fen}");
        copy.unmake_move(mv, undo);
        assert_eq!(copy, *p, "unmake of {mv:?} changed the position in {fen}");
    }

    // 2b. generate_noisy is exactly the legal captures and promotions.
    let mut noisy = MoveList::new();
    generate_noisy(p, &mut noisy);
    let expected: Vec<u16> = legal
        .iter()
        .filter(|&mv| noisy_by_board(p, mv))
        .map(|m| m.raw())
        .collect();
    let mut expected = expected;
    expected.sort_unstable();
    assert_eq!(sorted_raw(&noisy), expected, "generate_noisy mismatch in {fen}");
    for mv in noisy.iter() {
        assert!(
            legal.contains(mv),
            "noisy move {mv:?} is not legal in {fen}"
        );
        // And playing it is really safe (generate_noisy is a separate path).
        let mut copy = *p;
        let undo = copy.make_move(mv);
        assert!(
            !copy.king_attacked(us),
            "noisy move {mv:?} leaves the king in check in {fen}"
        );
        copy.unmake_move(mv, undo);
        assert_eq!(copy, *p);
    }

    // 2c. Brute force: every pseudo-legal move, filtered by make/unmake and
    // king safety, must give exactly the legal list.
    let mut pseudo = MoveList::new();
    generate_pseudo_legal(p, &mut pseudo);
    let mut brute: Vec<u16> = pseudo
        .iter()
        .filter(|&mv| {
            let mut copy = *p;
            let undo = copy.make_move(mv);
            let ok = !copy.king_attacked(us);
            copy.unmake_move(mv, undo);
            ok
        })
        .map(|m| m.raw())
        .collect();
    brute.sort_unstable();
    assert_eq!(
        brute,
        sorted_raw(&legal),
        "generate_legal disagrees with brute-force filtering in {fen}"
    );

    // 2d. perft(1) uses a separate bulk counter (count_legal): it must agree
    // with the materialized legal list, and restore the position.
    let mut copy = *p;
    assert_eq!(
        perft(&mut copy, 1),
        legal.len() as u64,
        "perft(1) disagrees with the legal move count in {fen}"
    );
    assert_eq!(copy, *p, "perft(1) did not restore the position");
}

#[test]
fn movegen_fuzz_legal_and_noisy_are_consistent() {
    let mut rng = Rng::new(SEED_MOVEGEN);
    let mut positions = 0u64;
    for game in 0..120usize {
        random_walk(
            &mut rng,
            TRICKY_FENS[game % TRICKY_FENS.len()],
            90,
            &mut |p| {
                check_movegen(p);
                positions += 1;
            },
        );
    }
    assert!(positions > 5_000, "fuzz covered too few positions: {positions}");
}

/// `is_legal` (used by the GUI) must agree with membership in the legal list,
/// and must reject garbage moves.
#[test]
fn movegen_fuzz_is_legal_matches_generate_legal() {
    let mut rng = Rng::new(SEED_MOVEGEN ^ 0x15_1E6A1);
    let mut positions = 0u64;
    let mut moves = 0u64;
    for game in 0..20usize {
        let mut p = pos(TRICKY_FENS[game % TRICKY_FENS.len()]);
        for ply in 0..80 {
            if ply % 5 == 0 {
                let mut legal = MoveList::new();
                generate_legal(&p, &mut legal);
                let mut pseudo = MoveList::new();
                generate_pseudo_legal(&p, &mut pseudo);
                for mv in pseudo.iter() {
                    assert_eq!(
                        is_legal(&p, mv),
                        legal.contains(mv),
                        "is_legal disagrees for {mv:?} in {}",
                        p.to_fen()
                    );
                    moves += 1;
                }
                assert!(!is_legal(&p, Move::NONE));
                assert!(!is_legal(&p, Move::new(0, 0)));
                positions += 1;
            }
            match random_legal(&mut rng, &p) {
                Some(mv) => {
                    p.make_move(mv);
                }
                None => break,
            }
        }
    }
    assert!(positions > 100 && moves > 3_000);
}

// ---------------------------------------------------------------------------
// 3. Search invariants fuzz: legal best move and legal PV.
// ---------------------------------------------------------------------------

fn check_search(searcher: &mut Searcher, eval: &mut ClassicalEval, p: &Position) {
    let mut legal = MoveList::new();
    generate_legal(p, &mut legal);

    let mut search_pos = *p;
    let result = searcher.search(
        &mut search_pos,
        &Limits {
            depth: Some(3),
            ..Default::default()
        },
        eval,
        &mut |_| {},
    );

    assert_eq!(search_pos, *p, "search did not restore the root position");
    if legal.is_empty() {
        // Mated or stalemated: no move may be reported.
        assert!(
            result.best_move.is_none(),
            "search returned {:?} with no legal moves in {}",
            result.best_move,
            p.to_fen()
        );
        assert!(result.pv.is_empty(), "search returned a PV with no legal moves");
        return;
    }
    assert!(
        legal.contains(result.best_move),
        "search returned illegal best move {:?} in {}",
        result.best_move,
        p.to_fen()
    );

    // Replay the PV: every move must be legal in sequence.
    let mut replay = *p;
    for mv in &result.pv {
        let mut legal_here = MoveList::new();
        generate_legal(&replay, &mut legal_here);
        assert!(
            legal_here.contains(*mv),
            "PV move {mv:?} is illegal in {}",
            replay.to_fen()
        );
        replay.make_move(*mv);
    }
    if let Some(first) = result.pv.first() {
        assert_eq!(*first, result.best_move, "PV does not start with the best move");
    }
}

#[test]
fn search_fuzz_best_move_and_pv_are_legal() {
    let mut rng = Rng::new(SEED_SEARCH);
    let mut searcher = Searcher::new(8);
    let mut eval = ClassicalEval;
    let mut searched = 0u64;

    for game in 0..16usize {
        let mut p = pos(TRICKY_FENS[game % TRICKY_FENS.len()]);
        for ply in 0..40 {
            if ply % 4 == 0 && searched < 24 {
                check_search(&mut searcher, &mut eval, &p);
                searched += 1;
            }
            match random_legal(&mut rng, &p) {
                Some(mv) => {
                    p.make_move(mv);
                }
                None => break,
            }
        }
    }
    assert!(searched >= 8, "fuzz searched too few positions: {searched}");
}

// ---------------------------------------------------------------------------
// 4. Record fuzz: serialization preserves the position.
// ---------------------------------------------------------------------------

#[test]
fn record_fuzz_bytes_and_stream_roundtrip() {
    let mut rng = Rng::new(SEED_RECORD);
    let mut records: Vec<Record> = Vec::new();

    for game in 0..60usize {
        let mut p = pos(TRICKY_FENS[game % TRICKY_FENS.len()]);
        for _ in 0..50 {
            let mut legal = MoveList::new();
            generate_legal(&p, &mut legal);
            if legal.is_empty() {
                break;
            }
            let mv = legal.get(rng.below(legal.len() as u32) as usize);
            let best = legal.get(rng.below(legal.len() as u32) as usize);
            let rec = Record::from_position(
                &p,
                mv,
                best,
                rng.next_u32() as i16,
                rng.next_u32() as u8,
                [1i8, 0, -1][rng.below(3) as usize],
                rng.next_u32() as u8,
                rng.next_u32(),
            );

            // Byte roundtrip is lossless.
            let bytes = rec.to_bytes();
            let back = Record::from_bytes(&bytes);
            assert_eq!(back, rec);

            // The stored placement must rebuild the exact board state (the
            // halfmove/fullmove counters are deliberately not stored).
            let expected = Position::from_parts(
                p.pieces, p.colors, p.mailbox, p.side, p.castling, p.ep, 0, 1,
            );
            assert_eq!(
                back.position(),
                expected,
                "record position mismatch for {}",
                p.to_fen()
            );

            records.push(rec);
            p.make_move(mv);
        }
    }
    assert!(records.len() > 500, "record fuzz covered too little");

    // Stream roundtrip, mixing the single and batched writers.
    let mut stream = Vec::new();
    {
        let mut w = RecordWriter::new(&mut stream).unwrap();
        for (i, rec) in records.iter().enumerate() {
            if i % 3 == 0 {
                w.write_all(std::slice::from_ref(rec)).unwrap();
            } else {
                w.write(rec).unwrap();
            }
        }
        w.flush().unwrap();
    }
    let mut batched = Vec::new();
    {
        let mut w = RecordWriter::new(&mut batched).unwrap();
        w.write_all(&records).unwrap();
    }
    assert_eq!(stream, batched, "write and write_all produced different bytes");

    let mut r = RecordReader::new(&stream[..]).unwrap();
    for rec in &records {
        assert_eq!(r.next().unwrap().as_ref(), Some(rec));
    }
    assert!(r.next().unwrap().is_none(), "reader produced trailing records");
}

// ---------------------------------------------------------------------------
// 5. NNUE fuzz: incremental accumulator equals a full refresh.
// ---------------------------------------------------------------------------

#[test]
fn nnue_fuzz_incremental_matches_refresh() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("engine dir has a parent")
        .join("data")
        .join("random.psw");
    if !path.exists() {
        eprintln!("skipping NNUE fuzz: {} not found", path.display());
        return;
    }
    let path = path.to_str().expect("utf-8 path");
    // The fixture is optional and owned by the training pipeline: skip when it
    // is absent or written in a format this build no longer reads (the .psw
    // format is migrated by the NNUE work, which regenerates data separately).
    let mut inc = match NnueEvaluator::from_file(path) {
        Ok(ev) => ev,
        Err(err) => {
            eprintln!("skipping NNUE fuzz: cannot load {path}: {err}");
            return;
        }
    };
    // `inc` keeps an incremental accumulator; `fresh` always refreshes from
    // scratch (its stack stays empty), so it is the reference.
    let fresh = match NnueEvaluator::from_file(path) {
        Ok(ev) => ev,
        Err(err) => {
            eprintln!("skipping NNUE fuzz: cannot load {path} twice: {err}");
            return;
        }
    };

    // Scripted lines that force en passant, promotion and castling through
    // push/pop, where random walks might not reach them.
    let scripted: &[(&str, &[Move])] = &[
        ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", &[Move::new(36, 43)]),
        ("4k3/1P6/8/8/8/8/8/4K3 w - - 0 1", &[Move::with_promo(49, 57, 5)]),
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", &[Move::new(4, 6), Move::new(60, 58)]),
    ];
    for &(fen, line) in scripted {
        let mut p = pos(fen);
        let mut stack: Vec<(Move, Undo)> = Vec::new();
        assert_eq!(inc.evaluate(&p), fresh.evaluate(&p), "diverged at {fen}");
        for &mv in line {
            inc.push(&p, mv);
            let undo = p.make_move(mv);
            stack.push((mv, undo));
            assert_eq!(
                inc.evaluate(&p),
                fresh.evaluate(&p),
                "incremental eval diverged after {mv:?} from {fen}"
            );
        }
        while let Some((mv, undo)) = stack.pop() {
            p.unmake_move(mv, undo);
            inc.pop();
            assert_eq!(
                inc.evaluate(&p),
                fresh.evaluate(&p),
                "incremental eval diverged after pop of {mv:?}"
            );
        }
    }

    // Random pushes and pops; settle and compare at every node.
    let mut rng = Rng::new(SEED_NNUE);
    for game in 0..8usize {
        let mut p = pos(TRICKY_FENS[game % TRICKY_FENS.len()]);
        let mut stack: Vec<(Move, Undo)> = Vec::new();
        for step in 0..80 {
            assert_eq!(
                inc.evaluate(&p),
                fresh.evaluate(&p),
                "incremental eval diverged at {} (game {game} step {step})",
                p.to_fen()
            );
            // Pop back at random (and regularly) so the stack is exercised
            // in both directions.
            if !stack.is_empty() && (step % 7 == 6 || rng.below(5) == 0) {
                let (mv, undo) = stack.pop().unwrap();
                p.unmake_move(mv, undo);
                inc.pop();
                continue;
            }
            match random_legal(&mut rng, &p) {
                Some(mv) => {
                    inc.push(&p, mv);
                    let undo = p.make_move(mv);
                    stack.push((mv, undo));
                }
                None => break,
            }
        }
        while let Some((mv, undo)) = stack.pop() {
            p.unmake_move(mv, undo);
            inc.pop();
            assert_eq!(inc.evaluate(&p), fresh.evaluate(&p));
        }
    }

    // And a real search through the NNUE push/pop path.
    let mut searcher = Searcher::new(8);
    let mut p = pos(TRICKY_FENS[1]);
    let result = searcher.search(
        &mut p,
        &Limits {
            depth: Some(2),
            ..Default::default()
        },
        &mut inc,
        &mut |_| {},
    );
    let mut legal = MoveList::new();
    generate_legal(&p, &mut legal);
    assert!(legal.contains(result.best_move));
    assert_eq!(inc.evaluate(&p), fresh.evaluate(&p));
}
