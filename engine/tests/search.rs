//! Search behaviour tests: mates, stalemate, and move legality invariants.

use pawnstorm_engine::board::{generate_legal, Move, MoveList, Position};
use pawnstorm_engine::eval::ClassicalEval;
use pawnstorm_engine::rng::Rng;
use pawnstorm_engine::search::tt::{MATE_SCORE, MATE_THRESHOLD};
use pawnstorm_engine::search::{Limits, Searcher};

fn search(fen: &str, depth: u32) -> (String, i32, Vec<String>) {
    let mut pos = Position::from_fen(fen).expect("valid fen");
    let mut searcher = Searcher::new(16);
    let mut eval = ClassicalEval;
    let result = searcher.search(
        &mut pos,
        &Limits {
            depth: Some(depth),
            ..Default::default()
        },
        &mut eval,
        &mut |_| {},
    );
    (
        format!("{:?}", result.best_move),
        result.score,
        result.pv.iter().map(|m| format!("{m:?}")).collect(),
    )
}

#[test]
fn finds_back_rank_mate_in_one() {
    let (mv, score, _) = search("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", 3);
    assert_eq!(mv, "a1a8");
    assert!(score >= MATE_THRESHOLD, "score {score} should be mate");
}

#[test]
fn finds_fools_mate() {
    let (mv, score, _) = search("rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq g3 0 2", 3);
    assert_eq!(mv, "d8h4");
    assert!(score >= MATE_THRESHOLD, "score {score} should be mate");
}

#[test]
fn checkmate_scores_mate() {
    let (mv, score, _) = search("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", 2);
    assert_eq!(mv, "a1a1", "no move should be returned in a mated position");
    assert!(score <= -MATE_THRESHOLD, "score {score} should be mated");
}

#[test]
fn stalemate_scores_draw() {
    let (mv, score, pv) = search("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", 2);
    assert_eq!(mv, "a1a1");
    assert_eq!(score, 0);
    assert!(pv.is_empty());
}

#[test]
fn pv_moves_are_legal() {
    let fens = [
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    ];
    for fen in fens {
        let mut pos = Position::from_fen(fen).unwrap();
        let mut searcher = Searcher::new(16);
        let mut eval = ClassicalEval;
        let result = searcher.search(
            &mut pos,
            &Limits {
                depth: Some(5),
                ..Default::default()
            },
            &mut eval,
            &mut |_| {},
        );
        // Replay the PV and ensure every move is legal in sequence.
        let mut replay = pos;
        for mv in &result.pv {
            let mut legal = MoveList::new();
            generate_legal(&replay, &mut legal);
            assert!(
                legal.contains(*mv),
                "PV move {mv:?} is illegal in {}",
                replay.to_fen()
            );
            replay.make_move(*mv);
        }
    }
}

#[test]
fn best_move_is_legal_in_random_positions() {
    let mut rng = Rng::new(12345);
    let mut pos = Position::startpos();
    let mut searcher = Searcher::new(8);
    let mut eval = ClassicalEval;
    for _ in 0..40 {
        let mut legal = MoveList::new();
        generate_legal(&pos, &mut legal);
        if legal.is_empty() {
            pos = Position::startpos();
            continue;
        }
        // Search a few plies in the current position.
        let mut search_pos = pos;
        let result = searcher.search(
            &mut search_pos,
            &Limits {
                depth: Some(3),
                ..Default::default()
            },
            &mut eval,
            &mut |_| {},
        );
        assert!(
            legal.contains(result.best_move),
            "search returned illegal move {:?} in {}",
            result.best_move,
            pos.to_fen()
        );
        // Then play a random legal move to reach a new position.
        let mv = legal.get(rng.below(legal.len() as u32) as usize);
        pos.make_move(mv);
    }
}

#[test]
fn mate_score_is_distance_adjusted() {
    // Mate in one: the score must be MATE - 1 plies away, i.e. close to MATE.
    let (_, score, _) = search("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", 2);
    assert!(score >= MATE_SCORE - 2, "score {score}");
    assert!(score <= MATE_SCORE);
}

#[test]
fn root_move_restriction_limits_the_search() {
    let mut pos = Position::startpos();
    let mut searcher = Searcher::new(8);
    let mut eval = ClassicalEval;
    let e2e4 = Move::new(12, 28); // e2e4
    searcher.set_root_moves(Some(vec![e2e4]));
    let result = searcher.search(
        &mut pos,
        &Limits {
            depth: Some(4),
            ..Default::default()
        },
        &mut eval,
        &mut |_| {},
    );
    assert_eq!(result.best_move, e2e4);
    assert_eq!(result.pv.first().copied(), Some(e2e4));
    // The restriction persists only while set; clearing it restores all moves.
    searcher.set_root_moves(None);
    let result = searcher.search(
        &mut pos,
        &Limits {
            depth: Some(3),
            ..Default::default()
        },
        &mut eval,
        &mut |_| {},
    );
    assert!(!result.best_move.is_none());
}
