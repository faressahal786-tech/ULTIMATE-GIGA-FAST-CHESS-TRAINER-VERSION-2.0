//! Tests for SAN generation, PGN export and the game helpers built on them.

use pawnstorm_engine::board::{
    generate_legal, make_square, Move, MoveList, Position, BISHOP, KNIGHT, PAWN, QUEEN, ROOK,
};
use pawnstorm_engine::gui::game::{Game, GameStatus, PlayerSide};
use pawnstorm_engine::san::{move_to_san, moves_to_pgn};

fn pos(fen: &str) -> Position {
    Position::from_fen(fen).expect("valid FEN")
}

fn sq(file: u8, rank: u8) -> u8 {
    make_square(file, rank)
}

/// Error message from a PGN import that must fail.
fn import_err(pgn: &str) -> String {
    match Game::from_pgn(pgn) {
        Ok(_) => panic!("expected PGN import to fail: {pgn}"),
        Err(err) => err,
    }
}

/// First legal move from `from` to `to`. Move generation lists the queen
/// promotion first, so promotion tests get a queen.
fn find(pos: &Position, from: u8, to: u8) -> Move {
    let mut list = MoveList::new();
    generate_legal(pos, &mut list);
    let mv = list
        .iter()
        .find(|mv| mv.from() == from && mv.to() == to)
        .unwrap_or_else(|| panic!("no legal move {from}->{to} in {pos}"));
    mv
}

#[test]
fn opening_sequence() {
    let mut p = Position::startpos();
    let mut sans = Vec::new();
    for (from, to) in [(12u8, 28u8), (52, 36), (6, 21), (57, 42), (5, 33)] {
        let mv = find(&p, from, to);
        sans.push(move_to_san(&p, mv));
        p.make_move(mv);
    }
    assert_eq!(sans, ["e4", "e5", "Nf3", "Nc6", "Bb5"]);
}

#[test]
fn castling_both_sides() {
    let p = pos("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
    assert_eq!(move_to_san(&p, find(&p, sq(4, 0), sq(6, 0))), "O-O");
    assert_eq!(move_to_san(&p, find(&p, sq(4, 0), sq(2, 0))), "O-O-O");
}

#[test]
fn castling_with_check() {
    // The rook lands on f1 and checks the king on f8.
    let p = pos("5k2/8/8/8/8/8/8/4K2R w K - 0 1");
    assert_eq!(move_to_san(&p, find(&p, sq(4, 0), sq(6, 0))), "O-O+");
}

#[test]
fn promotion_with_check() {
    let p = pos("7k/4P3/8/8/8/8/8/4K3 w - - 0 1");
    let mv = find(&p, sq(4, 6), sq(4, 7));
    assert_eq!(mv.promo() as usize, QUEEN);
    assert_eq!(move_to_san(&p, mv), "e8=Q+");
}

#[test]
fn capture_promotion() {
    let p = pos("3r3k/4P3/8/8/8/8/8/4K3 w - - 0 1");
    assert_eq!(
        move_to_san(&p, find(&p, sq(4, 6), sq(3, 7))),
        "exd8=Q+"
    );
}

#[test]
fn fools_mate_ends_with_mate_suffix() {
    let mut p = Position::startpos();
    let mut last = String::new();
    for (from, to) in [(13u8, 21u8), (52, 36), (14, 30), (59, 31)] {
        let mv = find(&p, from, to);
        last = move_to_san(&p, mv);
        p.make_move(mv);
    }
    assert_eq!(last, "Qh4#");
}

#[test]
fn disambiguation_by_file() {
    // Knights on d3 and f3 can both reach e5.
    let p = pos("4k3/8/8/8/8/3N1N2/8/4K3 w - - 0 1");
    assert_eq!(move_to_san(&p, find(&p, sq(3, 2), sq(4, 4))), "Nde5");
    assert_eq!(move_to_san(&p, find(&p, sq(5, 2), sq(4, 4))), "Nfe5");
}

#[test]
fn disambiguation_by_rank() {
    // Rooks on a1 and a5 can both reach a3.
    let p = pos("4k3/8/8/R7/8/8/8/R3K3 w - - 0 1");
    assert_eq!(move_to_san(&p, find(&p, sq(0, 0), sq(0, 2))), "R1a3");
    assert_eq!(move_to_san(&p, find(&p, sq(0, 4), sq(0, 2))), "R5a3");
}

#[test]
fn pgn_has_headers_and_result() {
    let start = Position::startpos();
    let mut p = start;
    let mut moves = Vec::new();
    for (from, to) in [(13u8, 21u8), (52, 36), (14, 30), (59, 31)] {
        let mv = find(&p, from, to);
        p.make_move(mv);
        moves.push(mv);
    }
    let pgn = moves_to_pgn(&start, &moves);
    assert!(pgn.contains("[Event \"Pawnstorm game\"]"), "{pgn}");
    assert!(pgn.contains("[Site \"-\"]"), "{pgn}");
    assert!(pgn.contains("[Date "), "{pgn}");
    assert!(pgn.contains("[Round \"-\"]"), "{pgn}");
    assert!(pgn.contains("[White "), "{pgn}");
    assert!(pgn.contains("[Black "), "{pgn}");
    assert!(pgn.contains("[Result \"0-1\"]"), "{pgn}");
    assert!(pgn.contains("1. f3 e5 2. g4 Qh4# 0-1"), "{pgn}");
}

#[test]
fn pgn_numbering_starts_with_black() {
    // After 1. e4 it is black's turn in move 1.
    let start = pos("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
    let mv = find(&start, sq(4, 6), sq(4, 4)); // e7e5
    let pgn = moves_to_pgn(&start, &[mv]);
    assert!(pgn.contains("1... e5"), "{pgn}");
}

#[test]
fn moves_from_to_finds_promotions() {
    let p = pos("7k/4P3/8/8/8/8/8/4K3 w - - 0 1");
    let game = Game::from_position(p, true);
    let promotions = game.moves_from_to(sq(4, 6), sq(4, 7));
    assert_eq!(promotions.len(), 4);
    let mut promos: Vec<u8> = promotions.iter().map(|mv| mv.promo()).collect();
    promos.sort_unstable();
    assert_eq!(
        promos,
        [KNIGHT as u8, BISHOP as u8, ROOK as u8, QUEEN as u8]
    );
}

#[test]
fn moves_from_to_matches_the_opening_move() {
    let game = Game::new(PlayerSide::White);
    assert_eq!(game.moves_from_to(12, 28), vec![Move::new(12, 28)]);
    assert!(game.moves_from_to(12, 29).is_empty());
}

#[test]
fn game_history_san() {
    let mut game = Game::new(PlayerSide::White);
    for (from, to) in [(12u8, 28u8), (52, 36), (6, 21), (57, 42), (5, 33)] {
        let mv = find(game.position(), from, to);
        game.push_move(mv);
    }
    assert_eq!(game.history_san(), ["e4", "e5", "Nf3", "Nc6", "Bb5"]);
}

#[test]
fn captured_pieces_counts_regular_captures() {
    let mut game = Game::new(PlayerSide::White);
    // 1. e4 d5 2. exd5 Qxd5
    for (from, to) in [(12u8, 28u8), (51, 35), (28, 35), (59, 35)] {
        let mv = find(game.position(), from, to);
        game.push_move(mv);
    }
    let (by_white, by_black) = game.captured_pieces();
    assert_eq!(by_white[PAWN - 1], 1);
    assert_eq!(by_black[PAWN - 1], 1);
    assert_eq!(by_white.iter().sum::<u32>(), 1);
    assert_eq!(by_black.iter().sum::<u32>(), 1);
}

#[test]
fn captured_pieces_counts_en_passant() {
    let mut game = Game::new(PlayerSide::White);
    // 1. e4 a6 2. e5 d5 3. exd6 e.p.
    for (from, to) in [(12u8, 28u8), (48, 40), (28, 36), (51, 35), (36, 43)] {
        let mv = find(game.position(), from, to);
        game.push_move(mv);
    }
    let (by_white, by_black) = game.captured_pieces();
    assert_eq!(by_white[PAWN - 1], 1);
    assert_eq!(by_black, [0; 6]);
}

#[test]
fn material_balance_is_from_the_players_perspective() {
    let mut game = Game::new(PlayerSide::White);
    assert_eq!(game.material_balance(), 0);
    // 1. e4 d5 2. exd5: white is a pawn up.
    for (from, to) in [(12u8, 28u8), (51, 35), (28, 35)] {
        let mv = find(game.position(), from, to);
        game.push_move(mv);
    }
    assert_eq!(game.material_balance(), 100);
    let black_game = Game::from_position(*game.position(), false);
    assert_eq!(black_game.material_balance(), -100);
}

#[test]
fn game_to_pgn_reports_mate_and_draws() {
    // Fool's mate.
    let mut game = Game::new(PlayerSide::White);
    for (from, to) in [(13u8, 21u8), (52, 36), (14, 30), (59, 31)] {
        let mv = find(game.position(), from, to);
        game.push_move(mv);
    }
    let pgn = game.to_pgn();
    assert!(pgn.contains("[Result \"0-1\"]"), "{pgn}");
    assert!(pgn.contains("Qh4#"), "{pgn}");

    // Knights shuffle back and forth: threefold repetition.
    let mut draw_game = Game::new(PlayerSide::White);
    for (from, to) in [(6u8, 21u8), (62, 45), (21, 6), (45, 62)]
        .into_iter()
        .cycle()
        .take(8)
    {
        let mv = find(draw_game.position(), from, to);
        draw_game.push_move(mv);
    }
    assert!(matches!(draw_game.status(), GameStatus::Draw(_)));
    let draw_pgn = draw_game.to_pgn();
    assert!(draw_pgn.contains("[Result \"1/2-1/2\"]"), "{draw_pgn}");
}

#[test]
fn pgn_roundtrip_preserves_the_game() {
    let mut game = Game::new(PlayerSide::White);
    for (from, to) in [(12u8, 28u8), (52, 36), (6, 21), (57, 42), (5, 33)] {
        let mv = find(game.position(), from, to);
        game.push_move(mv);
    }
    let pgn = game.to_pgn();
    let imported = Game::from_pgn(&pgn).expect("our own PGN export must import");
    assert_eq!(imported.history_san(), game.history_san());
    assert_eq!(imported.position().to_fen(), game.position().to_fen());
    assert!(!imported.flipped());
}

#[test]
fn pgn_import_skips_comments_variations_and_annotations() {
    let pgn = r#"
[Event "Import test"]
[Site "?"]
[Result "1-0"]

1. e4 {king pawn} e5 (1... c5 2. Nf3 {sicilian} d6) 2. Nf3 $1 Nc6 3. Bb5 a6! 4. Ba4 1-0
"#;
    let game = Game::from_pgn(pgn).expect("valid PGN");
    assert_eq!(
        game.history_san(),
        ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4"]
    );
}

#[test]
fn pgn_import_uses_the_fen_header() {
    let pgn = "[Event \"From a FEN\"]\n\
               [FEN \"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1\"]\n\
               \n\
               1... e5 2. Nf3 Nc6 *";
    let game = Game::from_pgn(pgn).expect("valid PGN");
    assert_eq!(game.history_san(), ["e5", "Nf3", "Nc6"]);
    assert!(!game.flipped(), "PGN import is always unflipped");
}

#[test]
fn pgn_import_accepts_uci_tokens() {
    let game = Game::from_pgn("1. e2e4 e7e5 2. g1f3").expect("valid PGN");
    assert_eq!(game.history_san(), ["e4", "e5", "Nf3"]);
}

#[test]
fn pgn_import_normalizes_castling_zeros() {
    let pgn = "[FEN \"r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1\"]\n\n1. 0-0 0-0-0";
    let game = Game::from_pgn(pgn).expect("valid PGN");
    assert_eq!(game.history_san(), ["O-O", "O-O-O"]);
}

#[test]
fn pgn_import_rejects_an_illegal_move() {
    let err = import_err("1. e4 e5 2. Nf6");
    assert!(err.contains("Nf6"), "{err}");
}

#[test]
fn pgn_import_reports_an_ambiguous_move() {
    // Both knights can reach e5, so `Ne5` needs disambiguation.
    let pgn = "[FEN \"4k3/8/8/8/8/3N1N2/8/4K3 w - - 0 1\"]\n\n1. Ne5";
    let err = import_err(pgn);
    assert!(err.contains("ambiguous"), "{err}");
}

#[test]
fn pgn_import_rejects_a_bad_fen_header() {
    let err = import_err("[FEN \"not a fen\"]\n\n1. e4");
    assert!(err.contains("FEN"), "{err}");
}
