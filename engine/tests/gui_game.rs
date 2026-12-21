//! Tests for the game state layer of the native UI.

use pawnstorm_engine::board::{Move, Position};
use pawnstorm_engine::gui::game::{Game, GameStatus, PlayerSide};

// Square indices: a1 = 0, b1 = 1, ..., h8 = 63.
const E2: u8 = 12;
const E3: u8 = 20;
const E4: u8 = 28;
const F2: u8 = 13;
const F3: u8 = 21;
const G1: u8 = 6;
const G2: u8 = 14;
const G4: u8 = 30;
const E7: u8 = 52;
const E5: u8 = 36;
const D8: u8 = 59;
const H4: u8 = 31;
const G8: u8 = 62;
const F6: u8 = 45;

#[test]
fn play_and_undo_restores_startpos() {
    let start = Position::startpos().to_fen();
    let mut game = Game::new(PlayerSide::White);

    assert_eq!(game.try_play(E2, E4), Some(Move::new(E2, E4))); // 1.e4
    game.push_move(Move::new(E7, E5)); // 1...e5
    assert_eq!(game.try_play(G1, F3), Some(Move::new(G1, F3))); // 2.Nf3
    assert_eq!(game.history().len(), 3);

    game.undo_to_player();

    assert!(game.player_turn(), "undo must leave the player on move");
    assert_eq!(game.position().to_fen(), start);
    assert!(game.history().is_empty());
}

#[test]
fn undo_after_engine_reply_takes_back_the_round() {
    let mut game = Game::new(PlayerSide::White);
    game.try_play(E2, E4);
    game.push_move(Move::new(E7, E5));
    assert_eq!(game.history().len(), 2);

    game.undo_to_player();

    assert!(game.player_turn());
    assert_eq!(game.position().to_fen(), Position::startpos().to_fen());
    assert!(game.history().is_empty());
}

#[test]
fn fools_mate_is_checkmate() {
    let mut game = Game::new(PlayerSide::White);

    assert!(game.try_play(F2, F3).is_some()); // 1.f3
    game.push_move(Move::new(E7, E5)); // 1...e5
    assert!(game.try_play(G2, G4).is_some()); // 2.g4
    game.push_move(Move::new(D8, H4)); // 2...Qh4#

    assert_eq!(game.status(), GameStatus::Checkmate(1)); // black wins
}

#[test]
fn stalemate_is_detected() {
    let pos = Position::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1").unwrap();
    let game = Game::from_position(pos, true);
    assert_eq!(game.status(), GameStatus::Stalemate);
}

#[test]
fn king_vs_king_is_a_draw() {
    let pos = Position::from_fen("k7/8/8/8/8/8/8/K7 w - - 0 1").unwrap();
    let game = Game::from_position(pos, true);
    assert!(matches!(game.status(), GameStatus::Draw(_)));
}

#[test]
fn threefold_repetition_is_a_draw() {
    let mut game = Game::new(PlayerSide::White);
    // Ng1f3 Ng8f6 Ng1 back Ng8 back, twice.
    for (from, to) in [(G1, F3), (G8, F6), (F3, G1), (F6, G8)].into_iter().cycle().take(8) {
        game.push_move(Move::new(from, to));
    }
    assert_eq!(
        game.status(),
        GameStatus::Draw("threefold repetition".to_string())
    );
}

#[test]
fn fifty_move_rule_is_a_draw() {
    let pos = Position::from_fen("k7/8/8/8/8/8/8/KQ6 w - - 100 60").unwrap();
    let game = Game::from_position(pos, true);
    assert_eq!(game.status(), GameStatus::Draw("50-move rule".to_string()));
}

#[test]
fn legal_targets_from_e2() {
    let game = Game::new(PlayerSide::White);
    assert_eq!(game.legal_targets(E2), vec![E3, E4]);
}

#[test]
fn push_move_ignores_an_illegal_move() {
    let mut game = Game::new(PlayerSide::White);
    let before = game.position().to_fen();

    game.push_move(Move::new(E2, E5));

    assert_eq!(game.position().to_fen(), before);
    assert!(game.history().is_empty());
}

#[test]
fn reset_restores_the_start_position() {
    let mut game = Game::new(PlayerSide::White);
    game.try_play(E2, E4);
    game.reset();
    assert_eq!(game.position().to_fen(), Position::startpos().to_fen());
    assert!(game.history().is_empty());
    assert!(game.player_turn());
}

#[test]
fn black_player_starts_flipped() {
    let mut game = Game::new(PlayerSide::Black);
    assert!(game.flipped());
    assert!(!game.player_turn()); // white moves first
    game.flip();
    assert!(!game.flipped());
}

#[test]
fn undo_then_redo_replays_moves_in_order() {
    let mut game = Game::new(PlayerSide::White);
    game.try_play(E2, E4);
    game.push_move(Move::new(E7, E5));
    let after_two = game.position().to_fen();

    assert!(!game.can_redo());
    game.undo_to_player();
    assert!(game.can_redo());
    assert_eq!(game.position().to_fen(), Position::startpos().to_fen());

    assert!(game.redo()); // 1. e4
    assert_eq!(game.history_san(), ["e4"]);
    assert!(game.redo()); // 1... e5
    assert_eq!(game.history_san(), ["e4", "e5"]);
    assert_eq!(game.position().to_fen(), after_two);
    assert!(!game.can_redo());
    assert!(!game.redo());
}

#[test]
fn a_new_move_clears_the_redo_stack() {
    let mut game = Game::new(PlayerSide::White);
    game.try_play(E2, E4);
    game.push_move(Move::new(E7, E5));
    game.undo_to_player();
    assert!(game.can_redo());

    game.try_play(E2, E4);

    assert!(!game.can_redo());
    assert!(!game.redo());
    assert_eq!(game.history_san(), ["e4"]);
}

#[test]
fn pgn_import_sets_up_a_white_player() {
    let game = Game::from_pgn("1. e4 e5 2. Nf3").expect("valid PGN");
    assert!(!game.flipped());
    assert_eq!(game.history_san(), ["e4", "e5", "Nf3"]);
    assert!(!game.player_turn()); // black is to move after three plies
}
