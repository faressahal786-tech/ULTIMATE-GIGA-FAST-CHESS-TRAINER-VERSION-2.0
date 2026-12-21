# Pawnstorm GUI UX contract

Goal: the native app must be **discoverable without instructions** and feature-rich.
Interfaces shared by parallel agents (keep them exactly):

## board_widget.rs
```rust
pub enum BoardResponse { None, Click(u8), RightClick(u8), Drag { from: u8, to: u8 } }
pub struct BoardState {
    pub selected: Option<u8>,
    pub legal_targets: Vec<u8>,
    pub last_move: Option<(u8, u8)>,
    pub check_square: Option<u8>,
    pub flipped: bool,
    pub hint_move: Option<(u8, u8)>,   // arrow to draw
}
```

## san.rs (engine crate)
```rust
pub fn move_to_san(pos: &Position, mv: Move) -> String;
pub fn moves_to_pgn(start: &Position, moves: &[Move]) -> String;
```

## game.rs additions
```rust
pub fn moves_from_to(&self, from: u8, to: u8) -> Vec<Move>;
pub fn history_san(&self) -> Vec<String>;
pub fn to_pgn(&self) -> String;
pub fn captured_pieces(&self) -> ([u32; 6], [u32; 6]); // (by white, by black), pawn..king
pub fn material_balance(&self) -> i32;                 // centipawns, player's perspective
```

## Ownership
| agent | files |
|---|---|
| app UX | `engine/src/gui/app.rs`, `engine/src/gui/settings.rs` (new) |
| board | `engine/src/gui/board_widget.rs`, `engine/src/gui/pieces.rs` |
| features | `engine/src/san.rs`, `engine/src/gui/game.rs` |

Rules: only edit owned files; keep existing tests green; no GPU use; the crate may
temporarily not compile while others edit - retry and fix only your own files.
