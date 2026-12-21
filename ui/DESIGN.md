# Pawnstorm native UI - design and file ownership

Native desktop chess UI built with **egui/eframe 0.38** (crates.io is reachable).
Zero external assets: pieces are drawn with a font glyph fallback (Segoe UI
Symbol on Windows) or plain letters.

Run: `cargo run -p pawnstorm-ui --release` (or `run-ui.cmd`).

## Layout

- Left: the board (square, aspect 1:1, sized to the panel).
- Right side panel: status, engine info (depth, score, PV), move list,
  controls (New game, Undo, Hint, Flip, depth slider, weights path).

## Module interfaces (DO NOT change signatures without updating DESIGN.md)

### pieces.rs
```rust
pub struct PieceSet { /* owns font family name */ }
impl PieceSet {
    pub fn new(ctx: &egui::Context) -> Self;            // installs chess glyph font fallback
    pub fn glyph(piece: u8) -> char;                    // solid glyph per piece type
    pub fn draw_piece(&self, painter: &egui::Painter, center: egui::Pos2, size: f32, piece: u8);
}
```

### board_widget.rs
```rust
#[derive(Default, Clone)]
pub struct BoardState {
    pub selected: Option<u8>,
    pub legal_targets: Vec<u8>,
    pub last_move: Option<(u8, u8)>,
    pub check_square: Option<u8>,
    pub flipped: bool,
}
pub enum BoardResponse { None, Click(u8) }
pub fn square_rect(board_rect: egui::Rect, sq: u8, flipped: bool) -> egui::Rect;
pub fn square_at(board_rect: egui::Rect, pos: egui::Pos2, flipped: bool) -> Option<u8>;
pub fn show_board(
    ui: &mut egui::Ui,
    pos: &pawnstorm_engine::board::Position,
    state: &BoardState,
    pieces: &PieceSet,
    size: f32,
) -> BoardResponse;
```

### game.rs
```rust
pub enum PlayerSide { White, Black }
pub enum GameStatus { Ongoing, Checkmate(usize), Stalemate, Draw(String) }
pub struct Game { /* Position, history, player side, flip */ }
impl Game {
    pub fn new(player: PlayerSide) -> Self;
    pub fn reset(&mut self);
    pub fn position(&self) -> &Position;
    pub fn player_turn(&self) -> bool;
    pub fn legal_moves(&self) -> Vec<Move>;
    pub fn legal_targets(&self, from: u8) -> Vec<u8>;
    pub fn try_play(&mut self, from: u8, to: u8) -> Option<Move>; // queening by default
    pub fn push_move(&mut self, mv: Move);
    pub fn undo_to_player(&mut self);   // back to the player's turn
    pub fn flipped(&self) -> bool;
    pub fn flip(&mut self);
    pub fn status(&self) -> GameStatus;
    pub fn history(&self) -> &[(Position, Move)];
}
```

### engine_session.rs
```rust
pub enum EngineEvent { Info { depth: u32, score: i32, nodes: u64, pv: Vec<Move> }, BestMove(Move), Error(String) }
pub struct EngineSession { /* thread + channels */ }
impl EngineSession {
    pub fn new(weights: Option<String>, hash_mb: usize) -> Self;
    pub fn search(&mut self, pos: Position, depth: u32);
    pub fn stop(&mut self);
    pub fn set_weights(&mut self, weights: Option<String>);
    pub fn is_searching(&self) -> bool;
    pub fn poll(&mut self) -> Vec<EngineEvent>;
}
impl Drop for EngineSession { /* stop and join the thread */ }
```

### app.rs / main.rs
`ChessApp` owns `Game`, `EngineSession`, `PieceSet`, `BoardState`, the depth
setting and the latest engine info; it wires clicks -> legal moves -> engine
reply. `main.rs` only opens the window.

## Ownership (parallel agents)

| owner | files |
|---|---|
| shell agent | `ui/Cargo.toml`, `ui/src/main.rs`, `ui/src/app.rs`, `run-ui.cmd` |
| board agent | `ui/src/board_widget.rs`, `ui/src/pieces.rs` |
| session agent | `ui/src/engine_session.rs` |
| game agent | `ui/src/game.rs`, `ui/tests/game.rs` |

Rules:
- Only edit files you own. Keep the interfaces above.
- The crate may temporarily fail to compile while others are mid-edit;
  verify your own logic with `cargo test -p pawnstorm-ui` once the shell is up.
- No network assets, no image files, no GPU compute (the GUI itself may use
  the normal graphics backend).
