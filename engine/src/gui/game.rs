//! Game state on top of the engine's `Position`: player side, history,
//! undo, flip and status detection.

use crate::board::{
    file_of, generate_legal, piece_color, piece_type, Move, MoveList, Position, BISHOP, KNIGHT,
    PAWN, QUEEN, ROOK,
};
use crate::san;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PlayerSide {
    White,
    Black,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GameStatus {
    Ongoing,
    /// Winner color index (0 = white, 1 = black).
    Checkmate(usize),
    Stalemate,
    Draw(String),
}

pub struct Game {
    pos: Position,
    /// Position before each played move, paired with the move itself.
    history: Vec<(Position, Move)>,
    player_white: bool,
    flipped: bool,
    /// Zobrist key of every position reached so far (index 0 = initial),
    /// used for threefold-repetition detection.
    keys: Vec<u64>,
}

impl Game {
    pub fn new(player: PlayerSide) -> Self {
        let pos = Position::startpos();
        Game {
            pos,
            history: Vec::new(),
            player_white: player == PlayerSide::White,
            flipped: player == PlayerSide::Black,
            keys: vec![pos.key],
        }
    }

    /// Builds a game from an arbitrary position (puzzles, tests).
    pub fn from_position(pos: Position, player_white: bool) -> Self {
        Game {
            keys: vec![pos.key],
            pos,
            history: Vec::new(),
            player_white,
            flipped: !player_white,
        }
    }

    pub fn reset(&mut self) {
        let player_white = self.player_white;
        *self = Game::new(if player_white {
            PlayerSide::White
        } else {
            PlayerSide::Black
        });
    }

    pub fn position(&self) -> &Position {
        &self.pos
    }

    pub fn player_turn(&self) -> bool {
        (self.pos.side_to_move() == 0) == self.player_white
    }

    pub fn legal_moves(&self) -> Vec<Move> {
        let mut list = MoveList::new();
        generate_legal(&self.pos, &mut list);
        list.iter().collect()
    }

    /// Destination squares of all legal moves from `from`.
    pub fn legal_targets(&self, from: u8) -> Vec<u8> {
        let mut targets: Vec<u8> = Vec::new();
        for mv in self.legal_moves() {
            if mv.from() == from && !targets.contains(&mv.to()) {
                targets.push(mv.to());
            }
        }
        targets.sort_unstable();
        targets
    }

    /// Plays the player's move from `from` to `to` (queening by default).
    pub fn try_play(&mut self, from: u8, to: u8) -> Option<Move> {
        let mut chosen = None;
        for mv in self.legal_moves() {
            if mv.from() != from || mv.to() != to {
                continue;
            }
            match mv.promo() {
                // Prefer the plain move when there is one...
                0 => {
                    chosen = Some(mv);
                    break;
                }
                // ...and the queen when the move is a promotion.
                p if p as usize == QUEEN => chosen = Some(mv),
                _ => {
                    if chosen.is_none() {
                        chosen = Some(mv);
                    }
                }
            }
        }
        let mv = chosen?;
        self.apply(mv);
        Some(mv)
    }

    /// Plays any legal move (used for the engine's reply).
    pub fn push_move(&mut self, mv: Move) {
        let mut list = MoveList::new();
        generate_legal(&self.pos, &mut list);
        if !list.contains(mv) {
            // Ignore moves that do not belong to this position (e.g. a
            // stale engine reply after the player took something back).
            return;
        }
        self.apply(mv);
    }

    /// Takes back moves until it is the player's turn again.
    ///
    /// At least one full round is undone: pressing undo right after the
    /// engine replied returns to the position before the player's last
    /// move, not to the intermediate engine-to-move position.
    pub fn undo_to_player(&mut self) {
        let mut undone = 0;
        while let Some((prev, _)) = self.history.pop() {
            self.keys.pop();
            self.pos = prev;
            undone += 1;
            if undone >= 2 && self.player_turn() {
                break;
            }
        }
    }

    pub fn flipped(&self) -> bool {
        self.flipped
    }

    pub fn flip(&mut self) {
        self.flipped = !self.flipped;
    }

    pub fn status(&self) -> GameStatus {
        if self.legal_moves().is_empty() {
            return if self.pos.in_check() {
                GameStatus::Checkmate(1 - self.pos.side_to_move())
            } else {
                GameStatus::Stalemate
            };
        }
        // Fifty-move rule: 100 halfmoves (50 moves by each side) without
        // a pawn move or capture.
        if self.pos.halfmove >= 100 {
            return GameStatus::Draw("50-move rule".to_string());
        }
        // Threefold repetition: the current key appeared three times.
        let repeats = self.keys.iter().filter(|&&k| k == self.pos.key).count();
        if repeats >= 3 {
            return GameStatus::Draw("threefold repetition".to_string());
        }
        if self.insufficient_material() {
            return GameStatus::Draw("insufficient material".to_string());
        }
        GameStatus::Ongoing
    }

    pub fn history(&self) -> &[(Position, Move)] {
        &self.history
    }

    /// All legal moves from `from` to `to` (a promotion has up to four).
    pub fn moves_from_to(&self, from: u8, to: u8) -> Vec<Move> {
        self.legal_moves()
            .into_iter()
            .filter(|mv| mv.from() == from && mv.to() == to)
            .collect()
    }

    /// The game's moves in SAN, e.g. `["e4", "e5", "Nf3"]`.
    pub fn history_san(&self) -> Vec<String> {
        // The history stores the position before each move, so no replay is
        // needed.
        self.history
            .iter()
            .map(|(pos, mv)| san::move_to_san(pos, *mv))
            .collect()
    }

    /// PGN export of the whole game.
    pub fn to_pgn(&self) -> String {
        let start = self
            .history
            .first()
            .map(|(pos, _)| *pos)
            .unwrap_or(self.pos);
        let moves: Vec<Move> = self.history.iter().map(|&(_, mv)| mv).collect();
        let mut pgn = san::moves_to_pgn(&start, &moves);

        // The full game status knows about draws the final position alone
        // cannot show (threefold repetition, fifty-move rule), so rewrite
        // both the header and the movetext terminator with its result.
        let result = match self.status() {
            GameStatus::Checkmate(0) => "1-0",
            GameStatus::Checkmate(_) => "0-1",
            GameStatus::Stalemate | GameStatus::Draw(_) => "1/2-1/2",
            GameStatus::Ongoing => "*",
        };
        if let Some(head) = pgn.find("[Result \"") {
            if let Some(end) = pgn[head..].find(']') {
                pgn.replace_range(head..head + end + 1, &format!("[Result \"{result}\"]"));
            }
        }
        let trimmed = pgn.trim_end().len();
        if let Some(space) = pgn[..trimmed].rfind(char::is_whitespace) {
            pgn.replace_range(space + 1..trimmed, result);
        }
        pgn
    }

    /// Pieces captured by white and by black, counted per piece type.
    pub fn captured_pieces(&self) -> ([u32; 6], [u32; 6]) {
        let mut by_white = [0u32; 6];
        let mut by_black = [0u32; 6];
        for &(pos, mv) in &self.history {
            let mover = pos.piece_at(mv.from());
            if mover == 0 {
                continue;
            }
            let mover_color = piece_color(mover);
            // En passant: the captured pawn is not on the destination square.
            let capture_sq = if piece_type(mover) == PAWN
                && mv.to() == pos.ep
                && file_of(mv.from()) != file_of(mv.to())
            {
                if mover_color == 0 {
                    mv.to() - 8
                } else {
                    mv.to() + 8
                }
            } else {
                mv.to()
            };
            let captured = pos.piece_at(capture_sq);
            if captured == 0 {
                continue;
            }
            let index = piece_type(captured) - 1;
            if mover_color == 0 {
                by_white[index] += 1;
            } else {
                by_black[index] += 1;
            }
        }
        (by_white, by_black)
    }

    /// Material balance in centipawns from the player's perspective.
    pub fn material_balance(&self) -> i32 {
        let mut score = 0i32;
        for sq in 0..64u8 {
            let pc = self.pos.piece_at(sq);
            if pc == 0 {
                continue;
            }
            let value = match piece_type(pc) {
                PAWN => 100,
                KNIGHT => 320,
                BISHOP => 330,
                ROOK => 500,
                QUEEN => 900,
                _ => 0, // king
            };
            score += if piece_color(pc) == 0 { value } else { -value };
        }
        if self.player_white {
            score
        } else {
            -score
        }
    }

    fn apply(&mut self, mv: Move) {
        self.history.push((self.pos, mv));
        self.pos.make_move(mv);
        self.keys.push(self.pos.key);
    }

    /// K vs K and K+minor vs K cannot possibly mate.
    fn insufficient_material(&self) -> bool {
        let p = &self.pos;
        if p.pieces[PAWN - 1] | p.pieces[ROOK - 1] | p.pieces[QUEEN - 1] != 0 {
            return false;
        }
        let minors =
            p.pieces[KNIGHT - 1].count_ones() + p.pieces[BISHOP - 1].count_ones();
        minors <= 1
    }
}
