//! Game state on top of the engine's `Position`: player side, history,
//! undo, flip and status detection.

use crate::board::{
    file_of, generate_legal, piece_color, piece_type, Move, MoveList, Position, BISHOP, KING,
    KNIGHT, PAWN, QUEEN, ROOK,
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
    /// Moves taken back by `undo_to_player`, newest last, replayed by `redo`.
    redo: Vec<(Position, Move)>,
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
            redo: Vec::new(),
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
            redo: Vec::new(),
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
        while let Some((prev, mv)) = self.history.pop() {
            self.keys.pop();
            self.pos = prev;
            self.redo.push((prev, mv));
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

    /// Imports a PGN game (headers and movetext, optional FEN header).
    pub fn from_pgn(pgn: &str) -> Result<Game, String> {
        let (headers, movetext) = split_pgn(pgn);
        let mut pos = Position::startpos();
        for (name, value) in &headers {
            if name.eq_ignore_ascii_case("FEN") {
                pos = Position::from_fen(value)
                    .map_err(|e| format!("invalid FEN header \"{value}\": {e}"))?;
            }
        }

        // A PGN import is always played from White's point of view.
        let mut game = Game::from_position(pos, true);
        for raw in tokenize_movetext(&movetext) {
            let token = strip_move_number(&raw);
            if token.is_empty() {
                continue;
            }
            if is_result_token(token) {
                break;
            }
            let mv = move_from_token(&game.pos, token).map_err(|e| {
                format!(
                    "{e} at move {}{}",
                    game.pos.fullmove,
                    if game.pos.side_to_move() == 0 { "." } else { "..." }
                )
            })?;
            game.apply(mv);
        }
        Ok(game)
    }

    /// Redoes the last undone move, if any.
    pub fn redo(&mut self) -> bool {
        let (prev, mv) = match self.redo.pop() {
            Some(entry) => entry,
            None => return false,
        };
        self.pos = prev;
        self.history.push((prev, mv));
        self.pos.make_move(mv);
        self.keys.push(self.pos.key);
        true
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    fn apply(&mut self, mv: Move) {
        // A new move invalidates everything that could have been redone.
        self.redo.clear();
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

// ---------------------------------------------------------------------------
// PGN import helpers
// ---------------------------------------------------------------------------

/// Splits a PGN document into its header tags and the raw movetext.
fn split_pgn(pgn: &str) -> (Vec<(String, String)>, String) {
    let pgn = pgn.trim_start_matches('\u{feff}');
    let mut headers = Vec::new();
    let mut movetext = String::new();
    for line in pgn.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            if let Some(tag) = parse_tag(trimmed) {
                headers.push(tag);
                continue;
            }
        }
        // PGN escape lines start with '%' and are ignored completely.
        if trimmed.starts_with('%') {
            continue;
        }
        movetext.push_str(line);
        movetext.push('\n');
    }
    (headers, movetext)
}

/// Parses `[Name "value"]`, unescaping `\"` and `\\`. Returns None when the
/// line is not a tag pair.
fn parse_tag(line: &str) -> Option<(String, String)> {
    let inner = line.strip_prefix('[')?.strip_suffix(']')?.trim();
    let split = inner.find(char::is_whitespace)?;
    let name = inner[..split].to_string();
    let rest = inner[split..].trim_start().strip_prefix('"')?;
    let mut value = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => value.push(chars.next()?),
            '"' => return Some((name, value)),
            c => value.push(c),
        }
    }
    None
}

/// Movetext tokens with comments `{...}`, variations `(...)`, NAGs `$n` and
/// `;` line comments removed.
fn tokenize_movetext(text: &str) -> Vec<String> {
    fn flush(current: &mut String, tokens: &mut Vec<String>) {
        let token = current.trim();
        if !token.is_empty() {
            tokens.push(token.to_string());
        }
        current.clear();
    }

    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut brace_depth = 0u32;
    let mut paren_depth = 0u32;
    let mut line_comment = false;
    let mut chars = text.chars().peekable();

    while let Some(c) = chars.next() {
        if line_comment {
            if c == '\n' {
                line_comment = false;
            }
            continue;
        }
        if brace_depth > 0 {
            match c {
                '{' => brace_depth += 1,
                '}' => brace_depth -= 1,
                _ => {}
            }
            continue;
        }
        if paren_depth > 0 {
            match c {
                // Comments may appear inside variations; the brace guard
                // above keeps their contents from closing the variation.
                '{' => brace_depth = 1,
                '(' => paren_depth += 1,
                ')' => paren_depth -= 1,
                ';' => line_comment = true,
                _ => {}
            }
            continue;
        }
        match c {
            '{' => {
                flush(&mut current, &mut tokens);
                brace_depth = 1;
            }
            '(' => {
                flush(&mut current, &mut tokens);
                paren_depth = 1;
            }
            ';' => {
                flush(&mut current, &mut tokens);
                line_comment = true;
            }
            '$' => {
                flush(&mut current, &mut tokens);
                while matches!(chars.peek(), Some(d) if d.is_ascii_digit()) {
                    chars.next();
                }
            }
            ')' | '}' => {}
            c if c.is_whitespace() => flush(&mut current, &mut tokens),
            c => current.push(c),
        }
    }
    flush(&mut current, &mut tokens);
    tokens
}

/// Removes a PGN move-number prefix (`12.`, `12...`, `...`) from a token.
fn strip_move_number(token: &str) -> &str {
    let bytes = token.as_bytes();
    let mut digits = 0;
    while digits < bytes.len() && bytes[digits].is_ascii_digit() {
        digits += 1;
    }
    let mut dots = digits;
    while dots < bytes.len() && bytes[dots] == b'.' {
        dots += 1;
    }
    if dots > digits {
        &token[dots..]
    } else {
        token
    }
}

fn is_result_token(token: &str) -> bool {
    matches!(token, "1-0" | "0-1" | "1/2-1/2" | "1/2" | "*")
}

/// SAN without decorations: drops `!`, `?`, `+`, `#` and `e.p.` suffixes,
/// turns castling zeros into `O`s and normalizes promotions (`e8Q` -> `e8=Q`).
fn normalize_san(token: &str) -> String {
    let mut san = token.trim();
    if let Some(stripped) = san.strip_suffix("e.p.") {
        san = stripped.trim_end();
    }
    let mut san = san
        .trim_end_matches(|c: char| matches!(c, '+' | '#' | '!' | '?'))
        .replace('0', "O");
    if let Some(last) = san.chars().last() {
        if matches!(last, 'N' | 'B' | 'R' | 'Q') && san.len() >= 2 {
            let prev = san.as_bytes()[san.len() - 2];
            if prev.is_ascii_digit() {
                san.insert(san.len() - 1, '=');
            }
        }
    }
    san
}

/// Square index of a name like `e4`, or None when it is not a square.
fn square_from_name(name: &str) -> Option<u8> {
    let bytes = name.as_bytes();
    if bytes.len() != 2
        || !(b'a'..=b'h').contains(&bytes[0])
        || !(b'1'..=b'8').contains(&bytes[1])
    {
        return None;
    }
    Some((bytes[0] - b'a') + 8 * (bytes[1] - b'1'))
}

/// Parses a UCI move (`e2e4`, `e7e8q`) into (from, to, promotion piece).
fn parse_uci(token: &str) -> Option<(u8, u8, u8)> {
    if !token.is_ascii() {
        return None;
    }
    let bytes = token.as_bytes();
    if bytes.len() != 4 && bytes.len() != 5 {
        return None;
    }
    let from = square_from_name(&token[0..2])?;
    let to = square_from_name(&token[2..4])?;
    let promo = if bytes.len() == 5 {
        match bytes[4].to_ascii_lowercase() {
            b'n' => KNIGHT as u8,
            b'b' => BISHOP as u8,
            b'r' => ROOK as u8,
            b'q' => QUEEN as u8,
            _ => return None,
        }
    } else {
        0
    };
    Some((from, to, promo))
}

/// Splits a normalized SAN promotion suffix off the move core.
fn split_promotion(san: &str) -> (&str, u8) {
    for (suffix, piece) in [("=Q", QUEEN), ("=R", ROOK), ("=B", BISHOP), ("=N", KNIGHT)] {
        if let Some(core) = san.strip_suffix(suffix) {
            return (core, piece as u8);
        }
    }
    (san, 0)
}

/// Legal moves that fit a SAN token ignoring disambiguation (used when the
/// strict `move_to_san` comparison found nothing).
fn lenient_matches(pos: &Position, legal: &[Move], san: &str) -> Vec<Move> {
    if san.starts_with("O-O") {
        let queenside = san.starts_with("O-O-O");
        return legal
            .iter()
            .copied()
            .filter(|mv| {
                piece_type(pos.piece_at(mv.from())) == KING
                    && (mv.to() as i32 - mv.from() as i32).abs() == 2
                    && (mv.to() < mv.from()) == queenside
            })
            .collect();
    }

    let (core, promo) = split_promotion(san);
    if !core.is_ascii() || core.len() < 2 {
        return Vec::new();
    }
    let to = match square_from_name(&core[core.len() - 2..]) {
        Some(to) => to,
        None => return Vec::new(),
    };
    let piece = match core.as_bytes()[0] {
        b'N' => KNIGHT,
        b'B' => BISHOP,
        b'R' => ROOK,
        b'Q' => QUEEN,
        b'K' => KING,
        _ => PAWN,
    };
    let capture = core.contains('x');
    legal
        .iter()
        .copied()
        .filter(|&mv| {
            if piece_type(pos.piece_at(mv.from())) != piece || mv.to() != to {
                return false;
            }
            if promo != 0 && mv.promo() != promo {
                return false;
            }
            let captures = pos.piece_at(mv.to()) != 0
                || (piece == PAWN
                    && mv.to() == pos.ep
                    && file_of(mv.from()) != file_of(mv.to()));
            captures == capture
        })
        .collect()
}

/// Resolves one PGN move token (SAN, or UCI when it looks like one).
fn move_from_token(pos: &Position, token: &str) -> Result<Move, String> {
    let mut list = MoveList::new();
    generate_legal(pos, &mut list);
    let legal: Vec<Move> = list.iter().collect();

    let target = normalize_san(token);
    let exact: Vec<Move> = legal
        .iter()
        .copied()
        .filter(|&mv| normalize_san(&san::move_to_san(pos, mv)) == target)
        .collect();
    match exact.len() {
        1 => return Ok(exact[0]),
        n if n > 1 => return Err(format!("ambiguous move '{token}'")),
        _ => {}
    }

    if let Some((from, to, promo)) = parse_uci(token) {
        let matches: Vec<Move> = legal
            .iter()
            .copied()
            .filter(|mv| {
                mv.from() == from && mv.to() == to && (promo == 0 || mv.promo() == promo)
            })
            .collect();
        match matches.len() {
            1 => return Ok(matches[0]),
            n if n > 1 => return Err(format!("ambiguous move '{token}'")),
            _ => {}
        }
    }

    let lenient = lenient_matches(pos, &legal, &target);
    match lenient.len() {
        1 => Ok(lenient[0]),
        n if n > 1 => Err(format!("ambiguous move '{token}'")),
        _ => Err(format!("illegal move '{token}'")),
    }
}
