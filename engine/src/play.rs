//! Interactive terminal UI: play chess against the engine in the console.
//!
//! Commands: `help`, `new [w|b]`, `undo`, `flip`, `hint`, `eval`,
//! `depth N`, `time MS`, `weights PATH|classical`, `fen`, `load FEN`, `quit`.
//! Moves can be entered as UCI (`e2e4`) or SAN-like (`Nf3`, `exd5`, `O-O`,
//! `e8=Q`).

use std::io::{self, BufRead, Write};

use crate::board::{
    file_of, generate_legal, piece_color, piece_type, rank_of, Move, MoveList, Position, BISHOP,
    BLACK, KNIGHT, PAWN, QUEEN, ROOK, WHITE,
};use crate::eval::{ClassicalEval, Evaluator, NnueEvaluator};
use crate::search::{Limits, Searcher};
use crate::selfplay::parse_uci_move;

/// Configuration for the terminal UI.
#[derive(Clone, Debug)]
pub struct PlayConfig {
    /// Engine search depth (0 = use the time limit instead).
    pub depth: u32,
    /// Engine time per move in milliseconds (used when depth is 0).
    pub movetime_ms: u64,
    /// Optional NNUE weight file.
    pub weights: Option<String>,
    /// Human plays white by default.
    pub player_white: bool,
    pub hash_mb: usize,
}

impl Default for PlayConfig {
    fn default() -> Self {
        PlayConfig {
            depth: 8,
            movetime_ms: 1000,
            weights: None,
            player_white: true,
            hash_mb: 32,
        }
    }
}

/// Runs the interactive UI until `quit`/EOF.
pub fn run(cfg: &PlayConfig) -> io::Result<()> {
    let mut searcher = Searcher::new(cfg.hash_mb);
    let mut eval: Box<dyn Evaluator> = match &cfg.weights {
        Some(path) => Box::new(NnueEvaluator::from_file(path)?),
        None => Box::new(ClassicalEval),
    };

    let mut pos = Position::startpos();
    let mut player_white = cfg.player_white;
    let mut flipped = !player_white;
    let mut history: Vec<(Position, Move)> = Vec::new();
    let mut keys = vec![pos.key];
    let mut depth = cfg.depth;
    let mut movetime_ms = cfg.movetime_ms;
    let mut last_move: Option<Move> = None;

    println!("Pawnstorm terminal UI - type 'help' for commands");
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();

    loop {
        print_board(&pos, flipped, last_move);

        if let Some(msg) = game_over(&pos, &keys) {
            println!("{msg}");
            println!("type 'new' to start another game or 'quit'.");
            match next_command(&mut lines)? {
                Some(cmd) if cmd == "new" || cmd.starts_with("new ") => {
                    reset(
                        &mut pos,
                        &mut keys,
                        &mut history,
                        &mut last_move,
                        &mut player_white,
                        &mut flipped,
                        &cmd,
                    );
                    continue;
                }
                _ => break,
            }
        }

        let player_color = if player_white { WHITE } else { BLACK };
        if pos.side_to_move() != player_color {
            // Engine's turn.
            let (mv, summary) = engine_move(&mut searcher, &mut *eval, &mut pos, depth, movetime_ms);
            println!("engine: {summary}");
            match mv {
                Some(mv) => {
                    history.push((pos, mv));
                    pos.make_move(mv);
                    keys.push(pos.key);
                    last_move = Some(mv);
                }
                None => continue,
            }
            continue;
        }

        print!("your move (e2e4, Nf3, help): ");
        io::stdout().flush()?;
        let Some(line) = next_command(&mut lines)? else { break };
        let line = line.trim().to_string();
        if line.is_empty() {
            continue;
        }
        let mut words = line.split_whitespace();
        let cmd = words.next().unwrap_or("");
        let rest = line[cmd.len()..].trim().to_string();
        match cmd {
            "quit" | "exit" | "q" => break,
            "help" | "h" | "?" => print_help(),
            "new" => reset(
                &mut pos,
                &mut keys,
                &mut history,
                &mut last_move,
                &mut player_white,
                &mut flipped,
                &line,
            ),
            "undo" => {
                // Take back the engine reply and your last move.
                let mut restored = None;
                for _ in 0..2 {
                    if let Some((prev, _)) = history.pop() {
                        restored = Some(prev);
                    } else {
                        break;
                    }
                }
                if let Some(prev) = restored {
                    pos = prev;
                    keys.truncate(history.len() + 1);
                    last_move = history.last().map(|(_, mv)| *mv);
                    println!("move taken back.");
                } else {
                    println!("nothing to undo.");
                }
            }
            "flip" => flipped = !flipped,
            "hint" => {
                let (mv, summary) =
                    engine_move(&mut searcher, &mut *eval, &mut pos, depth, movetime_ms);
                println!("hint: {summary}");
                let _ = mv;
            }
            "eval" => {
                println!(
                    "static eval: {:+} cp for {}",
                    eval.evaluate(&pos),
                    if pos.side_to_move() == WHITE { "white" } else { "black" }
                );
            }
            "fen" => println!("{}", pos.to_fen()),
            "load" => match Position::from_fen(&rest) {
                Ok(p) => {
                    pos = p;
                    keys = vec![pos.key];
                    history.clear();
                    last_move = None;
                    println!("position loaded.");
                }
                Err(e) => println!("bad fen: {e}"),
            },
            "depth" => match rest.parse::<u32>() {
                Ok(d) => {
                    depth = d;
                    println!("engine depth: {depth}{}", if depth == 0 { " (using time limit)" } else { "" });
                }
                Err(_) => println!("usage: depth N"),
            },
            "time" => match rest.parse::<u64>() {
                Ok(ms) => {
                    movetime_ms = ms;
                    println!("engine time per move: {ms} ms");
                }
                Err(_) => println!("usage: time MILLISECONDS"),
            },
            "weights" => {
                if rest == "classical" || rest.is_empty() {
                    eval = Box::new(ClassicalEval);
                    println!("using the classical evaluator.");
                } else {
                    match NnueEvaluator::from_file(&rest) {
                        Ok(nn) => {
                            eval = Box::new(nn);
                            println!("loaded NNUE weights: {rest}");
                        }
                        Err(e) => println!("failed to load weights: {e}"),
                    }
                }
            }
            "moves" => {
                let mut list = MoveList::new();
                generate_legal(&pos, &mut list);
                let all: Vec<String> = list.iter().map(|m| format!("{m:?}")).collect();
                println!("legal moves: {}", all.join(" "));
            }
            _ => match parse_move(&pos, &line) {
                Some(mv) => {
                    history.push((pos, mv));
                    pos.make_move(mv);
                    keys.push(pos.key);
                    last_move = Some(mv);
                }
                None => println!("illegal or ambiguous move '{line}' (try e2e4 or help)"),
            },
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn reset(
    pos: &mut Position,
    keys: &mut Vec<u64>,
    history: &mut Vec<(Position, Move)>,
    last_move: &mut Option<Move>,
    player_white: &mut bool,
    flipped: &mut bool,
    command: &str,
) {
    *pos = Position::startpos();
    keys.clear();
    keys.push(pos.key);
    history.clear();
    *last_move = None;
    let side = command.split_whitespace().nth(1);
    match side {
        Some("w") | Some("white") => *player_white = true,
        Some("b") | Some("black") => *player_white = false,
        _ => {}
    }
    *flipped = !*player_white;
    println!(
        "new game - you play {}.",
        if *player_white { "white" } else { "black" }
    );
}

fn next_command<I: Iterator<Item = io::Result<String>>>(lines: &mut I) -> io::Result<Option<String>> {
    match lines.next() {
        Some(Ok(line)) => Ok(Some(line)),
        Some(Err(e)) => Err(e),
        None => Ok(None),
    }
}

fn engine_move(
    searcher: &mut Searcher,
    eval: &mut dyn Evaluator,
    pos: &mut Position,
    depth: u32,
    movetime_ms: u64,
) -> (Option<Move>, String) {
    let limits = if depth > 0 {
        Limits {
            depth: Some(depth),
            ..Default::default()
        }
    } else {
        Limits {
            movetime: Some(std::time::Duration::from_millis(movetime_ms)),
            ..Default::default()
        }
    };
    let mut last_depth = 0u32;
    let mut last_score = 0i32;
    let mut pv = String::new();
    let result = searcher.search(pos, &limits, eval, &mut |info| {
        last_depth = info.depth;
        last_score = info.score;
        pv = info
            .pv
            .iter()
            .map(|m| format!("{m:?}"))
            .collect::<Vec<_>>()
            .join(" ");
    });
    let mv = if result.best_move.is_none() {
        None
    } else {
        Some(result.best_move)
    };
    (
        mv,
        format!(
            "{:?} (depth {}, {:+.2} pawns) pv {}",
            result.best_move,
            last_depth,
            last_score as f64 / 100.0,
            pv
        ),
    )
}

fn print_help() {
    println!(
        "
Commands
  e2e4 | Nf3 | exd5 | O-O | e8=Q   make a move (UCI or SAN-like)
  moves          list all legal moves
  new [w|b]      start a new game (optionally choosing your side)
  undo           take back your last move and the engine reply
  hint           ask the engine for the best move
  eval           static evaluation of the position
  flip           rotate the board
  depth N        engine search depth (0 = use the time limit)
  time MS        engine time per move in milliseconds
  weights PATH   load NNUE weights (or 'classical')
  fen            print the current FEN
  load FEN       set up a position from FEN
  help           this text
  quit           leave"
    );
}

fn print_board(pos: &Position, flipped: bool, last_move: Option<Move>) {
    let _ = last_move;
    println!();
    let files = |flipped: bool| {
        let f: Vec<char> = if flipped {
            ('a'..='h').rev().collect()
        } else {
            ('a'..='h').collect()
        };
        f.iter().map(|c| format!("{c} ")).collect::<String>()
    };
    println!("    {}", files(flipped));
    for r in 0..8u8 {
        let rank = if flipped { r } else { 7 - r };
        let mut row = String::new();
        for f in 0..8u8 {
            let file = if flipped { 7 - f } else { f };
            let sq = rank * 8 + file;
            let pc = pos.piece_at(sq);
            let ch = if pc == 0 {
                '.'
            } else {
                let c = match piece_type(pc) {
                    1 => 'p',
                    2 => 'n',
                    3 => 'b',
                    4 => 'r',
                    5 => 'q',
                    6 => 'k',
                    _ => '?',
                };
                if piece_color(pc) == WHITE {
                    c.to_ascii_uppercase()
                } else {
                    c
                }
            };
            row.push(ch);
            row.push(' ');
        }
        println!(" {}  {}", rank + 1, row);
    }
    println!("    {}\n", files(flipped));
    let side = if pos.side_to_move() == WHITE { "white" } else { "black" };
    let check = if pos.in_check() { " - CHECK" } else { "" };
    println!(
        "{side} to move ({}{}){check}",
        pos.fullmove,
        if pos.side_to_move() == WHITE { "." } else { "..." }
    );
}

fn game_over(pos: &Position, keys: &[u64]) -> Option<String> {
    let mut list = MoveList::new();
    generate_legal(pos, &mut list);
    if list.is_empty() {
        return Some(if pos.in_check() {
            format!(
                "checkmate - {} wins!",
                if pos.side_to_move() == WHITE { "black" } else { "white" }
            )
        } else {
            "stalemate - draw.".to_string()
        });
    }
    if pos.halfmove >= 100 {
        return Some("draw by the 50-move rule.".to_string());
    }
    if keys.iter().filter(|&&k| k == pos.key).count() >= 3 {
        return Some("draw by threefold repetition.".to_string());
    }
    if insufficient_material(pos) {
        return Some("draw by insufficient material.".to_string());
    }
    None
}

fn insufficient_material(pos: &Position) -> bool {
    if pos.pieces[PAWN - 1] | pos.pieces[ROOK - 1] | pos.pieces[QUEEN - 1] != 0 {
        return false;
    }
    let minors = pos.pieces[KNIGHT - 1].count_ones() + pos.pieces[BISHOP - 1].count_ones();
    minors <= 1
}

/// Parses UCI or SAN-like move text in the context of `pos`.
pub fn parse_move(pos: &Position, input: &str) -> Option<Move> {
    let text = input.trim().trim_end_matches(['+', '#', '!', '?', ' ']);
    if text.is_empty() {
        return None;
    }
    // UCI first ("e2e4q").
    if let Some(mv) = parse_uci_move(pos, text) {
        return Some(mv);
    }

    // Castling.
    let castle = text.to_ascii_lowercase().replace('-', "");
    if castle == "oo" || castle == "00" {
        return castle_move(pos, true);
    }
    if castle == "ooo" || castle == "000" {
        return castle_move(pos, false);
    }

    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    let piece = match chars.first() {
        Some('N') => KNIGHT,
        Some('B') => BISHOP,
        Some('R') => ROOK,
        Some('Q') => QUEEN,
        Some('K') => 6,
        _ => PAWN,
    };
    if matches!(chars.first(), Some('N' | 'B' | 'R' | 'Q' | 'K')) {
        i = 1;
    }

    let mut from_file: Option<u8> = None;
    let mut from_rank: Option<u8> = None;
    let mut squares: Vec<u8> = Vec::new();
    let mut capture = false;
    while i < chars.len() {
        let c = chars[i];
        if c == 'x' || c == 'X' {
            capture = true;
            i += 1;
            continue;
        }
        if ('a'..='h').contains(&c) {
            if i + 1 < chars.len() && chars[i + 1].is_ascii_digit() {
                let file = c as u8 - b'a';
                let rank = chars[i + 1] as u8 - b'1';
                squares.push(rank * 8 + file);
                i += 2;
            } else {
                from_file = Some(c as u8 - b'a');
                i += 1;
            }
            continue;
        }
        if c.is_ascii_digit() && (1..=8).contains(&c.to_digit(10).unwrap_or(0)) {
            from_rank = Some(c as u8 - b'1');
        }
        i += 1;
    }

    let dest = *squares.last()?;
    if squares.len() > 1 {
        let from = squares[0];
        from_file = Some(file_of(from));
        from_rank = Some(rank_of(from));
    }

    // Promotion: "e8=Q", "e8q" or implied queen.
    let mut promo = 0u8;
    for chunk in text.split('=') {
        if let Some(c) = chunk.chars().last() {
            match c {
                'N' | 'n' => promo = 2,
                'B' | 'b' => promo = 3,
                'R' | 'r' => promo = 4,
                'Q' | 'q' => promo = 5,
                _ => {}
            }
        }
    }
    if promo == 0
        && piece == PAWN
        && (rank_of(dest) == 0 || rank_of(dest) == 7)
    {
        promo = QUEEN as u8;
    }

    let mut list = MoveList::new();
    generate_legal(pos, &mut list);
    let mut candidates: Vec<Move> = Vec::new();
    for mv in list.iter() {
        let pc = pos.piece_at(mv.from());
        if piece_type(pc) != piece || mv.to() != dest || mv.promo() != promo {
            continue;
        }
        if capture && !pos.is_capture(mv) {
            continue;
        }
        if let Some(f) = from_file {
            if file_of(mv.from()) != f {
                continue;
            }
        }
        if let Some(r) = from_rank {
            if rank_of(mv.from()) != r {
                continue;
            }
        }
        candidates.push(mv);
    }
    if candidates.len() > 1 && !capture {
        // Prefer the quiet interpretation ("e4" is the pawn push, not exd4).
        let quiet: Vec<Move> = candidates
            .iter()
            .copied()
            .filter(|&mv| !pos.is_capture(mv))
            .collect();
        if !quiet.is_empty() {
            candidates = quiet;
        }
    }
    if candidates.len() == 1 {
        Some(candidates[0])
    } else {
        None
    }
}

fn castle_move(pos: &Position, king_side: bool) -> Option<Move> {
    let mut list = MoveList::new();
    generate_legal(pos, &mut list);
    let found = list.iter().find(|&mv| {
        piece_type(pos.piece_at(mv.from())) == 6
            && (mv.to() as i8 - mv.from() as i8).abs() == 2
            && (mv.to() > mv.from()) == king_side
    });
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_uci_and_san() {
        let pos = Position::startpos();
        assert_eq!(parse_move(&pos, "e2e4"), Some(Move::new(12, 28)));
        assert_eq!(parse_move(&pos, "e4"), Some(Move::new(12, 28)));
        assert_eq!(parse_move(&pos, "Nf3"), Some(Move::new(6, 21)));
        assert_eq!(parse_move(&pos, "Ng1f3"), Some(Move::new(6, 21)));
        assert_eq!(parse_move(&pos, "O-O"), None);
        assert_eq!(parse_move(&pos, "zzz"), None);
    }

    #[test]
    fn parses_castling_and_captures() {
        let fen = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1";
        let pos = Position::from_fen(fen).unwrap();
        assert_eq!(parse_move(&pos, "O-O"), Some(Move::new(4, 6)));
        assert_eq!(parse_move(&pos, "0-0-0"), Some(Move::new(4, 2)));

        let fen = "4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1";
        let pos = Position::from_fen(fen).unwrap();
        assert_eq!(parse_move(&pos, "exd5"), Some(Move::new(28, 35)));
    }

    #[test]
    fn parses_promotion() {
        let fen = "8/4P3/8/8/8/8/k7/4K3 w - - 0 1";
        let pos = Position::from_fen(fen).unwrap();
        assert_eq!(parse_move(&pos, "e8=Q"), Some(Move::with_promo(52, 60, 5)));
        assert_eq!(parse_move(&pos, "e8"), Some(Move::with_promo(52, 60, 5)));
        assert_eq!(parse_move(&pos, "e8=N"), Some(Move::with_promo(52, 60, 2)));
    }
}
