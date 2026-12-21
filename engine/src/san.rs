//! Standard Algebraic Notation and PGN export.

use crate::board::{
    file_of, generate_legal, piece_type, rank_of, Move, MoveList, Position, KING, PAWN,
};

/// SAN letter for each piece type (index = piece type, pawns have none).
const PIECE_LETTERS: [char; 7] = [' ', ' ', 'N', 'B', 'R', 'Q', 'K'];

fn file_char(sq: u8) -> char {
    (b'a' + file_of(sq)) as char
}

fn rank_char(sq: u8) -> char {
    (b'1' + rank_of(sq)) as char
}

/// Square name in algebraic notation, e.g. `e4`.
fn square_name(sq: u8) -> String {
    format!("{}{}", file_char(sq), rank_char(sq))
}

/// True when `mv` captures, including en passant (a pawn moving diagonally
/// onto the en-passant square). Unlike `Position::is_capture` this does not
/// mistake a quiet pawn push onto the en-passant square for a capture.
fn is_capture(pos: &Position, mv: Move) -> bool {
    if pos.piece_at(mv.to()) != 0 {
        return true;
    }
    piece_type(pos.piece_at(mv.from())) == PAWN
        && mv.to() == pos.ep
        && file_of(mv.from()) != file_of(mv.to())
}

/// The shortest disambiguation string for a non-pawn `mv`: the from-file,
/// the from-rank, or both when other pieces of the same type could also move
/// to the destination.
fn disambiguation(pos: &Position, mv: Move, pt: usize) -> String {
    let mut list = MoveList::new();
    generate_legal(pos, &mut list);
    let others: Vec<Move> = list
        .iter()
        .filter(|&other| {
            other != mv
                && other.to() == mv.to()
                && piece_type(pos.piece_at(other.from())) == pt
        })
        .collect();
    if others.is_empty() {
        return String::new();
    }
    let same_file = others.iter().any(|m| file_of(m.from()) == file_of(mv.from()));
    let same_rank = others.iter().any(|m| rank_of(m.from()) == rank_of(mv.from()));
    if !same_file {
        file_char(mv.from()).to_string()
    } else if !same_rank {
        rank_char(mv.from()).to_string()
    } else {
        format!("{}{}", file_char(mv.from()), rank_char(mv.from()))
    }
}

/// SAN of `mv` in `pos` (e.g. `Nf3`, `exd5`, `O-O`, `e8=Q+`, `Qh4#`).
pub fn move_to_san(pos: &Position, mv: Move) -> String {
    let pt = piece_type(pos.piece_at(mv.from()));
    let capture = is_capture(pos, mv);
    let mut san = String::new();

    if pt == KING && (mv.to() as i32 - mv.from() as i32).abs() == 2 {
        san.push_str(if mv.to() > mv.from() { "O-O" } else { "O-O-O" });
    } else if pt == PAWN {
        if capture {
            san.push(file_char(mv.from()));
            san.push('x');
        }
        san.push_str(&square_name(mv.to()));
        if mv.promo() != 0 {
            san.push('=');
            san.push(PIECE_LETTERS[mv.promo() as usize]);
        }
    } else {
        san.push(PIECE_LETTERS[pt]);
        san.push_str(&disambiguation(pos, mv, pt));
        if capture {
            san.push('x');
        }
        san.push_str(&square_name(mv.to()));
    }

    // Check and mate are detected on the position after the move.
    let mut next = *pos;
    let undo = next.make_move(mv);
    let in_check = next.in_check();
    let has_reply = next.has_legal_move();
    next.unmake_move(mv, undo);
    if in_check {
        san.push(if has_reply { '+' } else { '#' });
    }
    san
}

/// A complete PGN document for the game starting at `start`.
pub fn moves_to_pgn(start: &Position, moves: &[Move]) -> String {
    // Result from the final position: a mate decides the game.
    let mut final_pos = *start;
    for &mv in moves {
        final_pos.make_move(mv);
    }
    let result = if !final_pos.has_legal_move() && final_pos.in_check() {
        if final_pos.side_to_move() == 0 {
            "0-1"
        } else {
            "1-0"
        }
    } else {
        "*"
    };

    let mut pgn = String::new();
    pgn.push_str("[Event \"Pawnstorm game\"]\n");
    pgn.push_str("[Site \"-\"]\n");
    pgn.push_str("[Date \"????.??.??\"]\n");
    pgn.push_str("[Round \"-\"]\n");
    pgn.push_str("[White \"?\"]\n");
    pgn.push_str("[Black \"?\"]\n");
    pgn.push_str(&format!("[Result \"{result}\"]\n"));
    pgn.push('\n');

    // Movetext: the move number is attached to the move it introduces so
    // line wrapping never separates them.
    let mut pos = *start;
    let mut fullmove = start.fullmove;
    let mut white_to_move = start.side_to_move() == 0;
    let mut tokens: Vec<String> = Vec::new();
    for (i, &mv) in moves.iter().enumerate() {
        let san = move_to_san(&pos, mv);
        if white_to_move {
            tokens.push(format!("{fullmove}. {san}"));
        } else if i == 0 {
            tokens.push(format!("{fullmove}... {san}"));
        } else {
            tokens.push(san);
        }
        pos.make_move(mv);
        if !white_to_move {
            fullmove += 1;
        }
        white_to_move = !white_to_move;
    }
    tokens.push(result.to_string());

    // Wrap the movetext at 80 columns, as PGN recommends.
    let mut line = String::new();
    for token in tokens {
        if !line.is_empty() && line.len() + 1 + token.len() > 80 {
            pgn.push_str(&line);
            pgn.push('\n');
            line.clear();
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(&token);
    }
    if !line.is_empty() {
        pgn.push_str(&line);
        pgn.push('\n');
    }
    pgn
}
