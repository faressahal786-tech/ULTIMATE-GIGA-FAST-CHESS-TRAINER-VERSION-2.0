//! FEN parsing and formatting.

use super::{make_piece, Position, BLACK, KING, NO_SQUARE, PAWN, WHITE};
use super::{CASTLE_BK, CASTLE_BQ, CASTLE_WK, CASTLE_WQ};

pub fn parse_fen(fen: &str) -> Result<Position, String> {
    let mut fields = fen.split_whitespace();
    let placement = fields.next().ok_or("missing piece placement")?;
    let side = fields.next().ok_or("missing side to move")?;
    let castling = fields.next().unwrap_or("-");
    let ep = fields.next().unwrap_or("-");
    let halfmove = fields.next().unwrap_or("0");
    let fullmove = fields.next().unwrap_or("1");

    let mut pos = Position::empty();
    let mut rank: i32 = 7;
    let mut file: i32 = 0;
    for ch in placement.chars() {
        match ch {
            '/' => {
                rank -= 1;
                file = 0;
                if rank < 0 {
                    return Err("too many ranks".into());
                }
            }
            '1'..='8' => file += ch as i32 - '0' as i32,
            _ => {
                if !(0..8).contains(&rank) || !(0..8).contains(&file) {
                    return Err(format!("bad placement at {ch}"));
                }
                let (color, pt) = match ch {
                    'P' => (WHITE, PAWN),
                    'N' => (WHITE, 2),
                    'B' => (WHITE, 3),
                    'R' => (WHITE, 4),
                    'Q' => (WHITE, 5),
                    'K' => (WHITE, KING),
                    'p' => (BLACK, PAWN),
                    'n' => (BLACK, 2),
                    'b' => (BLACK, 3),
                    'r' => (BLACK, 4),
                    'q' => (BLACK, 5),
                    'k' => (BLACK, KING),
                    _ => return Err(format!("unknown piece '{ch}'")),
                };
                let sq = (rank * 8 + file) as usize;
                let pc = make_piece(color, pt);
                pos.mailbox[sq] = pc;
                pos.pieces[pt - 1] |= 1u64 << sq;
                pos.colors[color] |= 1u64 << sq;
                if pt == KING {
                    pos.kings[color] = sq as u8;
                }
                file += 1;
            }
        }
    }
    if rank != 0 {
        return Err("wrong number of ranks".into());
    }

    pos.side = match side {
        "w" => WHITE as u8,
        "b" => BLACK as u8,
        _ => return Err(format!("bad side to move '{side}'")),
    };

    let mut cr = 0u8;
    if castling != "-" {
        for c in castling.chars() {
            cr |= match c {
                'K' => CASTLE_WK,
                'Q' => CASTLE_WQ,
                'k' => CASTLE_BK,
                'q' => CASTLE_BQ,
                _ => return Err(format!("bad castling '{c}'")),
            };
        }
    }
    pos.castling = cr;

    pos.ep = if ep == "-" {
        NO_SQUARE
    } else {
        let bytes = ep.as_bytes();
        if bytes.len() != 2 || !(b'a'..=b'h').contains(&bytes[0]) || !(b'1'..=b'8').contains(&bytes[1])
        {
            return Err(format!("bad ep square '{ep}'"));
        }
        (bytes[0] - b'a') + 8 * (bytes[1] - b'1')
    };

    pos.halfmove = halfmove.parse().map_err(|_| "bad halfmove")?;
    pos.fullmove = fullmove.parse().map_err(|_| "bad fullmove")?;

    if pos.kings[0] == NO_SQUARE || pos.kings[1] == NO_SQUARE {
        return Err("missing king".into());
    }

    pos.key = super::compute_key(&pos);
    Ok(pos)
}

pub fn format_fen(pos: &Position) -> String {
    let mut out = String::new();
    for rank in (0..8).rev() {
        let mut empty = 0;
        for file in 0..8 {
            let sq = rank * 8 + file;
            let pc = pos.mailbox[sq];
            if pc == 0 {
                empty += 1;
                continue;
            }
            if empty > 0 {
                out.push_str(&empty.to_string());
                empty = 0;
            }
            let ch = match super::piece_type(pc) {
                1 => 'p',
                2 => 'n',
                3 => 'b',
                4 => 'r',
                5 => 'q',
                6 => 'k',
                _ => '?',
            };
            out.push(if super::piece_color(pc) == WHITE {
                ch.to_ascii_uppercase()
            } else {
                ch
            });
        }
        if empty > 0 {
            out.push_str(&empty.to_string());
        }
        if rank > 0 {
            out.push('/');
        }
    }
    out.push(' ');
    out.push(if pos.side as usize == WHITE { 'w' } else { 'b' });
    out.push(' ');
    if pos.castling == 0 {
        out.push('-');
    } else {
        if pos.castling & CASTLE_WK != 0 {
            out.push('K');
        }
        if pos.castling & CASTLE_WQ != 0 {
            out.push('Q');
        }
        if pos.castling & CASTLE_BK != 0 {
            out.push('k');
        }
        if pos.castling & CASTLE_BQ != 0 {
            out.push('q');
        }
    }
    out.push(' ');
    if pos.ep == NO_SQUARE {
        out.push('-');
    } else {
        out.push((b'a' + (pos.ep & 7)) as char);
        out.push((b'1' + (pos.ep >> 3)) as char);
    }
    out.push_str(&format!(" {} {}", pos.halfmove, pos.fullmove));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::STARTPOS_FEN;

    #[test]
    fn roundtrip_kiwipete() {
        let fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
        let pos = parse_fen(fen).unwrap();
        assert_eq!(format_fen(&pos), fen);
    }

    #[test]
    fn startpos() {
        let pos = parse_fen(STARTPOS_FEN).unwrap();
        assert_eq!(format_fen(&pos), STARTPOS_FEN);
    }
}
