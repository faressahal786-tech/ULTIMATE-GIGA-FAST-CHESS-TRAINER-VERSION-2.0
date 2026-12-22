//! Self-play training record format: the shared contract between the Rust
//! engine (writer) and the Python trainer (reader). See docs/DATA_FORMAT.md.
//!
//! File layout:
//!   header: magic b"PSR1" (4 bytes) + version u32 LE (4 bytes)
//!   records: fixed 64-byte records, see `Record::to_bytes`.

use crate::board::{make_piece, piece_color, piece_type, Move, Position};
use std::io::{self, Read, Write};

pub const MAGIC: [u8; 4] = *b"PSR1";
pub const VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 8;
pub const RECORD_SIZE: usize = 64;

/// One training sample. `result` is from the side-to-move perspective:
/// 1 = win, 0 = draw, -1 = loss.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Record {
    /// 32 bytes: two 4-bit piece codes per byte, squares a1..h8.
    /// Code = color * 6 + (piece_type - 1), 15 = empty.
    pub board: [u8; 32],
    pub side: u8,
    pub castling: u8,
    pub ep: u8,
    pub depth: u8,
    pub ply: u8,
    pub result: i8,
    /// Move actually played by the engine.
    pub mv: u16,
    /// Best move found by the search at the root.
    pub best: u16,
    /// Search score in centipawns from the side-to-move perspective.
    pub score: i16,
    pub game_id: u32,
}

impl Record {
    #[allow(clippy::too_many_arguments)]
    pub fn from_position(
        pos: &Position,
        mv: Move,
        best: Move,
        score: i16,
        depth: u8,
        result: i8,
        ply: u8,
        game_id: u32,
    ) -> Record {
        // 15 (= empty) in both nibbles, then overwrite the occupied squares.
        let mut board = [0xFFu8; 32];
        let mut occ = pos.occupancy();
        while occ != 0 {
            let sq = occ.trailing_zeros() as usize;
            occ &= occ - 1;
            let pc = pos.mailbox[sq];
            let code = (piece_color(pc) * 6 + piece_type(pc) - 1) as u8;
            board[sq / 2] = (board[sq / 2] & !(0xF << (4 * (sq % 2)))) | (code << (4 * (sq % 2)));
        }
        Record {
            board,
            side: pos.side,
            castling: pos.castling,
            ep: pos.ep,
            depth,
            ply,
            result,
            mv: mv.raw(),
            best: best.raw(),
            score,
            game_id,
        }
    }

    /// Mailbox piece code at `sq` (0 = empty).
    #[inline]
    pub fn piece_at(&self, sq: usize) -> u8 {
        let code = (self.board[sq / 2] >> (4 * (sq % 2))) & 0xF;
        if code == 15 {
            0
        } else {
            make_piece((code / 6) as usize, (code % 6) as usize + 1)
        }
    }

    /// Reconstructs the position (halfmove/fullmove counters are not stored).
    pub fn position(&self) -> Position {
        let mut pieces = [0u64; 6];
        let mut colors = [0u64; 2];
        let mut mailbox = [0u8; 64];
        for sq in 0..64usize {
            let pc = self.piece_at(sq);
            if pc != 0 {
                mailbox[sq] = pc;
                pieces[piece_type(pc) - 1] |= 1u64 << sq;
                colors[piece_color(pc)] |= 1u64 << sq;
            }
        }
        Position::from_parts(
            pieces,
            colors,
            mailbox,
            self.side,
            self.castling,
            self.ep,
            0,
            1,
        )
    }

    pub fn played_move(&self) -> Move {
        Move::from_raw(self.mv)
    }

    pub fn best_move(&self) -> Move {
        Move::from_raw(self.best)
    }

    pub fn to_bytes(&self) -> [u8; RECORD_SIZE] {
        let mut b = [0u8; RECORD_SIZE];
        self.encode_into(&mut b);
        b
    }

    /// Serializes into `b` (exactly `RECORD_SIZE` bytes); the inverse of
    /// `from_bytes`.
    pub fn encode_into(&self, b: &mut [u8; RECORD_SIZE]) {
        b[0..32].copy_from_slice(&self.board);
        b[32] = self.side;
        b[33] = self.castling;
        b[34] = self.ep;
        b[35] = self.depth;
        b[36] = self.ply;
        b[37] = self.result as u8;
        b[38..40].copy_from_slice(&self.mv.to_le_bytes());
        b[40..42].copy_from_slice(&self.best.to_le_bytes());
        b[42..44].copy_from_slice(&self.score.to_le_bytes());
        b[44..48].copy_from_slice(&self.game_id.to_le_bytes());
    }

    pub fn from_bytes(b: &[u8; RECORD_SIZE]) -> Record {
        let mut board = [0u8; 32];
        board.copy_from_slice(&b[0..32]);
        Record {
            board,
            side: b[32],
            castling: b[33],
            ep: b[34],
            depth: b[35],
            ply: b[36],
            result: b[37] as i8,
            mv: u16::from_le_bytes([b[38], b[39]]),
            best: u16::from_le_bytes([b[40], b[41]]),
            score: i16::from_le_bytes([b[42], b[43]]),
            game_id: u32::from_le_bytes([b[44], b[45], b[46], b[47]]),
        }
    }
}

/// Writes a header followed by records.
pub struct RecordWriter<W: Write> {
    inner: W,
    /// Reused staging buffer for batched writes.
    buf: Vec<u8>,
}

impl<W: Write> RecordWriter<W> {
    pub fn new(mut inner: W) -> io::Result<RecordWriter<W>> {
        inner.write_all(&MAGIC)?;
        inner.write_all(&VERSION.to_le_bytes())?;
        Ok(RecordWriter {
            inner,
            buf: Vec::new(),
        })
    }

    pub fn write(&mut self, rec: &Record) -> io::Result<()> {
        self.inner.write_all(&rec.to_bytes())
    }

    /// Writes many records with a single underlying write (one per game in
    /// self-play instead of one per position).
    pub fn write_all(&mut self, recs: &[Record]) -> io::Result<()> {
        self.buf.clear();
        self.buf.reserve(recs.len() * RECORD_SIZE);
        for rec in recs {
            let start = self.buf.len();
            self.buf.resize(start + RECORD_SIZE, 0);
            let slot: &mut [u8; RECORD_SIZE] = (&mut self.buf[start..])
                .try_into()
                .expect("resized to RECORD_SIZE");
            rec.encode_into(slot);
        }
        self.inner.write_all(&self.buf)
    }

    pub fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// Reads a header followed by records.
pub struct RecordReader<R: Read> {
    inner: R,
}

impl<R: Read> RecordReader<R> {
    pub fn new(mut inner: R) -> io::Result<RecordReader<R>> {
        let mut header = [0u8; HEADER_SIZE];
        inner.read_exact(&mut header)?;
        if header[0..4] != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "not a Pawnstorm record file",
            ));
        }
        let version = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
        if version != VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported record version {version}"),
            ));
        }
        Ok(RecordReader { inner })
    }

    pub fn next(&mut self) -> io::Result<Option<Record>> {
        let mut buf = [0u8; RECORD_SIZE];
        let mut filled = 0;
        while filled < RECORD_SIZE {
            match self.inner.read(&mut buf[filled..])? {
                0 if filled == 0 => return Ok(None),
                0 => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated record",
                    ))
                }
                n => filled += n,
            }
        }
        Ok(Some(Record::from_bytes(&buf)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_roundtrip() {
        let pos = Position::startpos();
        let rec = Record::from_position(
            &pos,
            Move::new(12, 28),
            Move::new(12, 28),
            25,
            8,
            1,
            0,
            7,
        );
        let bytes = rec.to_bytes();
        assert_eq!(Record::from_bytes(&bytes), rec);

        let mut file = Vec::new();
        {
            let mut w = RecordWriter::new(&mut file).unwrap();
            w.write(&rec).unwrap();
        }
        let mut r = RecordReader::new(&file[..]).unwrap();
        assert_eq!(r.next().unwrap(), Some(rec));
        assert_eq!(r.next().unwrap(), None);

        assert_eq!(rec.position(), pos);
    }
}
