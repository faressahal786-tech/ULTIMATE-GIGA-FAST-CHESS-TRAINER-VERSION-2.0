//! Opening book: UCI move lines loaded from a text file.
//!
//! A book is a list of lines (move sequences from the start position). When
//! the moves played so far are a prefix of at least one line, probing returns
//! a random continuation from those lines. Standard library only.

use std::cell::Cell;
use std::io;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::board::{Move, Position};
use crate::selfplay::parse_uci_move;

/// An opening book backed by a set of move sequences.
#[derive(Clone, Debug)]
pub struct Book {
    lines: Vec<Vec<Move>>,
    /// splitmix64 state, in a `Cell` so `probe` can take `&self`.
    rng: Cell<u64>,
}

impl Book {
    /// Loads a book file (one UCI move line per entry, `#` comments).
    pub fn load(path: &str) -> io::Result<Book> {
        let text = std::fs::read_to_string(path)?;
        Self::parse(&text).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    /// Parses book text, validating every move against the rules.
    pub fn parse(text: &str) -> Result<Book, String> {
        let mut lines = Vec::new();
        for (line_no, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let mut pos = Position::startpos();
            let mut moves = Vec::new();
            for token in line.split_whitespace() {
                let mv = parse_uci_move(&pos, token).ok_or_else(|| {
                    format!("illegal book move '{token}' at line {}", line_no + 1)
                })?;
                pos.make_move(mv);
                moves.push(mv);
            }
            lines.push(moves);
        }
        Ok(Book::from_lines(lines))
    }

    /// Builds a book from already validated lines.
    pub fn from_lines(lines: Vec<Vec<Move>>) -> Book {
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x5EED_1234_5678_9ABC);
        Book {
            lines,
            rng: Cell::new(seed),
        }
    }

    /// Overrides the PRNG seed: two books with the same lines and seed probe
    /// identically (used by tests and reproducible matches).
    pub fn with_seed(self, seed: u64) -> Book {
        self.rng.set(seed);
        self
    }

    pub fn lines(&self) -> &[Vec<Move>] {
        &self.lines
    }

    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }

    /// Returns a random continuation when `moves` is a prefix of a book line.
    pub fn probe(&self, moves: &[Move]) -> Option<Move> {
        let mut candidates: Vec<Move> = Vec::new();
        for line in &self.lines {
            if line.len() > moves.len() && line.starts_with(moves) {
                let mv = line[moves.len()];
                if !candidates.contains(&mv) {
                    candidates.push(mv);
                }
            }
        }
        if candidates.is_empty() {
            None
        } else {
            let i = self.below(candidates.len() as u32) as usize;
            Some(candidates[i])
        }
    }

    /// One splitmix64 step, then a uniformly bounded index in `[0, n)`.
    fn below(&self, n: u32) -> u32 {
        let state = self.rng.get().wrapping_add(0x9E37_79B9_7F4A_7C15);
        self.rng.set(state);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (((z >> 32) as u32 as u64 * n as u64) >> 32) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Plays a UCI sequence from the start position.
    fn seq(text: &str) -> Vec<Move> {
        let mut pos = Position::startpos();
        let mut out = Vec::new();
        for token in text.split_whitespace() {
            let mv = parse_uci_move(&pos, token).unwrap();
            pos.make_move(mv);
            out.push(mv);
        }
        out
    }

    fn book(text: &str, seed: u64) -> Book {
        Book::parse(text).unwrap().with_seed(seed)
    }

    #[test]
    fn parses_comments_blank_lines_and_trailing_comments() {
        let b = book(
            "# opening book\n\ne2e4 e7e5 g1f3  # italian-ish\nd2d4 d7d5\n",
            1,
        );
        assert_eq!(b.lines().len(), 2);
        assert_eq!(b.lines()[0], seq("e2e4 e7e5 g1f3"));
        assert_eq!(b.lines()[1], seq("d2d4 d7d5"));
    }

    #[test]
    fn rejects_illegal_lines() {
        assert!(Book::parse("e2e5").is_err());
        assert!(Book::parse("e2e4 e7e5 z9z9").is_err());
    }

    #[test]
    fn probes_prefix_continuations() {
        let b = book(
            "e2e4 e7e5 g1f3 b8c6\ne2e4 e7e5 f1c4\ne2e4 c7c5\n",
            7,
        );
        let g1f3 = seq("e2e4 e7e5 g1f3")[2];
        let f1c4 = seq("e2e4 e7e5 f1c4")[2];
        for _ in 0..16 {
            let mv = b.probe(&seq("e2e4 e7e5")).expect("a continuation exists");
            assert!(mv == g1f3 || mv == f1c4, "unexpected continuation {mv:?}");
        }
    }

    #[test]
    fn probe_returns_none_without_a_match() {
        let b = book("e2e4 e7e5 g1f3\n", 7);
        assert_eq!(b.probe(&seq("d2d4")), None);
        // A complete line has no continuation left.
        assert_eq!(b.probe(&seq("e2e4 e7e5 g1f3")), None);
        // A longer sequence is not a prefix of the line.
        assert_eq!(b.probe(&seq("e2e4 e7e5 g1f3 b8c6")), None);
    }

    #[test]
    fn empty_book_probes_nothing() {
        let b = book("", 1);
        assert!(b.is_empty());
        assert_eq!(b.probe(&[]), None);
    }

    #[test]
    fn probes_from_the_start_position_return_a_first_move() {
        let b = book("e2e4 e7e5\nd2d4 d7d5\n", 3);
        let mv = b.probe(&[]).unwrap();
        assert!(mv == seq("e2e4")[0] || mv == seq("d2d4")[0]);
    }

    #[test]
    fn probes_are_deterministic_with_a_seed() {
        let text = "e2e4 e7e5 g1f3\ne2e4 e7e5 b1c3\ne2e4 e7e5 f2f4\n";
        let a = book(text, 123);
        let b = book(text, 123);
        let after = seq("e2e4 e7e5");
        let picks_a: Vec<Move> = (0..12).map(|_| a.probe(&after).unwrap()).collect();
        let picks_b: Vec<Move> = (0..12).map(|_| b.probe(&after).unwrap()).collect();
        assert_eq!(picks_a, picks_b);
        // The seeded probe actually cycles through several continuations.
        let distinct: BTreeSet<u16> = picks_a.iter().map(|m| m.raw()).collect();
        assert!(
            distinct.len() > 1,
            "expected varied continuations, got {picks_a:?}"
        );
    }
}
