//! Pawnstorm engine library.
//!
//! Original chess engine: bitboard board representation, legal move
//! generation, alpha-beta search, NNUE-style evaluation and a self-play
//! training data generator.

pub mod arena;
pub mod bench;
pub mod board;
pub mod book;
pub mod data;
pub mod eval;
pub mod gui;
pub mod play;
pub mod rng;
pub mod san;
pub mod search;
pub mod selfplay;
pub mod uci;

pub use board::Position;
