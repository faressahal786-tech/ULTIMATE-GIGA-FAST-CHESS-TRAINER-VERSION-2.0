//! Evaluation: the `Evaluator` trait plus classical and NNUE implementations.

pub mod classical;
pub mod nnue;
pub mod weights;

use crate::board::{Move, Position};

/// Static evaluator. Scores are centipawns from the side-to-move perspective.
/// Stateful evaluators (NNUE) can update their accumulator incrementally:
/// `push` is called before the move is made, `pop` after it is unmade.
pub trait Evaluator {
    fn evaluate(&self, pos: &Position) -> i32;

    /// Called once before a search starts so stateful evaluators can
    /// synchronize their internal state with the root position.
    fn set_position(&mut self, _pos: &Position) {}

    fn push(&mut self, _pos: &Position, _mv: Move) {}
    fn pop(&mut self) {}
}

pub use classical::ClassicalEval;
pub use nnue::NnueEvaluator;
