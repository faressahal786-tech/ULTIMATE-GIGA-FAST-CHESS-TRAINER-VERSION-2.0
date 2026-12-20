//! Time management: splits the remaining clock into an optimum and a maximum
//! search time, with a safety margin for GUI/network latency.

use super::Limits;
use std::time::Duration;

const MOVE_OVERHEAD: Duration = Duration::from_millis(30);

/// Returns `(optimum, maximum)` time for this move.
pub fn allocate(limits: &Limits, side_to_move: usize, legal_moves: usize) -> (Duration, Duration) {
    if let Some(mt) = limits.movetime {
        let max = mt
            .saturating_sub(MOVE_OVERHEAD / 2)
            .max(Duration::from_millis(1));
        return (max, max);
    }
    let (clock, inc) = match side_to_move {
        0 => (limits.wtime, limits.winc),
        _ => (limits.btime, limits.binc),
    };
    let Some(clock) = clock else {
        return (Duration::MAX, Duration::MAX);
    };
    let inc = inc.unwrap_or_default();
    let mtg = limits.movestogo.unwrap_or(30).max(1) as u32;
    let usable = clock.saturating_sub(MOVE_OVERHEAD);
    // Simple allocation: spend a fraction of remaining time plus most of the increment.
    let base = usable / mtg + inc.mul_f64(0.8);
    let optimum = base.min(usable);
    let maximum = (base.mul_f64(2.5)).min(usable).max(optimum);
    let _ = legal_moves;
    (optimum, maximum)
}
