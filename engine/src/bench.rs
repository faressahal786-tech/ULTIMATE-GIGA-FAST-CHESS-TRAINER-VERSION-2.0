//! Benchmarks: perft suite and fixed-depth search bench.

use crate::board::{perft, Position};
use crate::eval::ClassicalEval;
use crate::search::{Limits, Searcher};
use std::time::Instant;

/// Standard perft positions with their published leaf counts.
pub const PERFT_SUITE: &[(&str, u32, u64)] = &[
    (
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        5,
        4_865_609,
    ),
    (
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        4,
        4_085_603,
    ),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674_624),
    (
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        4,
        422_333,
    ),
    (
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        4,
        2_103_487,
    ),
    (
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        4,
        3_894_594,
    ),
];

/// Runs the perft suite, checking counts and measuring movegen nodes/second.
pub fn run_perft_suite() -> u64 {
    let mut total = 0u64;
    let start = Instant::now();
    for (fen, depth, expected) in PERFT_SUITE {
        let mut pos = Position::from_fen(fen).expect("valid fen");
        let nodes = perft(&mut pos, *depth);
        assert_eq!(nodes, *expected, "perft mismatch for {fen}");
        total += nodes;
        println!("perft({depth}) {fen}: {nodes} OK");
    }
    let secs = start.elapsed().as_secs_f64();
    println!(
        "perft suite: {total} nodes in {secs:.3}s = {:.0} knps",
        total as f64 / secs / 1000.0
    );
    total
}

/// Fixed-depth search over a set of positions; returns total nodes searched.
pub fn run_search_bench() -> u64 {
    let positions = [
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    ];
    let mut searcher = Searcher::new(64);
    let mut eval = ClassicalEval;
    let mut total = 0u64;
    let start = Instant::now();
    for fen in positions {
        let mut pos = Position::from_fen(fen).expect("valid fen");
        let limits = Limits {
            depth: Some(8),
            ..Default::default()
        };
        let res = searcher.search(&mut pos, &limits, &mut eval, &mut |_info| {});
        total += res.nodes;
    }
    let secs = start.elapsed().as_secs_f64();
    println!(
        "search bench: {total} nodes in {secs:.3}s = {:.0} knps",
        total as f64 / secs / 1000.0
    );
    total
}
