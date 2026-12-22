//! Head-to-head match play between two evaluators (weight files or
//! classical), used to measure Elo differences and gate new generations.
//!
//! Both players share the same search implementation; only the evaluator
//! differs. Colors alternate every game and both sides use the same opening
//! set, so the comparison is fair.

use std::io;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use crate::board::{generate_legal, MoveList, Position, BISHOP, KNIGHT, PAWN, QUEEN, ROOK};
use crate::eval::{ClassicalEval, Evaluator, NnueEvaluator};
use crate::rng::Rng;
use crate::search::{Limits, Searcher};
use crate::selfplay::{load_openings, threefold_repetition};

#[derive(Clone, Debug)]
pub struct ArenaConfig {
    pub games: u32,
    pub depth: u32,
    pub nodes: u64,
    /// Weight files; `None` means the classical evaluator.
    pub a: Option<String>,
    pub b: Option<String>,
    pub openings: Option<String>,
    pub seed: u64,
    pub max_ply: u32,
    pub hash_mb: usize,
    pub workers: u32,
    /// Clear each worker's transposition table every N games (0 = never).
    pub tt_clear_every: u32,
}

impl Default for ArenaConfig {
    fn default() -> Self {
        ArenaConfig {
            games: 100,
            depth: 8,
            nodes: 0,
            a: None,
            b: None,
            openings: None,
            seed: 1,
            max_ply: 400,
            hash_mb: 32,
            workers: 1,
            tt_clear_every: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MatchStats {
    pub games: u64,
    pub a_wins: u64,
    pub b_wins: u64,
    pub draws: u64,
}

impl MatchStats {
    /// Score of A in [0, 1].
    pub fn score(&self) -> f64 {
        if self.games == 0 {
            0.5
        } else {
            (self.a_wins as f64 + 0.5 * self.draws as f64) / self.games as f64
        }
    }

    /// Elo difference implied by the score (A minus B).
    pub fn elo(&self) -> f64 {
        let s = self.score();
        if s <= 0.0 {
            -1000.0
        } else if s >= 1.0 {
            1000.0
        } else {
            -400.0 * (1.0 / s - 1.0).log10()
        }
    }

    /// Approximate 95%-level standard error of the Elo estimate.
    pub fn elo_err(&self) -> f64 {
        let n = self.games.max(1) as f64;
        let s = self.score().clamp(1e-9, 1.0 - 1e-9);
        (400.0 / std::f64::consts::LN_10) * (1.0 / (s * (1.0 - s) * n)).sqrt()
    }

    pub fn merge(&mut self, other: &MatchStats) {
        self.games += other.games;
        self.a_wins += other.a_wins;
        self.b_wins += other.b_wins;
        self.draws += other.draws;
    }
}

fn make_eval(path: &Option<String>) -> io::Result<Box<dyn Evaluator>> {
    match path {
        Some(p) => Ok(Box::new(NnueEvaluator::from_file(p)?)),
        None => Ok(Box::new(ClassicalEval)),
    }
}

fn insufficient_material(pos: &Position) -> bool {
    if pos.pieces[PAWN - 1] | pos.pieces[ROOK - 1] | pos.pieces[QUEEN - 1] != 0 {
        return false;
    }
    let minors = pos.pieces[KNIGHT - 1].count_ones() + pos.pieces[BISHOP - 1].count_ones();
    minors <= 1
}

/// Runs the match and returns A's statistics.
pub fn run(cfg: &ArenaConfig) -> io::Result<MatchStats> {
    let start = Instant::now();
    let workers = if cfg.workers == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(1)
    } else {
        cfg.workers
    };
    if cfg.depth == 0 && cfg.nodes == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "arena needs --depth or --nodes",
        ));
    }
    let openings = match &cfg.openings {
        Some(path) => load_openings(path)?,
        None => Vec::new(),
    };
    // No point starting workers that can never be handed a game: each worker
    // allocates its own transposition table (and two evaluators).
    let workers = workers.min(cfg.games.max(1));
    // Fail fast on unreadable weights.
    make_eval(&cfg.a)?;
    make_eval(&cfg.b)?;

    let next_game = AtomicU32::new(0);
    let results: Vec<io::Result<MatchStats>> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for worker_id in 0..workers {
            let next_game = &next_game;
            let openings = &openings;
            handles.push(scope.spawn(move || -> io::Result<MatchStats> {
                let mut searcher = Searcher::new(cfg.hash_mb);
                let mut eval_a = make_eval(&cfg.a)?;
                let mut eval_b = make_eval(&cfg.b)?;
                let mut stats = MatchStats::default();
                let mut keys: Vec<u64> = Vec::with_capacity(cfg.max_ply as usize + 64);
                let limits = if cfg.depth > 0 {
                    Limits {
                        depth: Some(cfg.depth),
                        ..Default::default()
                    }
                } else {
                    Limits {
                        nodes: Some(cfg.nodes.max(1)),
                        ..Default::default()
                    }
                };
                let mut games_played = 0u32;
                loop {
                    let id = next_game.fetch_add(1, Ordering::Relaxed);
                    if id >= cfg.games {
                        break;
                    }
                    if cfg.tt_clear_every != 0 && games_played % cfg.tt_clear_every == 0 {
                        searcher.clear();
                    }
                    games_played += 1;
                    let mut rng =
                        Rng::new(cfg.seed ^ (id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let a_is_white = id % 2 == 0;
                    let winner = play_game(
                        cfg,
                        &mut searcher,
                        &mut *eval_a,
                        &mut *eval_b,
                        &openings,
                        &mut rng,
                        a_is_white,
                        &limits,
                        &mut keys,
                    );
                    stats.games += 1;
                    match winner {
                        Some(color) => {
                            if (color == 0) == a_is_white {
                                stats.a_wins += 1;
                            } else {
                                stats.b_wins += 1;
                            }
                        }
                        None => stats.draws += 1,
                    }
                    let _ = worker_id;
                }
                Ok(stats)
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| {
                    Err(io::Error::new(io::ErrorKind::Other, "arena worker panicked"))
                })
            })
            .collect()
    });

    let mut total = MatchStats::default();
    for r in results {
        total.merge(&r?);
    }
    let elapsed = start.elapsed().as_secs_f64();

    println!(
        "arena: {} games ({}W {}L {}D) in {:.1}s: score {:.1}%, Elo {:+.1} +/- {:.1} (95%)",
        total.games,
        total.a_wins,
        total.b_wins,
        total.draws,
        elapsed,
        total.score() * 100.0,
        total.elo(),
        total.elo_err()
    );
    println!(
        "arena_json {{\"games\":{},\"a_wins\":{},\"b_wins\":{},\"draws\":{},\"score\":{:.4},\"elo\":{:.1},\"elo_err\":{:.1}}}",
        total.games,
        total.a_wins,
        total.b_wins,
        total.draws,
        total.score(),
        total.elo(),
        total.elo_err()
    );
    Ok(total)
}

/// Plays one game; returns the winner color, or None for a draw.
#[allow(clippy::too_many_arguments)]
fn play_game(
    cfg: &ArenaConfig,
    searcher: &mut Searcher,
    eval_a: &mut dyn Evaluator,
    eval_b: &mut dyn Evaluator,
    openings: &[Vec<crate::board::Move>],
    rng: &mut Rng,
    a_is_white: bool,
    limits: &Limits,
    keys: &mut Vec<u64>,
) -> Option<usize> {
    let mut pos = Position::startpos();
    keys.clear();
    keys.push(pos.key);
    let mut ply: u32 = 0;

    if !openings.is_empty() {
        let line = &openings[rng.below(openings.len() as u32) as usize];
        for &mv in line {
            pos.make_move(mv);
            keys.push(pos.key);
            ply += 1;
        }
    }

    let mut resign_streak = 0u32;
    loop {
        // Draw adjudication first; checkmate still outranks it, so legal moves
        // are only generated when the side to move is in check.
        if pos.halfmove >= 100
            || threefold_repetition(keys, pos.halfmove)
            || insufficient_material(&pos)
            || ply >= cfg.max_ply
        {
            if pos.in_check() {
                let mut legal = MoveList::new();
                generate_legal(&pos, &mut legal);
                if legal.is_empty() {
                    return Some(pos.side_to_move() ^ 1);
                }
            }
            return None;
        }

        let stm = pos.side_to_move();
        let a_to_move = (stm == 0) == a_is_white;
        let eval: &mut dyn Evaluator = if a_to_move { eval_a } else { eval_b };
        let result = searcher.search(&mut pos, limits, eval, &mut |_| {});

        // No legal move: mate or stalemate (the search returns no move only
        // then).
        if result.best_move.is_none() {
            return if pos.in_check() {
                Some(stm ^ 1)
            } else {
                None
            };
        }

        if ply > 20 && result.score <= -900 {
            resign_streak += 1;
            if resign_streak >= 4 {
                return Some(stm ^ 1);
            }
        } else {
            resign_streak = 0;
        }

        pos.make_move(result.best_move);
        keys.push(pos.key);
        ply += 1;
    }
}

/// Parses `arena` CLI arguments.
pub fn config_from_args(args: &[String]) -> Result<ArenaConfig, String> {
    let mut cfg = ArenaConfig::default();
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let value = args
            .get(i + 1)
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag {
            "--games" => cfg.games = value.parse().map_err(|_| "bad --games")?,
            "--depth" => cfg.depth = value.parse().map_err(|_| "bad --depth")?,
            "--nodes" => cfg.nodes = value.parse().map_err(|_| "bad --nodes")?,
            "--a" => cfg.a = Some(value.clone()),
            "--b" => cfg.b = Some(value.clone()),
            "--openings" => cfg.openings = Some(value.clone()),
            "--seed" => cfg.seed = value.parse().map_err(|_| "bad --seed")?,
            "--max-ply" => cfg.max_ply = value.parse().map_err(|_| "bad --max-ply")?,
            "--hash" => cfg.hash_mb = value.parse().map_err(|_| "bad --hash")?,
            "--workers" => cfg.workers = value.parse().map_err(|_| "bad --workers")?,
            "--clear-every" => cfg.tt_clear_every = value.parse().map_err(|_| "bad --clear-every")?,
            other => return Err(format!("unknown arena flag {other}")),
        }
        i += 2;
    }
    Ok(cfg)
}
