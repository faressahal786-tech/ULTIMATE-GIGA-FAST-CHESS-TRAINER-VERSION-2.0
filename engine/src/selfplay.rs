//! Multithreaded self-play game generation.
//!
//! Each worker thread plays complete games with its own searcher and
//! evaluator, writing PSR1 training records to its own shard file. Game
//! results are back-filled into every recorded position from the
//! side-to-move perspective.

use std::fs::File;
use std::io::{self, BufWriter};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use crate::board::{
    generate_legal, Move, MoveList, Position, BISHOP, KNIGHT, PAWN, QUEEN, ROOK,
};
use crate::data::{Record, RecordWriter};
use crate::eval::{ClassicalEval, Evaluator, NnueEvaluator};
use crate::rng::Rng;
use crate::search::{Limits, Searcher};

/// Everything the self-play generator needs.
#[derive(Clone, Debug)]
pub struct SelfPlayConfig {
    /// Number of games to generate in total.
    pub games: u32,
    /// Fixed search depth per move (0 = use node limit).
    pub depth: u32,
    /// Node limit per move (0 = unlimited).
    pub nodes: u64,
    /// Parallel games.
    pub workers: u32,
    /// Base seed; each game is seeded deterministically from it.
    pub seed: u64,
    /// Output file for training records (per-worker suffixes are added).
    pub out: String,
    /// Optional opening lines (one UCI move list per line).
    pub openings: Option<String>,
    /// Optional NNUE weight file; classical eval when absent.
    pub weights: Option<String>,
    /// Adjudicate draws after this many plies.
    pub max_ply: u32,
    /// Resign when the search score stays hopeless for several plies.
    pub resign: bool,
    /// Add random moves for the first N plies for opening diversity.
    pub random_plies: u32,
    /// Transposition table size per worker in MB.
    pub hash_mb: usize,
    /// Clear each worker's transposition table every N games (0 = never;
    /// entries from older games are aged out by the search generation).
    pub tt_clear_every: u32,
}

impl Default for SelfPlayConfig {
    fn default() -> Self {
        SelfPlayConfig {
            games: 100,
            depth: 0,
            nodes: 20_000,
            workers: 1,
            seed: 1,
            out: "selfplay.bin".into(),
            openings: None,
            weights: None,
            max_ply: 400,
            resign: true,
            random_plies: 8,
            hash_mb: 64,
            tt_clear_every: 0,
        }
    }
}

/// Statistics returned when generation finishes.
#[derive(Clone, Copy, Debug, Default)]
pub struct SelfPlayStats {
    pub games: u64,
    pub positions: u64,
    pub white_wins: u64,
    pub black_wins: u64,
    pub draws: u64,
    pub elapsed_ms: u64,
}

impl SelfPlayStats {
    pub fn merge(&mut self, other: &SelfPlayStats) {
        self.games += other.games;
        self.positions += other.positions;
        self.white_wins += other.white_wins;
        self.black_wins += other.black_wins;
        self.draws += other.draws;
    }

    pub fn games_per_sec(&self) -> f64 {
        if self.elapsed_ms == 0 {
            0.0
        } else {
            self.games as f64 * 1000.0 / self.elapsed_ms as f64
        }
    }

    pub fn positions_per_sec(&self) -> f64 {
        if self.elapsed_ms == 0 {
            0.0
        } else {
            self.positions as f64 * 1000.0 / self.elapsed_ms as f64
        }
    }
}

enum EvalKind {
    Classical,
    Nnue(String),
}

impl EvalKind {
    fn make(&self) -> io::Result<Box<dyn Evaluator>> {
        match self {
            EvalKind::Classical => Ok(Box::new(ClassicalEval)),
            EvalKind::Nnue(path) => Ok(Box::new(NnueEvaluator::from_file(path)?)),
        }
    }
}

/// Runs self-play and writes records to per-worker shards of `cfg.out`.
pub fn run(cfg: &SelfPlayConfig) -> io::Result<SelfPlayStats> {
    let start = Instant::now();
    let workers = if cfg.workers == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(1)
    } else {
        cfg.workers
    };
    if cfg.games == 0 {
        return Ok(SelfPlayStats::default());
    }
    // No point starting workers that can never be handed a game: each worker
    // allocates its own transposition table.
    let workers = workers.min(cfg.games);
    if cfg.depth == 0 && cfg.nodes == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "selfplay needs --depth or --nodes",
        ));
    }

    let openings = match &cfg.openings {
        Some(path) => load_openings(path)?,
        None => Vec::new(),
    };
    let eval_kind = match &cfg.weights {
        Some(path) => EvalKind::Nnue(path.clone()),
        None => EvalKind::Classical,
    };
    // Validate the NNUE file once before spawning workers.
    if let EvalKind::Nnue(path) = &eval_kind {
        NnueEvaluator::from_file(path)?;
    }

    let next_game = AtomicU32::new(0);
    let stem = cfg.out.strip_suffix(".bin").unwrap_or(&cfg.out);

    let results: Vec<io::Result<SelfPlayStats>> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for worker_id in 0..workers {
            let next_game = &next_game;
            let openings = &openings;
            let eval_kind = &eval_kind;
            let stem = stem.to_string();
            handles.push(scope.spawn(move || {
                worker(cfg, worker_id, next_game, openings, eval_kind, &stem)
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| {
                    Err(io::Error::new(io::ErrorKind::Other, "self-play worker panicked"))
                })
            })
            .collect()
    });

    let mut total = SelfPlayStats::default();
    for r in results {
        total.merge(&r?);
    }
    total.elapsed_ms = start.elapsed().as_millis() as u64;

    println!(
        "selfplay: {} games ({}W {}B {}D), {} positions in {:.1}s = {:.2} games/s, {:.0} pos/s",
        total.games,
        total.white_wins,
        total.black_wins,
        total.draws,
        total.positions,
        total.elapsed_ms as f64 / 1000.0,
        total.games_per_sec(),
        total.positions_per_sec()
    );
    Ok(total)
}

fn worker(
    cfg: &SelfPlayConfig,
    worker_id: u32,
    next_game: &AtomicU32,
    openings: &[Vec<Move>],
    eval_kind: &EvalKind,
    stem: &str,
) -> io::Result<SelfPlayStats> {
    let path = format!("{stem}-w{worker_id}.bin");
    let file = File::create(&path)?;
    let mut writer = RecordWriter::new(BufWriter::with_capacity(1 << 20, file))?;
    let mut searcher = Searcher::new(cfg.hash_mb);
    let mut eval = eval_kind.make()?;
    let mut stats = SelfPlayStats::default();
    // Reused across games: no per-game heap traffic.
    let mut keys: Vec<u64> = Vec::with_capacity(cfg.max_ply as usize + 64);
    let mut records: Vec<Record> = Vec::with_capacity(cfg.max_ply as usize + 16);
    let mut games_played = 0u32;

    loop {
        let game_id = next_game.fetch_add(1, Ordering::Relaxed);
        if game_id >= cfg.games {
            break;
        }
        if cfg.tt_clear_every != 0 && games_played % cfg.tt_clear_every == 0 {
            searcher.clear();
        }
        games_played += 1;
        let mut rng = Rng::new(cfg.seed ^ (game_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let (winner, plies) = play_game(
            cfg,
            &mut searcher,
            &mut *eval,
            openings,
            &mut rng,
            game_id,
            &mut keys,
            &mut records,
        );
        writer.write_all(&records)?;
        writer.flush()?;
        stats.games += 1;
        stats.positions += records.len() as u64;
        match winner {
            Some(0) => stats.white_wins += 1,
            Some(_) => stats.black_wins += 1,
            None => stats.draws += 1,
        }
        let _ = plies;
    }
    Ok(stats)
}

/// True when the current position occurred three times. Only positions since
/// the last irreversible move (halfmove clock) can repeat, so scanning that
/// window is equivalent to scanning the whole game history.
#[inline]
pub(crate) fn threefold_repetition(keys: &[u64], halfmove: u16) -> bool {
    let Some(&key) = keys.last() else {
        return false;
    };
    let window = (halfmove as usize + 1).min(keys.len());
    let mut seen = 0;
    for &k in keys[keys.len() - window..].iter().rev() {
        if k == key {
            seen += 1;
            if seen >= 3 {
                return true;
            }
        }
    }
    false
}

/// Plays one game into `records` (results back-filled). Returns the winner
/// color (None for a draw) and the number of plies.
///
/// `keys` and `records` are caller-owned scratch buffers reused across games.
#[allow(clippy::too_many_arguments)]
fn play_game(
    cfg: &SelfPlayConfig,
    searcher: &mut Searcher,
    eval: &mut dyn Evaluator,
    openings: &[Vec<Move>],
    rng: &mut Rng,
    game_id: u32,
    keys: &mut Vec<u64>,
    records: &mut Vec<Record>,
) -> (Option<usize>, u32) {
    let mut pos = Position::startpos();
    keys.clear();
    keys.push(pos.key);
    records.clear();
    let mut ply: u32 = 0;

    if !openings.is_empty() {
        let line = &openings[rng.below(openings.len() as u32) as usize];
        for &mv in line {
            pos.make_move(mv);
            keys.push(pos.key);
            ply += 1;
        }
    }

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

    let mut random_left = cfg.random_plies;
    let mut resign_streak = 0u32;
    let winner: Option<usize>;

    loop {
        // Draw adjudication runs before move generation; the only thing that
        // outranks it is checkmate, so legal moves are generated only when the
        // side to move is in check (as the old movegen-first order did).
        if pos.halfmove >= 100
            || threefold_repetition(keys, pos.halfmove)
            || insufficient_material(&pos)
            || ply >= cfg.max_ply
        {
            if pos.in_check() {
                let mut legal = MoveList::new();
                generate_legal(&pos, &mut legal);
                if legal.is_empty() {
                    winner = Some(pos.side_to_move() ^ 1);
                    break;
                }
            }
            winner = None;
            break;
        }

        if random_left > 0 {
            let mut legal = MoveList::new();
            generate_legal(&pos, &mut legal);
            if legal.is_empty() {
                winner = if pos.in_check() {
                    Some(pos.side_to_move() ^ 1)
                } else {
                    None // stalemate
                };
                break;
            }
            random_left -= 1;
            let mv = legal.get(rng.below(legal.len() as u32) as usize);
            pos.make_move(mv);
            keys.push(pos.key);
            ply += 1;
            continue;
        }

        let result = searcher.search(&mut pos, &limits, eval, &mut |_| {});

        // The search always returns a move when one is legal, so this is the
        // mate/stalemate case the old pre-search movegen check caught.
        if result.best_move.is_none() {
            winner = if pos.in_check() {
                Some(pos.side_to_move() ^ 1)
            } else {
                None // stalemate
            };
            break;
        }

        if cfg.resign && ply > 20 && result.score <= -900 {
            resign_streak += 1;
            if resign_streak >= 4 {
                winner = Some(pos.side_to_move() ^ 1);
                records.push(Record::from_position(
                    &pos,
                    result.best_move,
                    result.best_move,
                    result.score.clamp(-32000, 32000) as i16,
                    result.depth.min(255) as u8,
                    0,
                    ply.min(255) as u8,
                    game_id,
                ));
                break;
            }
        } else {
            resign_streak = 0;
        }

        let mv = result.best_move;
        records.push(Record::from_position(
            &pos,
            mv,
            result.best_move,
            result.score.clamp(-32000, 32000) as i16,
            result.depth.min(255) as u8,
            0,
            ply.min(255) as u8,
            game_id,
        ));
        pos.make_move(mv);
        keys.push(pos.key);
        ply += 1;
    }

    // Back-fill the game result from each record's side-to-move perspective.
    for rec in records.iter_mut() {
        rec.result = match winner {
            Some(w) => {
                if rec.side as usize == w {
                    1
                } else {
                    -1
                }
            }
            None => 0,
        };
    }
    (winner, ply)
}

fn insufficient_material(pos: &Position) -> bool {
    if pos.pieces[PAWN - 1] | pos.pieces[ROOK - 1] | pos.pieces[QUEEN - 1] != 0 {
        return false;
    }
    let minors = pos.pieces[KNIGHT - 1].count_ones() + pos.pieces[BISHOP - 1].count_ones();
    minors <= 1
}

/// Parses an opening file into validated move sequences.
pub fn load_openings(path: &str) -> io::Result<Vec<Vec<Move>>> {
    let text = std::fs::read_to_string(path)?;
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
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("illegal opening move '{token}' at {path}:{}", line_no + 1),
                )
            })?;
            pos.make_move(mv);
            moves.push(mv);
        }
        lines.push(moves);
    }
    Ok(lines)
}

/// Parses a UCI move string in the context of `pos`, returning a legal move.
pub fn parse_uci_move(pos: &Position, text: &str) -> Option<Move> {
    let bytes = text.as_bytes();
    if bytes.len() < 4 {
        return None;
    }
    if !(b'a'..=b'h').contains(&bytes[0]) || !(b'1'..=b'8').contains(&bytes[1]) {
        return None;
    }
    if !(b'a'..=b'h').contains(&bytes[2]) || !(b'1'..=b'8').contains(&bytes[3]) {
        return None;
    }
    let from = (bytes[0] - b'a') + 8 * (bytes[1] - b'1');
    let to = (bytes[2] - b'a') + 8 * (bytes[3] - b'1');
    let promo = match bytes.get(4) {
        Some(b'n') => 2,
        Some(b'b') => 3,
        Some(b'r') => 4,
        Some(b'q') => 5,
        None => 0,
        _ => return None,
    };
    let mut list = MoveList::new();
    generate_legal(pos, &mut list);
    let found = list
        .iter()
        .find(|&mv| mv.from() == from && mv.to() == to && mv.promo() == promo);
    found
}

/// Parses `selfplay` CLI arguments (`--games 100 --depth 8 ...`).
pub fn config_from_args(args: &[String]) -> Result<SelfPlayConfig, String> {
    let mut cfg = SelfPlayConfig::default();
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if flag == "--no-resign" {
            cfg.resign = false;
            i += 1;
            continue;
        }
        let value = args
            .get(i + 1)
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag {
            "--games" => cfg.games = value.parse().map_err(|_| "bad --games")?,
            "--depth" => cfg.depth = value.parse().map_err(|_| "bad --depth")?,
            "--nodes" => cfg.nodes = value.parse().map_err(|_| "bad --nodes")?,
            "--workers" => cfg.workers = value.parse().map_err(|_| "bad --workers")?,
            "--seed" => cfg.seed = value.parse().map_err(|_| "bad --seed")?,
            "--out" => cfg.out = value.clone(),
            "--openings" => cfg.openings = Some(value.clone()),
            "--weights" => cfg.weights = Some(value.clone()),
            "--max-ply" => cfg.max_ply = value.parse().map_err(|_| "bad --max-ply")?,
            "--random-plies" => {
                cfg.random_plies = value.parse().map_err(|_| "bad --random-plies")?
            }
            "--hash" => cfg.hash_mb = value.parse().map_err(|_| "bad --hash")?,
            "--clear-every" => cfg.tt_clear_every = value.parse().map_err(|_| "bad --clear-every")?,
            other => return Err(format!("unknown selfplay flag {other}")),
        }
        i += 2;
    }
    Ok(cfg)
}
