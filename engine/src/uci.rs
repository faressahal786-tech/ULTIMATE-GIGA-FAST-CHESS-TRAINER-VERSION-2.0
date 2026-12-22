//! UCI protocol front end.
//!
//! The search runs on a background thread so the main loop keeps reading
//! stdin (needed for `stop`, `ponderhit` and `isready` during a search).
//!
//! Advertised options: `Hash`, `Threads`, `MultiPV`, `Ponder`, `OwnBook`,
//! `BookFile` and `EvalFile`. `UCI_Opponent` and `UCI_Chess960` are accepted
//! but ignored: the engine always plays standard chess and has no opponent
//! model.

use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::board::{generate_legal, perft, Move, MoveList, Position};
use crate::book::Book;
use crate::eval::{ClassicalEval, Evaluator, NnueEvaluator};
use crate::search::timeman;
use crate::search::tt::{MATE_SCORE, MATE_THRESHOLD};
use crate::search::{Limits, SearchInfo, SearchResult, Searcher};
use crate::selfplay::parse_uci_move;

/// Upper bound advertised for the `Threads` option.
const MAX_THREADS: usize = 32;
/// Upper bound for `MultiPV`: every extra PV is a full re-search.
const MAX_MULTIPV: usize = 3;

enum EvalKind {
    Classical,
    Nnue(String),
}

struct RunningSearch {
    stop: Arc<AtomicBool>,
    handle: JoinHandle<(Option<SearchResult>, Searcher)>,
    /// Set while a `go ponder` search runs: `bestmove` is held back until
    /// the gate is released by `ponderhit` (or `stop`).
    ponder: Option<PonderState>,
    /// Identifies this search; a ponderhit timer only stops its own search.
    generation: u64,
}

struct PonderState {
    /// `true` releases the final `bestmove` line.
    release: Arc<(Mutex<bool>, Condvar)>,
    /// Limits from the original `go ponder`, applied on `ponderhit`.
    limits: Limits,
    /// Depth/nodes caps applied by the info callback once the ponder hits
    /// (a running search cannot change its own limits).
    caps: Arc<PonderCaps>,
}

#[derive(Default)]
struct PonderCaps {
    /// 0 = no cap.
    depth: AtomicU32,
    /// 0 = no cap.
    nodes: AtomicU64,
}

pub struct Engine {
    pos: Position,
    searcher: Searcher,
    history: Vec<u64>,
    /// Moves played from the start position (opening book probing).
    moves: Vec<Move>,
    /// Whether `pos` came from `position startpos`; the book only knows
    /// start-position lines.
    from_start: bool,
    eval_kind: EvalKind,
    running: Option<RunningSearch>,
    multipv: usize,
    own_book: bool,
    book_path: String,
    book: Option<Book>,
    search_id: u64,
    /// Latest search id, shared with ponderhit timers so a stale timer can
    /// never stop a later search.
    current_search: Arc<AtomicU64>,
}

impl Engine {
    pub fn new(hash_mb: usize) -> Engine {
        Engine {
            pos: Position::startpos(),
            searcher: Searcher::new(hash_mb),
            history: vec![Position::startpos().key],
            moves: Vec::new(),
            from_start: true,
            eval_kind: EvalKind::Classical,
            running: None,
            multipv: 1,
            own_book: false,
            book_path: "openings.txt".to_string(),
            book: None,
            search_id: 0,
            current_search: Arc::new(AtomicU64::new(0)),
        }
    }

    fn make_eval(&self) -> Box<dyn Evaluator + Send> {
        match &self.eval_kind {
            EvalKind::Classical => Box::new(ClassicalEval),
            EvalKind::Nnue(path) => match NnueEvaluator::from_file(path) {
                Ok(nn) => Box::new(nn),
                Err(e) => {
                    eprintln!("info string failed to load NNUE weights: {e}");
                    Box::new(ClassicalEval)
                }
            },
        }
    }

    fn load_book(&mut self) {
        if self.book.is_some() {
            return;
        }
        match Book::load(&self.book_path) {
            Ok(book) => self.book = Some(book),
            Err(e) => {
                eprintln!("info string failed to load opening book '{}': {e}", self.book_path)
            }
        }
    }

    fn go(&mut self, params: GoParams) {
        self.stop_search();
        self.search_id += 1;
        self.current_search.store(self.search_id, Ordering::Relaxed);
        let generation = self.search_id;

        // Legal root moves; `searchmoves` narrows them.
        let mut legal = MoveList::new();
        generate_legal(&self.pos, &mut legal);
        let mut pool: Vec<Move> = legal.iter().collect();
        if !params.searchmoves.is_empty() {
            let mut allowed = Vec::new();
            for token in &params.searchmoves {
                match parse_uci_move(&self.pos, token) {
                    Some(mv) if !allowed.contains(&mv) => allowed.push(mv),
                    Some(_) => {}
                    None => eprintln!("info string ignoring illegal searchmove '{token}'"),
                }
            }
            if allowed.is_empty() {
                eprintln!("info string no legal searchmoves, searching every move");
            } else {
                pool.retain(|mv| allowed.contains(mv));
            }
        }
        if pool.is_empty() {
            println!("bestmove 0000");
            let _ = io::stdout().flush();
            return;
        }

        // Opening book: play a known continuation instead of searching.
        if self.own_book && !params.ponder && params.searchmoves.is_empty() && self.from_start {
            self.load_book();
            let mv = self.book.as_ref().and_then(|book| book.probe(&self.moves));
            if let Some(mv) = mv.filter(|mv| pool.contains(mv)) {
                println!("info string book move");
                println!("bestmove {mv:?}");
                let _ = io::stdout().flush();
                return;
            }
        }

        // While pondering the search runs without limits; `ponderhit` applies
        // the real ones. MultiPV is disabled while pondering (repeated
        // searches do not fit the ponder time switch).
        let total = if params.ponder { 1 } else { self.multipv };
        // Only restrict the root when something is actually excluded.
        let restrict = !params.searchmoves.is_empty() || total > 1;
        let (limits, ponder) = if params.ponder {
            (
                Limits {
                    infinite: true,
                    ..Limits::default()
                },
                Some(PonderState {
                    release: Arc::new((Mutex::new(false), Condvar::new())),
                    limits: params.limits.clone(),
                    caps: Arc::new(PonderCaps::default()),
                }),
            )
        } else {
            (params.limits.clone(), None)
        };
        let gate = ponder.as_ref().map(|p| p.release.clone());
        let caps = ponder.as_ref().map(|p| p.caps.clone());

        let pos = self.pos;
        let mut searcher = std::mem::replace(&mut self.searcher, Searcher::new(1));
        let stop = searcher.stop.clone();
        stop.store(false, Ordering::Relaxed);
        let thread_stop = stop.clone();
        let eval = self.make_eval();
        let handle = std::thread::spawn(move || {
            let stop = thread_stop;
            let mut pos = pos;
            let mut eval = eval;
            let mut first: Option<SearchResult> = None;
            for i in 1..=total {
                if pool.is_empty() || (i > 1 && stop.load(Ordering::Relaxed)) {
                    break;
                }
                // MultiPV: re-search with the already reported best moves
                // excluded from the root.
                if restrict {
                    searcher.set_root_moves(Some(pool.clone()));
                } else {
                    searcher.set_root_moves(None);
                }
                let part = scale_limits(&limits, total);
                let result = searcher.search(&mut pos, &part, &mut *eval, &mut |info| {
                    print_info(info, if total > 1 { Some(i) } else { None });
                    if let Some(caps) = &caps {
                        let depth = caps.depth.load(Ordering::Relaxed);
                        let nodes = caps.nodes.load(Ordering::Relaxed);
                        if (depth != 0 && info.depth >= depth)
                            || (nodes != 0 && info.nodes >= nodes)
                        {
                            stop.store(true, Ordering::Relaxed);
                        }
                    }
                });
                pool.retain(|&m| m != result.best_move);
                if first.is_none() {
                    first = Some(result);
                }
                if stop.load(Ordering::Relaxed) {
                    break;
                }
            }

            // Hold `bestmove` back until ponderhit or stop releases it.
            if let Some(gate) = gate {
                let (lock, cv) = &*gate;
                let mut released = lock.lock().unwrap_or_else(|e| e.into_inner());
                while !*released {
                    released = cv.wait(released).unwrap_or_else(|e| e.into_inner());
                }
            }

            searcher.set_root_moves(None);
            match &first {
                Some(r) if !r.best_move.is_none() && !r.ponder.is_none() => {
                    println!("bestmove {:?} ponder {:?}", r.best_move, r.ponder)
                }
                Some(r) if !r.best_move.is_none() => println!("bestmove {:?}", r.best_move),
                _ => println!("bestmove 0000"),
            }
            let _ = io::stdout().flush();
            (first, searcher)
        });
        self.running = Some(RunningSearch {
            stop,
            handle,
            ponder,
            generation,
        });
    }

    /// Stops a running search (if any) and reclaims the searcher/TT.
    pub fn stop_search(&mut self) {
        if let Some(run) = self.running.take() {
            let RunningSearch {
                stop,
                handle,
                ponder,
                ..
            } = run;
            stop.store(true, Ordering::Relaxed);
            if let Some(ponder) = ponder {
                let (lock, cv) = &*ponder.release;
                let mut released = lock.lock().unwrap_or_else(|e| e.into_inner());
                *released = true;
                cv.notify_all();
            }
            match handle.join() {
                Ok((_, searcher)) => self.searcher = searcher,
                Err(_) => eprintln!("info string search thread panicked"),
            }
        }
    }

    /// Switches a pondering search to the real time allocation: releases the
    /// pending `bestmove` and applies the limits from `go ponder`.
    fn ponderhit(&mut self) {
        let Some(run) = self.running.as_mut() else {
            return;
        };
        let Some(ponder) = run.ponder.take() else {
            return;
        };
        {
            let (lock, cv) = &*ponder.release;
            let mut released = lock.lock().unwrap_or_else(|e| e.into_inner());
            *released = true;
            cv.notify_all();
        }
        // Depth/nodes limits are enforced by the info callback caps...
        if let Some(depth) = ponder.limits.depth {
            ponder.caps.depth.store(depth, Ordering::Relaxed);
        }
        if let Some(nodes) = ponder.limits.nodes {
            ponder.caps.nodes.store(nodes, Ordering::Relaxed);
        }
        // ...and time limits by a timer that sets the stop flag.
        let (_, hard) = timeman::allocate(&ponder.limits, self.pos.side_to_move(), 32);
        if hard != Duration::MAX {
            let stop = run.stop.clone();
            let generation = run.generation;
            let current = self.current_search.clone();
            std::thread::spawn(move || {
                std::thread::sleep(hard);
                if current.load(Ordering::Relaxed) == generation {
                    stop.store(true, Ordering::Relaxed);
                }
            });
        }
    }

    fn set_position(&mut self, line: &str) -> Result<(), String> {
        self.stop_search();
        self.moves.clear();
        let mut tokens = line.split_whitespace();
        match tokens.next() {
            Some("startpos") => {
                self.pos = Position::startpos();
                self.from_start = true;
            }
            Some("fen") => {
                self.from_start = false;
                let mut fields = Vec::new();
                let mut early_moves: Option<Vec<&str>> = None;
                while fields.len() < 6 {
                    match tokens.next() {
                        Some("moves") => {
                            early_moves = Some(tokens.by_ref().collect());
                            break;
                        }
                        Some(t) => fields.push(t),
                        None => break,
                    }
                }
                self.pos = Position::from_fen(&fields.join(" "))?;
                self.history = vec![self.pos.key];
                if let Some(moves) = early_moves {
                    let mut rest = vec!["moves"];
                    rest.extend(moves);
                    return self.apply_moves(&rest);
                }
                // No early "moves": any remaining tokens are handled below.
            }
            _ => return Err("position needs 'startpos' or 'fen'".into()),
        }
        self.history = vec![self.pos.key];
        let rest: Vec<&str> = tokens.collect();
        self.apply_moves(&rest)
    }

    fn apply_moves(&mut self, tokens: &[&str]) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        if tokens[0] != "moves" {
            return Err(format!("expected 'moves', got '{}'", tokens[0]));
        }
        for token in &tokens[1..] {
            let mv = parse_uci_move(&self.pos, token)
                .ok_or_else(|| format!("illegal move '{token}'"))?;
            self.pos.make_move(mv);
            self.history.push(self.pos.key);
            self.moves.push(mv);
        }
        Ok(())
    }

    fn set_option(&mut self, line: &str) -> Result<(), String> {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let name_start = tokens
            .iter()
            .position(|&t| t == "name")
            .ok_or("missing 'name'")?;
        let value_start = tokens.iter().position(|&t| t == "value");
        let name_end = value_start.unwrap_or(tokens.len());
        let name = tokens[name_start + 1..name_end].join(" ");
        let value = value_start.ok_or("missing 'value'")? + 1;
        match name.as_str() {
            "Hash" => {
                let mb: usize = tokens
                    .get(value)
                    .ok_or("missing hash value")?
                    .parse()
                    .map_err(|_| "bad Hash value")?;
                self.stop_search();
                self.searcher.set_hash(mb.clamp(1, 8192));
            }
            "Threads" => {
                let n: usize = tokens
                    .get(value)
                    .ok_or("missing Threads value")?
                    .parse()
                    .map_err(|_| "bad Threads value")?;
                self.stop_search();
                self.searcher.set_threads(n.clamp(1, MAX_THREADS));
            }
            "MultiPV" => {
                let n: usize = tokens
                    .get(value)
                    .ok_or("missing MultiPV value")?
                    .parse()
                    .map_err(|_| "bad MultiPV value")?;
                self.multipv = n.clamp(1, MAX_MULTIPV);
            }
            "OwnBook" => {
                self.own_book = matches!(
                    tokens.get(value).copied(),
                    Some("true" | "1" | "yes" | "on")
                );
                if self.own_book {
                    self.load_book();
                }
            }
            "BookFile" => {
                self.book_path = tokens[value..].join(" ");
                self.book = None;
                if self.own_book {
                    self.load_book();
                }
            }
            "EvalFile" => {
                let path = tokens[value..].join(" ");
                if path.is_empty() || path == "<empty>" {
                    self.eval_kind = EvalKind::Classical;
                } else {
                    self.eval_kind = EvalKind::Nnue(path);
                }
            }
            // Accepted for GUI compatibility but ignored (documented).
            "Ponder" | "UCI_Opponent" | "UCI_Chess960" => {}
            other => eprintln!("info string unknown option '{other}'"),
        }
        Ok(())
    }
}

fn print_info(info: &SearchInfo, multipv: Option<usize>) {
    let elapsed = info.time.as_secs_f64().max(1e-6);
    let nps = info.nodes as f64 / elapsed;
    let score = if info.score.abs() >= MATE_THRESHOLD {
        let moves = (MATE_SCORE - info.score.abs() + 1) / 2;
        if info.score > 0 {
            format!("mate {moves}")
        } else {
            format!("mate {}", -moves)
        }
    } else {
        format!("cp {}", info.score)
    };
    let pv: String = info
        .pv
        .iter()
        .map(|mv| format!(" {mv:?}"))
        .collect::<Vec<_>>()
        .join("");
    let multipv = multipv.map(|i| format!(" multipv {i}")).unwrap_or_default();
    println!(
        "info{multipv} depth {} seldepth {} score {} nodes {} nps {:.0} hashfull {} time {} pv{}",
        info.depth,
        info.seldepth,
        score,
        info.nodes,
        nps,
        info.hashfull,
        info.time.as_millis(),
        pv
    );
}

/// One parsed `go` command.
#[derive(Default)]
struct GoParams {
    limits: Limits,
    ponder: bool,
    searchmoves: Vec<String>,
}

/// Keywords that end a `searchmoves` list.
const GO_KEYWORDS: [&str; 12] = [
    "searchmoves",
    "ponder",
    "wtime",
    "btime",
    "winc",
    "binc",
    "movestogo",
    "depth",
    "nodes",
    "mate",
    "movetime",
    "infinite",
];

fn parse_go(tokens: &[&str]) -> GoParams {
    let mut params = GoParams::default();
    let ms = |s: &str| s.parse::<u64>().ok().map(Duration::from_millis);
    let mut i = 0;
    while i < tokens.len() {
        let value = tokens.get(i + 1).copied();
        match tokens[i] {
            "searchmoves" => {
                i += 1;
                while i < tokens.len() && !GO_KEYWORDS.contains(&tokens[i]) {
                    params.searchmoves.push(tokens[i].to_string());
                    i += 1;
                }
                continue;
            }
            "ponder" => {
                params.ponder = true;
                i += 1;
                continue;
            }
            "wtime" => params.limits.wtime = value.and_then(ms),
            "btime" => params.limits.btime = value.and_then(ms),
            "winc" => params.limits.winc = value.and_then(ms),
            "binc" => params.limits.binc = value.and_then(ms),
            "movestogo" => params.limits.movestogo = value.and_then(|v| v.parse().ok()),
            "depth" => params.limits.depth = value.and_then(|v| v.parse().ok()),
            "nodes" => params.limits.nodes = value.and_then(|v| v.parse().ok()),
            "movetime" => params.limits.movetime = value.and_then(ms),
            "infinite" => {
                params.limits.infinite = true;
                i += 1;
                continue;
            }
            _ => {}
        }
        i += 2;
    }
    if params.limits.infinite {
        params.limits.wtime = None;
        params.limits.btime = None;
        params.limits.movetime = None;
        params.limits.depth = None;
        params.limits.nodes = None;
    }
    params
}

/// Divides the time budget between the MultiPV re-searches.
fn scale_limits(limits: &Limits, parts: usize) -> Limits {
    if parts <= 1 {
        return limits.clone();
    }
    let parts = parts as u32;
    let share = |d: Option<Duration>| d.map(|d| d / parts);
    Limits {
        wtime: share(limits.wtime),
        btime: share(limits.btime),
        winc: share(limits.winc),
        binc: share(limits.binc),
        movetime: share(limits.movetime),
        ..limits.clone()
    }
}

/// Runs the UCI loop on stdin/stdout until `quit` or EOF.
pub fn uci_loop() {
    let mut engine = Engine::new(64);
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let line = line.trim().to_string();
        if line.is_empty() {
            continue;
        }
        match handle(&mut engine, &line) {
            Ok(true) => {}
            Ok(false) => break,
            Err(e) => eprintln!("info string error: {e}"),
        }
    }
    engine.stop_search();
}

/// Handles one UCI command. Returns false on `quit`.
pub fn handle(engine: &mut Engine, line: &str) -> Result<bool, String> {
    let mut parts = line.splitn(2, char::is_whitespace);
    let cmd = parts.next().unwrap_or("");
    let rest = parts.next().unwrap_or("").trim();
    match cmd {
        "uci" => {
            println!("id name Pawnstorm {}", env!("CARGO_PKG_VERSION"));
            println!("id author Pawnstorm Team");
            println!("option name Hash type spin default 64 min 1 max 8192");
            println!(
                "option name Threads type spin default {} min 1 max {MAX_THREADS}",
                engine.searcher.threads()
            );
            println!("option name MultiPV type spin default 1 min 1 max {MAX_MULTIPV}");
            println!("option name Ponder type check default false");
            println!("option name OwnBook type check default false");
            println!("option name BookFile type string default openings.txt");
            println!("option name EvalFile type string default <empty>");
            println!("uciok");
            let _ = io::stdout().flush();
        }
        "isready" => {
            println!("readyok");
            let _ = io::stdout().flush();
        }
        "ucinewgame" => {
            engine.stop_search();
            engine.searcher.clear();
            engine.pos = Position::startpos();
            engine.history = vec![engine.pos.key];
            engine.moves.clear();
            engine.from_start = true;
        }
        "position" => engine.set_position(rest)?,
        "go" => {
            let tokens: Vec<&str> = rest.split_whitespace().collect();
            engine.go(parse_go(&tokens));
        }
        "stop" => engine.stop_search(),
        "ponderhit" => engine.ponderhit(),
        "setoption" => engine.set_option(rest)?,
        "d" => {
            println!("{}", engine.pos);
            println!("fen: {}", engine.pos.to_fen());
            println!("key: {:016x}", engine.pos.key);
            if !engine.moves.is_empty() {
                let moves: Vec<String> = engine.moves.iter().map(|m| format!("{m:?}")).collect();
                println!("moves: {}", moves.join(" "));
            }
        }
        "perft" => {
            let depth: u32 = rest.trim().parse().unwrap_or(1);
            let mut pos = engine.pos;
            println!("perft({depth}) = {}", perft(&mut pos, depth));
        }
        "quit" => {
            engine.stop_search();
            return Ok(false);
        }
        _ => {}
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_go_time_controls() {
        let p = parse_go(&[
            "wtime", "1000", "btime", "2000", "winc", "10", "binc", "20", "movestogo", "30",
        ]);
        assert_eq!(p.limits.wtime, Some(Duration::from_millis(1000)));
        assert_eq!(p.limits.btime, Some(Duration::from_millis(2000)));
        assert_eq!(p.limits.winc, Some(Duration::from_millis(10)));
        assert_eq!(p.limits.binc, Some(Duration::from_millis(20)));
        assert_eq!(p.limits.movestogo, Some(30));
        assert!(!p.ponder);
        assert!(p.searchmoves.is_empty());
    }

    #[test]
    fn parses_searchmoves_until_the_next_keyword() {
        let p = parse_go(&[
            "ponder", "searchmoves", "e2e4", "d2d4", "wtime", "5000", "btime", "4000",
        ]);
        assert!(p.ponder);
        assert_eq!(p.searchmoves, vec!["e2e4", "d2d4"]);
        assert_eq!(p.limits.wtime, Some(Duration::from_millis(5000)));
        assert_eq!(p.limits.btime, Some(Duration::from_millis(4000)));
    }

    #[test]
    fn infinite_ignores_time_controls() {
        let p = parse_go(&["wtime", "1000", "movetime", "50", "infinite"]);
        assert!(p.limits.infinite);
        assert_eq!(p.limits.wtime, None);
        assert_eq!(p.limits.movetime, None);
    }

    #[test]
    fn splits_time_between_multipv_searches() {
        let limits = Limits {
            movetime: Some(Duration::from_millis(900)),
            wtime: Some(Duration::from_millis(3000)),
            ..Default::default()
        };
        let scaled = scale_limits(&limits, 3);
        assert_eq!(scaled.movetime, Some(Duration::from_millis(300)));
        assert_eq!(scaled.wtime, Some(Duration::from_millis(1000)));
        assert_eq!(scale_limits(&limits, 1).movetime, limits.movetime);
    }

    #[test]
    fn multipv_option_is_clamped() {
        let mut engine = Engine::new(1);
        engine.set_option("name MultiPV value 10").unwrap();
        assert_eq!(engine.multipv, MAX_MULTIPV);
        engine.set_option("name MultiPV value 0").unwrap();
        assert_eq!(engine.multipv, 1);
        engine.set_option("name MultiPV value 2").unwrap();
        assert_eq!(engine.multipv, 2);
    }

    #[test]
    fn threads_option_is_clamped() {
        let mut engine = Engine::new(1);
        engine.set_option("name Threads value 99").unwrap();
        assert_eq!(engine.searcher.threads(), MAX_THREADS);
        engine.set_option("name Threads value 0").unwrap();
        assert_eq!(engine.searcher.threads(), 1);
    }

    #[test]
    fn position_tracks_move_history() {
        let mut engine = Engine::new(1);
        engine
            .set_position("startpos moves e2e4 e7e5 g1f3")
            .unwrap();
        assert_eq!(engine.moves.len(), 3);
        assert_eq!(engine.history.len(), 4);
        assert!(engine.from_start);
        engine.set_position("startpos").unwrap();
        assert!(engine.moves.is_empty());
        engine
            .set_position("fen 8/8/8/8/8/8/8/K6k w - - 0 1")
            .unwrap();
        assert!(!engine.from_start);
    }
}
