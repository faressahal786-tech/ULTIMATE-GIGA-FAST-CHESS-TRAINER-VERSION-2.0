//! UCI protocol front end.
//!
//! The search runs on a background thread so the main loop keeps reading
//! stdin (needed for `stop` and `isready` during an infinite search).

use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use crate::board::{perft, Position};
use crate::eval::{ClassicalEval, Evaluator, NnueEvaluator};
use crate::search::tt::{MATE_SCORE, MATE_THRESHOLD};
use crate::search::{Limits, SearchInfo, SearchResult, Searcher};
use crate::selfplay::parse_uci_move;

enum EvalKind {
    Classical,
    Nnue(String),
}

struct RunningSearch {
    stop: Arc<AtomicBool>,
    handle: JoinHandle<(SearchResult, Searcher)>,
}

pub struct Engine {
    pos: Position,
    searcher: Searcher,
    history: Vec<u64>,
    eval_kind: EvalKind,
    running: Option<RunningSearch>,
}

impl Engine {
    pub fn new(hash_mb: usize) -> Engine {
        Engine {
            pos: Position::startpos(),
            searcher: Searcher::new(hash_mb),
            history: vec![Position::startpos().key],
            eval_kind: EvalKind::Classical,
            running: None,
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

    fn go(&mut self, limits: Limits) {
        self.stop_search();
        let pos = self.pos;
        let mut searcher = std::mem::replace(&mut self.searcher, Searcher::new(1));
        let stop = searcher.stop.clone();
        stop.store(false, Ordering::Relaxed);
        let eval = self.make_eval();
        let handle = std::thread::spawn(move || {
            let mut pos = pos;
            let mut eval = eval;
            let result = searcher.search(&mut pos, &limits, &mut *eval, &mut |info| print_info(info));
            if result.best_move.is_none() {
                println!("bestmove 0000");
            } else if result.ponder.is_none() {
                println!("bestmove {:?}", result.best_move);
            } else {
                println!("bestmove {:?} ponder {:?}", result.best_move, result.ponder);
            }
            let _ = io::stdout().flush();
            (result, searcher)
        });
        self.running = Some(RunningSearch { stop, handle });
    }

    /// Stops a running search (if any) and reclaims the searcher/TT.
    pub fn stop_search(&mut self) {
        if let Some(run) = self.running.take() {
            run.stop.store(true, Ordering::Relaxed);
            match run.handle.join() {
                Ok((_, searcher)) => self.searcher = searcher,
                Err(_) => eprintln!("info string search thread panicked"),
            }
        }
    }

    fn set_position(&mut self, line: &str) -> Result<(), String> {
        self.stop_search();
        let mut tokens = line.split_whitespace();
        match tokens.next() {
            Some("startpos") => {
                self.pos = Position::startpos();
            }
            Some("fen") => {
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
        }
        Ok(())
    }

    fn set_option(&mut self, line: &str) -> Result<(), String> {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let name_start = tokens.iter().position(|&t| t == "name").ok_or("missing 'name'")?;
        let value_start = tokens.iter().position(|&t| t == "value");
        let name_end = value_start.unwrap_or(tokens.len());
        let name = tokens[name_start + 1..name_end].join(" ");
        match name.as_str() {
            "Hash" => {
                let value = tokens
                    .get(value_start.ok_or("missing 'value'")? + 1)
                    .ok_or("missing hash value")?;
                let mb: usize = value.parse().map_err(|_| "bad Hash value")?;
                self.stop_search();
                self.searcher.set_hash(mb.clamp(1, 8192));
            }
            "EvalFile" => {
                let path = tokens[value_start.ok_or("missing 'value'")? + 1..].join(" ");
                if path.is_empty() || path == "<empty>" {
                    self.eval_kind = EvalKind::Classical;
                } else {
                    self.eval_kind = EvalKind::Nnue(path);
                }
            }
            other => eprintln!("info string unknown option '{other}'"),
        }
        Ok(())
    }
}

fn print_info(info: &SearchInfo) {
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
    println!(
        "info depth {} seldepth {} score {} nodes {} nps {:.0} hashfull {} time {} pv{}",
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

fn parse_limits(tokens: &[&str]) -> Limits {
    let mut limits = Limits::default();
    let mut i = 0;
    let ms = |s: &str| s.parse::<u64>().ok().map(Duration::from_millis);
    while i < tokens.len() {
        let value = tokens.get(i + 1).copied();
        match tokens[i] {
            "wtime" => limits.wtime = value.and_then(ms),
            "btime" => limits.btime = value.and_then(ms),
            "winc" => limits.winc = value.and_then(ms),
            "binc" => limits.binc = value.and_then(ms),
            "movestogo" => limits.movestogo = value.and_then(|v| v.parse().ok()),
            "depth" => limits.depth = value.and_then(|v| v.parse().ok()),
            "nodes" => limits.nodes = value.and_then(|v| v.parse().ok()),
            "movetime" => limits.movetime = value.and_then(ms),
            "infinite" => {
                limits.infinite = true;
                i += 1;
                continue;
            }
            _ => {}
        }
        i += 2;
    }
    if limits.infinite {
        limits.wtime = None;
        limits.btime = None;
        limits.movetime = None;
        limits.depth = None;
        limits.nodes = None;
    }
    limits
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
            println!("id name Pawnstorm 0.12.0");
            println!("id author Pawnstorm Team");
            println!("option name Hash type spin default 64 min 1 max 8192");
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
        }
        "position" => engine.set_position(rest)?,
        "go" => {
            let tokens: Vec<&str> = rest.split_whitespace().collect();
            engine.go(parse_limits(&tokens));
        }
        "stop" => engine.stop_search(),
        "ponderhit" => {}
        "setoption" => engine.set_option(rest)?,
        "d" => {
            println!("{}", engine.pos);
            println!("fen: {}", engine.pos.to_fen());
            println!("key: {:016x}", engine.pos.key);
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
