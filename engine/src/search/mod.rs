//! Iterative deepening alpha-beta search with PVS, transposition table,
//! quiescence, aspiration windows, LMR, null move pruning and move ordering.

pub mod ordering;
pub mod timeman;
pub mod tt;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::board::{
    count, generate_legal, Move, MoveList, Position, BISHOP, KNIGHT, PAWN, QUEEN, ROOK,
};
use crate::eval::Evaluator;
use ordering::MoveOrderer;
use tt::{
    score_from_tt, score_to_tt, TranspositionTable, BOUND_EXACT, BOUND_LOWER, BOUND_UPPER,
    MATE_SCORE, MATE_THRESHOLD, MAX_PLY,
};

/// Search limits coming from UCI or self-play.
#[derive(Clone, Debug, Default)]
pub struct Limits {
    pub depth: Option<u32>,
    pub nodes: Option<u64>,
    pub movetime: Option<Duration>,
    pub wtime: Option<Duration>,
    pub btime: Option<Duration>,
    pub winc: Option<Duration>,
    pub binc: Option<Duration>,
    pub movestogo: Option<u32>,
    pub infinite: bool,
}

/// Progress report emitted after every completed depth.
#[derive(Clone, Debug)]
pub struct SearchInfo {
    pub depth: u32,
    pub seldepth: u32,
    pub score: i32,
    pub nodes: u64,
    pub time: Duration,
    pub pv: Vec<Move>,
    pub hashfull: u32,
}

#[derive(Clone, Debug)]
pub struct SearchResult {
    pub best_move: Move,
    pub ponder: Move,
    pub score: i32,
    pub depth: u32,
    pub nodes: u64,
    pub pv: Vec<Move>,
}

pub struct Searcher {
    pub tt: TranspositionTable,
    pub orderer: MoveOrderer,
    /// Set externally (e.g. UCI `stop`) to abort the search.
    pub stop: Arc<AtomicBool>,
}

impl Searcher {
    pub fn new(hash_mb: usize) -> Searcher {
        Searcher {
            tt: TranspositionTable::new(hash_mb),
            orderer: MoveOrderer::new(),
            stop: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn clear(&mut self) {
        self.tt.clear();
        self.orderer.clear();
    }

    pub fn set_hash(&mut self, hash_mb: usize) {
        self.tt = TranspositionTable::new(hash_mb);
    }

    /// Searches `pos` under `limits`, calling `info` after each depth.
    pub fn search(
        &mut self,
        pos: &mut Position,
        limits: &Limits,
        eval: &mut dyn Evaluator,
        info: &mut dyn FnMut(&SearchInfo),
    ) -> SearchResult {
        let start = Instant::now();
        let (soft_time, hard_time) = timeman::allocate(limits, pos.side_to_move(), 32);
        eval.set_position(pos);
        self.orderer.age();
        self.stop.store(false, Ordering::Relaxed);

        let mut ctx = Ctx {
            eval,
            orderer: &mut self.orderer,
            tt: &mut self.tt,
            stop_flag: &self.stop,
            limits,
            start,
            hard_time,
            nodes: 0,
            aborted: false,
            seldepth: 0,
            path: [0; MAX_PLY],
            pv: [[Move::NONE; MAX_PLY]; MAX_PLY],
            pv_len: [0; MAX_PLY],
        };

        let max_depth = limits
            .depth
            .unwrap_or(MAX_PLY as u32 - 8)
            .min(MAX_PLY as u32 - 8)
            .max(1);

        let mut best_move = Move::NONE;
        let mut best_pv: Vec<Move> = Vec::new();
        let mut best_score = 0;
        let mut last_depth = 0;
        let mut prev_score = 0;

        for depth in 1..=max_depth {
            let mut delta = 25;
            let mut alpha = -MATE_SCORE;
            let mut beta = MATE_SCORE;
            if depth >= 4 {
                alpha = (prev_score - delta).max(-MATE_SCORE);
                beta = (prev_score + delta).min(MATE_SCORE);
            }
            let mut iter_score = 0;
            let mut completed = false;
            loop {
                ctx.pv_len[0] = 0;
                let score = negamax(&mut ctx, pos, depth as i32, alpha, beta, 0);
                if ctx.aborted {
                    break;
                }
                if score <= alpha {
                    beta = (alpha + beta) / 2;
                    let new_alpha = alpha.saturating_sub(delta).max(-MATE_SCORE);
                    delta = delta.saturating_mul(2);
                    if new_alpha == alpha {
                        // Window cannot widen further; the score is a bound
                        // at the full window, accept it as the result.
                        iter_score = score;
                        completed = true;
                        break;
                    }
                    alpha = new_alpha;
                    continue;
                }
                if score >= beta {
                    let new_beta = beta.saturating_add(delta).min(MATE_SCORE);
                    delta = delta.saturating_mul(2);
                    if new_beta == beta {
                        iter_score = score;
                        completed = true;
                        break;
                    }
                    beta = new_beta;
                    continue;
                }
                iter_score = score;
                completed = true;
                break;
            }
            if !completed {
                break;
            }
            prev_score = iter_score;
            best_score = iter_score;
            last_depth = depth;
            if ctx.pv_len[0] > 0 {
                best_pv = ctx.pv[0][..ctx.pv_len[0]].to_vec();
                best_move = best_pv[0];
            }
            let elapsed = start.elapsed();
            info(&SearchInfo {
                depth,
                seldepth: ctx.seldepth as u32,
                score: best_score,
                nodes: ctx.nodes,
                time: elapsed,
                pv: best_pv.clone(),
                hashfull: ctx.tt.hashfull(),
            });
            if best_score.abs() >= MATE_THRESHOLD || depth >= max_depth {
                break;
            }
            if start.elapsed() >= soft_time {
                break;
            }
            if let Some(limit) = limits.nodes {
                if ctx.nodes >= limit {
                    break;
                }
            }
        }

        // Never return a move the engine cannot play.
        if best_move.is_none() {
            let mut list = MoveList::new();
            generate_legal(pos, &mut list);
            if !list.is_empty() {
                best_move = list.get(0);
            }
        }

        SearchResult {
            best_move,
            ponder: best_pv.get(1).copied().unwrap_or(Move::NONE),
            score: best_score,
            depth: last_depth,
            nodes: ctx.nodes,
            pv: best_pv,
        }
    }
}

/// Per-thread search context passed down the recursion.
struct Ctx<'a> {
    eval: &'a mut dyn Evaluator,
    orderer: &'a mut MoveOrderer,
    tt: &'a mut TranspositionTable,
    stop_flag: &'a AtomicBool,
    limits: &'a Limits,
    start: Instant,
    hard_time: Duration,
    nodes: u64,
    aborted: bool,
    seldepth: usize,
    /// Zobrist keys of the current search path (for repetition detection).
    path: [u64; MAX_PLY],
    pv: [[Move; MAX_PLY]; MAX_PLY],
    pv_len: [usize; MAX_PLY],
}

impl Ctx<'_> {
    #[inline]
    fn should_stop(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        // Checking the clock costs; amortize over 1024 nodes.
        if self.nodes & 1023 != 0 {
            return false;
        }
        if self.stop_flag.load(Ordering::Relaxed) {
            self.aborted = true;
            return true;
        }
        if let Some(limit) = self.limits.nodes {
            if self.nodes >= limit {
                self.aborted = true;
                return true;
            }
        }
        if self.start.elapsed() >= self.hard_time {
            self.aborted = true;
            return true;
        }
        false
    }

    #[inline]
    fn is_repetition(&self, key: u64, ply: usize) -> bool {
        self.path[..ply].contains(&key)
    }
}

#[inline]
fn has_non_pawn_material(pos: &Position, color: usize) -> bool {
    (pos.pieces[KNIGHT - 1]
        | pos.pieces[BISHOP - 1]
        | pos.pieces[ROOK - 1]
        | pos.pieces[QUEEN - 1])
        & pos.colors[color]
        != 0
}

/// True for dead-drawn material (no pawns/rooks/queens and at most one minor).
fn insufficient_material(pos: &Position) -> bool {
    if pos.pieces[PAWN - 1] | pos.pieces[ROOK - 1] | pos.pieces[QUEEN - 1] != 0 {
        return false;
    }
    let minors = count(pos.pieces[KNIGHT - 1]) + count(pos.pieces[BISHOP - 1]);
    minors <= 1
}

/// Material value used for delta pruning in quiescence.
#[inline]
fn piece_value(pt: usize) -> i32 {
    match pt {
        PAWN => 100,
        KNIGHT => 320,
        BISHOP => 330,
        ROOK => 500,
        QUEEN => 900,
        _ => 0,
    }
}

#[inline]
fn capture_gain(pos: &Position, mv: Move) -> i32 {
    let victim = pos.piece_at(mv.to());
    let gain = if victim != 0 {
        piece_value(crate::board::piece_type(victim))
    } else {
        0
    };
    let promo = if mv.promo() != 0 {
        piece_value(mv.promo() as usize) - piece_value(PAWN)
    } else {
        0
    };
    gain + promo
}

fn negamax(
    ctx: &mut Ctx,
    pos: &mut Position,
    mut depth: i32,
    mut alpha: i32,
    mut beta: i32,
    ply: usize,
) -> i32 {
    ctx.pv_len[ply] = 0;
    ctx.path[ply] = pos.key;

    if ply > 0 {
        if pos.halfmove >= 100 || ctx.is_repetition(pos.key, ply) || insufficient_material(pos) {
            return 0;
        }
    }
    if ply >= MAX_PLY - 1 {
        return ctx.eval.evaluate(pos);
    }

    // Mate distance pruning.
    alpha = alpha.max(-MATE_SCORE + ply as i32);
    beta = beta.min(MATE_SCORE - ply as i32 - 1);
    if alpha >= beta {
        return alpha;
    }

    ctx.nodes += 1;
    if ctx.should_stop() {
        return 0;
    }
    if ply > ctx.seldepth {
        ctx.seldepth = ply;
    }

    let pv_node = beta - alpha > 1;
    let key = pos.key;
    let mut tt_move = Move::NONE;
    if let Some(entry) = ctx.tt.probe(key) {
        tt_move = Move::from_raw(entry.mv);
        if !pv_node && entry.depth as i32 >= depth {
            let score = score_from_tt(entry.score as i32, ply as i32);
            match entry.bound {
                BOUND_EXACT => return score,
                BOUND_LOWER if score >= beta => return score,
                BOUND_UPPER if score <= alpha => return score,
                _ => {}
            }
        }
    }

    let in_check = pos.in_check();
    if in_check {
        depth += 1; // check extension
    }
    if depth <= 0 {
        return quiescence(ctx, pos, alpha, beta, ply);
    }

    let static_eval = if in_check {
        -MATE_SCORE
    } else {
        ctx.eval.evaluate(pos)
    };

    // Reverse futility pruning.
    if !pv_node
        && !in_check
        && depth <= 8
        && static_eval - 80 * depth >= beta
        && beta.abs() < MATE_THRESHOLD
    {
        return static_eval;
    }

    // Null move pruning.
    if !pv_node
        && !in_check
        && depth >= 3
        && static_eval >= beta
        && has_non_pawn_material(pos, pos.side_to_move())
    {
        let undo = pos.make_null();
        let r = 3 + depth / 5;
        let score = -negamax(ctx, pos, depth - 1 - r, -beta, -beta + 1, ply + 1);
        pos.unmake_null(undo);
        if ctx.aborted {
            return 0;
        }
        if score >= beta && score.abs() < MATE_THRESHOLD {
            return beta;
        }
    }

    let mut list = MoveList::new();
    generate_legal(pos, &mut list);
    if list.is_empty() {
        return if in_check {
            -MATE_SCORE + ply as i32
        } else {
            0
        };
    }

    let alpha_orig = alpha;
    let mut best_score = -MATE_SCORE - 1;
    let mut best_move = Move::NONE;
    let mut moves_searched = 0i32;

    let mut i = 0;
    while i < list.len() {
        list.pick_best(i, |mv| ctx.orderer.score(pos, mv, tt_move, ply));
        let mv = list.get(i);
        i += 1;

        let is_quiet = !pos.is_capture(mv) && mv.promo() == 0;

        if !pv_node && !in_check && is_quiet && best_score > -MATE_THRESHOLD {
            // Late move pruning.
            if depth <= 4 && moves_searched >= 3 + depth * depth {
                break;
            }
            // Futility pruning.
            if depth <= 6 && static_eval + 90 + 65 * depth <= alpha {
                continue;
            }
        }

        ctx.eval.push(pos, mv);
        let undo = pos.make_move(mv);
        let new_depth = depth - 1;
        let score;
        if moves_searched == 0 {
            score = -negamax(ctx, pos, new_depth, -beta, -alpha, ply + 1);
        } else {
            let mut r = 0;
            if depth >= 3 && moves_searched >= 3 && is_quiet {
                r = ((moves_searched as f64).ln() * (depth as f64).ln() / 2.0) as i32;
                r = r.clamp(1, new_depth - 1);
            }
            let mut s = -negamax(ctx, pos, new_depth - r, -alpha - 1, -alpha, ply + 1);
            if s > alpha && r > 0 {
                s = -negamax(ctx, pos, new_depth, -alpha - 1, -alpha, ply + 1);
            }
            if s > alpha && s < beta {
                s = -negamax(ctx, pos, new_depth, -beta, -alpha, ply + 1);
            }
            score = s;
        }
        pos.unmake_move(mv, undo);
        ctx.eval.pop();
        if ctx.aborted {
            return 0;
        }
        moves_searched += 1;

        if score > best_score {
            best_score = score;
            if score > alpha {
                alpha = score;
                best_move = mv;
                // Thread the PV through the triangular table.
                let child_len = ctx.pv_len[ply + 1];
                let child = ctx.pv[ply + 1];
                ctx.pv[ply][0] = mv;
                ctx.pv[ply][1..1 + child_len].copy_from_slice(&child[..child_len]);
                ctx.pv_len[ply] = child_len + 1;
                if score >= beta {
                    ctx.orderer.on_cutoff(pos, mv, ply, depth);
                    break;
                }
            }
        }
    }

    let bound = if best_score >= beta {
        BOUND_LOWER
    } else if best_score > alpha_orig {
        BOUND_EXACT
    } else {
        BOUND_UPPER
    };
    ctx.tt.store(
        key,
        best_move,
        score_to_tt(best_score, ply as i32),
        depth.clamp(0, 255) as u8,
        bound,
    );
    best_score
}

fn quiescence(ctx: &mut Ctx, pos: &mut Position, mut alpha: i32, beta: i32, ply: usize) -> i32 {
    ctx.nodes += 1;
    if ctx.should_stop() {
        return 0;
    }
    ctx.pv_len[ply] = 0;
    if ply >= MAX_PLY - 1 {
        return ctx.eval.evaluate(pos);
    }
    if ply > ctx.seldepth {
        ctx.seldepth = ply;
    }

    let in_check = pos.in_check();
    let stand = if in_check {
        -MATE_SCORE
    } else {
        ctx.eval.evaluate(pos)
    };
    if !in_check {
        if stand >= beta {
            return stand;
        }
        if stand > alpha {
            alpha = stand;
        }
    }
    let mut best = stand;

    let mut list = MoveList::new();
    generate_legal(pos, &mut list);
    if in_check && list.is_empty() {
        return -MATE_SCORE + ply as i32;
    }
    let mut i = 0;
    let mut searched = 0;
    while i < list.len() {
        list.pick_best(i, |mv| ctx.orderer.score(pos, mv, Move::NONE, ply));
        let mv = list.get(i);
        i += 1;
        let noisy = pos.is_capture(mv) || mv.promo() != 0;
        if !in_check && !noisy {
            continue;
        }
        // Delta pruning.
        if !in_check && stand + capture_gain(pos, mv) + 200 < alpha {
            continue;
        }
        ctx.eval.push(pos, mv);
        let undo = pos.make_move(mv);
        let score = -quiescence(ctx, pos, -beta, -alpha, ply + 1);
        pos.unmake_move(mv, undo);
        ctx.eval.pop();
        if ctx.aborted {
            return 0;
        }
        if score > best {
            best = score;
            if score > alpha {
                alpha = score;
                if score >= beta {
                    return score;
                }
            }
        }
        searched += 1;
        if searched >= 64 {
            break;
        }
    }
    best
}
