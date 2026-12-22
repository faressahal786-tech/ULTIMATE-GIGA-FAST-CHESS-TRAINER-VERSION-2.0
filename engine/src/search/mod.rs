//! Iterative deepening alpha-beta search with PVS, transposition table,
//! quiescence (SEE/delta pruned), aspiration windows, LMR, null move pruning
//! with verification, internal iterative deepening and move ordering.

pub mod ordering;
pub mod timeman;
pub mod tt;

use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::board::{
    count, generate_legal, generate_noisy, Move, MoveList, Position, BISHOP, KNIGHT, PAWN, QUEEN,
    ROOK,
};
use crate::eval::Evaluator;
use ordering::{see, MoveOrderer};
use tt::{
    score_from_tt, score_to_tt, TranspositionTable, BOUND_EXACT, BOUND_LOWER, BOUND_UPPER,
    MATE_SCORE, MATE_THRESHOLD, MAX_PLY,
};

/// Maximum number of check extensions along a single path. Bounds the tree on
/// perpetual-check lines.
const MAX_CHECK_EXT: u8 = 8;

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
    /// Restricts the root moves of the next search (analysis / MultiPV).
    /// Must be a non-empty subset of the legal root moves when set.
    pub root_moves: Option<Vec<Move>>,
}

impl Searcher {
    pub fn new(hash_mb: usize) -> Searcher {
        Searcher {
            tt: TranspositionTable::new(hash_mb),
            orderer: MoveOrderer::new(),
            stop: Arc::new(AtomicBool::new(false)),
            root_moves: None,
        }
    }

    /// Restricts (or clears, with `None`) the root move set.
    pub fn set_root_moves(&mut self, moves: Option<Vec<Move>>) {
        self.root_moves = moves;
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
        self.tt.new_search();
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
            move_path: [Move::NONE; MAX_PLY],
            ext_used: [0; MAX_PLY],
            no_null: false,
            ln_depth: std::array::from_fn(|i| (i as f64).ln()),
            ln_move: std::array::from_fn(|i| (i as f64).ln()),
            pv: [[Move::NONE; MAX_PLY]; MAX_PLY],
            pv_len: [0; MAX_PLY],
            root_moves: self.root_moves.clone(),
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
            let mut delta = 16;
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
                let full_window = alpha <= -MATE_SCORE && beta >= MATE_SCORE;
                if score <= alpha && !full_window {
                    let new_beta = (alpha + beta) / 2;
                    let new_alpha = (score - delta).max(-MATE_SCORE);
                    if new_alpha == alpha && new_beta == beta {
                        // The window cannot shrink any further: accept the
                        // bound as the result instead of looping forever.
                        iter_score = score;
                        completed = true;
                        break;
                    }
                    beta = new_beta;
                    alpha = new_alpha;
                    delta += delta / 3;
                    continue;
                }
                if score >= beta && !full_window {
                    let new_beta = (score + delta).min(MATE_SCORE);
                    if new_beta == beta {
                        iter_score = score;
                        completed = true;
                        break;
                    }
                    beta = new_beta;
                    delta += delta / 3;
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

        // Never return a move the engine cannot play (and keep the root
        // restriction honoured even if the search stopped immediately).
        if best_move.is_none() {
            let mut list = MoveList::new();
            generate_legal(pos, &mut list);
            let mut restricted = MoveList::new();
            if let Some(allowed) = &self.root_moves {
                for mv in list.iter() {
                    if allowed.contains(&mv) {
                        restricted.push(mv);
                    }
                }
            }
            if !restricted.is_empty() {
                best_move = restricted.get(0);
            } else if !list.is_empty() {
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
    /// Move that led to each ply (counter-move heuristic).
    move_path: [Move; MAX_PLY],
    /// Check extensions used along the path (extension budget).
    ext_used: [u8; MAX_PLY],
    /// Set while a null-move verification search runs.
    no_null: bool,
    /// Precomputed natural logs (LMR is log(depth) * log(move index); the
    /// table replaces two `f64::ln` calls per reduced move).
    ln_depth: [f64; MAX_PLY],
    ln_move: [f64; 256],
    pv: [[Move; MAX_PLY]; MAX_PLY],
    pv_len: [usize; MAX_PLY],
    /// Root move restriction (analysis / MultiPV).
    root_moves: Option<Vec<Move>>,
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

    /// Repetition detection over the current path. A position can only
    /// repeat since the last irreversible move (halfmove clock), and only at
    /// an even distance (same side to move), so the scan is short in the
    /// middlegame instead of walking the whole path.
    #[inline]
    fn is_repetition(&self, key: u64, ply: usize, halfmove: usize) -> bool {
        let first = ply.saturating_sub(halfmove);
        let mut i = ply;
        while i >= first + 2 {
            i -= 2;
            if self.path[i] == key {
                return true;
            }
        }
        false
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

/// Packs an ordering score, the (inverted) move index and the move itself
/// into one word. Bigger is better; equal scores keep generation order
/// because a lower index compares greater.
#[inline(always)]
fn pack_move(score: i32, index: usize, mv: Move) -> u64 {
    (((score as u32) ^ 0x8000_0000) as u64) << 24
        | ((255 - index) as u64) << 16
        | mv.raw() as u64
}

#[inline(always)]
fn unpack_score(packed: u64) -> i32 {
    (((packed >> 24) as u32) ^ 0x8000_0000) as i32
}

/// Replaces only the score bits of a packed entry.
#[inline(always)]
fn repack(packed: u64, score: i32) -> u64 {
    (packed & 0x00FF_FFFF) | ((((score as u32) ^ 0x8000_0000) as u64) << 24)
}

#[allow(clippy::too_many_arguments)]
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
        if pos.halfmove >= 100
            || ctx.is_repetition(pos.key, ply, pos.halfmove as usize)
            || insufficient_material(pos)
        {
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

    // Check extension, limited so perpetual checks cannot explode the tree.
    let ext_base = if ply == 0 { 0 } else { ctx.ext_used[ply - 1] };
    if in_check && depth > 0 && ext_base < MAX_CHECK_EXT {
        depth += 1;
        ctx.ext_used[ply] = ext_base + 1;
    } else {
        ctx.ext_used[ply] = ext_base;
    }

    // Internal iterative reduction: without a TT hint the move ordering here
    // is a guess, so search this node one ply shallower; a re-search happens
    // naturally if the shallower result raises alpha.
    if depth >= 3 && tt_move.is_none() && !in_check {
        depth -= 1;
    }

    if depth <= 0 {
        return quiescence(ctx, pos, alpha, beta, ply, in_check);
    }

    let static_eval = if in_check {
        -MATE_SCORE
    } else if pv_node {
        // Only used by non-PV pruning below; skip the (expensive) eval.
        0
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

    // Null move pruning with a verification guard at higher depths.
    if !pv_node
        && !in_check
        && !ctx.no_null
        && depth >= 3
        && static_eval >= beta
        && has_non_pawn_material(pos, pos.side_to_move())
    {
        let r = 3 + depth / 5;
        ctx.move_path[ply + 1] = Move::NONE;
        let undo = pos.make_null();
        let score = -negamax(ctx, pos, depth - 1 - r, -beta, -beta + 1, ply + 1);
        pos.unmake_null(undo);
        if ctx.aborted {
            return 0;
        }
        if score >= beta && score.abs() < MATE_THRESHOLD {
            // At high depth, re-verify the cutoff with null move disabled:
            // zugzwang-ish positions can otherwise be pruned incorrectly.
            if depth >= 9 {
                ctx.no_null = true;
                let v = negamax(ctx, pos, depth - 1 - r, beta - 1, beta, ply);
                ctx.no_null = false;
                ctx.pv_len[ply] = 0;
                if ctx.aborted {
                    return 0;
                }
                if v >= beta {
                    return beta;
                }
            } else {
                return beta;
            }
        }
    }

    let mut list = MoveList::new();
    generate_legal(pos, &mut list);
    if ply == 0 {
        if let Some(allowed) = &ctx.root_moves {
            list.retain(|mv| allowed.contains(&mv));
        }
    }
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

    // Score every move once, then run a selection sort. Score, inverse
    // index and move are packed into one u64 so selecting the best entry is
    // a single word compare, and the selected entry is swapped into a
    // consumed prefix instead of rescanning the whole list every time. SEE
    // is computed lazily, only for captures that actually get selected.
    let n = list.len();
    let prev = ctx.move_path[ply];
    let counter = if prev.is_none() {
        Move::NONE
    } else {
        ctx.orderer.counter[prev.from() as usize][prev.to() as usize]
    };
    let mut packed = [MaybeUninit::<u64>::uninit(); crate::board::movegen::MAX_MOVES];
    for (j, mv) in list.iter().enumerate() {
        packed[j].write(pack_move(
            ctx.orderer.score(pos, mv, tt_move, ply, counter),
            j,
            mv,
        ));
    }

    let mut idx = 0usize;
    let mut end = n;
    while idx < end {
        // Select the best of the unconsumed entries.
        let mut best = idx;
        // SAFETY: entries [idx, end) were initialized above.
        let mut best_val = unsafe { *packed[idx].assume_init_ref() };
        for j in idx + 1..end {
            let v = unsafe { *packed[j].assume_init_ref() };
            if v > best_val {
                best_val = v;
                best = j;
            }
        }
        if best != idx {
            packed.swap(idx, best);
        }
        let best_ord = unpack_score(best_val);
        let mv = Move::from_raw(best_val as u16);
        let is_quiet = !pos.is_capture(mv) && mv.promo() == 0;

        // Lazy SEE for captures: defer losing ones to the end (or prune).
        // Any score below -900_000 means SEE was already applied.
        if !is_quiet && best_ord > -900_000 {
            let s = see(pos, mv);
            if s < 0 {
                if !pv_node || depth <= 2 {
                    // Drop it from the active range.
                    end -= 1;
                    packed.swap(idx, end);
                } else {
                    let lower =
                        -1_000_000 + (best_ord - ordering::SCORE_CAPTURE).clamp(0, 999);
                    packed[idx].write(repack(best_val, lower));
                }
                continue;
            }
        }

        idx += 1;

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

        ctx.move_path[ply + 1] = mv;
        ctx.eval.push(pos, mv);
        let undo = pos.make_move(mv);
        // The child probes this key first; start the cache line early.
        ctx.tt.prefetch(pos.key);
        let new_depth = depth - 1;
        let score;
        if moves_searched == 0 {
            score = -negamax(ctx, pos, new_depth, -beta, -alpha, ply + 1);
        } else {
            let mut r = 0;
            if depth >= 3 && moves_searched >= 2 {
                // Log-log reduction; captures are reduced too (late captures
                // are usually refuted by the quieter search and re-searched
                // when they fail high).
                let l = ctx.ln_move[moves_searched.min(255) as usize];
                let d = ctx.ln_depth[(depth as usize).min(MAX_PLY - 1)];
                let mut red = (0.80 + 0.45 * l * d) as i32;
                if is_quiet && best_ord >= ordering::SCORE_KILLER {
                    red -= 1;
                }
                if pos.in_check() {
                    // The move gives check: reduce less.
                    red -= 1;
                }
                r = red.clamp(0, new_depth - 1);
            }
            let mut s;
            if r > 0 {
                s = -negamax(ctx, pos, new_depth - r, -alpha - 1, -alpha, ply + 1);
                // Fail high under reduction: re-search at full depth.
                if s > alpha {
                    s = -negamax(ctx, pos, new_depth, -alpha - 1, -alpha, ply + 1);
                }
            } else {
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
                    ctx.orderer.on_cutoff(pos, mv, ply, depth, prev);
                    break;
                }
            }
        } else if is_quiet {
            // Quiet move that failed to raise alpha: penalize it.
            ctx.orderer.on_fail_low(pos, mv, depth);
        }
    }

    if moves_searched == 0 {
        // Every move was pruned away: report the static eval as a fail-low
        // bound instead of the -INF sentinel (which would look like a mate
        // score to the caller), and store nothing.
        return static_eval;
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

fn quiescence(
    ctx: &mut Ctx,
    pos: &mut Position,
    mut alpha: i32,
    beta: i32,
    ply: usize,
    in_check: bool,
) -> i32 {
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
    if in_check {
        // Full evasions while in check (and detect mate).
        generate_legal(pos, &mut list);
        if list.is_empty() {
            return -MATE_SCORE + ply as i32;
        }
    } else {
        // Only captures and promotions outside check.
        generate_noisy(pos, &mut list);
    }

    let n = list.len();
    let prev = ctx.move_path[ply];
    let counter = if prev.is_none() {
        Move::NONE
    } else {
        ctx.orderer.counter[prev.from() as usize][prev.to() as usize]
    };
    let mut packed = [MaybeUninit::<u64>::uninit(); crate::board::movegen::MAX_MOVES];
    for (j, mv) in list.iter().enumerate() {
        packed[j].write(pack_move(ctx.orderer.score(pos, mv, Move::NONE, ply, counter), j, mv));
    }

    let mut searched = 0;
    let mut idx = 0usize;
    while idx < n {
        let mut best_i = idx;
        // SAFETY: entries [idx, n) were initialized above.
        let mut best_val = unsafe { *packed[idx].assume_init_ref() };
        for j in idx + 1..n {
            let v = unsafe { *packed[j].assume_init_ref() };
            if v > best_val {
                best_val = v;
                best_i = j;
            }
        }
        if best_i != idx {
            packed.swap(idx, best_i);
        }
        idx += 1;
        let mv = Move::from_raw(best_val as u16);

        if !in_check {
            // SEE pruning: skip captures that lose material by force.
            let gain = see(pos, mv);
            if gain < 0 {
                continue;
            }
            // Delta pruning: even a best-case capture cannot raise alpha.
            if stand + gain + 150 <= alpha {
                continue;
            }
        }

        ctx.move_path[ply + 1] = mv;
        ctx.eval.push(pos, mv);
        let undo = pos.make_move(mv);
        let child_check = pos.in_check();
        let score = -quiescence(ctx, pos, -beta, -alpha, ply + 1, child_check);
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
