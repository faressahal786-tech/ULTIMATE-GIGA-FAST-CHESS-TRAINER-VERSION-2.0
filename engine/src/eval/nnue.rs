//! Pawnstorm NNUE inference.
//!
//! Architecture (see `docs/NNUE_SPEC.md`):
//! - perspective feature transformer: HalfKA2 features, 45056 -> 256, two
//!   perspectives concatenated to 512 clamped-ReLU activations,
//! - value head: 512 -> 32 -> 1 (centipawns),
//! - policy head: 512 -> 64 -> 4096 (from-to logits, masked to legal moves).

use super::weights::{
    NetworkWeights, ACT_MAX, FT_OUT, POLICY_HIDDEN, POLICY_OUT, VALUE_HIDDEN,
};
use super::Evaluator;
use crate::board::{make_piece, piece_color, piece_type, Move, Position, KING, PAWN, WHITE};

/// Piece slots of one perspective: 5 own, 5 enemy, enemy king.
const SLOTS: usize = 11;
/// Feature stride of one king square: `SLOTS * 64` (704).
const KING_STRIDE: usize = SLOTS * 64;
/// Input width of the dense heads: both perspectives concatenated.
const INPUTS: usize = 2 * FT_OUT;

type Accumulator = [i16; FT_OUT];

pub struct NnueEvaluator {
    pub weights: NetworkWeights,
    /// Accumulator of both perspectives, indexed by color.
    acc: [Accumulator; 2],
    /// Saved accumulators: one entry per outstanding `push`.
    stack: Vec<[Accumulator; 2]>,
    /// u8 x i8 kernel layout of `value_w1` (see [`madd_layout`]).
    value_w1_madd: Vec<i8>,
    /// u8 x i8 kernel layout of `policy_w1`.
    policy_w1_madd: Vec<i8>,
}

/// Reorders an `[inputs][outputs]` i8 weight matrix so one 32-byte vector
/// holds, for 8 consecutive outputs, the weights of 4 consecutive inputs:
/// `[w(i0,j), w(i1,j), w(i2,j), w(i3,j)]` per output `j`.
///
/// `_mm256_maddubs_epi16` then computes one i16 pair sum per output and
/// `_mm256_madd_epi16` with ones folds each group of four into one i32 lane,
/// i.e. one full 4-input dot product per output lane.
fn madd_layout(src: &[i8], inputs: usize, outputs: usize) -> Vec<i8> {
    debug_assert_eq!(inputs % 4, 0);
    debug_assert_eq!(outputs % 8, 0);
    let groups = outputs / 8;
    let mut out = vec![0i8; inputs * outputs];
    for b in 0..inputs / 4 {
        for g in 0..groups {
            for k in 0..8 {
                for t in 0..4 {
                    out[(b * groups + g) * 32 + k * 4 + t] =
                        src[(4 * b + t) * outputs + 8 * g + k];
                }
            }
        }
    }
    out
}

impl NnueEvaluator {
    pub fn new(weights: NetworkWeights) -> NnueEvaluator {
        let value_w1_madd = madd_layout(&weights.value_w1, INPUTS, VALUE_HIDDEN);
        let policy_w1_madd = madd_layout(&weights.policy_w1, INPUTS, POLICY_HIDDEN);
        NnueEvaluator {
            weights,
            acc: [[0; FT_OUT]; 2],
            stack: Vec::with_capacity(128),
            value_w1_madd,
            policy_w1_madd,
        }
    }

    pub fn from_file(path: &str) -> std::io::Result<NnueEvaluator> {
        Ok(NnueEvaluator::new(NetworkWeights::load(path)?))
    }

    /// Raw from-to logits for the policy head (index = from * 64 + to).
    pub fn policy_logits(&self, pos: &Position) -> [i16; 4096] {
        let act = self.activations(pos);
        self.policy_from_activations(&act)
    }

    /// Clipped-ReLU inputs of the dense heads as u8, in side-to-move order.
    fn activations(&self, pos: &Position) -> [u8; INPUTS] {
        let mut act = [0u8; INPUTS];
        if self.stack.is_empty() {
            // No incremental state: rebuild both perspectives from scratch.
            let mut acc = [[0i16; FT_OUT]; 2];
            for p in 0..2 {
                refresh_perspective(&mut acc[p], &self.weights, pos, p);
            }
            fill_activations(&acc, pos.side as usize, &mut act);
        } else {
            fill_activations(&self.acc, pos.side as usize, &mut act);
        }
        act
    }

    /// Integer value head. Returns centipawns from the side to move.
    fn value(&self, act: &[u8; INPUTS]) -> i32 {
        let w = &self.weights;
        debug_assert_eq!(w.value_hidden, VALUE_HIDDEN);

        let mut v1 = [0i32; VALUE_HIDDEN];
        value_layer(act, &w.value_w1, &self.value_w1_madd, &mut v1);

        let mut v2 = w.value_b2;
        for (j, &v) in v1.iter().enumerate() {
            let h = ((v + w.value_b1[j]) >> w.shift1).clamp(0, ACT_MAX as i32);
            v2 += h * w.value_w2[j] as i32;
        }

        (((v2 >> w.shift2) as f32) * w.value_scale) as i32
    }

    /// Integer policy head, one logit per from-to pair.
    fn policy_from_activations(&self, act: &[u8; INPUTS]) -> [i16; POLICY_OUT] {
        let w = &self.weights;
        debug_assert_eq!(w.policy_hidden, POLICY_HIDDEN);
        debug_assert_eq!(w.policy_out, POLICY_OUT);

        let mut p1 = [0i32; POLICY_HIDDEN];
        policy_layer1(act, &w.policy_w1, &self.policy_w1_madd, &mut p1);

        let mut hidden = [0u8; POLICY_HIDDEN];
        for (h, (&v, &b)) in hidden.iter_mut().zip(p1.iter().zip(&w.policy_b1)) {
            *h = ((v + b) >> w.shift3).clamp(0, ACT_MAX as i32) as u8;
        }

        let mut sums = [0i32; POLICY_OUT];
        sums.copy_from_slice(&w.policy_b2);
        for (k, &h) in hidden.iter().enumerate() {
            if h == 0 {
                continue;
            }
            let row = &w.policy_w2[k * POLICY_OUT..(k + 1) * POLICY_OUT];
            let h = h as i32;
            for (sum, &weight) in sums.iter_mut().zip(row) {
                *sum += h * weight as i32;
            }
        }

        let mut out = [0i16; POLICY_OUT];
        for (o, &sum) in out.iter_mut().zip(&sums) {
            *o = (sum >> w.shift4) as i16;
        }
        out
    }

    fn push_move(&mut self, pos: &Position, mv: Move) {
        if self.stack.is_empty() {
            // The base accumulator may be stale (a new root position): rebuild.
            for p in 0..2 {
                refresh_perspective(&mut self.acc[p], &self.weights, pos, p);
            }
        }

        let is_king = piece_type(pos.mailbox[mv.from() as usize]) == KING;

        // Plan the update first and prefetch every FT row it will touch, so
        // the memory latency overlaps with saving the accumulator below.
        let mut plan = [([(0usize, false); 4], 0usize); 2];
        let mut refresh = [false; 2];
        let mut after = None;
        if is_king {
            // A king move (including castling) changes the anchor of its
            // perspective, so that perspective is rebuilt from the position
            // after the move. The other perspective is updated incrementally.
            let mut a = *pos;
            a.make_move(mv);
            for p in 0..2 {
                if a.kings[p] != pos.kings[p] {
                    refresh[p] = true;
                } else {
                    plan[p] = move_deltas(pos, mv, p);
                }
            }
            after = Some(a);
        } else {
            for p in 0..2 {
                plan[p] = move_deltas(pos, mv, p);
            }
        }
        for p in 0..2 {
            if !refresh[p] {
                for &(feature, _) in &plan[p].0[..plan[p].1] {
                    prefetch_feature(&self.weights, feature);
                }
            }
        }

        self.stack.push(self.acc);

        for p in 0..2 {
            if refresh[p] {
                refresh_perspective(
                    &mut self.acc[p],
                    &self.weights,
                    after.as_ref().expect("king move has a successor position"),
                    p,
                );
            } else {
                apply_deltas(&mut self.acc[p], &self.weights, &plan[p].0[..plan[p].1]);
            }
        }
    }

    fn pop_move(&mut self) {
        match self.stack.pop() {
            Some(saved) => self.acc = saved,
            None => debug_assert!(false, "NnueEvaluator::pop called without a matching push"),
        }
    }
}

impl Evaluator for NnueEvaluator {
    fn evaluate(&self, pos: &Position) -> i32 {
        let act = self.activations(pos);
        self.value(&act)
    }

    fn push(&mut self, pos: &Position, mv: Move) {
        self.push_move(pos, mv);
    }

    fn pop(&mut self) {
        self.pop_move();
    }
}

/// Slot of `pc` from the point of view of `perspective` (the own king must be
/// skipped by the caller).
#[inline]
fn slot_of(pc: u8, perspective: usize) -> usize {
    let color = piece_color(pc);
    let pt = piece_type(pc);
    if color == perspective {
        debug_assert!(pt != KING, "own king has no feature");
        pt - 1
    } else if pt == KING {
        SLOTS - 1
    } else {
        5 + pt - 1
    }
}

/// Square as seen from `perspective`: ranks are flipped for black so that a
/// color-mirrored position maps onto the same feature rows. This is what
/// makes the mirror-symmetry property required by `docs/NNUE_SPEC.md`
/// structural for arbitrary (trained) weights.
#[inline]
fn orient(perspective: usize, sq: u8) -> u8 {
    sq ^ (perspective as u8 * 56)
}

/// HalfKA2 feature index: `king_sq * 704 + slot * 64 + piece_sq`, with both
/// squares oriented to the perspective color.
#[inline]
fn feature_index(king_sq: u8, pc: u8, sq: u8, perspective: usize) -> usize {
    let king = orient(perspective, king_sq) as usize;
    let piece = orient(perspective, sq) as usize;
    king * KING_STRIDE + slot_of(pc, perspective) * 64 + piece
}

/// Prefetches the FT row of `feature` (512 bytes = 8 cache lines) into L1.
/// Two lines are enough to get the hardware prefetcher going on each half.
#[inline]
fn prefetch_feature(weights: &NetworkWeights, feature: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        let p = unsafe { weights.ft_weights.as_ptr().add(feature * FT_OUT) } as *const i8;
        // SAFETY: prefetch never faults, even for an invalid hint address.
        unsafe {
            _mm_prefetch(p, _MM_HINT_T0);
            _mm_prefetch(p.add(256), _MM_HINT_T0);
        }
    }
    let _ = (weights, feature);
}

/// Applies signed feature deltas to one accumulator in a single pass over it:
/// `(feature, true)` adds that FT row, `(feature, false)` subtracts it. One
/// pass per move instead of one pass per feature cuts the accumulator
/// load/store traffic by the number of features.
#[inline]
fn apply_deltas(acc: &mut Accumulator, weights: &NetworkWeights, deltas: &[(usize, bool)]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was detected at runtime; every feature
            // index is in range and acc has FT_OUT i16 elements.
            unsafe {
                match deltas.len() {
                    2 => apply2_avx2(acc, weights, deltas[0], deltas[1]),
                    3 => apply3_avx2(acc, weights, deltas[0], deltas[1], deltas[2]),
                    4 => apply4_avx2(acc, weights, deltas[0], deltas[1], deltas[2], deltas[3]),
                    _ => apply_deltas_avx2(acc, weights, deltas),
                }
            }
            return;
        }
    }
    for (i, a) in acc.iter_mut().enumerate() {
        let mut v = *a;
        for &(feature, add) in deltas {
            let w = weights.ft_weights[feature * FT_OUT + i];
            v = if add { v.wrapping_add(w) } else { v.wrapping_sub(w) };
        }
        *a = v;
    }
}

#[cfg(target_arch = "x86_64")]
macro_rules! apply_avx2 {
    ($name:ident, $($d:ident),+) => {
        /// SAFETY: caller checked AVX2 support; every feature index is in range.
        #[target_feature(enable = "avx2")]
        unsafe fn $name(acc: &mut Accumulator, weights: &NetworkWeights, $($d: (usize, bool)),+) {
            use std::arch::x86_64::*;
            let ap = acc.as_mut_ptr() as *mut __m256i;
            let wp = weights.ft_weights.as_ptr();
            for i in 0..FT_OUT / 16 {
                let mut a = _mm256_loadu_si256(ap.add(i));
                $(
                    let w = _mm256_loadu_si256(wp.add($d.0 * FT_OUT + i * 16) as *const __m256i);
                    a = if $d.1 {
                        _mm256_add_epi16(a, w)
                    } else {
                        _mm256_sub_epi16(a, w)
                    };
                )+
                _mm256_storeu_si256(ap.add(i), a);
            }
        }
    };
}
#[cfg(target_arch = "x86_64")]
apply_avx2!(apply2_avx2, d0, d1);
#[cfg(target_arch = "x86_64")]
apply_avx2!(apply3_avx2, d0, d1, d2);
#[cfg(target_arch = "x86_64")]
apply_avx2!(apply4_avx2, d0, d1, d2, d3);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_deltas_avx2(
    acc: &mut Accumulator,
    weights: &NetworkWeights,
    deltas: &[(usize, bool)],
) {
    use std::arch::x86_64::*;
    let ap = acc.as_mut_ptr() as *mut __m256i;
    let wp = weights.ft_weights.as_ptr();
    for i in 0..FT_OUT / 16 {
        let mut a = _mm256_loadu_si256(ap.add(i));
        for &(feature, add) in deltas {
            let w = _mm256_loadu_si256(wp.add(feature * FT_OUT + i * 16) as *const __m256i);
            a = if add {
                _mm256_add_epi16(a, w)
            } else {
                _mm256_sub_epi16(a, w)
            };
        }
        _mm256_storeu_si256(ap.add(i), a);
    }
}

/// Adds several FT rows to one accumulator in a single pass (used to rebuild
/// a perspective).
#[inline]
fn apply_adds(acc: &mut Accumulator, weights: &NetworkWeights, features: &[usize]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was detected at runtime; every feature
            // index is in range and acc has FT_OUT i16 elements.
            unsafe { apply_adds_avx2(acc, weights, features) };
            return;
        }
    }
    for (i, a) in acc.iter_mut().enumerate() {
        let mut v = *a;
        for &feature in features {
            v = v.wrapping_add(weights.ft_weights[feature * FT_OUT + i]);
        }
        *a = v;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_adds_avx2(acc: &mut Accumulator, weights: &NetworkWeights, features: &[usize]) {
    use std::arch::x86_64::*;
    let ap = acc.as_mut_ptr() as *mut __m256i;
    let wp = weights.ft_weights.as_ptr();
    for i in 0..FT_OUT / 16 {
        let mut a = _mm256_loadu_si256(ap.add(i));
        for &feature in features {
            let w = _mm256_loadu_si256(wp.add(feature * FT_OUT + i * 16) as *const __m256i);
            a = _mm256_add_epi16(a, w);
        }
        _mm256_storeu_si256(ap.add(i), a);
    }
}

/// Rebuilds one perspective from the full board.
fn refresh_perspective(
    acc: &mut Accumulator,
    weights: &NetworkWeights,
    pos: &Position,
    perspective: usize,
) {
    debug_assert_eq!(weights.ft_bias.len(), FT_OUT);
    acc.copy_from_slice(&weights.ft_bias);
    let base = orient(perspective, pos.kings[perspective]) as usize * KING_STRIDE;
    // At most 31 pieces other than the perspective's own king have features.
    let mut features = [0usize; 32];
    let mut n = 0;
    for sq in 0..64 {
        let pc = pos.mailbox[sq];
        if pc == 0 {
            continue;
        }
        let pt = piece_type(pc);
        let color = piece_color(pc);
        if pt == KING && color == perspective {
            continue;
        }
        let slot = if color == perspective {
            pt - 1
        } else if pt == KING {
            SLOTS - 1
        } else {
            5 + pt - 1
        };
        features[n] = base + slot * 64 + orient(perspective, sq as u8) as usize;
        n += 1;
    }
    for &feature in &features[..n] {
        prefetch_feature(weights, feature);
    }
    apply_adds(acc, weights, &features[..n]);
}

/// Feature changes of `mv` for one perspective whose king did not move, as
/// `(feature, add)` pairs. `pos` is the position before the move.
fn move_deltas(pos: &Position, mv: Move, perspective: usize) -> ([(usize, bool); 4], usize) {
    let mut out = [(0usize, false); 4];
    let mut n = 0;
    let from = mv.from();
    let to = mv.to();
    let pc = pos.mailbox[from as usize];
    let pt = piece_type(pc);
    let us = pos.side as usize;

    // En passant captures remove a pawn behind the destination square.
    let cap_sq = if pt == PAWN && to == pos.ep {
        if us == WHITE {
            to - 8
        } else {
            to + 8
        }
    } else {
        to
    };
    let captured = pos.mailbox[cap_sq as usize];
    let new_pc = if pt == PAWN && mv.promo() != 0 {
        make_piece(us, mv.promo() as usize)
    } else {
        pc
    };
    let king = pos.kings[perspective];

    out[n] = (feature_index(king, pc, from, perspective), false);
    n += 1;
    if captured != 0 {
        out[n] = (feature_index(king, captured, cap_sq, perspective), false);
        n += 1;
    }
    out[n] = (feature_index(king, new_pc, to, perspective), true);
    n += 1;

    if pt == KING && (to as isize - from as isize).abs() == 2 {
        let (rook_from, rook_to) = castle_rook_squares(to);
        let rook = pos.mailbox[rook_from as usize];
        out[n] = (feature_index(king, rook, rook_from, perspective), false);
        n += 1;
        out[n] = (feature_index(king, rook, rook_to, perspective), true);
        n += 1;
    }
    (out, n)
}

/// Rook squares of a castling move, keyed by the king destination.
#[inline]
fn castle_rook_squares(king_to: u8) -> (u8, u8) {
    match king_to {
        62 => (63, 61), // e8g8
        58 => (56, 59), // e8c8
        6 => (7, 5),    // e1g1
        2 => (0, 3),    // e1c1
        _ => {
            debug_assert!(false, "king moved two squares without castling");
            (0, 0)
        }
    }
}

/// Writes the 512 clipped-ReLU activations as u8, `[acc(stm), acc(opp)]`.
#[inline]
fn fill_activations(acc: &[Accumulator; 2], stm: usize, act: &mut [u8; INPUTS]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was detected at runtime; the accumulators
            // have FT_OUT i16 each and `act` has INPUTS = 2 * FT_OUT.
            unsafe { fill_activations_avx2(acc, stm, act) };
            return;
        }
    }
    for (a, &v) in act[..FT_OUT].iter_mut().zip(&acc[stm]) {
        *a = v.clamp(0, ACT_MAX) as u8;
    }
    for (a, &v) in act[FT_OUT..].iter_mut().zip(&acc[stm ^ 1]) {
        *a = v.clamp(0, ACT_MAX) as u8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill_activations_avx2(acc: &[Accumulator; 2], stm: usize, act: &mut [u8; INPUTS]) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let max = _mm256_set1_epi16(ACT_MAX);
    for p in 0..2 {
        let src = acc[stm ^ p].as_ptr();
        let dst = act.as_mut_ptr().add(p * FT_OUT);
        for i in 0..FT_OUT / 32 {
            let v0 = _mm256_min_epi16(
                _mm256_max_epi16(_mm256_loadu_si256(src.add(i * 32) as *const __m256i), zero),
                max,
            );
            let v1 = _mm256_min_epi16(
                _mm256_max_epi16(
                    _mm256_loadu_si256(src.add(i * 32 + 16) as *const __m256i),
                    zero,
                ),
                max,
            );
            // Both halves are in 0..=127, so the saturating pack to u8 is exact.
            let packed = _mm256_packus_epi16(v0, v1);
            let ordered = _mm256_permute4x64_epi64(packed, 0b1101_1000);
            _mm256_storeu_si256(dst.add(i * 32) as *mut __m256i, ordered);
        }
    }
}

/// Number of 32-bit lanes of one output group (8 outputs of 4 inputs each).
const GROUP: usize = 32;

/// `v1[j] = sum_i act[i] * w1[i][j]` with the u8 x i8 AVX2 kernel.
#[inline]
fn value_layer(act: &[u8; INPUTS], w1: &[i8], packed: &[i8], out: &mut [i32; VALUE_HIDDEN]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was detected at runtime; `act` has INPUTS
            // elements, `packed` INPUTS * VALUE_HIDDEN bytes and `out`
            // VALUE_HIDDEN elements.
            unsafe { value_layer_avx2(act, packed, out) };
            return;
        }
    }
    value_layer_scalar(act, w1, out);
}

fn value_layer_scalar(act: &[u8; INPUTS], w1: &[i8], out: &mut [i32; VALUE_HIDDEN]) {
    for o in out.iter_mut() {
        *o = 0;
    }
    for i in 0..INPUTS {
        let a = act[i] as i32;
        if a == 0 {
            continue;
        }
        let row = &w1[i * VALUE_HIDDEN..(i + 1) * VALUE_HIDDEN];
        for (o, &w) in out.iter_mut().zip(row) {
            *o += a * w as i32;
        }
    }
}

/// AVX2 u8 x i8 kernel: `maddubs` computes one i16 pair sum per output, then
/// `madd` with ones folds the four inputs of each output into one i32 lane.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn value_layer_avx2(act: &[u8; INPUTS], packed: &[i8], out: &mut [i32; VALUE_HIDDEN]) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_si256(); VALUE_HIDDEN / 8];
    let ap = act.as_ptr();
    let wp = packed.as_ptr();
    for b in 0..INPUTS / 4 {
        // Four activation bytes replicated to every 32-bit lane.
        let a = _mm256_set1_epi32(std::ptr::read_unaligned(ap.add(4 * b) as *const i32));
        for (g, acc) in acc.iter_mut().enumerate() {
            let w = _mm256_loadu_si256(
                wp.add((b * (VALUE_HIDDEN / 8) + g) * GROUP) as *const __m256i
            );
            let pair = _mm256_maddubs_epi16(a, w);
            *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(pair, ones));
        }
    }
    let o = out.as_mut_ptr() as *mut __m256i;
    for (g, &a) in acc.iter().enumerate() {
        _mm256_storeu_si256(o.add(g), a);
    }
}

/// `p1[k] = sum_i act[i] * w1[i][k]` with the u8 x i8 AVX2 kernel.
#[inline]
fn policy_layer1(act: &[u8; INPUTS], w1: &[i8], packed: &[i8], out: &mut [i32; POLICY_HIDDEN]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was detected at runtime; `act` has INPUTS
            // elements, `packed` INPUTS * POLICY_HIDDEN bytes and `out`
            // POLICY_HIDDEN elements.
            unsafe { policy_layer1_avx2(act, packed, out) };
            return;
        }
    }
    policy_layer1_scalar(act, w1, out);
}

fn policy_layer1_scalar(act: &[u8; INPUTS], w1: &[i8], out: &mut [i32; POLICY_HIDDEN]) {
    for o in out.iter_mut() {
        *o = 0;
    }
    for i in 0..INPUTS {
        let a = act[i] as i32;
        if a == 0 {
            continue;
        }
        let row = &w1[i * POLICY_HIDDEN..(i + 1) * POLICY_HIDDEN];
        for (o, &w) in out.iter_mut().zip(row) {
            *o += a * w as i32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn policy_layer1_avx2(act: &[u8; INPUTS], packed: &[i8], out: &mut [i32; POLICY_HIDDEN]) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_si256(); POLICY_HIDDEN / 8];
    let ap = act.as_ptr();
    let wp = packed.as_ptr();
    for b in 0..INPUTS / 4 {
        let a = _mm256_set1_epi32(std::ptr::read_unaligned(ap.add(4 * b) as *const i32));
        for (g, acc) in acc.iter_mut().enumerate() {
            let w = _mm256_loadu_si256(
                wp.add((b * (POLICY_HIDDEN / 8) + g) * GROUP) as *const __m256i
            );
            let pair = _mm256_maddubs_epi16(a, w);
            *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(pair, ones));
        }
    }
    let o = out.as_mut_ptr() as *mut __m256i;
    for (g, &a) in acc.iter().enumerate() {
        _mm256_storeu_si256(o.add(g), a);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{NO_SQUARE, Undo};
    use crate::eval::weights::{test_support as synth, NetworkWeights};

    #[test]
    fn value_layer_dispatch_matches_scalar_reference() {
        let ev = evaluator();
        let mut rng = crate::rng::Rng::new(3);
        for _ in 0..8 {
            let mut acc = [[0i16; FT_OUT]; 2];
            for p in 0..2 {
                for a in acc[p].iter_mut() {
                    // Mix of negative (clamped) and positive values.
                    *a = (rng.next_u32() % 400) as i16 - 120;
                }
            }
            let stm = (rng.next_u32() % 2) as usize;
            let mut act = [0u8; INPUTS];
            super::fill_activations(&acc, stm, &mut act);
            let mut got = [0i32; VALUE_HIDDEN];
            super::value_layer(&act, &ev.weights.value_w1, &ev.value_w1_madd, &mut got);
            let mut expected = [0i32; VALUE_HIDDEN];
            super::value_layer_scalar(&act, &ev.weights.value_w1, &mut expected);
            assert_eq!(got, expected);
            // And against the plain dense formulation on the original weights.
            for j in 0..VALUE_HIDDEN {
                let mut sum = 0i32;
                for i in 0..INPUTS {
                    sum += act[i] as i32 * ev.weights.value_w1[i * VALUE_HIDDEN + j] as i32;
                }
                assert_eq!(got[j], sum, "output {j}");
            }
        }
    }
    use crate::eval::Evaluator;

    fn evaluator() -> NnueEvaluator {
        NnueEvaluator::new(
            NetworkWeights::from_bytes(synth::psw_bytes()).expect("synthetic weights parse"),
        )
    }

    /// Independent, deliberately naive reference of the feature extraction.
    fn ref_accumulators(w: &NetworkWeights, pos: &Position) -> [[i16; FT_OUT]; 2] {
        let mut out = [[0i16; FT_OUT]; 2];
        for (p, acc) in out.iter_mut().enumerate() {
            acc.copy_from_slice(&w.ft_bias);
            for sq in 0..64usize {
                let pc = pos.mailbox[sq];
                if pc == 0 {
                    continue;
                }
                let pt = piece_type(pc);
                let color = piece_color(pc);
                if color == p && pt == KING {
                    continue;
                }
                let slot = if color == p {
                    pt - 1
                } else if pt == KING {
                    10
                } else {
                    5 + pt - 1
                };
                let king = (pos.kings[p] ^ (p as u8 * 56)) as usize;
                let piece = (sq as u8 ^ (p as u8 * 56)) as usize;
                let feature = king * 704 + slot * 64 + piece;
                for o in 0..FT_OUT {
                    acc[o] = acc[o].wrapping_add(w.ft_weights[feature * FT_OUT + o]);
                }
            }
        }
        out
    }

    fn ref_activations(w: &NetworkWeights, pos: &Position) -> [u8; INPUTS] {
        let acc = ref_accumulators(w, pos);
        let stm = pos.side as usize;
        let mut act = [0u8; INPUTS];
        for i in 0..FT_OUT {
            act[i] = acc[stm][i].clamp(0, ACT_MAX) as u8;
            act[FT_OUT + i] = acc[stm ^ 1][i].clamp(0, ACT_MAX) as u8;
        }
        act
    }

    fn ref_value(w: &NetworkWeights, pos: &Position) -> i32 {
        let act = ref_activations(w, pos);
        let mut v1 = [0i32; VALUE_HIDDEN];
        for j in 0..VALUE_HIDDEN {
            v1[j] = w.value_b1[j];
        }
        for i in 0..INPUTS {
            for j in 0..VALUE_HIDDEN {
                v1[j] += act[i] as i32 * w.value_w1[i * VALUE_HIDDEN + j] as i32;
            }
        }
        let mut v2 = w.value_b2;
        for j in 0..VALUE_HIDDEN {
            let h = (v1[j] >> w.shift1).clamp(0, ACT_MAX as i32);
            v2 += h * w.value_w2[j] as i32;
        }
        ((v2 >> w.shift2) as f32 * w.value_scale) as i32
    }

    fn ref_policy(w: &NetworkWeights, pos: &Position) -> [i16; POLICY_OUT] {
        let act = ref_activations(w, pos);
        let mut p1 = [0i32; POLICY_HIDDEN];
        for k in 0..POLICY_HIDDEN {
            p1[k] = w.policy_b1[k];
        }
        for i in 0..INPUTS {
            for k in 0..POLICY_HIDDEN {
                p1[k] += act[i] as i32 * w.policy_w1[i * POLICY_HIDDEN + k] as i32;
            }
        }
        let mut hp = [0u8; POLICY_HIDDEN];
        for k in 0..POLICY_HIDDEN {
            hp[k] = (p1[k] >> w.shift3).clamp(0, ACT_MAX as i32) as u8;
        }
        let mut out = [0i16; POLICY_OUT];
        for (m, o) in out.iter_mut().enumerate() {
            let mut sum = w.policy_b2[m];
            for k in 0..POLICY_HIDDEN {
                sum += hp[k] as i32 * w.policy_w2[k * POLICY_OUT + m] as i32;
            }
            *o = (sum >> w.shift4) as i16;
        }
        out
    }

    #[test]
    fn accumulator_arithmetic_wraps() {
        let ev = evaluator();
        let mut acc = [i16::MAX; FT_OUT];
        let mut expected = acc;
        for (e, &w) in expected.iter_mut().zip(&ev.weights.ft_weights[..FT_OUT]) {
            *e = e.wrapping_add(w);
        }
        // The synthetic row mixes signs, so some lanes must have wrapped.
        assert!(ev.weights.ft_weights[..FT_OUT].iter().any(|&w| w > 0));
        assert!(expected.iter().any(|&e| e < 0));
        super::apply_deltas(&mut acc, &ev.weights, &[(0, true)]);
        assert_eq!(acc, expected);
        super::apply_deltas(&mut acc, &ev.weights, &[(0, false)]);
        assert!(acc.iter().all(|&a| a == i16::MAX));
    }

    #[test]
    fn forward_pass_matches_reference() {
        let ev = evaluator();
        let fens = [
            crate::board::STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r2q1rk1/ppp2ppp/2n1bn2/2b1p3/3pP3/3P1N2/PPP1BPPP/RNBQ1RK1 b - - 0 1",
        ];
        for fen in fens {
            let pos = Position::from_fen(fen).unwrap();
            assert_eq!(
                ev.evaluate(&pos),
                ref_value(&ev.weights, &pos),
                "value mismatch for {fen}"
            );
            assert_eq!(
                ev.policy_logits(&pos),
                ref_policy(&ev.weights, &pos),
                "policy mismatch for {fen}"
            );
        }
    }

    /// Scripted legal opening (movegen is not available while these tests are
    /// written): each pair is from-to.
    const OPENING: &[(u8, u8)] = &[
        (12, 28), // e4
        (52, 36), // e5
        (6, 21),  // Nf3
        (57, 42), // Nc6
        (5, 33),  // Bb5
        (48, 40), // a6
        (33, 24), // Ba4
        (62, 45), // Nf6
        (4, 6),   // O-O
        (61, 52), // Be7
        (5, 4),   // Re1
        (51, 43), // d6
        (11, 27), // d4
        (42, 27), // Nxd4
        (21, 27), // Nxd4
        (43, 35), // d5
        (28, 35), // exd5
        (36, 28), // e4
        (1, 18),  // Nc3
        (28, 20), // e3
        (3, 12),  // Qe2
        (20, 13), // exf2+
        (12, 13), // Qxf2
        (45, 35), // Nxd5
        (2, 38),  // Bg5
        (53, 45), // f6
        (38, 45), // Bxf6
        (35, 45), // Nxf6
    ];

    #[test]
    fn incremental_matches_full_refresh_over_opening() {
        let mut ev = evaluator();
        let mut pos = Position::startpos();
        let mut saved: Vec<(Move, Undo, Position)> = Vec::new();

        for &(from, to) in OPENING {
            let mv = Move::new(from, to);
            let before = pos;
            ev.push(&pos, mv);
            let undo = pos.make_move(mv);
            assert_eq!(
                ev.acc,
                ref_accumulators(&ev.weights, &pos),
                "accumulator mismatch after {mv:?}"
            );
            assert_eq!(
                ev.evaluate(&pos),
                ref_value(&ev.weights, &pos),
                "value mismatch after {mv:?}"
            );
            saved.push((mv, undo, before));
        }
        assert_eq!(ev.stack.len(), OPENING.len());

        while let Some((mv, undo, before)) = saved.pop() {
            pos.unmake_move(mv, undo);
            ev.pop();
            assert_eq!(pos, before);
            assert_eq!(
                ev.acc,
                ref_accumulators(&ev.weights, &pos),
                "accumulator mismatch after pop {mv:?}"
            );
            assert_eq!(
                ev.evaluate(&pos),
                ref_value(&ev.weights, &pos),
                "value mismatch after pop {mv:?}"
            );
        }
        assert!(ev.stack.is_empty());
    }

    fn check_move(ev: &mut NnueEvaluator, pos: &mut Position, mv: Move) {
        let before = *pos;
        ev.push(pos, mv);
        let undo = pos.make_move(mv);
        assert_eq!(
            ev.acc,
            ref_accumulators(&ev.weights, pos),
            "accumulator mismatch after {mv:?} from {}",
            before.to_fen()
        );
        assert_eq!(
            ev.evaluate(pos),
            ref_value(&ev.weights, pos),
            "value mismatch after {mv:?} from {}",
            before.to_fen()
        );
        pos.unmake_move(mv, undo);
        ev.pop();
        assert_eq!(*pos, before);
        assert_eq!(
            ev.acc,
            ref_accumulators(&ev.weights, pos),
            "accumulator mismatch after pop {mv:?}"
        );
        assert_eq!(
            ev.evaluate(pos),
            ref_value(&ev.weights, pos),
            "value mismatch after pop {mv:?}"
        );
    }

    #[test]
    fn incremental_matches_full_refresh_for_special_moves() {
        let mut ev = evaluator();
        let cases: &[(&str, Move)] = &[
            // En passant capture.
            ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", Move::new(36, 43)),
            // Promotion and capture-promotion.
            ("4k3/1P6/8/8/8/8/8/4K3 w - - 0 1", Move::with_promo(49, 57, 5)),
            ("r3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", Move::with_promo(49, 56, 5)),
            // Castling for both colors and both sides.
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", Move::new(4, 6)),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", Move::new(4, 2)),
            ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", Move::new(60, 62)),
            ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", Move::new(60, 58)),
            // Ordinary capture, quiet king move, black promotion.
            ("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1", Move::new(28, 35)),
            ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", Move::new(4, 12)),
            ("4k3/8/8/8/8/8/4p3/6K1 b - - 0 1", Move::with_promo(12, 4, 5)),
        ];
        for &(fen, mv) in cases {
            let mut pos = Position::from_fen(fen).unwrap();
            check_move(&mut ev, &mut pos, mv);
            assert!(ev.stack.is_empty());
        }
    }

    /// Color swap + rank flip + side swap.
    fn mirror(pos: &Position) -> Position {
        let mut pieces = [0u64; 6];
        let mut colors = [0u64; 2];
        let mut mailbox = [0u8; 64];
        for sq in 0..64usize {
            let pc = pos.mailbox[sq];
            if pc == 0 {
                continue;
            }
            let msq = sq ^ 56;
            let mpc = make_piece(piece_color(pc) ^ 1, piece_type(pc));
            mailbox[msq] = mpc;
            pieces[piece_type(pc) - 1] |= 1u64 << msq;
            colors[piece_color(pc) ^ 1] |= 1u64 << msq;
        }
        let castling = ((pos.castling & 0b0011) << 2) | ((pos.castling & 0b1100) >> 2);
        let ep = if pos.ep == NO_SQUARE {
            NO_SQUARE
        } else {
            pos.ep ^ 56
        };
        Position::from_parts(
            pieces,
            colors,
            mailbox,
            pos.side ^ 1,
            castling,
            ep,
            pos.halfmove,
            pos.fullmove,
        )
    }

    #[test]
    fn mirror_symmetry() {
        let ev = evaluator();
        let fens = [
            crate::board::STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r2q1rk1/ppp2ppp/2n1bn2/2b1p3/3pP3/3P1N2/PPP1BPPP/RNBQ1RK1 b - - 0 1",
            "4k3/8/8/8/8/8/8/4K2Q w - - 0 1",
        ];
        for fen in fens {
            let pos = Position::from_fen(fen).unwrap();
            let mirrored = mirror(&pos);
            assert_eq!(
                ev.evaluate(&pos),
                ev.evaluate(&mirrored),
                "mirror mismatch for {fen}"
            );
        }
    }
}
