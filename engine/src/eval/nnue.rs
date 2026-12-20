//! Pawnstorm NNUE inference.
//!
//! Architecture (see `docs/NNUE_SPEC.md`):
//! - perspective feature transformer: HalfKA2 features, 45056 -> 256, two
//!   perspectives concatenated to 512 clamped-ReLU activations,
//! - value head: 512 -> 32 -> 1 (centipawns),
//! - policy head: 512 -> 64 -> 4096 (from-to logits, masked to legal moves).

use super::weights::{NetworkWeights, FT_OUT, POLICY_HIDDEN, POLICY_OUT, VALUE_HIDDEN};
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
    /// AVX2-friendly transposed copy of `value_w1`: `[VALUE_HIDDEN][INPUTS]`.
    value_w1_t: Vec<i16>,
}

impl NnueEvaluator {
    pub fn new(weights: NetworkWeights) -> NnueEvaluator {
        // Transpose [in][out] -> [out][in] so each output dot product reads
        // contiguous memory (vectorizes with AVX2 madd).
        let mut value_w1_t = vec![0i16; INPUTS * VALUE_HIDDEN];
        for i in 0..INPUTS {
            for j in 0..VALUE_HIDDEN {
                value_w1_t[j * INPUTS + i] = weights.value_w1[i * VALUE_HIDDEN + j];
            }
        }
        NnueEvaluator {
            weights,
            acc: [[0; FT_OUT]; 2],
            stack: Vec::with_capacity(128),
            value_w1_t,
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

    /// Clipped-ReLU inputs of the dense heads, in side-to-move order.
    fn activations(&self, pos: &Position) -> [i32; INPUTS] {
        let mut act = [0i32; INPUTS];
        if self.stack.is_empty() {
            // No incremental state: rebuild both perspectives from scratch.
            let mut acc = [[0i16; FT_OUT]; 2];
            for p in 0..2 {
                refresh_perspective(&mut acc[p], &self.weights, pos, p);
            }
            fill_activations(&acc, pos, &mut act);
        } else {
            fill_activations(&self.acc, pos, &mut act);
        }
        act
    }

    /// Integer value head. Returns centipawns from the side to move.
    fn value(&self, act: &[i32; INPUTS]) -> i32 {
        let w = &self.weights;
        debug_assert_eq!(w.value_hidden, VALUE_HIDDEN);

        let mut act16 = [0i16; INPUTS];
        for (dst, &src) in act16.iter_mut().zip(act.iter()) {
            *dst = src as i16;
        }

        let mut v1 = [0i32; VALUE_HIDDEN];
        v1.copy_from_slice(&w.value_b1);
        for (j, v) in v1.iter_mut().enumerate() {
            let row = &self.value_w1_t[j * INPUTS..(j + 1) * INPUTS];
            *v += dot_i16(&act16, row);
        }

        let mut v2 = w.value_b2;
        for (v, &weight) in v1.iter().zip(&w.value_w2) {
            let h = (v >> w.shift1).clamp(0, 255);
            v2 += h * weight as i32;
        }

        (((v2 >> w.shift2) as f32) * w.value_scale) as i32
    }

    /// Integer policy head, one logit per from-to pair.
    fn policy_from_activations(&self, act: &[i32; INPUTS]) -> [i16; POLICY_OUT] {
        let w = &self.weights;
        debug_assert_eq!(w.policy_hidden, POLICY_HIDDEN);
        debug_assert_eq!(w.policy_out, POLICY_OUT);

        let mut p1 = [0i32; POLICY_HIDDEN];
        p1.copy_from_slice(&w.policy_b1);
        for i in 0..INPUTS {
            let a = act[i];
            if a == 0 {
                continue;
            }
            let row = &w.policy_w1[i * POLICY_HIDDEN..(i + 1) * POLICY_HIDDEN];
            for (v, &weight) in p1.iter_mut().zip(row) {
                *v += a * weight as i32;
            }
        }

        let mut hidden = [0i32; POLICY_HIDDEN];
        for (h, &v) in hidden.iter_mut().zip(&p1) {
            *h = (v >> w.shift3).clamp(0, 255);
        }

        let mut sums = [0i32; POLICY_OUT];
        sums.copy_from_slice(&w.policy_b2);
        for (k, &h) in hidden.iter().enumerate() {
            if h == 0 {
                continue;
            }
            let row = &w.policy_w2[k * POLICY_OUT..(k + 1) * POLICY_OUT];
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
        self.stack.push(self.acc);

        if piece_type(pos.mailbox[mv.from() as usize]) == KING {
            // A king move (including castling) changes the anchor of its
            // perspective, so that perspective is rebuilt from the position
            // after the move. The other perspective is updated incrementally.
            let mut after = *pos;
            after.make_move(mv);
            for p in 0..2 {
                if after.kings[p] != pos.kings[p] {
                    refresh_perspective(&mut self.acc[p], &self.weights, &after, p);
                } else {
                    update_perspective(&mut self.acc[p], &self.weights, pos, mv, p);
                }
            }
        } else {
            for p in 0..2 {
                update_perspective(&mut self.acc[p], &self.weights, pos, mv, p);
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

#[inline]
fn add_row(acc: &mut Accumulator, row: &[i16]) {
    debug_assert_eq!(row.len(), FT_OUT);
    for (a, &w) in acc.iter_mut().zip(row) {
        *a = a.wrapping_add(w);
    }
}

#[inline]
fn sub_row(acc: &mut Accumulator, row: &[i16]) {
    debug_assert_eq!(row.len(), FT_OUT);
    for (a, &w) in acc.iter_mut().zip(row) {
        *a = a.wrapping_sub(w);
    }
}

#[inline]
fn add_feature(acc: &mut Accumulator, weights: &NetworkWeights, feature: usize) {
    let start = feature * FT_OUT;
    add_row(acc, &weights.ft_weights[start..start + FT_OUT]);
}

#[inline]
fn remove_feature(acc: &mut Accumulator, weights: &NetworkWeights, feature: usize) {
    let start = feature * FT_OUT;
    sub_row(acc, &weights.ft_weights[start..start + FT_OUT]);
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
        add_feature(
            acc,
            weights,
            base + slot * 64 + orient(perspective, sq as u8) as usize,
        );
    }
}

/// Applies the feature changes of `mv` to one perspective whose king did not
/// move. `pos` is the position before the move.
fn update_perspective(
    acc: &mut Accumulator,
    weights: &NetworkWeights,
    pos: &Position,
    mv: Move,
    perspective: usize,
) {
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

    remove_feature(acc, weights, feature_index(king, pc, from, perspective));
    if captured != 0 {
        remove_feature(
            acc,
            weights,
            feature_index(king, captured, cap_sq, perspective),
        );
    }
    add_feature(acc, weights, feature_index(king, new_pc, to, perspective));

    if pt == KING && (to as isize - from as isize).abs() == 2 {
        let (rook_from, rook_to) = castle_rook_squares(to);
        let rook = pos.mailbox[rook_from as usize];
        remove_feature(
            acc,
            weights,
            feature_index(king, rook, rook_from, perspective),
        );
        add_feature(
            acc,
            weights,
            feature_index(king, rook, rook_to, perspective),
        );
    }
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

/// Writes the 512 clipped-ReLU activations, `[acc(stm), acc(opp)]`.
#[inline]
fn fill_activations(acc: &[Accumulator; 2], pos: &Position, act: &mut [i32; INPUTS]) {
    let stm = pos.side as usize;
    for (a, &v) in act[..FT_OUT].iter_mut().zip(&acc[stm]) {
        *a = v.clamp(0, 255) as i32;
    }
    for (a, &v) in act[FT_OUT..].iter_mut().zip(&acc[stm ^ 1]) {
        *a = v.clamp(0, 255) as i32;
    }
}

/// i16 dot product, vectorized with AVX2 when the CPU supports it.
#[inline]
fn dot_i16(a: &[i16], w: &[i16]) -> i32 {
    debug_assert_eq!(a.len(), w.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was detected at runtime and both slices
            // are valid for reads of `a.len()` elements.
            return unsafe { dot_i16_avx2(a, w) };
        }
    }
    a.iter()
        .zip(w.iter())
        .map(|(&x, &y)| x as i32 * y as i32)
        .sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i16_avx2(a: &[i16], w: &[i16]) -> i32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut acc = _mm256_setzero_si256();
    let mut i = 0;
    while i + 16 <= n {
        let va = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
        let vw = _mm256_loadu_si256(w.as_ptr().add(i) as *const __m256i);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(va, vw));
        i += 16;
    }
    let hi = _mm256_extracti128_si256(acc, 1);
    let lo = _mm256_castsi256_si128(acc);
    let s = _mm_add_epi32(lo, hi);
    let s = _mm_hadd_epi32(s, s);
    let s = _mm_hadd_epi32(s, s);
    let mut sum = _mm_cvtsi128_si32(s);
    while i < n {
        sum += a[i] as i32 * w[i] as i32;
        i += 1;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{NO_SQUARE, Undo};
    use crate::eval::weights::{test_support as synth, NetworkWeights};

    #[test]
    fn dot_i16_matches_scalar_reference() {
        let mut rng = crate::rng::Rng::new(3);
        for len in [16usize, 32, 33, 511, 512, 528] {
            let a: Vec<i16> = (0..len).map(|_| (rng.next_u32() % 512) as i16).collect();
            let w: Vec<i16> = (0..len)
                .map(|_| (rng.next_u32() % 1024) as i16 - 512)
                .collect();
            let expected: i32 = a
                .iter()
                .zip(&w)
                .map(|(&x, &y)| x as i32 * y as i32)
                .sum();
            assert_eq!(dot_i16(&a, &w), expected, "length {len}");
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

    fn ref_activations(w: &NetworkWeights, pos: &Position) -> [i32; INPUTS] {
        let acc = ref_accumulators(w, pos);
        let stm = pos.side as usize;
        let mut act = [0i32; INPUTS];
        for i in 0..FT_OUT {
            act[i] = acc[stm][i].clamp(0, 255) as i32;
            act[FT_OUT + i] = acc[stm ^ 1][i].clamp(0, 255) as i32;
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
                v1[j] += act[i] * w.value_w1[i * VALUE_HIDDEN + j] as i32;
            }
        }
        let mut v2 = w.value_b2;
        for j in 0..VALUE_HIDDEN {
            let h = (v1[j] >> w.shift1).clamp(0, 255);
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
                p1[k] += act[i] * w.policy_w1[i * POLICY_HIDDEN + k] as i32;
            }
        }
        let mut hp = [0i32; POLICY_HIDDEN];
        for k in 0..POLICY_HIDDEN {
            hp[k] = (p1[k] >> w.shift3).clamp(0, 255);
        }
        let mut out = [0i16; POLICY_OUT];
        for (m, o) in out.iter_mut().enumerate() {
            let mut sum = w.policy_b2[m];
            for k in 0..POLICY_HIDDEN {
                sum += hp[k] * w.policy_w2[k * POLICY_OUT + m] as i32;
            }
            *o = (sum >> w.shift4) as i16;
        }
        out
    }

    #[test]
    fn accumulator_arithmetic_wraps() {
        let mut acc = [i16::MAX; FT_OUT];
        let row = [1i16; FT_OUT];
        super::add_row(&mut acc, &row);
        assert!(acc.iter().all(|&a| a == i16::MIN));
        super::sub_row(&mut acc, &row);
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
