//! Loading of `.psw` NNUE weight files. The format is specified in
//! `docs/NNUE_SPEC.md`; the Python exporter (`trainer/pawnstorm_trainer/export.py`)
//! writes the same format.

use std::fs;
use std::io;

pub const MAGIC: [u8; 4] = *b"PSW1";
/// Version 2 stores the dense weights as `i8` (version 1 used `i16`).
pub const VERSION: u32 = 2;

/// HalfKA2 feature count: 64 king squares * 11 slots * 64 piece squares.
pub const FEATURES: usize = 64 * 11 * 64;
pub const FT_OUT: usize = 256;
pub const VALUE_HIDDEN: usize = 32;
pub const POLICY_HIDDEN: usize = 64;
pub const POLICY_OUT: usize = 64 * 64;

/// Size of the fixed `.psw` header in bytes.
pub const HEADER_SIZE: usize = 64;

/// Largest absolute dense weight. The dense weights are `i8`, and with the
/// activations clamped to `0..=127` (`ACT_MAX`) each `maddubs` pair sum is at
/// most `2 * 127 * 127 = 32258`, inside i16, so the u8 x i8 kernel is exact.
/// The i32 accumulation bound is `512 * 127 * 127 = 8_257_536`, far inside i32.
pub const MAX_DENSE_WEIGHT: u32 = 127;

/// Maximum dense-layer activation. `_mm256_maddubs_epi16` saturates its i16
/// result, so activations are clamped to 127 to keep `2 * 127 * 127 < 2^15`.
pub const ACT_MAX: i16 = 127;

/// All network parameters, dequantized views included.
pub struct NetworkWeights {
    pub features: usize,
    pub ft_out: usize,
    pub value_hidden: usize,
    pub policy_hidden: usize,
    pub policy_out: usize,

    pub ft_weights: Vec<i16>,
    pub ft_bias: Vec<i16>,

    pub value_w1: Vec<i8>,
    pub value_b1: Vec<i32>,
    pub value_w2: Vec<i8>,
    pub value_b2: i32,
    pub value_scale: f32,

    pub policy_w1: Vec<i8>,
    pub policy_b1: Vec<i32>,
    pub policy_w2: Vec<i8>,
    pub policy_b2: Vec<i32>,
    pub policy_scale: f32,

    // The header also carries the four right-shift amounts used by the integer
    // forward pass. They are kept here so inference has every parameter it
    // needs without re-reading the file.
    pub shift1: u8,
    pub shift2: u8,
    pub shift3: u8,
    pub shift4: u8,
}

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("invalid .psw file: {}", msg.into()),
    )
}

fn check_dim(name: &str, got: usize, expected: usize) -> io::Result<()> {
    if got != expected {
        return Err(invalid(format!("{name} = {got}, expected {expected}")));
    }
    Ok(())
}

fn check_dense_range(name: &str, weights: &[i8]) -> io::Result<()> {
    for (i, &w) in weights.iter().enumerate() {
        if w.unsigned_abs() as u32 > MAX_DENSE_WEIGHT {
            return Err(invalid(format!(
                "{name}[{i}] = {w} exceeds the maximum dense weight magnitude {MAX_DENSE_WEIGHT}"
            )));
        }
    }
    Ok(())
}

/// Exact size in bytes of a `.psw` file with the given dimensions.
fn expected_file_size(
    features: usize,
    ft_out: usize,
    value_hidden: usize,
    policy_hidden: usize,
    policy_out: usize,
) -> usize {
    HEADER_SIZE
        // ft_weights, ft_bias
        + features * ft_out * 2
        + ft_out * 2
        // value_w1, value_b1, value_w2, value_b2 (dense weights are i8)
        + 2 * ft_out * value_hidden
        + value_hidden * 4
        + value_hidden
        + 4
        // policy_w1, policy_b1, policy_w2, policy_b2
        + 2 * ft_out * policy_hidden
        + policy_hidden * 4
        + policy_hidden * policy_out
        + policy_out * 4
}

impl NetworkWeights {
    pub fn load(path: &str) -> io::Result<NetworkWeights> {
        let bytes = fs::read(path)?;
        NetworkWeights::from_bytes(&bytes)
    }

    /// Parses a `.psw` image already held in memory.
    pub fn from_bytes(data: &[u8]) -> io::Result<NetworkWeights> {
        let mut cur = Cursor::new(data);

        let magic = cur.take(4)?;
        if magic != MAGIC {
            return Err(invalid(format!("bad magic {magic:?}, expected {MAGIC:?}")));
        }
        let version = cur.u32()?;
        if version != VERSION {
            return Err(invalid(format!(
                "unsupported version {version}, expected {VERSION}"
            )));
        }
        let features = cur.u32()? as usize;
        let ft_out = cur.u32()? as usize;
        let value_hidden = cur.u32()? as usize;
        let policy_hidden = cur.u32()? as usize;
        let policy_out = cur.u32()? as usize;
        let shift1 = cur.u8()?;
        let shift2 = cur.u8()?;
        let shift3 = cur.u8()?;
        let shift4 = cur.u8()?;
        let value_scale = cur.f32()?;
        let policy_scale = cur.f32()?;
        let _reserved = cur.take(24)?;

        check_dim("features", features, FEATURES)?;
        check_dim("ft_out", ft_out, FT_OUT)?;
        check_dim("value_hidden", value_hidden, VALUE_HIDDEN)?;
        check_dim("policy_hidden", policy_hidden, POLICY_HIDDEN)?;
        check_dim("policy_out", policy_out, POLICY_OUT)?;
        for (name, shift) in [
            ("shift1", shift1),
            ("shift2", shift2),
            ("shift3", shift3),
            ("shift4", shift4),
        ] {
            if shift >= 32 {
                return Err(invalid(format!(
                    "{name} = {shift} is out of range (must be < 32)"
                )));
            }
        }
        if !value_scale.is_finite() || !policy_scale.is_finite() {
            return Err(invalid("value_scale and policy_scale must be finite"));
        }

        let expected =
            expected_file_size(features, ft_out, value_hidden, policy_hidden, policy_out);
        if data.len() != expected {
            return Err(invalid(format!(
                "file has {} bytes, expected {expected}",
                data.len()
            )));
        }

        let ft_weights = cur.i16s(features * ft_out)?;
        let ft_bias = cur.i16s(ft_out)?;
        let value_w1 = cur.i8s(2 * ft_out * value_hidden)?;
        let value_b1 = cur.i32s(value_hidden)?;
        let value_w2 = cur.i8s(value_hidden)?;
        let value_b2 = cur.i32()?;
        let policy_w1 = cur.i8s(2 * ft_out * policy_hidden)?;
        let policy_b1 = cur.i32s(policy_hidden)?;
        let policy_w2 = cur.i8s(policy_hidden * policy_out)?;
        let policy_b2 = cur.i32s(policy_out)?;
        debug_assert_eq!(cur.pos, data.len(), "payload size was validated above");

        // The integer forward pass relies on this bound to stay inside i32.
        check_dense_range("value_w1", &value_w1)?;
        check_dense_range("value_w2", &value_w2)?;
        check_dense_range("policy_w1", &policy_w1)?;
        check_dense_range("policy_w2", &policy_w2)?;

        Ok(NetworkWeights {
            features,
            ft_out,
            value_hidden,
            policy_hidden,
            policy_out,
            ft_weights,
            ft_bias,
            value_w1,
            value_b1,
            value_w2,
            value_b2,
            value_scale,
            policy_w1,
            policy_b1,
            policy_w2,
            policy_b2,
            policy_scale,
            shift1,
            shift2,
            shift3,
            shift4,
        })
    }
}

/// Little-endian reader over the raw file bytes.
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Cursor<'a> {
        Cursor { data, pos: 0 }
    }

    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| invalid("section size overflow"))?;
        if end > self.data.len() {
            return Err(invalid(format!(
                "unexpected end of file: need {n} bytes at offset {}, only {} available",
                self.pos,
                self.data.len().saturating_sub(self.pos)
            )));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> io::Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self) -> io::Result<i32> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn f32(&mut self) -> io::Result<f32> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i16s(&mut self, n: usize) -> io::Result<Vec<i16>> {
        let bytes = self.take(n.checked_mul(2).ok_or_else(|| invalid("section size overflow"))?)?;
        Ok(bytes
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect())
    }

    fn i8s(&mut self, n: usize) -> io::Result<Vec<i8>> {
        let bytes = self.take(n)?;
        Ok(bytes.iter().map(|&b| b as i8).collect())
    }

    fn i32s(&mut self, n: usize) -> io::Result<Vec<i32>> {
        let bytes = self.take(n.checked_mul(4).ok_or_else(|| invalid("section size overflow"))?)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}

/// Deterministic synthetic weights used by the unit tests of this module and
/// of `nnue.rs`. Values are pure functions of the element index, which makes
/// it easy to verify that every section was read at the right offset.
#[cfg(test)]
pub(crate) mod test_support {
    use super::*;

    fn hash(mut z: u64) -> u64 {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn synth(i: usize, salt: u64, span: u64, offset: i64) -> i64 {
        (hash(i as u64 ^ salt) % span) as i64 + offset
    }

    pub fn ft_weight(i: usize) -> i16 {
        synth(i, 0x1111_1111, 201, -100) as i16
    }

    pub fn ft_bias(i: usize) -> i16 {
        synth(i, 0x2222_2222, 101, -50) as i16
    }

    pub fn value_w1(i: usize) -> i8 {
        synth(i, 0x3333_3333, 255, -127) as i8
    }

    pub fn value_b1(i: usize) -> i32 {
        synth(i, 0x4444_4444, 2001, -1000) as i32
    }

    pub fn value_w2(i: usize) -> i8 {
        synth(i, 0x5555_5555, 255, -127) as i8
    }

    pub const VALUE_B2: i32 = 1234;

    pub fn policy_w1(i: usize) -> i8 {
        synth(i, 0x6666_6666, 255, -127) as i8
    }

    pub fn policy_b1(i: usize) -> i32 {
        synth(i, 0x7777_7777, 2001, -1000) as i32
    }

    pub fn policy_w2(i: usize) -> i8 {
        synth(i, 0x8888_8888, 255, -127) as i8
    }

    pub fn policy_b2(i: usize) -> i32 {
        synth(i, 0x9999_9999, 2001, -1000) as i32
    }

    pub const SHIFT1: u8 = 8;
    pub const SHIFT2: u8 = 8;
    pub const SHIFT3: u8 = 8;
    pub const SHIFT4: u8 = 8;
    pub const VALUE_SCALE: f32 = 0.5;
    pub const POLICY_SCALE: f32 = 0.25;

    fn push_i16s(buf: &mut Vec<u8>, n: usize, value: fn(usize) -> i16) {
        for i in 0..n {
            buf.extend_from_slice(&value(i).to_le_bytes());
        }
    }

    fn push_i8s(buf: &mut Vec<u8>, n: usize, value: fn(usize) -> i8) {
        for i in 0..n {
            buf.push(value(i) as u8);
        }
    }

    fn push_i32s(buf: &mut Vec<u8>, n: usize, value: fn(usize) -> i32) {
        for i in 0..n {
            buf.extend_from_slice(&value(i).to_le_bytes());
        }
    }

    pub fn psw_bytes() -> &'static [u8] {
        static BYTES: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
        BYTES.get_or_init(build).as_slice()
    }

    fn build() -> Vec<u8> {
        let mut b = Vec::with_capacity(expected_file_size(
            FEATURES,
            FT_OUT,
            VALUE_HIDDEN,
            POLICY_HIDDEN,
            POLICY_OUT,
        ));
        b.extend_from_slice(&MAGIC);
        b.extend_from_slice(&VERSION.to_le_bytes());
        b.extend_from_slice(&(FEATURES as u32).to_le_bytes());
        b.extend_from_slice(&(FT_OUT as u32).to_le_bytes());
        b.extend_from_slice(&(VALUE_HIDDEN as u32).to_le_bytes());
        b.extend_from_slice(&(POLICY_HIDDEN as u32).to_le_bytes());
        b.extend_from_slice(&(POLICY_OUT as u32).to_le_bytes());
        b.push(SHIFT1);
        b.push(SHIFT2);
        b.push(SHIFT3);
        b.push(SHIFT4);
        b.extend_from_slice(&VALUE_SCALE.to_le_bytes());
        b.extend_from_slice(&POLICY_SCALE.to_le_bytes());
        b.extend_from_slice(&[0u8; 24]);

        push_i16s(&mut b, FEATURES * FT_OUT, ft_weight);
        push_i16s(&mut b, FT_OUT, ft_bias);
        push_i8s(&mut b, 2 * FT_OUT * VALUE_HIDDEN, value_w1);
        push_i32s(&mut b, VALUE_HIDDEN, value_b1);
        push_i8s(&mut b, VALUE_HIDDEN, value_w2);
        b.extend_from_slice(&VALUE_B2.to_le_bytes());
        push_i8s(&mut b, 2 * FT_OUT * POLICY_HIDDEN, policy_w1);
        push_i32s(&mut b, POLICY_HIDDEN, policy_b1);
        push_i8s(&mut b, POLICY_HIDDEN * POLICY_OUT, policy_w2);
        push_i32s(&mut b, POLICY_OUT, policy_b2);
        b
    }

    /// Writes `bytes` to a uniquely named file in the system temp directory.
    pub fn write_temp(tag: &str, bytes: &[u8]) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "pawnstorm-{}-{tag}.psw",
            std::process::id()
        ));
        std::fs::write(&path, bytes).expect("write synthetic .psw");
        path
    }
}

#[cfg(test)]
mod tests {
    use super::test_support as synth;
    use super::*;

    #[test]
    fn parses_synthetic_file() {
        let path = synth::write_temp("parse", synth::psw_bytes());
        let w = NetworkWeights::load(path.to_str().unwrap()).expect("load synthetic .psw");
        let _ = std::fs::remove_file(&path);

        assert_eq!(w.features, FEATURES);
        assert_eq!(w.ft_out, FT_OUT);
        assert_eq!(w.value_hidden, VALUE_HIDDEN);
        assert_eq!(w.policy_hidden, POLICY_HIDDEN);
        assert_eq!(w.policy_out, POLICY_OUT);
        assert_eq!(
            (w.shift1, w.shift2, w.shift3, w.shift4),
            (synth::SHIFT1, synth::SHIFT2, synth::SHIFT3, synth::SHIFT4)
        );
        assert_eq!(w.value_scale, synth::VALUE_SCALE);
        assert_eq!(w.policy_scale, synth::POLICY_SCALE);

        assert_eq!(w.ft_weights.len(), FEATURES * FT_OUT);
        assert_eq!(w.ft_weights[0], synth::ft_weight(0));
        assert_eq!(w.ft_weights[12_345], synth::ft_weight(12_345));
        assert_eq!(
            w.ft_weights[FEATURES * FT_OUT - 1],
            synth::ft_weight(FEATURES * FT_OUT - 1)
        );
        assert_eq!(w.ft_bias[0], synth::ft_bias(0));
        assert_eq!(w.ft_bias[FT_OUT - 1], synth::ft_bias(FT_OUT - 1));

        assert_eq!(w.value_w1[0], synth::value_w1(0));
        assert_eq!(
            w.value_w1[2 * FT_OUT * VALUE_HIDDEN - 1],
            synth::value_w1(2 * FT_OUT * VALUE_HIDDEN - 1)
        );
        assert_eq!(w.value_b1[0], synth::value_b1(0));
        assert_eq!(w.value_b1[VALUE_HIDDEN - 1], synth::value_b1(VALUE_HIDDEN - 1));
        assert_eq!(w.value_w2[0], synth::value_w2(0));
        assert_eq!(w.value_w2[VALUE_HIDDEN - 1], synth::value_w2(VALUE_HIDDEN - 1));
        assert_eq!(w.value_b2, synth::VALUE_B2);

        assert_eq!(w.policy_w1[0], synth::policy_w1(0));
        assert_eq!(
            w.policy_w1[2 * FT_OUT * POLICY_HIDDEN - 1],
            synth::policy_w1(2 * FT_OUT * POLICY_HIDDEN - 1)
        );
        assert_eq!(w.policy_b1[0], synth::policy_b1(0));
        assert_eq!(w.policy_w2[0], synth::policy_w2(0));
        assert_eq!(
            w.policy_w2[POLICY_HIDDEN * POLICY_OUT - 1],
            synth::policy_w2(POLICY_HIDDEN * POLICY_OUT - 1)
        );
        assert_eq!(w.policy_b2[0], synth::policy_b2(0));
        assert_eq!(w.policy_b2[POLICY_OUT - 1], synth::policy_b2(POLICY_OUT - 1));
    }

    fn corrupted(offset: usize, value: u8) -> Vec<u8> {
        let mut bytes = synth::psw_bytes().to_vec();
        bytes[offset] = value;
        bytes
    }

    fn expect_err(result: io::Result<NetworkWeights>) -> io::Error {
        match result {
            Ok(_) => panic!("expected the .psw parser to reject the input"),
            Err(err) => err,
        }
    }

    #[test]
    fn rejects_bad_magic() {
        let err = expect_err(NetworkWeights::from_bytes(&corrupted(0, b'X')));
        assert!(err.to_string().contains("magic"), "unexpected error: {err}");
    }

    #[test]
    fn rejects_bad_version() {
        let bytes = corrupted(4, 1);
        let err = expect_err(NetworkWeights::from_bytes(&bytes));
        assert!(err.to_string().contains("version"), "unexpected error: {err}");
    }

    #[test]
    fn rejects_wrong_dimensions() {
        // ft_out is a u32 at offset 12.
        let bytes = corrupted(12, 128);
        let err = expect_err(NetworkWeights::from_bytes(&bytes));
        assert!(err.to_string().contains("ft_out"), "unexpected error: {err}");
    }

    #[test]
    fn rejects_bad_shift() {
        // shift1 is a u8 at offset 28.
        let bytes = corrupted(28, 40);
        let err = expect_err(NetworkWeights::from_bytes(&bytes));
        assert!(err.to_string().contains("shift1"), "unexpected error: {err}");
    }

    #[test]
    fn rejects_truncated_file() {
        let mut bytes = synth::psw_bytes().to_vec();
        bytes.pop();
        let err = expect_err(NetworkWeights::from_bytes(&bytes));
        assert!(err.to_string().contains("bytes"), "unexpected error: {err}");
    }

    #[test]
    fn rejects_trailing_bytes() {
        let mut bytes = synth::psw_bytes().to_vec();
        bytes.push(0);
        let err = expect_err(NetworkWeights::from_bytes(&bytes));
        assert!(err.to_string().contains("bytes"), "unexpected error: {err}");
    }

    #[test]
    fn rejects_oversized_dense_weight() {
        // First value_w1 element: header + ft weights + ft bias.
        let offset = HEADER_SIZE + FEATURES * FT_OUT * 2 + FT_OUT * 2;
        let mut bytes = synth::psw_bytes().to_vec();
        bytes[offset] = 128; // -128 as i8, outside the documented -127..127
        let err = expect_err(NetworkWeights::from_bytes(&bytes));
        assert!(err.to_string().contains("value_w1"), "unexpected error: {err}");
    }
}
