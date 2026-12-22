"""Shared architecture constants.

Keep in sync with docs/NNUE_SPEC.md, docs/DATA_FORMAT.md and
engine/src/eval/weights.rs / engine/src/data.rs.
"""

FEATURES = 45056          # 64 king squares * 11 slots * 64 squares
FT_OUT = 256
VALUE_HIDDEN = 32
POLICY_HIDDEN = 64
POLICY_OUT = 4096         # from * 64 + to

PSW_MAGIC = b"PSW1"
PSW_VERSION = 2  # v2: dense weights are i8 (v1 stored them as i16)
PSW_HEADER_SIZE = 64

RECORD_MAGIC = b"PSR1"
RECORD_VERSION = 1
RECORD_HEADER_SIZE = 8
RECORD_SIZE = 64
