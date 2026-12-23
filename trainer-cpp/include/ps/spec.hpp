#pragma once

// Shared architecture and file-format constants.
// Keep in sync with docs/NNUE_SPEC.md, docs/DATA_FORMAT.md and the Python
// reference trainer/pawnstorm_trainer/spec.py.

#include <cstdint>
#include <string_view>

namespace ps {

// -- network architecture (docs/NNUE_SPEC.md section 1) ------------------
inline constexpr int FEATURES = 45056;  // 64 king squares * 11 slots * 64
inline constexpr int FT_OUT = 256;      // feature-transformer outputs
inline constexpr int VALUE_HIDDEN = 32;
inline constexpr int POLICY_HIDDEN = 64;
inline constexpr int POLICY_OUT = 4096;  // from * 64 + to
inline constexpr int HALF_WIDTH = 32;    // feature indices per perspective
inline constexpr int KING_STRIDE = 11 * 64;
inline constexpr int ACT_MAX = 127;  // integer clipped-ReLU maximum

// -- .psw weight format (docs/NNUE_SPEC.md section 4) --------------------
inline constexpr std::string_view PSW_MAGIC = "PSW1";
inline constexpr uint32_t PSW_VERSION = 2;
inline constexpr int PSW_HEADER_SIZE = 64;

// -- PSR1 self-play records (docs/DATA_FORMAT.md section 1) --------------
inline constexpr std::string_view RECORD_MAGIC = "PSR1";
inline constexpr uint32_t RECORD_VERSION = 1;
inline constexpr int RECORD_HEADER_SIZE = 8;
inline constexpr int RECORD_SIZE = 64;

// -- training targets (docs/NNUE_SPEC.md section 5) ----------------------
inline constexpr float DEFAULT_BLEND = 0.5f;
inline constexpr float RESULT_SCALE = 400.f;
inline constexpr float SCORE_CLIP = 1000.f;
inline constexpr float MASKED_LOGIT = -1e9f;

}  // namespace ps
