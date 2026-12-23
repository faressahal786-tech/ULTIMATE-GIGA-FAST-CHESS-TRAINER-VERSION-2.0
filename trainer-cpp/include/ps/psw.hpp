#pragma once

// The integer network in .psw v2 layout (docs/NNUE_SPEC.md section 4) and
// its serializer. Mirrors the NetworkWeights dataclass and the
// write_psw/read_psw functions of trainer/pawnstorm_trainer/export.py.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "ps/spec.hpp"

namespace ps {

struct NetworkWeights {
    // -- dimensions (header fields) --------------------------------------
    int features = FEATURES;
    int ft_out = FT_OUT;
    int value_hidden = VALUE_HIDDEN;
    int policy_hidden = POLICY_HIDDEN;
    int policy_out = POLICY_OUT;

    // -- sections, in .psw file order -------------------------------------
    std::vector<int16_t> ft_weights;  // [features * ft_out]
    std::vector<int16_t> ft_bias;     // [ft_out]
    std::vector<int8_t> value_w1;     // [2*ft_out * value_hidden]
    std::vector<int32_t> value_b1;    // [value_hidden]
    std::vector<int8_t> value_w2;     // [value_hidden]
    int32_t value_b2 = 0;
    std::vector<int8_t> policy_w1;    // [2*ft_out * policy_hidden]
    std::vector<int32_t> policy_b1;   // [policy_hidden]
    std::vector<int8_t> policy_w2;    // [policy_hidden * policy_out]
    std::vector<int32_t> policy_b2;   // [policy_out]

    // -- quantization parameters (header fields) ---------------------------
    uint8_t shift1 = 0;
    uint8_t shift2 = 0;
    uint8_t shift3 = 0;
    uint8_t shift4 = 0;
    float value_scale = 1.f;
    float policy_scale = 1.f;

    // Allocates every section for the current dimensions.
    void resize_to_dims();
    // Serialized size in bytes (64-byte header + all sections).
    size_t file_size() const;
};

// Both return false on I/O errors, bad magic/version or truncated sections.
// On failure `error` (when non-null) receives a human-readable reason and
// `read_psw` leaves `weights` unchanged.
bool write_psw(const NetworkWeights& weights, const std::string& path,
               std::string* error = nullptr);
bool read_psw(NetworkWeights& weights, const std::string& path,
              std::string* error = nullptr);

}  // namespace ps
