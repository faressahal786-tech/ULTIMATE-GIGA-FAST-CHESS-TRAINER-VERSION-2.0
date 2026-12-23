#pragma once

// PSR1 self-play records (docs/DATA_FORMAT.md section 1) and the replay
// buffer used to build training batches. Mirrors
// trainer/pawnstorm_trainer/data.py.

#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "ps/spec.hpp"

namespace ps {

// One decoded self-play record: HalfKA2 features plus training targets.
// Same field order as the Python build_batch() output.
struct Sample {
    int32_t features[64];  // [0:32) stm perspective, [32:64) opponent, zero padded
    int16_t counts[2];     // valid features per half
    uint16_t played;       // from | to << 6 | promo << 12
    uint16_t best;         // search best move, 0 when absent
    int16_t score;         // search score, centipawns, stm perspective
    int8_t result;         // game result, stm perspective: 1 win, 0 draw, -1 loss
};

struct Shard {
    std::vector<Sample> samples;
};

// Reads one PSR1 shard: header validation, record decoding and HalfKA2
// feature extraction. Returns false on I/O or format errors.
bool read_shard(const std::string& path, Shard& out);

// Uniform random access over every sample of every PSR1 file under the
// directories added with add_dir(). Decoded shards are cached in memory.
struct ReplayBuffer {
    ReplayBuffer() = default;

    void add_dir(const std::string& dir);
    size_t size() const;
    void sample_batch(int batch, std::mt19937_64& rng, std::vector<Sample>& out) const;

private:
    // Private state is NOT part of the contract: the data owner may replace
    // it (e.g. with a per-shard LRU cache) without touching other modules.
    std::vector<std::string> dirs_;
    std::vector<Sample> samples_;
};

// value target: blend * result * 400 + (1 - blend) * clamp(score, -1000, 1000)
float value_target(int8_t result, int16_t score, float blend = DEFAULT_BLEND);

// from-to policy index: from * 64 + to (input: from | to << 6 | promo << 12).
int policy_index(uint16_t move);

}  // namespace ps
