// PSR1 self-play shards and the replay buffer.
//
// Record layout: docs/DATA_FORMAT.md section 1 (writer: engine/src/data.rs).
// HalfKA2 features: docs/NNUE_SPEC.md section 1.
// Mirrors trainer/pawnstorm_trainer/data.py.

#include "ps/data.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <system_error>
#include <utility>
#include <vector>

#include "ps/spec.hpp"

namespace ps {
namespace {

constexpr int PIECE_KING = 6;
constexpr int ENEMY_KING_SLOT = 10;
constexpr int EMPTY_NIBBLE = 15;

// Offsets inside one 64-byte record (docs/DATA_FORMAT.md section 1).
constexpr size_t REC_SIDE = 32;
constexpr size_t REC_RESULT = 37;
constexpr size_t REC_PLAYED = 38;
constexpr size_t REC_BEST = 40;
constexpr size_t REC_SCORE = 42;

uint32_t load_u32(const uint8_t* p)
{
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint16_t load_u16(const uint8_t* p)
{
    return static_cast<uint16_t>(p[0] | (p[1] << 8));
}

int16_t load_i16(const uint8_t* p)
{
    return static_cast<int16_t>(load_u16(p));
}

// HalfKA2 features of one perspective (docs/NNUE_SPEC.md section 1).
// `board` holds the record's piece nibbles for a1..h8; `out` receives the
// HALF_WIDTH indices in slot-then-square order, zero padded.
// Returns the number of valid features, or -1 when the position has no
// exactly-one king of `perspective` (a corrupt record).
int half_features(const uint8_t board[64], int perspective, int32_t out[HALF_WIDTH])
{
    // Squares are oriented from the perspective's point of view: as-is for
    // white, rank-flipped (sq ^ 56) for black - the anchor king included.
    const int flip = perspective == 0 ? 0 : 56;
    int anchor = -1;
    int keys[64];
    int n = 0;
    for (int square = 0; square < 64; ++square) {
        const int code = board[square];
        if (code == EMPTY_NIBBLE) {
            continue;
        }
        const int color = code / 6;      // 0 white, 1 black
        const int kind = code % 6 + 1;   // 1 pawn .. 6 king
        if (color == perspective && kind == PIECE_KING) {
            if (anchor >= 0) {
                return -1;  // two kings of one color
            }
            anchor = square ^ flip;
            continue;
        }
        int slot;
        if (color == perspective) {
            slot = kind - 1;  // own pawn..queen: 0..4
        } else if (kind == PIECE_KING) {
            slot = ENEMY_KING_SLOT;  // 10
        } else {
            slot = 5 + kind - 1;  // enemy pawn..queen: 5..9
        }
        keys[n++] = slot * 64 + (square ^ flip);
    }
    std::fill(out, out + HALF_WIDTH, 0);
    if (anchor < 0) {
        return -1;  // no king of this color
    }
    // Slot-then-square order; keys are unique among the valid pieces.
    std::sort(keys, keys + n);
    const int take = std::min(n, HALF_WIDTH);
    for (int i = 0; i < take; ++i) {
        out[i] = anchor * KING_STRIDE + keys[i];
    }
    return n;
}

// Decodes one 64-byte record into a Sample. Returns false for a corrupt
// record (bad side byte or an impossible king setup).
bool decode_record(const uint8_t* raw, Sample& out)
{
    uint8_t board[64];
    for (int i = 0; i < 32; ++i) {
        board[2 * i] = raw[i] & 0x0F;
        board[2 * i + 1] = static_cast<uint8_t>(raw[i] >> 4);
    }
    const int side = raw[REC_SIDE];
    if (side > 1) {
        return false;
    }
    int32_t halves[2][HALF_WIDTH];
    int counts[2];
    for (int perspective = 0; perspective < 2; ++perspective) {
        counts[perspective] = half_features(board, perspective, halves[perspective]);
        if (counts[perspective] < 0) {
            return false;
        }
    }
    // Side-to-move order: [stm half | opponent half].
    const int stm = side;
    const int opp = 1 - side;
    for (int i = 0; i < HALF_WIDTH; ++i) {
        out.features[i] = halves[stm][i];
        out.features[HALF_WIDTH + i] = halves[opp][i];
    }
    out.counts[0] = static_cast<int16_t>(counts[stm]);
    out.counts[1] = static_cast<int16_t>(counts[opp]);
    out.played = load_u16(raw + REC_PLAYED);
    out.best = load_u16(raw + REC_BEST);
    out.score = load_i16(raw + REC_SCORE);
    out.result = static_cast<int8_t>(raw[REC_RESULT]);
    return true;
}

}  // namespace

bool read_shard(const std::string& path, Shard& out)
{
    out.samples.clear();

    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    in.seekg(0, std::ios::end);
    const std::streamoff end = in.tellg();
    if (end < RECORD_HEADER_SIZE) {
        return false;
    }
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(static_cast<size_t>(end));
    if (!in.read(reinterpret_cast<char*>(bytes.data()), end)) {
        return false;
    }

    if (std::memcmp(bytes.data(), RECORD_MAGIC.data(), 4) != 0) {
        return false;
    }
    if (load_u32(bytes.data() + 4) != RECORD_VERSION) {
        return false;
    }

    // A shard may be appended to while self-play runs: keep whole records and
    // ignore a truncated trailing one (same tolerance as the Python reader).
    const size_t count = (bytes.size() - RECORD_HEADER_SIZE) / RECORD_SIZE;
    Shard decoded;
    decoded.samples.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        Sample sample{};
        if (!decode_record(bytes.data() + RECORD_HEADER_SIZE + i * RECORD_SIZE, sample)) {
            return false;
        }
        decoded.samples.push_back(sample);
    }
    out = std::move(decoded);
    return true;
}

void ReplayBuffer::add_dir(const std::string& dir)
{
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) {
        return;  // nothing to add (the caller may race a self-play directory)
    }
    std::vector<fs::path> files;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        if (!it->is_regular_file(ec)) {
            continue;
        }
        if (it->path().extension() == ".bin") {
            files.push_back(it->path());
        }
    }
    std::sort(files.begin(), files.end());

    dirs_.push_back(dir);
    for (const fs::path& file : files) {
        Shard shard;
        if (!read_shard(file.string(), shard)) {
            continue;  // not a valid PSR1 shard: skip it
        }
        samples_.insert(samples_.end(), shard.samples.begin(), shard.samples.end());
    }
}

size_t ReplayBuffer::size() const
{
    return samples_.size();
}

void ReplayBuffer::sample_batch(int batch, std::mt19937_64& rng,
                                std::vector<Sample>& out) const
{
    if (batch <= 0 || samples_.empty()) {
        out.clear();
        return;
    }
    out.resize(static_cast<size_t>(batch));
    std::uniform_int_distribution<size_t> pick(0, samples_.size() - 1);
    for (Sample& sample : out) {
        sample = samples_[pick(rng)];
    }
}

float value_target(int8_t result, int16_t score, float blend)
{
    const float clipped =
        std::min(std::max(static_cast<float>(score), -SCORE_CLIP), SCORE_CLIP);
    const float z = static_cast<float>(result);
    return blend * (z * RESULT_SCALE) + (1.f - blend) * clipped;
}

int policy_index(uint16_t move)
{
    return static_cast<int>(((move & 63u) << 6) | ((move >> 6) & 63u));
}

}  // namespace ps
