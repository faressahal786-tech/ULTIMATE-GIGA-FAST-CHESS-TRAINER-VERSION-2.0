// Tests for PSR1 decoding, HalfKA2 features, targets and replay sampling.
// Expected values mirror trainer/tests/test_data.py.

#include "ps/check.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "ps/data.hpp"
#include "ps/spec.hpp"

namespace {

using Board = std::array<uint8_t, 64>;

constexpr int WHITE = 0;
constexpr int BLACK = 1;
constexpr int PAWN = 1;
constexpr int KNIGHT = 2;
constexpr int BISHOP = 3;
constexpr int ROOK = 4;
constexpr int QUEEN = 5;
constexpr int KING = 6;

constexpr int HALF = ps::HALF_WIDTH;
constexpr int STRIDE = ps::KING_STRIDE;

// Square 0 = a1 ... 63 = h8.
int sq(const char* name)
{
    return (name[0] - 'a') + (name[1] - '1') * 8;
}

// Mailbox code: (color << 3) | piece type.
uint8_t piece(int color, int kind)
{
    return static_cast<uint8_t>((color << 3) | kind);
}

Board startpos()
{
    Board board{};
    const uint8_t back_rank[8] = {ROOK, KNIGHT, BISHOP, QUEEN, KING, BISHOP, KNIGHT, ROOK};
    for (int file = 0; file < 8; ++file) {
        board[file] = piece(WHITE, back_rank[file]);
        board[8 + file] = piece(WHITE, PAWN);
        board[48 + file] = piece(BLACK, PAWN);
        board[56 + file] = piece(BLACK, back_rank[file]);
    }
    return board;
}

Board after_e4()
{
    Board board = startpos();
    board[sq("e2")] = 0;
    board[sq("e4")] = piece(WHITE, PAWN);
    return board;
}

// A small, asymmetric position (same as the Python mirror test).
Board mirror_pos()
{
    Board board{};
    board[sq("g2")] = piece(WHITE, KING);
    board[sq("c7")] = piece(BLACK, KING);
    board[sq("e4")] = piece(WHITE, PAWN);
    board[sq("d5")] = piece(BLACK, KNIGHT);
    board[sq("b1")] = piece(WHITE, BISHOP);
    board[sq("h8")] = piece(BLACK, ROOK);
    return board;
}

// Swap colors and flip ranks.
Board mirror_pieces(const Board& board)
{
    Board mirrored{};
    for (int square = 0; square < 64; ++square) {
        const uint8_t code = board[square];
        if (code != 0) {
            mirrored[square ^ 56] = piece(1 - (code >> 3), code & 7);
        }
    }
    return mirrored;
}

constexpr uint16_t E2E4 = static_cast<uint16_t>(12 | (28 << 6));
constexpr uint16_t G1F3 = static_cast<uint16_t>(6 | (21 << 6));
constexpr uint16_t G8F6 = static_cast<uint16_t>(62 | (45 << 6));

// -- PSR1 writer (docs/DATA_FORMAT.md section 1) ---------------------------

#pragma pack(push, 1)
struct RawRecord {
    uint8_t board[32];
    uint8_t side;
    uint8_t castling;
    uint8_t ep;
    uint8_t depth;
    uint8_t ply;
    int8_t result;
    uint16_t played;
    uint16_t best;
    int16_t score;
    uint32_t game_id;
    uint8_t reserved[16];
};
#pragma pack(pop)

static_assert(sizeof(RawRecord) == ps::RECORD_SIZE, "PSR1 record must be 64 bytes");

// Mailbox code -> record nibble: color * 6 + (type - 1), 15 = empty.
uint8_t record_nibble(uint8_t mailbox)
{
    if (mailbox == 0) {
        return 15;
    }
    return static_cast<uint8_t>((mailbox >> 3) * 6 + (mailbox & 7) - 1);
}

RawRecord make_record(const Board& board, int side = WHITE, int result = 0,
                      uint16_t played = 0, uint16_t best = 0, int score = 0,
                      uint32_t game_id = 0, int depth = 8, int ply = 0,
                      int castling = 0xF, int ep = 64)
{
    RawRecord record{};
    for (int square = 0; square < 64; ++square) {
        record.board[square / 2] |= static_cast<uint8_t>(
            record_nibble(board[square]) << (4 * (square % 2)));
    }
    record.side = static_cast<uint8_t>(side);
    record.castling = static_cast<uint8_t>(castling);
    record.ep = static_cast<uint8_t>(ep);
    record.depth = static_cast<uint8_t>(depth);
    record.ply = static_cast<uint8_t>(ply);
    record.result = static_cast<int8_t>(result);
    record.played = played;
    record.best = best;
    record.score = static_cast<int16_t>(score);
    record.game_id = game_id;
    return record;
}

void write_shard(const std::filesystem::path& path,
                 const std::vector<RawRecord>& records,
                 std::string_view magic = "PSR1", uint32_t version = 1)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(magic.data(), 4);
    const char version_bytes[4] = {
        static_cast<char>(version & 0xFF), static_cast<char>((version >> 8) & 0xFF),
        static_cast<char>((version >> 16) & 0xFF), static_cast<char>((version >> 24) & 0xFF)};
    out.write(version_bytes, 4);
    for (const RawRecord& record : records) {
        out.write(reinterpret_cast<const char*>(&record), sizeof record);
    }
}

void append_bytes(const std::filesystem::path& path, const std::string& bytes)
{
    std::ofstream out(path, std::ios::binary | std::ios::app);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

struct TempDir {
    std::filesystem::path path;
    TempDir()
    {
        std::random_device rd;
        path = std::filesystem::temp_directory_path() /
               ("pawnstorm-data-test-" + std::to_string(rd()) + "-" +
                std::to_string(rd()));
        std::filesystem::create_directories(path);
    }
    ~TempDir()
    {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

// -- helpers over decoded samples -----------------------------------------

std::vector<int32_t> half(const ps::Sample& sample, int index)
{
    return std::vector<int32_t>(sample.features + index * HALF,
                                sample.features + index * HALF + HALF);
}

// The valid entries of one half (counts[index] leading features).
std::multiset<int32_t> valid_half(const ps::Sample& sample, int index)
{
    std::multiset<int32_t> out;
    const int count = std::min<int>(sample.counts[index], HALF);
    for (int i = 0; i < count; ++i) {
        out.insert(sample.features[index * HALF + i]);
    }
    return out;
}

void check_features_eq(const std::vector<int32_t>& actual,
                       const std::vector<int32_t>& expected)
{
    CHECK_EQ(actual.size(), expected.size());
    const size_t n = std::min(actual.size(), expected.size());
    for (size_t i = 0; i < n; ++i) {
        if (actual[i] != expected[i]) {
            CHECK_EQ(actual[i], expected[i]);  // reports the first mismatch
            return;
        }
    }
}

// Naive per-piece HalfKA2 implementation straight from the spec.
std::vector<int32_t> reference_half(const Board& board, int perspective)
{
    int king = -1;
    for (int square = 0; square < 64; ++square) {
        if (board[square] == piece(perspective, KING)) {
            king = square;
            break;
        }
    }
    CHECK(king >= 0);
    const auto orient = [perspective](int square) {
        return perspective == WHITE ? square : square ^ 56;
    };
    std::vector<std::pair<int, int>> features;
    for (int square = 0; square < 64; ++square) {
        const uint8_t code = board[square];
        if (code == 0 || square == king) {
            continue;
        }
        const int color = code >> 3;
        const int kind = code & 7;
        int slot;
        if (color == perspective) {
            slot = kind - 1;
        } else if (kind == KING) {
            slot = 10;
        } else {
            slot = 5 + kind - 1;
        }
        features.emplace_back(slot, orient(square));
    }
    std::sort(features.begin(), features.end());
    std::vector<int32_t> out;
    for (const auto& [slot, square] : features) {
        out.push_back(orient(king) * STRIDE + slot * 64 + square);
    }
    return out;
}

// -- record decoding -------------------------------------------------------

void startpos_record_decodes()
{
    TempDir tmp;
    const auto path = tmp.path / "startpos.bin";
    write_shard(path, {make_record(startpos(), WHITE, /*result=*/1, E2E4, E2E4,
                                   /*score=*/20, /*game_id=*/42)});

    ps::Shard shard;
    CHECK(ps::read_shard(path.string(), shard));
    CHECK_EQ(shard.samples.size(), size_t{1});
    if (shard.samples.size() != 1) {
        return;
    }
    const ps::Sample& sample = shard.samples[0];
    CHECK_EQ(sample.counts[0], 31);
    CHECK_EQ(sample.counts[1], 31);
    CHECK_EQ(sample.played, E2E4);
    CHECK_EQ(sample.best, E2E4);
    CHECK_EQ(sample.score, 20);
    CHECK_EQ(static_cast<int>(sample.result), 1);

    // Known hand-computed indices for the white perspective, anchor e1 = 4:
    // king * 704 + slot * 64 + piece square.
    const std::multiset<int32_t> white = valid_half(sample, 0);
    CHECK_EQ(white.size(), size_t{31});
    for (const int32_t expected : {
             4 * 704 + 0 * 64 + sq("a2"),   // own pawn a2     = 2824
             4 * 704 + 1 * 64 + sq("b1"),   // own knight b1   = 2881
             4 * 704 + 4 * 64 + sq("d1"),   // own queen d1    = 3075
             4 * 704 + 8 * 64 + sq("a8"),   // enemy rook a8   = 3384
             4 * 704 + 10 * 64 + sq("e8"),  // enemy king e8   = 3516
         }) {
        CHECK_EQ(white.count(expected), size_t{1});
    }
    // Slot-then-square order: the first eight are the pawns a2..h2.
    const std::vector<int32_t> row = half(sample, 0);
    for (int i = 0; i < 8; ++i) {
        CHECK_EQ(row[i], 4 * 704 + (sq("a2") + i));
    }
    // Every valid index lies inside the feature table and is never 0.
    for (int i = 0; i < sample.counts[0]; ++i) {
        CHECK(sample.features[i] > 0);
        CHECK(sample.features[i] < ps::FEATURES);
    }
    // The start position mirrors onto itself, so both halves agree.
    check_features_eq(half(sample, 1), half(sample, 0));
}

void after_e4_record_decodes()
{
    TempDir tmp;
    const auto path = tmp.path / "after-e4.bin";
    write_shard(path, {make_record(after_e4(), BLACK, /*result=*/0, E2E4, G8F6,
                                   /*score=*/-15, /*game_id=*/7, /*depth=*/8,
                                   /*ply=*/1, /*castling=*/0xF, /*ep=*/sq("e3"))});

    ps::Shard shard;
    CHECK(ps::read_shard(path.string(), shard));
    CHECK_EQ(shard.samples.size(), size_t{1});
    if (shard.samples.size() != 1) {
        return;
    }
    const ps::Sample& sample = shard.samples[0];
    CHECK_EQ(sample.counts[0], 31);
    CHECK_EQ(sample.counts[1], 31);
    CHECK_EQ(sample.played, E2E4);
    CHECK_EQ(sample.best, G8F6);
    CHECK_EQ(sample.score, -15);
    CHECK_EQ(static_cast<int>(sample.result), 0);

    // Side to move is black: the first half is the black perspective
    // (anchor e8 -> 4 after orienting), the second the white perspective.
    const std::multiset<int32_t> black = valid_half(sample, 0);
    for (const int32_t expected : {
             4 * 704 + 0 * 64 + (sq("e7") ^ 56),   // own pawn e7 -> e2 = 2828
             4 * 704 + 5 * 64 + (sq("e4") ^ 56),   // enemy pawn e4 -> e5 = 3172
             4 * 704 + 10 * 64 + (sq("e1") ^ 56),  // enemy king e1 -> e8 = 3516
         }) {
        CHECK_EQ(black.count(expected), size_t{1});
    }
    // Every black-perspective index is anchored on the oriented black king.
    for (const int32_t feature : black) {
        CHECK_EQ(feature / STRIDE, 4);
    }

    const std::multiset<int32_t> white = valid_half(sample, 1);
    CHECK_EQ(white.count(4 * 704 + 0 * 64 + sq("e4")), size_t{1});  // own pawn e4
    CHECK_EQ(white.count(4 * 704 + 0 * 64 + sq("a2")), size_t{1});  // own pawn a2
    CHECK_EQ(white.count(4 * 704 + 10 * 64 + sq("e8")), size_t{1}); // enemy king
    // The e2 pawn has moved: no own pawn feature on e2 any more.
    CHECK_EQ(white.count(4 * 704 + 0 * 64 + sq("e2")), size_t{0});
}

void multiple_records_keep_order()
{
    TempDir tmp;
    const auto path = tmp.path / "multi.bin";
    write_shard(path, {
        make_record(startpos(), WHITE, 0, E2E4, E2E4, 0),
        make_record(after_e4(), BLACK, 0, E2E4, G8F6, -15),
        make_record(mirror_pos(), BLACK, -1, G8F6, 0, -999),
    });
    ps::Shard shard;
    CHECK(ps::read_shard(path.string(), shard));
    CHECK_EQ(shard.samples.size(), size_t{3});
    if (shard.samples.size() != 3) {
        return;
    }
    CHECK_EQ(static_cast<int>(shard.samples[0].result), 0);
    CHECK_EQ(static_cast<int>(shard.samples[1].result), 0);
    CHECK_EQ(static_cast<int>(shard.samples[2].result), -1);
    CHECK_EQ(shard.samples[1].score, -15);
    CHECK_EQ(shard.samples[2].score, -999);
    CHECK_EQ(shard.samples[1].best, G8F6);
    CHECK_EQ(shard.samples[2].played, G8F6);
}

void empty_payload_is_a_valid_shard()
{
    TempDir tmp;
    const auto path = tmp.path / "empty.bin";
    write_shard(path, {});
    ps::Shard shard;
    CHECK(ps::read_shard(path.string(), shard));
    CHECK_EQ(shard.samples.size(), size_t{0});
}

void header_validation()
{
    TempDir tmp;

    // Bad magic.
    const auto bad_magic = tmp.path / "bad-magic.bin";
    write_shard(bad_magic, {make_record(startpos())}, "XXXX");
    ps::Shard shard;
    CHECK(!ps::read_shard(bad_magic.string(), shard));

    // Unsupported version.
    const auto bad_version = tmp.path / "bad-version.bin";
    write_shard(bad_version, {make_record(startpos())}, "PSR1", 2);
    CHECK(!ps::read_shard(bad_version.string(), shard));

    // Too short for the header.
    const auto short_file = tmp.path / "short.bin";
    {
        std::ofstream out(short_file, std::ios::binary);
        out.write("PS", 2);
    }
    CHECK(!ps::read_shard(short_file.string(), shard));

    // Missing file.
    CHECK(!ps::read_shard((tmp.path / "missing.bin").string(), shard));
}

void truncated_tail_is_ignored()
{
    TempDir tmp;
    const std::vector<RawRecord> records = {make_record(startpos()),
                                            make_record(after_e4(), BLACK)};
    for (const size_t extra : {size_t{10}, size_t{ps::RECORD_SIZE - 1}}) {
        const auto path = tmp.path / ("partial-" + std::to_string(extra) + ".bin");
        write_shard(path, records);
        append_bytes(path, std::string(extra, '\x01'));

        ps::Shard shard;
        CHECK(ps::read_shard(path.string(), shard));
        CHECK_EQ(shard.samples.size(), records.size());
    }
}

// -- HalfKA2 features ------------------------------------------------------

ps::Sample decode_one(const Board& board, int side)
{
    TempDir tmp;
    const auto path = tmp.path / "one.bin";
    write_shard(path, {make_record(board, side)});
    ps::Shard shard;
    CHECK(ps::read_shard(path.string(), shard));
    CHECK_EQ(shard.samples.size(), size_t{1});
    return shard.samples.empty() ? ps::Sample{} : shard.samples[0];
}

void features_match_naive_reference()
{
    const std::vector<std::pair<Board, int>> positions = {
        {startpos(), WHITE}, {after_e4(), BLACK}, {mirror_pos(), WHITE},
        {mirror_pieces(mirror_pos()), BLACK}, {mirror_pos(), BLACK},
    };
    for (const auto& [board, side] : positions) {
        const ps::Sample sample = decode_one(board, side);
        check_features_eq(half(sample, 0), [&] {
            std::vector<int32_t> row = reference_half(board, side);
            row.resize(HALF, 0);
            return row;
        }());
        check_features_eq(half(sample, 1), [&] {
            std::vector<int32_t> row = reference_half(board, 1 - side);
            row.resize(HALF, 0);
            return row;
        }());
        CHECK_EQ(sample.counts[0] + sample.counts[1],
                 static_cast<int16_t>(2 * (reference_half(board, side).size())));
    }
    // The sparse mirror position has six pieces: five features per half.
    const ps::Sample sparse = decode_one(mirror_pos(), WHITE);
    CHECK_EQ(sparse.counts[0], 5);
    CHECK_EQ(sparse.counts[1], 5);
}

void mirror_consistency()
{
    const std::vector<std::pair<Board, int>> positions = {
        {startpos(), WHITE}, {after_e4(), BLACK}, {mirror_pos(), WHITE},
    };
    for (const auto& [board, side] : positions) {
        const ps::Sample original = decode_one(board, side);
        const ps::Sample mirrored = decode_one(mirror_pieces(board), 1 - side);
        for (int i = 0; i < 64; ++i) {
            CHECK_EQ(mirrored.features[i], original.features[i]);
        }
        CHECK_EQ(mirrored.counts[0], original.counts[0]);
        CHECK_EQ(mirrored.counts[1], original.counts[1]);
    }
}

void record_without_a_king_is_rejected()
{
    TempDir tmp;
    Board board{};
    board[sq("a1")] = piece(WHITE, KING);  // no black king
    const auto path = tmp.path / "kingless.bin";
    write_shard(path, {make_record(board, WHITE)});
    ps::Shard shard;
    CHECK(!ps::read_shard(path.string(), shard));
}

// -- targets ---------------------------------------------------------------

void value_target_matches_python()
{
    CHECK_NEAR(ps::value_target(1, 100), 250.0f, 1e-4f);
    // Score is clipped to +-1000.
    CHECK_NEAR(ps::value_target(1, 2000), 700.0f, 1e-4f);
    CHECK_NEAR(ps::value_target(-1, -2000), -700.0f, 1e-4f);
    CHECK_NEAR(ps::value_target(0, 500, 0.0f), 500.0f, 1e-4f);
    CHECK_NEAR(ps::value_target(-1, 500, 1.0f), -400.0f, 1e-4f);
}

void policy_index_maps_from_to()
{
    CHECK_EQ(ps::policy_index(E2E4), sq("e2") * 64 + sq("e4"));
    CHECK_EQ(ps::policy_index(G1F3), sq("g1") * 64 + sq("f3"));
    CHECK_EQ(ps::policy_index(G8F6), sq("g8") * 64 + sq("f6"));
}

// -- ReplayBuffer ----------------------------------------------------------

std::vector<RawRecord> shard_records(const Board& base, int offset, int count,
                                     int side_offset = 0)
{
    std::vector<RawRecord> records;
    for (int i = 0; i < count; ++i) {
        records.push_back(make_record(base, (i + side_offset) % 2,
                                      std::array<int, 3>{-1, 0, 1}[i % 3], E2E4,
                                      i % 2 ? G1F3 : 0, i * 37 - 100, offset + i));
    }
    return records;
}

void replay_buffer_size_and_sampling()
{
    TempDir tmp;
    const auto shards = tmp.path / "shards";
    std::filesystem::create_directories(shards);
    write_shard(shards / "gen000-w1.bin", shard_records(after_e4(), 10, 7, 1));
    write_shard(shards / "gen000-w0.bin", shard_records(startpos(), 0, 10));

    ps::ReplayBuffer buffer;
    buffer.add_dir(shards.string());
    CHECK_EQ(buffer.size(), size_t{17});

    // Every cached sample, keyed by its feature row, for membership checks.
    std::set<std::vector<int32_t>> expected_rows;
    {
        ps::Shard first;
        ps::Shard second;
        CHECK(ps::read_shard((shards / "gen000-w0.bin").string(), first));
        CHECK(ps::read_shard((shards / "gen000-w1.bin").string(), second));
        for (const ps::Shard* shard : {&first, &second}) {
            for (const ps::Sample& sample : shard->samples) {
                expected_rows.insert(std::vector<int32_t>(sample.features,
                                                         sample.features + 64));
            }
        }
    }

    std::mt19937_64 rng(1234);
    std::vector<ps::Sample> batch;
    buffer.sample_batch(64, rng, batch);
    CHECK_EQ(batch.size(), size_t{64});
    for (const ps::Sample& sample : batch) {
        CHECK(expected_rows.count(std::vector<int32_t>(sample.features,
                                                      sample.features + 64)) == 1);
        CHECK_EQ(sample.counts[0] + sample.counts[1], 62);
        CHECK_EQ(sample.counts[0], 31);
    }

    // Same seed, same batch.
    std::mt19937_64 rng_a(7);
    std::mt19937_64 rng_b(7);
    std::vector<ps::Sample> batch_a;
    std::vector<ps::Sample> batch_b;
    buffer.sample_batch(8, rng_a, batch_a);
    buffer.sample_batch(8, rng_b, batch_b);
    CHECK_EQ(batch_a.size(), batch_b.size());
    for (size_t i = 0; i < std::min(batch_a.size(), batch_b.size()); ++i) {
        CHECK(std::memcmp(batch_a[i].features, batch_b[i].features,
                          sizeof batch_a[i].features) == 0);
    }

    // Non-positive batch sizes and an empty buffer produce an empty batch.
    buffer.sample_batch(0, rng, batch);
    CHECK_EQ(batch.size(), size_t{0});
    ps::ReplayBuffer empty;
    empty.sample_batch(4, rng, batch);
    CHECK_EQ(batch.size(), size_t{0});
    CHECK_EQ(empty.size(), size_t{0});
}

void replay_buffer_skips_partial_tail_and_bad_files()
{
    TempDir tmp;
    const auto shards = tmp.path / "shards";
    std::filesystem::create_directories(shards);
    const auto path = shards / "gen000-w0.bin";
    write_shard(path, shard_records(startpos(), 0, 2));
    append_bytes(path, std::string(10, '\x01'));
    // A file that is not a PSR1 shard is skipped, not fatal.
    {
        std::ofstream out(shards / "notes.bin", std::ios::binary);
        out.write("not a shard", 11);
    }
    ps::ReplayBuffer buffer;
    buffer.add_dir(shards.string());
    CHECK_EQ(buffer.size(), size_t{2});
    std::vector<ps::Sample> batch;
    std::mt19937_64 rng(0);
    buffer.sample_batch(4, rng, batch);
    CHECK_EQ(batch.size(), size_t{4});

    // Missing directories are a no-op.
    buffer.add_dir((tmp.path / "missing").string());
    CHECK_EQ(buffer.size(), size_t{2});
}

}  // namespace

RUN_TEST(startpos_record_decodes)
RUN_TEST(after_e4_record_decodes)
RUN_TEST(multiple_records_keep_order)
RUN_TEST(empty_payload_is_a_valid_shard)
RUN_TEST(header_validation)
RUN_TEST(truncated_tail_is_ignored)
RUN_TEST(features_match_naive_reference)
RUN_TEST(mirror_consistency)
RUN_TEST(record_without_a_king_is_rejected)
RUN_TEST(value_target_matches_python)
RUN_TEST(policy_index_maps_from_to)
RUN_TEST(replay_buffer_size_and_sampling)
RUN_TEST(replay_buffer_skips_partial_tail_and_bad_files)
