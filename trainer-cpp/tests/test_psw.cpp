// Tests for the .psw v2 serializer (docs/NNUE_SPEC.md section 4): roundtrip,
// exact spec file size, rejection of corrupted/truncated files and a
// byte-identical re-write of the real data/random.psw fixture.

#include "ps/check.hpp"
#include "ps/psw.hpp"
#include "ps/spec.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

// -- helpers ---------------------------------------------------------------

// Deterministic synthetic weights: every element is a pure function of its
// index, so a wrong offset or section order in the serializer shows up as a
// mismatch. Same idea as the Rust loader's test_support.
uint64_t hash64(uint64_t z)
{
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

int64_t synth(size_t i, uint64_t salt, int64_t span, int64_t offset)
{
    return static_cast<int64_t>(hash64(i ^ salt) % static_cast<uint64_t>(span)) + offset;
}

ps::NetworkWeights make_weights()
{
    ps::NetworkWeights w;
    w.resize_to_dims();
    for (size_t i = 0; i < w.ft_weights.size(); ++i) {
        w.ft_weights[i] = static_cast<int16_t>(synth(i, 0x1111, 201, -100));
    }
    for (size_t i = 0; i < w.ft_bias.size(); ++i) {
        w.ft_bias[i] = static_cast<int16_t>(synth(i, 0x2222, 101, -50));
    }
    for (size_t i = 0; i < w.value_w1.size(); ++i) {
        w.value_w1[i] = static_cast<int8_t>(synth(i, 0x3333, 255, -127));
    }
    for (size_t i = 0; i < w.value_b1.size(); ++i) {
        w.value_b1[i] = static_cast<int32_t>(synth(i, 0x4444, 2001, -1000));
    }
    for (size_t i = 0; i < w.value_w2.size(); ++i) {
        w.value_w2[i] = static_cast<int8_t>(synth(i, 0x5555, 255, -127));
    }
    w.value_b2 = 1234;
    for (size_t i = 0; i < w.policy_w1.size(); ++i) {
        w.policy_w1[i] = static_cast<int8_t>(synth(i, 0x6666, 255, -127));
    }
    for (size_t i = 0; i < w.policy_b1.size(); ++i) {
        w.policy_b1[i] = static_cast<int32_t>(synth(i, 0x7777, 2001, -1000));
    }
    for (size_t i = 0; i < w.policy_w2.size(); ++i) {
        w.policy_w2[i] = static_cast<int8_t>(synth(i, 0x8888, 255, -127));
    }
    for (size_t i = 0; i < w.policy_b2.size(); ++i) {
        w.policy_b2[i] = static_cast<int32_t>(synth(i, 0x9999, 2001, -1000));
    }
    w.shift1 = 8;
    w.shift2 = 9;
    w.shift3 = 10;
    w.shift4 = 11;
    w.value_scale = 0.5f;
    w.policy_scale = 0.25f;
    return w;
}

// Unique directory per test, removed on scope exit.
struct TempDir {
    fs::path path;

    TempDir()
    {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("pawnstorm-psw-test-" + std::to_string(stamp));
        fs::create_directories(path);
    }
    ~TempDir()
    {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    fs::path file(const std::string& name) const { return path / name; }
};

std::string read_bytes(const fs::path& path)
{
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in),
                       std::istreambuf_iterator<char>());
}

void write_bytes(const fs::path& path, const std::string& data)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
}

// Writes the synthetic weights to `path` and returns the file bytes.
std::string write_valid(const fs::path& path)
{
    std::string error;
    CHECK(ps::write_psw(make_weights(), path.string(), &error));
    CHECK(error.empty());
    return read_bytes(path);
}

bool mentions(const std::string& message, const char* needle)
{
    return message.find(needle) != std::string::npos;
}

template <typename T>
void check_section(const std::vector<T>& actual, const std::vector<T>& expected,
                   const char* name)
{
    CHECK_EQ(actual.size(), expected.size());
    if (actual.size() != expected.size()) {
        return;
    }
    size_t mismatch = actual.size();
    for (size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != expected[i]) {
            mismatch = i;
            break;
        }
    }
    CHECK(mismatch == actual.size());
    if (mismatch != actual.size()) {
        std::cerr << "  " << name << ": first mismatch at index " << mismatch << "\n";
    }
}

void check_weights_equal(const ps::NetworkWeights& actual, const ps::NetworkWeights& expected)
{
    CHECK_EQ(actual.features, expected.features);
    CHECK_EQ(actual.ft_out, expected.ft_out);
    CHECK_EQ(actual.value_hidden, expected.value_hidden);
    CHECK_EQ(actual.policy_hidden, expected.policy_hidden);
    CHECK_EQ(actual.policy_out, expected.policy_out);
    CHECK_EQ(actual.shift1, expected.shift1);
    CHECK_EQ(actual.shift2, expected.shift2);
    CHECK_EQ(actual.shift3, expected.shift3);
    CHECK_EQ(actual.shift4, expected.shift4);
    CHECK_EQ(actual.value_scale, expected.value_scale);
    CHECK_EQ(actual.policy_scale, expected.policy_scale);
    check_section(actual.ft_weights, expected.ft_weights, "ft_weights");
    check_section(actual.ft_bias, expected.ft_bias, "ft_bias");
    check_section(actual.value_w1, expected.value_w1, "value_w1");
    check_section(actual.value_b1, expected.value_b1, "value_b1");
    check_section(actual.value_w2, expected.value_w2, "value_w2");
    CHECK_EQ(actual.value_b2, expected.value_b2);
    check_section(actual.policy_w1, expected.policy_w1, "policy_w1");
    check_section(actual.policy_b1, expected.policy_b1, "policy_b1");
    check_section(actual.policy_w2, expected.policy_w2, "policy_w2");
    check_section(actual.policy_b2, expected.policy_b2, "policy_b2");
}

// -- tests -----------------------------------------------------------------

void psw_roundtrip()
{
    TempDir dir;
    const ps::NetworkWeights original = make_weights();
    const fs::path path = dir.file("roundtrip.psw");

    std::string error;
    CHECK(ps::write_psw(original, path.string(), &error));
    CHECK(error.empty());

    ps::NetworkWeights loaded;
    CHECK(ps::read_psw(loaded, path.string(), &error));
    CHECK(error.empty());
    check_weights_equal(loaded, original);

    // The re-written file is byte-identical as well.
    const fs::path again = dir.file("roundtrip-again.psw");
    CHECK(ps::write_psw(loaded, again.string(), &error));
    CHECK(read_bytes(path) == read_bytes(again));
}

void psw_file_size_matches_spec()
{
    ps::NetworkWeights w;
    w.resize_to_dims();
    CHECK_EQ(w.ft_weights.size(), static_cast<size_t>(ps::FEATURES) * ps::FT_OUT);
    CHECK_EQ(w.ft_bias.size(), static_cast<size_t>(ps::FT_OUT));
    CHECK_EQ(w.value_w1.size(), static_cast<size_t>(2) * ps::FT_OUT * ps::VALUE_HIDDEN);
    CHECK_EQ(w.value_b1.size(), static_cast<size_t>(ps::VALUE_HIDDEN));
    CHECK_EQ(w.value_w2.size(), static_cast<size_t>(ps::VALUE_HIDDEN));
    CHECK_EQ(w.policy_w1.size(), static_cast<size_t>(2) * ps::FT_OUT * ps::POLICY_HIDDEN);
    CHECK_EQ(w.policy_b1.size(), static_cast<size_t>(ps::POLICY_HIDDEN));
    CHECK_EQ(w.policy_w2.size(), static_cast<size_t>(ps::POLICY_HIDDEN) * ps::POLICY_OUT);
    CHECK_EQ(w.policy_b2.size(), static_cast<size_t>(ps::POLICY_OUT));
    CHECK_EQ(w.file_size(), static_cast<size_t>(23'397'348));

    TempDir dir;
    const fs::path path = dir.file("size.psw");
    CHECK(ps::write_psw(w, path.string()));
    CHECK_EQ(fs::file_size(path), static_cast<uintmax_t>(23'397'348));
}

void psw_rejects_bad_magic()
{
    TempDir dir;
    const fs::path path = dir.file("bad-magic.psw");
    std::string bytes = write_valid(path);
    bytes[0] = 'X';
    write_bytes(path, bytes);

    ps::NetworkWeights loaded;
    loaded.shift1 = 77;  // sentinel: a failed read must not touch the output
    std::string error;
    CHECK(!ps::read_psw(loaded, path.string(), &error));
    CHECK(mentions(error, "magic"));
    CHECK_EQ(loaded.shift1, 77);
}

void psw_rejects_bad_version()
{
    TempDir dir;
    const fs::path path = dir.file("bad-version.psw");
    std::string bytes = write_valid(path);
    bytes[4] = 1;  // version = 1 (i16 dense weights)
    bytes[5] = 0;
    bytes[6] = 0;
    bytes[7] = 0;
    write_bytes(path, bytes);

    ps::NetworkWeights loaded;
    std::string error;
    CHECK(!ps::read_psw(loaded, path.string(), &error));
    CHECK(mentions(error, "version"));
}

void psw_rejects_bad_dimensions()
{
    TempDir dir;
    const fs::path path = dir.file("bad-dims.psw");
    std::string bytes = write_valid(path);
    bytes[12] = 0x80;  // ft_out low byte: 256 -> 384
    write_bytes(path, bytes);

    ps::NetworkWeights loaded;
    std::string error;
    CHECK(!ps::read_psw(loaded, path.string(), &error));
    CHECK(mentions(error, "ft_out"));
}

void psw_rejects_bad_shift()
{
    TempDir dir;
    const fs::path path = dir.file("bad-shift.psw");
    std::string bytes = write_valid(path);
    bytes[28] = 40;  // shift1 must be < 32
    write_bytes(path, bytes);

    ps::NetworkWeights loaded;
    std::string error;
    CHECK(!ps::read_psw(loaded, path.string(), &error));
    CHECK(mentions(error, "shift1"));
}

void psw_rejects_truncated_file()
{
    TempDir dir;

    {  // one payload byte missing
        const fs::path path = dir.file("truncated.psw");
        std::string bytes = write_valid(path);
        bytes.pop_back();
        write_bytes(path, bytes);

        ps::NetworkWeights loaded;
        std::string error;
        CHECK(!ps::read_psw(loaded, path.string(), &error));
        CHECK(mentions(error, "bytes"));
    }

    {  // header only
        const fs::path path = dir.file("header-only.psw");
        std::string bytes = write_valid(path);
        bytes.resize(ps::PSW_HEADER_SIZE);
        write_bytes(path, bytes);

        ps::NetworkWeights loaded;
        std::string error;
        CHECK(!ps::read_psw(loaded, path.string(), &error));
        CHECK(mentions(error, "bytes"));
    }
}

void psw_rejects_trailing_bytes()
{
    TempDir dir;
    const fs::path path = dir.file("trailing.psw");
    std::string bytes = write_valid(path);
    bytes.push_back('\0');
    write_bytes(path, bytes);

    ps::NetworkWeights loaded;
    std::string error;
    CHECK(!ps::read_psw(loaded, path.string(), &error));
    CHECK(mentions(error, "bytes"));
}

void psw_rejects_oversized_dense_weight()
{
    TempDir dir;
    const fs::path path = dir.file("dense-128.psw");
    std::string bytes = write_valid(path);
    // First value_w1 element: header + ft weights + ft bias.
    const size_t offset = ps::PSW_HEADER_SIZE +
                          static_cast<size_t>(ps::FEATURES) * ps::FT_OUT * sizeof(int16_t) +
                          static_cast<size_t>(ps::FT_OUT) * sizeof(int16_t);
    bytes[offset] = static_cast<char>(0x80);  // -128 as i8, outside -127..127
    write_bytes(path, bytes);

    ps::NetworkWeights loaded;
    std::string error;
    CHECK(!ps::read_psw(loaded, path.string(), &error));
    CHECK(mentions(error, "value_w1"));
}

void psw_rejects_missing_file()
{
    TempDir dir;
    ps::NetworkWeights loaded;
    std::string error;
    CHECK(!ps::read_psw(loaded, dir.file("does-not-exist.psw").string(), &error));
    CHECK(mentions(error, "open"));
}

void psw_write_rejects_malformed_weights()
{
    TempDir dir;
    const std::string path = dir.file("unused.psw").string();
    std::string error;

    ps::NetworkWeights w = make_weights();
    w.ft_bias.pop_back();
    CHECK(!ps::write_psw(w, path, &error));
    CHECK(mentions(error, "ft_bias"));

    w = make_weights();
    w.value_w1[0] = -128;
    CHECK(!ps::write_psw(w, path, &error));
    CHECK(mentions(error, "value_w1"));

    w = make_weights();
    w.shift1 = 32;
    CHECK(!ps::write_psw(w, path, &error));
    CHECK(mentions(error, "shift1"));
}

// Looks for data/random.psw from the source location (absolute __FILE__) and
// every ancestor of the working directory.
fs::path find_random_psw()
{
    std::vector<fs::path> roots;
    const fs::path source = fs::path(__FILE__);
    if (source.is_absolute()) {
        roots.push_back(source.parent_path().parent_path().parent_path());
    }
    std::error_code ec;
    for (fs::path dir = fs::current_path(ec); !dir.empty(); dir = dir.parent_path()) {
        roots.push_back(dir);
        if (dir == dir.parent_path()) {
            break;
        }
    }
    for (const fs::path& root : roots) {
        const fs::path candidate = root / "data" / "random.psw";
        if (fs::exists(candidate, ec)) {
            return candidate;
        }
    }
    return {};
}

void psw_reads_random_fixture()
{
    const fs::path fixture = find_random_psw();
    if (fixture.empty()) {
        std::cout << "  data/random.psw not found - skipping the fixture test\n";
        return;
    }

    ps::NetworkWeights w;
    std::string error;
    CHECK(ps::read_psw(w, fixture.string(), &error));
    CHECK(error.empty());

    CHECK_EQ(w.features, ps::FEATURES);
    CHECK_EQ(w.ft_out, ps::FT_OUT);
    CHECK_EQ(w.value_hidden, ps::VALUE_HIDDEN);
    CHECK_EQ(w.policy_hidden, ps::POLICY_HIDDEN);
    CHECK_EQ(w.policy_out, ps::POLICY_OUT);
    CHECK(w.shift1 < 32);
    CHECK(w.shift2 < 32);
    CHECK(w.shift3 < 32);
    CHECK(w.shift4 < 32);
    CHECK(std::isfinite(w.value_scale));
    CHECK(std::isfinite(w.policy_scale));
    CHECK_EQ(w.ft_weights.size(), static_cast<size_t>(ps::FEATURES) * ps::FT_OUT);
    CHECK_EQ(w.ft_bias.size(), static_cast<size_t>(ps::FT_OUT));
    CHECK_EQ(w.value_w1.size(), static_cast<size_t>(2) * ps::FT_OUT * ps::VALUE_HIDDEN);
    CHECK_EQ(w.value_b1.size(), static_cast<size_t>(ps::VALUE_HIDDEN));
    CHECK_EQ(w.value_w2.size(), static_cast<size_t>(ps::VALUE_HIDDEN));
    CHECK_EQ(w.policy_w1.size(), static_cast<size_t>(2) * ps::FT_OUT * ps::POLICY_HIDDEN);
    CHECK_EQ(w.policy_b1.size(), static_cast<size_t>(ps::POLICY_HIDDEN));
    CHECK_EQ(w.policy_w2.size(), static_cast<size_t>(ps::POLICY_HIDDEN) * ps::POLICY_OUT);
    CHECK_EQ(w.policy_b2.size(), static_cast<size_t>(ps::POLICY_OUT));

    CHECK_EQ(fs::file_size(fixture), static_cast<uintmax_t>(23'397'348));
    CHECK_EQ(w.file_size(), static_cast<size_t>(23'397'348));

    // Re-writing the parsed weights must reproduce the fixture byte for byte.
    TempDir dir;
    const fs::path rewritten = dir.file("random-rewritten.psw");
    CHECK(ps::write_psw(w, rewritten.string(), &error));
    CHECK(error.empty());
    const std::string original_bytes = read_bytes(fixture);
    const std::string rewritten_bytes = read_bytes(rewritten);
    CHECK_EQ(rewritten_bytes.size(), original_bytes.size());
    if (rewritten_bytes.size() == original_bytes.size()) {
        size_t mismatch = original_bytes.size();
        for (size_t i = 0; i < original_bytes.size(); ++i) {
            if (original_bytes[i] != rewritten_bytes[i]) {
                mismatch = i;
                break;
            }
        }
        CHECK(mismatch == original_bytes.size());
        if (mismatch != original_bytes.size()) {
            std::cerr << "  first differing byte at offset " << mismatch << "\n";
        }
    }
}

}  // namespace

RUN_TEST(psw_roundtrip)
RUN_TEST(psw_file_size_matches_spec)
RUN_TEST(psw_rejects_bad_magic)
RUN_TEST(psw_rejects_bad_version)
RUN_TEST(psw_rejects_bad_dimensions)
RUN_TEST(psw_rejects_bad_shift)
RUN_TEST(psw_rejects_truncated_file)
RUN_TEST(psw_rejects_trailing_bytes)
RUN_TEST(psw_rejects_oversized_dense_weight)
RUN_TEST(psw_rejects_missing_file)
RUN_TEST(psw_write_rejects_malformed_weights)
RUN_TEST(psw_reads_random_fixture)
