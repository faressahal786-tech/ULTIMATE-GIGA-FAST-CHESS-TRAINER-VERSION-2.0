// .psw v2 weight files (docs/NNUE_SPEC.md section 4): a 64-byte little-endian
// header followed by the ten sections in fixed order. Byte-compatible with
// export.py's write_psw/read_psw and the engine's weights.rs loader.

#include "ps/psw.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace ps {
namespace {

// -- error reporting -------------------------------------------------------

bool fail(std::string* error, std::string message)
{
    if (error != nullptr) {
        *error = std::move(message);
    }
    return false;
}

// -- little-endian encoding ------------------------------------------------

template <typename T>
void append_le(std::string& out, T value)
{
    using U = std::make_unsigned_t<T>;
    const U bits = static_cast<U>(value);
    for (size_t i = 0; i < sizeof(T); ++i) {
        out.push_back(static_cast<char>((bits >> (8 * i)) & 0xFF));
    }
}

template <typename T>
void append_section(std::string& out, const std::vector<T>& values)
{
    for (const T value : values) {
        append_le(out, value);
    }
}

// Human-readable magic for error messages ("PSW1" or its hex bytes).
std::string magic_text(std::string_view magic)
{
    static const char digits[] = "0123456789abcdef";
    bool printable = true;
    for (const char c : magic) {
        const auto byte = static_cast<unsigned char>(c);
        printable = printable && byte >= 0x20 && byte < 0x7F;
    }
    if (printable) {
        return "'" + std::string(magic) + "'";
    }
    std::string hex = "0x";
    for (const char c : magic) {
        const auto byte = static_cast<unsigned char>(c);
        hex.push_back(digits[byte >> 4]);
        hex.push_back(digits[byte & 0xF]);
    }
    return hex;
}

// -- little-endian decoding ------------------------------------------------

// Reads fields from a whole-file buffer. `ok` turns false on the first short
// read; callers check it once after a group of reads.
struct Reader {
    const std::string& data;
    size_t pos = 0;
    bool ok = true;

    size_t remaining() const { return data.size() - pos; }

    uint8_t u8()
    {
        if (!ok || remaining() < 1) {
            ok = false;
            return 0;
        }
        return static_cast<uint8_t>(data[pos++]);
    }

    uint32_t u32()
    {
        if (!ok || remaining() < 4) {
            ok = false;
            return 0;
        }
        uint32_t value = 0;
        for (int i = 0; i < 4; ++i) {
            value |= uint32_t(static_cast<uint8_t>(data[pos + i])) << (8 * i);
        }
        pos += 4;
        return value;
    }

    int32_t i32() { return static_cast<int32_t>(u32()); }

    float f32() { return std::bit_cast<float>(u32()); }

    template <typename T>
    std::vector<T> vec(size_t count)
    {
        std::vector<T> out;
        if (!ok || count > remaining() / sizeof(T)) {
            ok = false;
            return out;
        }
        out.resize(count);
        for (size_t i = 0; i < count; ++i) {
            using U = std::make_unsigned_t<T>;
            U bits = 0;
            for (size_t b = 0; b < sizeof(T); ++b) {
                bits |= U(static_cast<uint8_t>(data[pos + b])) << (8 * b);
            }
            pos += sizeof(T);
            out[i] = static_cast<T>(bits);
        }
        return out;
    }
};

// -- validation ------------------------------------------------------------

bool check_dim(std::string* error, const char* name, uint32_t got, int expected)
{
    if (got != static_cast<uint32_t>(expected)) {
        return fail(error, "invalid .psw header: " + std::string(name) + " = " +
                               std::to_string(got) + ", expected " +
                               std::to_string(expected));
    }
    return true;
}

bool check_shift(std::string* error, const char* name, uint8_t shift)
{
    if (shift >= 32) {
        return fail(error, std::string(name) + " = " + std::to_string(shift) +
                               " is out of range (must be < 32)");
    }
    return true;
}

bool check_dense_range(std::string* error, const char* name,
                       const std::vector<int8_t>& weights)
{
    for (size_t i = 0; i < weights.size(); ++i) {
        if (std::abs(static_cast<int>(weights[i])) > 127) {
            return fail(error, std::string("invalid .psw file: ") + name + "[" +
                                   std::to_string(i) + "] = " +
                                   std::to_string(static_cast<int>(weights[i])) +
                                   " exceeds the maximum dense weight magnitude 127");
        }
    }
    return true;
}

bool check_section_size(std::string* error, const char* name, size_t got,
                        size_t expected)
{
    if (got != expected) {
        return fail(error, std::string(".psw section '") + name + "' has " +
                               std::to_string(got) + " elements, expected " +
                               std::to_string(expected) + " for the header dimensions");
    }
    return true;
}

bool check_dims_positive(const NetworkWeights& weights, std::string* error)
{
    if (weights.features <= 0 || weights.ft_out <= 0 || weights.value_hidden <= 0 ||
        weights.policy_hidden <= 0 || weights.policy_out <= 0) {
        return fail(error, ".psw dimensions must all be positive");
    }
    return true;
}

}  // namespace

// -- NetworkWeights --------------------------------------------------------

void NetworkWeights::resize_to_dims()
{
    const auto elements = [](std::initializer_list<int> dims) -> size_t {
        size_t total = 1;
        for (const int dim : dims) {
            if (dim <= 0) {
                return 0;
            }
            total *= static_cast<size_t>(dim);
        }
        return total;
    };

    ft_weights.assign(elements({features, ft_out}), 0);
    ft_bias.assign(elements({ft_out}), 0);
    value_w1.assign(elements({2, ft_out, value_hidden}), 0);
    value_b1.assign(elements({value_hidden}), 0);
    value_w2.assign(elements({value_hidden}), 0);
    value_b2 = 0;
    policy_w1.assign(elements({2, ft_out, policy_hidden}), 0);
    policy_b1.assign(elements({policy_hidden}), 0);
    policy_w2.assign(elements({policy_hidden, policy_out}), 0);
    policy_b2.assign(elements({policy_out}), 0);
}

size_t NetworkWeights::file_size() const
{
    return static_cast<size_t>(PSW_HEADER_SIZE) +
           ft_weights.size() * sizeof(int16_t) + ft_bias.size() * sizeof(int16_t) +
           value_w1.size() * sizeof(int8_t) + value_b1.size() * sizeof(int32_t) +
           value_w2.size() * sizeof(int8_t) + sizeof(int32_t) +
           policy_w1.size() * sizeof(int8_t) + policy_b1.size() * sizeof(int32_t) +
           policy_w2.size() * sizeof(int8_t) + policy_b2.size() * sizeof(int32_t);
}

// -- serialization ---------------------------------------------------------

bool write_psw(const NetworkWeights& weights, const std::string& path,
               std::string* error)
{
    if (error != nullptr) {
        error->clear();
    }
    if (!check_dims_positive(weights, error)) {
        return false;
    }
    if (!check_section_size(error, "ft_weights", weights.ft_weights.size(),
                            static_cast<size_t>(weights.features) * weights.ft_out) ||
        !check_section_size(error, "ft_bias", weights.ft_bias.size(),
                            static_cast<size_t>(weights.ft_out)) ||
        !check_section_size(error, "value_w1", weights.value_w1.size(),
                            static_cast<size_t>(2) * weights.ft_out * weights.value_hidden) ||
        !check_section_size(error, "value_b1", weights.value_b1.size(),
                            static_cast<size_t>(weights.value_hidden)) ||
        !check_section_size(error, "value_w2", weights.value_w2.size(),
                            static_cast<size_t>(weights.value_hidden)) ||
        !check_section_size(error, "policy_w1", weights.policy_w1.size(),
                            static_cast<size_t>(2) * weights.ft_out * weights.policy_hidden) ||
        !check_section_size(error, "policy_b1", weights.policy_b1.size(),
                            static_cast<size_t>(weights.policy_hidden)) ||
        !check_section_size(error, "policy_w2", weights.policy_w2.size(),
                            static_cast<size_t>(weights.policy_hidden) * weights.policy_out) ||
        !check_section_size(error, "policy_b2", weights.policy_b2.size(),
                            static_cast<size_t>(weights.policy_out))) {
        return false;
    }
    if (!check_shift(error, "shift1", weights.shift1) ||
        !check_shift(error, "shift2", weights.shift2) ||
        !check_shift(error, "shift3", weights.shift3) ||
        !check_shift(error, "shift4", weights.shift4)) {
        return false;
    }
    if (!std::isfinite(weights.value_scale) || !std::isfinite(weights.policy_scale)) {
        return fail(error, "value_scale and policy_scale must be finite");
    }
    if (!check_dense_range(error, "value_w1", weights.value_w1) ||
        !check_dense_range(error, "value_w2", weights.value_w2) ||
        !check_dense_range(error, "policy_w1", weights.policy_w1) ||
        !check_dense_range(error, "policy_w2", weights.policy_w2)) {
        return false;
    }

    std::string out;
    out.reserve(weights.file_size());

    // 64-byte header, little-endian.
    out += PSW_MAGIC;
    append_le(out, static_cast<uint32_t>(PSW_VERSION));
    append_le(out, static_cast<uint32_t>(weights.features));
    append_le(out, static_cast<uint32_t>(weights.ft_out));
    append_le(out, static_cast<uint32_t>(weights.value_hidden));
    append_le(out, static_cast<uint32_t>(weights.policy_hidden));
    append_le(out, static_cast<uint32_t>(weights.policy_out));
    append_le(out, weights.shift1);
    append_le(out, weights.shift2);
    append_le(out, weights.shift3);
    append_le(out, weights.shift4);
    append_le(out, std::bit_cast<uint32_t>(weights.value_scale));
    append_le(out, std::bit_cast<uint32_t>(weights.policy_scale));
    out.append(24, '\0');  // reserved

    // Sections, in file order.
    append_section(out, weights.ft_weights);
    append_section(out, weights.ft_bias);
    append_section(out, weights.value_w1);
    append_section(out, weights.value_b1);
    append_section(out, weights.value_w2);
    append_le(out, weights.value_b2);
    append_section(out, weights.policy_w1);
    append_section(out, weights.policy_b1);
    append_section(out, weights.policy_w2);
    append_section(out, weights.policy_b2);

    const std::filesystem::path destination(path);
    if (destination.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(destination.parent_path(), ec);
        if (ec) {
            return fail(error, "cannot create directory '" +
                                   destination.parent_path().string() + "': " + ec.message());
        }
    }
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) {
        return fail(error, "cannot open '" + path + "' for writing");
    }
    file.write(out.data(), static_cast<std::streamsize>(out.size()));
    file.close();
    if (!file) {
        return fail(error, "failed while writing '" + path + "'");
    }
    return true;
}

bool read_psw(NetworkWeights& weights, const std::string& path, std::string* error)
{
    if (error != nullptr) {
        error->clear();
    }
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        return fail(error, "cannot open '" + path + "' for reading");
    }
    const std::streamoff end = file.tellg();
    if (end < 0) {
        return fail(error, "cannot determine the size of '" + path + "'");
    }
    std::string data(static_cast<size_t>(end), '\0');
    file.seekg(0, std::ios::beg);
    if (!data.empty()) {
        file.read(data.data(), static_cast<std::streamsize>(data.size()));
        if (file.gcount() != static_cast<std::streamsize>(data.size())) {
            return fail(error, "truncated read of '" + path + "'");
        }
    }

    Reader reader{data};
    char magic[4] = {};
    for (char& c : magic) {
        c = static_cast<char>(reader.u8());
    }
    if (!reader.ok) {
        return fail(error, "truncated .psw header: '" + path + "' has " +
                               std::to_string(data.size()) + " bytes, need " +
                               std::to_string(PSW_HEADER_SIZE));
    }
    if (std::string_view(magic, sizeof(magic)) != PSW_MAGIC) {
        return fail(error, "bad .psw magic " + magic_text(std::string_view(magic, sizeof(magic))) +
                               ", expected " + magic_text(PSW_MAGIC));
    }

    const uint32_t version = reader.u32();
    const uint32_t features = reader.u32();
    const uint32_t ft_out = reader.u32();
    const uint32_t value_hidden = reader.u32();
    const uint32_t policy_hidden = reader.u32();
    const uint32_t policy_out = reader.u32();
    const uint8_t shift1 = reader.u8();
    const uint8_t shift2 = reader.u8();
    const uint8_t shift3 = reader.u8();
    const uint8_t shift4 = reader.u8();
    const float value_scale = reader.f32();
    const float policy_scale = reader.f32();
    for (int i = 0; i < 24; ++i) {
        reader.u8();  // reserved
    }
    if (!reader.ok) {
        return fail(error, "truncated .psw header: need " + std::to_string(PSW_HEADER_SIZE) +
                               " bytes");
    }

    if (version != PSW_VERSION) {
        return fail(error, "unsupported .psw version " + std::to_string(version) +
                               ", expected " + std::to_string(PSW_VERSION));
    }
    // The trainer and the engine are compiled for one architecture, so a file
    // with different dimensions could never be used - reject it like the Rust
    // loader does.
    if (!check_dim(error, "features", features, FEATURES) ||
        !check_dim(error, "ft_out", ft_out, FT_OUT) ||
        !check_dim(error, "value_hidden", value_hidden, VALUE_HIDDEN) ||
        !check_dim(error, "policy_hidden", policy_hidden, POLICY_HIDDEN) ||
        !check_dim(error, "policy_out", policy_out, POLICY_OUT)) {
        return false;
    }
    if (!check_shift(error, "shift1", shift1) || !check_shift(error, "shift2", shift2) ||
        !check_shift(error, "shift3", shift3) || !check_shift(error, "shift4", shift4)) {
        return false;
    }
    if (!std::isfinite(value_scale) || !std::isfinite(policy_scale)) {
        return fail(error, "value_scale and policy_scale must be finite");
    }

    const size_t expected_size =
        static_cast<size_t>(PSW_HEADER_SIZE) +
        static_cast<size_t>(features) * ft_out * sizeof(int16_t) +
        static_cast<size_t>(ft_out) * sizeof(int16_t) +
        static_cast<size_t>(2) * ft_out * value_hidden * sizeof(int8_t) +
        static_cast<size_t>(value_hidden) * sizeof(int32_t) +
        static_cast<size_t>(value_hidden) * sizeof(int8_t) + sizeof(int32_t) +
        static_cast<size_t>(2) * ft_out * policy_hidden * sizeof(int8_t) +
        static_cast<size_t>(policy_hidden) * sizeof(int32_t) +
        static_cast<size_t>(policy_hidden) * policy_out * sizeof(int8_t) +
        static_cast<size_t>(policy_out) * sizeof(int32_t);
    if (data.size() != expected_size) {
        return fail(error, "file has " + std::to_string(data.size()) + " bytes, expected " +
                               std::to_string(expected_size));
    }

    NetworkWeights parsed;
    parsed.features = static_cast<int>(features);
    parsed.ft_out = static_cast<int>(ft_out);
    parsed.value_hidden = static_cast<int>(value_hidden);
    parsed.policy_hidden = static_cast<int>(policy_hidden);
    parsed.policy_out = static_cast<int>(policy_out);
    parsed.shift1 = shift1;
    parsed.shift2 = shift2;
    parsed.shift3 = shift3;
    parsed.shift4 = shift4;
    parsed.value_scale = value_scale;
    parsed.policy_scale = policy_scale;

    parsed.ft_weights = reader.vec<int16_t>(static_cast<size_t>(features) * ft_out);
    parsed.ft_bias = reader.vec<int16_t>(ft_out);
    parsed.value_w1 = reader.vec<int8_t>(static_cast<size_t>(2) * ft_out * value_hidden);
    parsed.value_b1 = reader.vec<int32_t>(value_hidden);
    parsed.value_w2 = reader.vec<int8_t>(value_hidden);
    parsed.value_b2 = reader.i32();
    parsed.policy_w1 = reader.vec<int8_t>(static_cast<size_t>(2) * ft_out * policy_hidden);
    parsed.policy_b1 = reader.vec<int32_t>(policy_hidden);
    parsed.policy_w2 = reader.vec<int8_t>(static_cast<size_t>(policy_hidden) * policy_out);
    parsed.policy_b2 = reader.vec<int32_t>(policy_out);
    if (!reader.ok || reader.pos != data.size()) {
        return fail(error, "truncated .psw section data");
    }

    // The integer forward pass relies on this bound to stay inside i32.
    if (!check_dense_range(error, "value_w1", parsed.value_w1) ||
        !check_dense_range(error, "value_w2", parsed.value_w2) ||
        !check_dense_range(error, "policy_w1", parsed.policy_w1) ||
        !check_dense_range(error, "policy_w2", parsed.policy_w2)) {
        return false;
    }

    weights = std::move(parsed);
    return true;
}

}  // namespace ps
