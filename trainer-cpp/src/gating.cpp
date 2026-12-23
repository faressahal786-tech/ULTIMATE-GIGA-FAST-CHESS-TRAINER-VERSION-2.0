// Generation gating and match-record logging.
//
// The decision rules mirror trainer/pawnstorm_trainer/gating.py exactly and
// the Elo math mirrors pawnstorm_trainer/selfplay.py::elo_from_score and
// pawnstorm_trainer/evaluate.py::estimate_elo_err.

#include "ps/gating.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>

namespace ps {
namespace {

// Formats like Python's f-strings ("%+.1f" / "%.1f" with the same rounding).
std::string format_text(const char* pattern, ...)
{
    char buffer[512];
    va_list args;
    va_start(args, pattern);
    const int written = std::vsnprintf(buffer, sizeof buffer, pattern, args);
    va_end(args);
    if (written <= 0) {
        return {};
    }
    if (static_cast<size_t>(written) < sizeof buffer) {
        return std::string(buffer, static_cast<size_t>(written));
    }
    std::string out(static_cast<size_t>(written), '\0');
    va_start(args, pattern);
    std::vsnprintf(out.data(), out.size() + 1, pattern, args);
    va_end(args);
    return out;
}

// JSON string literal (quotes included).
std::string json_string(const std::string& text)
{
    std::string out;
    out.reserve(text.size() + 2);
    out.push_back('"');
    for (const char ch : text) {
        const unsigned char byte = static_cast<unsigned char>(ch);
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (byte < 0x20) {
                    char escaped[8];
                    std::snprintf(escaped, sizeof escaped, "\\u%04x", byte);
                    out += escaped;
                } else {
                    out.push_back(ch);
                }
        }
    }
    out.push_back('"');
    return out;
}

// Shortest round-trip text for a finite double, in fixed notation for the
// usual range so timestamps and scores stay readable; non-finite -> null.
std::string number_text(double value)
{
    if (!std::isfinite(value)) {
        return "null";
    }
    char buffer[64];
    const double magnitude = std::fabs(value);
    const std::chars_format format = (magnitude >= 1e-4 && magnitude < 1e16)
                                        ? std::chars_format::fixed
                                        : std::chars_format::general;
    const std::to_chars_result result =
        std::to_chars(buffer, buffer + sizeof buffer, value, format);
    if (result.ec != std::errc{}) {
        return "null";
    }
    return std::string(buffer, result.ptr);
}

// One flat JSON object with keys in sorted order (the match record is flat).
std::string dump_flat(const JsonObject& object)
{
    std::string out = "{";
    bool first = true;
    for (const auto& [key, value] : object) {
        if (!first) {
            out.push_back(',');
        }
        first = false;
        out += json_string(key);
        out.push_back(':');
        switch (value.type) {
            case JsonValue::Type::Null: out += "null"; break;
            case JsonValue::Type::Bool: out += value.boolean ? "true" : "false"; break;
            case JsonValue::Type::Number: out += number_text(value.number); break;
            case JsonValue::Type::String: out += json_string(value.string); break;
        }
    }
    out.push_back('}');
    return out;
}

}  // namespace

double elo_from_score(double score)
{
    if (score <= 0.0) {
        return -1000.0;
    }
    if (score >= 1.0) {
        return 1000.0;
    }
    return -400.0 * std::log10(1.0 / score - 1.0);
}

double elo_error(double score, int games)
{
    const int n = std::max(1, games);
    const double s = std::min(std::max(score, 1e-9), 1.0 - 1e-9);
    return (400.0 / std::log(10.0)) * std::sqrt(1.0 / (s * (1.0 - s) * n));
}

GateDecision decide(double elo, double elo_err, int games, int min_games,
                    double threshold)
{
    const double error = std::max(0.0, elo_err);
    const int required = std::max(0, min_games);
    const double lower = elo - error;

    GateDecision decision;
    decision.elo_lower = lower;

    if (games <= 0) {
        decision.reason = "no games played: nothing to judge";
        return decision;
    }

    if (games >= required) {
        if (lower > threshold) {
            decision.accept = true;
            decision.reason = format_text("%d games: lower bound %+.1f Elo > %+.1f",
                                          games, lower, threshold);
        } else {
            decision.reason = format_text("%d games: lower bound %+.1f Elo <= %+.1f",
                                          games, lower, threshold);
        }
        return decision;
    }

    // Fewer games than the minimum: demand strong evidence.
    if (elo > 2.0 * error && elo > threshold) {
        decision.accept = true;
        decision.reason = format_text(
            "only %d games but strong evidence: %+.1f Elo > 2*err (%.1f) and > %+.1f",
            games, elo, 2.0 * error, threshold);
    } else {
        decision.reason = format_text(
            "only %d games (< %d) and weak evidence: %+.1f Elo vs error %.1f",
            games, required, elo, error);
    }
    return decision;
}

JsonObject append_match_result(const std::string& run_dir, JsonObject record)
{
    std::error_code error;
    std::filesystem::create_directories(run_dir, error);
    const std::filesystem::path path =
        std::filesystem::path(run_dir) / MATCHES_FILE;
    std::ofstream out(path, std::ios::app | std::ios::binary);
    if (!out) {
        return {};
    }
    out << dump_flat(record) << '\n';
    out.flush();
    if (!out) {
        return {};
    }
    return record;
}

}  // namespace ps
