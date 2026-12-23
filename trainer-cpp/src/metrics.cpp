// Dashboard file helpers: metrics.jsonl, state.json and control.json under
// runs/<run>/ (schemas in docs/DATA_FORMAT.md section 3). Mirrors
// trainer/pawnstorm_trainer/metrics.py.
//
// There is a single writer per file - the orchestrator owns metrics.jsonl and
// state.json, the dashboard owns control.json - so no file locking is needed.
// JSON documents are written atomically (temp file in the same directory +
// rename), so readers never observe a half-written document.

#include "ps/metrics.hpp"

#include <atomic>
#include <chrono>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <utility>

namespace ps {
namespace {

namespace fs = std::filesystem;

// -- paths -------------------------------------------------------------------
fs::path run_file(const std::string& run_dir, const char* name)
{
    return fs::path(run_dir) / name;
}

// -- time --------------------------------------------------------------------
double now_seconds()
{
    using std::chrono::duration;
    using std::chrono::system_clock;
    return duration<double>(system_clock::now().time_since_epoch()).count();
}

// -- JSON glue ---------------------------------------------------------------
// The JSON helpers live in json.cpp; these two wrappers are the only place
// metrics.cpp touches them.
std::string encode(const JsonObject& object)
{
    return dump_object(object);
}

bool decode(std::string_view text, JsonObject& out)
{
    return parse_object(text, out);
}

// -- files -------------------------------------------------------------------
void ensure_parent(const fs::path& path)
{
    const fs::path parent = path.parent_path();
    if (parent.empty()) {
        return;
    }
    std::error_code ec;
    fs::create_directories(parent, ec);
    if (ec) {
        throw std::runtime_error("cannot create directory " + parent.string() + ": " +
                                 ec.message());
    }
}

JsonObject read_json(const fs::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return {};
    }
    std::string text((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
    // Trim surrounding whitespace so the parser only sees the document.
    std::size_t begin = 0;
    std::size_t end = text.size();
    const auto is_space = [](char c) {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    while (begin < end && is_space(text[begin])) {
        ++begin;
    }
    while (end > begin && is_space(text[end - 1])) {
        --end;
    }
    JsonObject object;
    if (!decode(std::string_view(text).substr(begin, end - begin), object)) {
        return {};
    }
    return object;
}

void write_json_atomic(const fs::path& path, const JsonObject& object)
{
    ensure_parent(path);

    // Unique temp name in the same directory (single writer per file, so a
    // timestamp plus a process-local sequence is enough).
    static std::atomic<unsigned long long> sequence{0};
    const std::string tmp_name =
        "." + path.filename().string() + "." +
        std::to_string(static_cast<unsigned long long>(now_seconds() * 1e6)) + "-" +
        std::to_string(sequence.fetch_add(1)) + ".tmp";
    const fs::path tmp = path.parent_path() / tmp_name;

    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("cannot create " + tmp.string());
        }
        out << encode(object) << '\n';
        out.flush();
        if (!out) {
            std::error_code ignored;
            fs::remove(tmp, ignored);
            throw std::runtime_error("cannot write " + tmp.string());
        }
    }

    // std::filesystem::rename replaces an existing destination file.
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) {
        std::error_code ignored;
        fs::remove(tmp, ignored);
        throw std::runtime_error("cannot replace " + path.string() + ": " +
                                 ec.message());
    }
}

// -- control -----------------------------------------------------------------
bool is_control_action(std::string_view action)
{
    for (std::string_view candidate : CONTROL_ACTIONS) {
        if (candidate == action) {
            return true;
        }
    }
    return false;
}

}  // namespace

// -- metrics.jsonl -----------------------------------------------------------

JsonObject append_metric(const std::string& run_dir, JsonObject metric)
{
    metric.try_emplace("ts", JsonValue(now_seconds()));
    const fs::path path = run_file(run_dir, METRICS_FILE);
    ensure_parent(path);
    // Binary mode: write LF even on Windows, matching the Python trainer.
    std::ofstream out(path, std::ios::binary | std::ios::app);
    if (!out) {
        throw std::runtime_error("cannot append to " + path.string());
    }
    out << encode(metric) << '\n';
    out.flush();
    if (!out) {
        throw std::runtime_error("cannot write " + path.string());
    }
    return metric;
}

std::vector<JsonObject> read_tail(const std::string& run_dir, int limit)
{
    std::vector<JsonObject> result;
    std::ifstream in(run_file(run_dir, METRICS_FILE), std::ios::binary);
    if (!in) {
        return result;
    }

    // Keep only the last `limit` objects (all when limit <= 0).
    const std::size_t capacity = limit > 0 ? static_cast<std::size_t>(limit) : 0;
    std::deque<JsonObject> tail;

    std::string line;
    while (std::getline(in, line)) {
        // Blank, malformed and partially written trailing lines are skipped
        // instead of failing the whole read.
        std::size_t begin = 0;
        std::size_t end = line.size();
        const auto is_space = [](char c) {
            return c == ' ' || c == '\t' || c == '\r' || c == '\n';
        };
        while (begin < end && is_space(line[begin])) {
            ++begin;
        }
        while (end > begin && is_space(line[end - 1])) {
            --end;
        }
        if (begin == end) {
            continue;
        }
        JsonObject object;
        if (!decode(std::string_view(line).substr(begin, end - begin), object)) {
            continue;
        }
        tail.push_back(std::move(object));
        if (capacity != 0 && tail.size() > capacity) {
            tail.pop_front();
        }
    }

    result.assign(std::make_move_iterator(tail.begin()),
                  std::make_move_iterator(tail.end()));
    return result;
}

JsonObject latest_metric(const std::string& run_dir)
{
    std::vector<JsonObject> tail = read_tail(run_dir, 1);
    if (tail.empty()) {
        return {};
    }
    return std::move(tail.back());
}

// -- state.json --------------------------------------------------------------

JsonObject read_state(const std::string& run_dir)
{
    return read_json(run_file(run_dir, STATE_FILE));
}

JsonObject write_state(const std::string& run_dir, JsonObject state)
{
    write_json_atomic(run_file(run_dir, STATE_FILE), state);
    return state;
}

// -- control.json ------------------------------------------------------------

JsonObject read_control(const std::string& run_dir)
{
    return read_json(run_file(run_dir, CONTROL_FILE));
}

JsonObject write_control(const std::string& run_dir, JsonObject control)
{
    write_json_atomic(run_file(run_dir, CONTROL_FILE), control);
    return control;
}

JsonObject make_control(const std::string& action, double requested_at)
{
    if (!is_control_action(action)) {
        throw std::invalid_argument("unknown control action '" + action +
                                    "'; expected pause, resume, save or stop");
    }
    JsonObject control;
    for (std::string_view name : CONTROL_ACTIONS) {
        control.emplace(std::string(name),
                        JsonValue(name == std::string_view(action)));
    }
    control.emplace("requested_at",
                    JsonValue(requested_at < 0.0 ? now_seconds() : requested_at));
    return control;
}

}  // namespace ps
