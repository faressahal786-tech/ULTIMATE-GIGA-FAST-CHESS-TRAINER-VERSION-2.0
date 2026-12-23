#pragma once

// Command-line parsing for ps-trainer (src/main.cpp).
//
// Every subcommand declares its options as OptionSpec entries; parse_args()
// turns argv into a map, and one parse_<command>() validates types and
// required options into a typed struct. Everything here is pure (no I/O), so
// tests/test_cli.cpp exercises it directly; src/main.cpp only dispatches the
// parsed structures. apply_*_config() map a flat JSON document onto the
// config structs - the file read itself stays in main.cpp.

#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

#include "ps/json.hpp"
#include "ps/orchestrator.hpp"
#include "ps/train.hpp"

namespace ps::cli {

// -- generic option parsing ----------------------------------------------------

// One accepted option: "--name" (with a value) or "--name" (a flag).
struct OptionSpec {
    std::string name;  // includes the leading dashes, e.g. "--run-dir"
    bool takes_value = true;
};

// Result of parsing one subcommand's argv.
struct ParsedArgs {
    std::map<std::string, std::string> values;  // option -> text ("true" for flags)
    bool help = false;                         // -h/--help seen
};

// Parses `args` (argv without the subcommand name) against `specs`.
// Accepted forms: --name value, --name=value and --name for flags.
// "-h"/"--help" sets out.help and stops parsing successfully.
// Returns false and fills `error` on an unknown option, a missing value, a
// value given to a flag, or a bare (positional) argument.
inline bool parse_args(const std::vector<std::string>& args,
                       const std::vector<OptionSpec>& specs, ParsedArgs& out,
                       std::string& error)
{
    out = ParsedArgs{};
    for (std::size_t i = 0; i < args.size(); ++i) {
        std::string token = args[i];
        if (token == "-h" || token == "--help") {
            out.help = true;
            return true;
        }
        if (token.size() < 2 || token[0] != '-') {
            error = "unexpected argument '" + token + "'";
            return false;
        }
        std::string value;
        bool inline_value = false;
        const std::size_t equals = token.find('=');
        if (equals != std::string::npos) {
            value = token.substr(equals + 1);
            inline_value = true;
            token = token.substr(0, equals);
        }

        const OptionSpec* spec = nullptr;
        for (const OptionSpec& candidate : specs) {
            if (candidate.name == token) {
                spec = &candidate;
                break;
            }
        }
        if (spec == nullptr) {
            error = "unknown option '" + token + "'";
            return false;
        }
        if (spec->takes_value) {
            if (!inline_value) {
                if (i + 1 >= args.size()) {
                    error = "option '" + token + "' needs a value";
                    return false;
                }
                value = args[++i];
            }
        } else {
            if (inline_value) {
                error = "option '" + token + "' does not take a value";
                return false;
            }
            value = "true";
        }
        out.values[token] = value;
    }
    return true;
}

// -- typed conversion ----------------------------------------------------------

inline std::optional<long long> to_llong(const std::string& text)
{
    if (text.empty()) {
        return std::nullopt;
    }
    long long value = 0;
    const char* const begin = text.data();
    const char* const end = begin + text.size();
    const std::from_chars_result result = std::from_chars(begin, end, value);
    if (result.ec != std::errc{} || result.ptr != end) {
        return std::nullopt;
    }
    return value;
}

inline std::optional<int> to_int(const std::string& text)
{
    const std::optional<long long> value = to_llong(text);
    if (!value || *value < std::numeric_limits<int>::min() ||
        *value > std::numeric_limits<int>::max()) {
        return std::nullopt;
    }
    return static_cast<int>(*value);
}

inline std::optional<double> to_double(const std::string& text)
{
    if (text.empty()) {
        return std::nullopt;
    }
    double value = 0.0;
    const char* const begin = text.data();
    const char* const end = begin + text.size();
    const std::from_chars_result result = std::from_chars(begin, end, value);
    if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(value)) {
        return std::nullopt;
    }
    return value;
}

// -- accessors -----------------------------------------------------------------

inline bool has(const ParsedArgs& args, const std::string& name)
{
    return args.values.find(name) != args.values.end();
}

inline std::string get(const ParsedArgs& args, const std::string& name,
                       const std::string& fallback = "")
{
    const auto it = args.values.find(name);
    return it == args.values.end() ? fallback : it->second;
}

// Requires `name` to be present; appends a usage hint to `error` otherwise.
inline bool require(const ParsedArgs& args, const std::string& name,
                    const std::string& usage, std::string& error)
{
    if (has(args, name)) {
        return true;
    }
    error = "missing required option '" + name + "' (usage: " + usage + ")";
    return false;
}

namespace detail {

inline bool read_int(const ParsedArgs& args, const char* name, int& target,
                     std::string& error)
{
    if (!has(args, name)) {
        return true;
    }
    const std::string& text = args.values.at(name);
    const std::optional<int> value = to_int(text);
    if (!value) {
        error = std::string("invalid integer for '") + name + "': '" + text + "'";
        return false;
    }
    target = *value;
    return true;
}

inline bool read_llong(const ParsedArgs& args, const char* name, long long& target,
                       std::string& error)
{
    if (!has(args, name)) {
        return true;
    }
    const std::string& text = args.values.at(name);
    const std::optional<long long> value = to_llong(text);
    if (!value) {
        error = std::string("invalid integer for '") + name + "': '" + text + "'";
        return false;
    }
    target = *value;
    return true;
}

inline bool read_double(const ParsedArgs& args, const char* name, double& target,
                        std::string& error)
{
    if (!has(args, name)) {
        return true;
    }
    const std::string& text = args.values.at(name);
    const std::optional<double> value = to_double(text);
    if (!value) {
        error = std::string("invalid number for '") + name + "': '" + text + "'";
        return false;
    }
    target = *value;
    return true;
}

}  // namespace detail

// -- device selection ----------------------------------------------------------
// The C++ trainer is built without CUDA, so the CPU is the only device: 'cpu'
// and 'auto' both run on the CPU ('auto' means "pick the best available
// device", and there is no GPU backend), while 'cuda'/'gpu' are rejected:
// a CUDA build would require the CUDA toolkit.

enum class Device { cpu, cuda };

struct DeviceChoice {
    Device device = Device::cpu;
    bool auto_selected = false;  // --device auto
};

inline bool parse_device(const std::string& text, DeviceChoice& out,
                         std::string& error)
{
    out = DeviceChoice{};
    if (text == "cpu") {
        return true;
    }
    if (text == "auto") {
        out.auto_selected = true;
        return true;
    }
    if (text == "cuda" || text == "gpu") {
        out.device = Device::cuda;
        error = "--device " + text +
                ": the C++ trainer is CPU-only (built without CUDA); a CUDA "
                "build would require the CUDA toolkit";
        return false;
    }
    error = "invalid --device '" + text + "' (expected auto, cpu, cuda or gpu)";
    return false;
}

// -- init ----------------------------------------------------------------------

struct InitArgs {
    std::string run_dir;
    std::string config;
    bool help = false;
};

inline bool parse_init(const std::vector<std::string>& args, InitArgs& out,
                       std::string& error)
{
    out = InitArgs{};
    ParsedArgs parsed;
    if (!parse_args(args, {{"--run-dir", true}, {"--config", true}}, parsed, error)) {
        return false;
    }
    out.help = parsed.help;
    if (out.help) {
        return true;
    }
    if (!require(parsed, "--run-dir", "init --run-dir DIR [--config FILE]", error)) {
        return false;
    }
    out.run_dir = get(parsed, "--run-dir");
    out.config = get(parsed, "--config");
    return true;
}

// -- loop ----------------------------------------------------------------------

struct LoopArgs {
    std::string run_dir;
    int generations = 1;
    std::string config;
    bool dashboard = false;
    std::optional<int> port;   // unset: keep the config / default port
    std::optional<int> games;  // --games: self-play games per generation
    std::optional<int> steps;  // --steps: training steps per generation
    DeviceChoice device;      // --device; cuda/gpu are rejected
    bool help = false;
};

inline bool parse_loop(const std::vector<std::string>& args, LoopArgs& out,
                       std::string& error)
{
    out = LoopArgs{};
    ParsedArgs parsed;
    if (!parse_args(args,
                    {{"--run-dir", true},
                     {"--generations", true},
                     {"--config", true},
                     {"--dashboard", false},
                     {"--port", true},
                     {"--games", true},
                     {"--steps", true},
                     {"--device", true}},
                    parsed, error)) {
        return false;
    }
    out.help = parsed.help;
    if (out.help) {
        return true;
    }
    const std::string usage =
        "loop --run-dir DIR --generations N [--config FILE] [--dashboard] "
        "[--port P] [--games N] [--steps N] [--device auto|cpu|cuda|gpu]";
    if (!require(parsed, "--run-dir", usage, error) ||
        !require(parsed, "--generations", usage, error)) {
        return false;
    }
    out.run_dir = get(parsed, "--run-dir");
    out.config = get(parsed, "--config");
    out.dashboard = has(parsed, "--dashboard");
    if (!detail::read_int(parsed, "--generations", out.generations, error)) {
        return false;
    }
    if (out.generations < 0) {
        error = "--generations must not be negative";
        return false;
    }
    int port = 0;
    if (!detail::read_int(parsed, "--port", port, error)) {
        return false;
    }
    if (has(parsed, "--port")) {
        if (port <= 0 || port > 65535) {
            error = "invalid --port (expected 1..65535)";
            return false;
        }
        out.port = port;
    }
    int games = 0;
    if (!detail::read_int(parsed, "--games", games, error)) {
        return false;
    }
    if (has(parsed, "--games")) {
        if (games < 0) {
            error = "--games must not be negative";
            return false;
        }
        out.games = games;
    }
    int steps = 0;
    if (!detail::read_int(parsed, "--steps", steps, error)) {
        return false;
    }
    if (has(parsed, "--steps")) {
        if (steps < 0) {
            error = "--steps must not be negative";
            return false;
        }
        out.steps = steps;
    }
    if (!parse_device(get(parsed, "--device", "cpu"), out.device, error)) {
        return false;
    }
    return true;
}

// -- train ---------------------------------------------------------------------

struct TrainArgs {
    std::string data;
    std::string out_dir;
    int steps = 0;
    std::optional<int> batch;
    std::optional<double> lr;
    DeviceChoice device;  // --device; cuda/gpu are rejected
    std::optional<unsigned long long> seed;
    std::string config;
    bool help = false;
};

inline bool parse_train(const std::vector<std::string>& args, TrainArgs& out,
                        std::string& error)
{
    out = TrainArgs{};
    ParsedArgs parsed;
    if (!parse_args(args,
                    {{"--data", true},
                     {"--out-dir", true},
                     {"--steps", true},
                     {"--batch", true},
                     {"--lr", true},
                     {"--device", true},
                     {"--seed", true},
                     {"--config", true}},
                    parsed, error)) {
        return false;
    }
    out.help = parsed.help;
    if (out.help) {
        return true;
    }
    const std::string usage =
        "train --data DIR --out-dir DIR --steps N [--batch N] [--lr X] "
        "[--device auto|cpu|cuda|gpu]";
    if (!require(parsed, "--data", usage, error) ||
        !require(parsed, "--out-dir", usage, error) ||
        !require(parsed, "--steps", usage, error)) {
        return false;
    }
    out.data = get(parsed, "--data");
    out.out_dir = get(parsed, "--out-dir");
    out.config = get(parsed, "--config");
    if (!parse_device(get(parsed, "--device", "cpu"), out.device, error)) {
        return false;
    }
    if (!detail::read_int(parsed, "--steps", out.steps, error)) {
        return false;
    }
    if (out.steps < 0) {
        error = "--steps must not be negative";
        return false;
    }
    int batch = 0;
    if (!detail::read_int(parsed, "--batch", batch, error)) {
        return false;
    }
    if (has(parsed, "--batch")) {
        if (batch <= 0) {
            error = "--batch must be positive";
            return false;
        }
        out.batch = batch;
    }
    double lr = 0.0;
    if (!detail::read_double(parsed, "--lr", lr, error)) {
        return false;
    }
    if (has(parsed, "--lr")) {
        if (!(lr > 0.0)) {
            error = "--lr must be positive";
            return false;
        }
        out.lr = lr;
    }
    long long seed = 0;
    if (!detail::read_llong(parsed, "--seed", seed, error)) {
        return false;
    }
    if (has(parsed, "--seed")) {
        if (seed < 0) {
            error = "--seed must not be negative";
            return false;
        }
        out.seed = static_cast<unsigned long long>(seed);
    }
    return true;
}

// -- selfplay ------------------------------------------------------------------

struct SelfplayArgs {
    std::string out;
    int games = 100;
    int depth = 8;
    int workers = 1;
    int hash_mb = 32;
    int max_plies = 300;
    std::string weights;
    std::string openings;
    std::string engine = "target/release/pawnstorm.exe";
    unsigned long long seed = 0;
    bool help = false;
};

inline bool parse_selfplay(const std::vector<std::string>& args, SelfplayArgs& out,
                           std::string& error)
{
    out = SelfplayArgs{};
    ParsedArgs parsed;
    if (!parse_args(args,
                    {{"--out", true},
                     {"--games", true},
                     {"--depth", true},
                     {"--workers", true},
                     {"--hash", true},
                     {"--max-ply", true},
                     {"--weights", true},
                     {"--openings", true},
                     {"--engine", true},
                     {"--seed", true}},
                    parsed, error)) {
        return false;
    }
    out.help = parsed.help;
    if (out.help) {
        return true;
    }
    const std::string usage =
        "selfplay --out FILE --games N --depth D [--workers W] [--hash MB] "
        "[--weights F] [--openings F]";
    if (!require(parsed, "--out", usage, error) ||
        !require(parsed, "--games", usage, error) ||
        !require(parsed, "--depth", usage, error)) {
        return false;
    }
    out.out = get(parsed, "--out");
    out.weights = get(parsed, "--weights");
    out.openings = get(parsed, "--openings");
    out.engine = get(parsed, "--engine", "target/release/pawnstorm.exe");
    if (!detail::read_int(parsed, "--games", out.games, error) ||
        !detail::read_int(parsed, "--depth", out.depth, error) ||
        !detail::read_int(parsed, "--workers", out.workers, error) ||
        !detail::read_int(parsed, "--hash", out.hash_mb, error) ||
        !detail::read_int(parsed, "--max-ply", out.max_plies, error)) {
        return false;
    }
    long long seed = 0;
    if (!detail::read_llong(parsed, "--seed", seed, error)) {
        return false;
    }
    if (seed < 0) {
        error = "--seed must not be negative";
        return false;
    }
    out.seed = static_cast<unsigned long long>(seed);

    if (out.games < 0) {
        error = "--games must not be negative";
        return false;
    }
    if (out.depth < 1) {
        error = "--depth must be positive";
        return false;
    }
    if (out.workers < 1) {
        error = "--workers must be positive";
        return false;
    }
    if (out.hash_mb < 1) {
        error = "--hash must be positive";
        return false;
    }
    if (out.max_plies < 2) {
        error = "--max-ply must be at least 2";
        return false;
    }
    return true;
}

// -- eval ----------------------------------------------------------------------

struct EvalArgs {
    std::string a;
    std::string b;
    int games = 0;
    int depth = 8;
    int workers = 1;
    int hash_mb = 32;
    std::string openings;
    std::string engine = "target/release/pawnstorm.exe";
    unsigned long long seed = 0;
    bool help = false;
};

inline bool parse_eval(const std::vector<std::string>& args, EvalArgs& out,
                       std::string& error)
{
    out = EvalArgs{};
    ParsedArgs parsed;
    if (!parse_args(args,
                    {{"--a", true},
                     {"--b", true},
                     {"--games", true},
                     {"--depth", true},
                     {"--workers", true},
                     {"--hash", true},
                     {"--openings", true},
                     {"--engine", true},
                     {"--seed", true}},
                    parsed, error)) {
        return false;
    }
    out.help = parsed.help;
    if (out.help) {
        return true;
    }
    const std::string usage =
        "eval --a FILE.psw --b FILE.psw --games N [--depth D] [--openings F]";
    if (!require(parsed, "--a", usage, error) ||
        !require(parsed, "--b", usage, error) ||
        !require(parsed, "--games", usage, error)) {
        return false;
    }
    out.a = get(parsed, "--a");
    out.b = get(parsed, "--b");
    out.openings = get(parsed, "--openings");
    out.engine = get(parsed, "--engine", "target/release/pawnstorm.exe");
    if (!detail::read_int(parsed, "--games", out.games, error) ||
        !detail::read_int(parsed, "--depth", out.depth, error) ||
        !detail::read_int(parsed, "--workers", out.workers, error) ||
        !detail::read_int(parsed, "--hash", out.hash_mb, error)) {
        return false;
    }
    long long seed = 0;
    if (!detail::read_llong(parsed, "--seed", seed, error)) {
        return false;
    }
    if (seed < 0) {
        error = "--seed must not be negative";
        return false;
    }
    out.seed = static_cast<unsigned long long>(seed);

    if (out.games < 0) {
        error = "--games must not be negative";
        return false;
    }
    if (out.depth < 1) {
        error = "--depth must be positive";
        return false;
    }
    if (out.workers < 1) {
        error = "--workers must be positive";
        return false;
    }
    if (out.hash_mb < 1) {
        error = "--hash must be positive";
        return false;
    }
    return true;
}

// -- gate ----------------------------------------------------------------------

struct GateArgs {
    double elo = 0.0;
    double err = 0.0;
    int games = 0;
    int min_games = 50;
    double threshold = 0.0;
    bool help = false;
};

inline bool parse_gate(const std::vector<std::string>& args, GateArgs& out,
                       std::string& error)
{
    out = GateArgs{};
    ParsedArgs parsed;
    if (!parse_args(args,
                    {{"--elo", true},
                     {"--err", true},
                     {"--games", true},
                     {"--min-games", true},
                     {"--threshold", true}},
                    parsed, error)) {
        return false;
    }
    out.help = parsed.help;
    if (out.help) {
        return true;
    }
    const std::string usage =
        "gate --elo E --err R --games G [--threshold T] [--min-games N]";
    if (!require(parsed, "--elo", usage, error) ||
        !require(parsed, "--err", usage, error) ||
        !require(parsed, "--games", usage, error)) {
        return false;
    }
    if (!detail::read_double(parsed, "--elo", out.elo, error) ||
        !detail::read_double(parsed, "--err", out.err, error) ||
        !detail::read_double(parsed, "--threshold", out.threshold, error) ||
        !detail::read_int(parsed, "--games", out.games, error) ||
        !detail::read_int(parsed, "--min-games", out.min_games, error)) {
        return false;
    }
    if (out.err < 0.0) {
        error = "--err must not be negative";
        return false;
    }
    if (out.games < 0) {
        error = "--games must not be negative";
        return false;
    }
    if (out.min_games < 0) {
        error = "--min-games must not be negative";
        return false;
    }
    return true;
}

// -- dashboard -----------------------------------------------------------------

struct DashboardArgs {
    std::string run_dir;
    std::string host = "127.0.0.1";
    int port = 8000;
    bool help = false;
};

inline bool parse_dashboard(const std::vector<std::string>& args,
                            DashboardArgs& out, std::string& error)
{
    out = DashboardArgs{};
    ParsedArgs parsed;
    if (!parse_args(args,
                    {{"--run-dir", true}, {"--port", true}, {"--host", true}},
                    parsed, error)) {
        return false;
    }
    out.help = parsed.help;
    if (out.help) {
        return true;
    }
    if (!require(parsed, "--run-dir", "dashboard --run-dir DIR [--port P] [--host H]",
                 error)) {
        return false;
    }
    out.run_dir = get(parsed, "--run-dir");
    out.host = get(parsed, "--host", "127.0.0.1");
    if (!detail::read_int(parsed, "--port", out.port, error)) {
        return false;
    }
    if (out.port <= 0 || out.port > 65535) {
        error = "invalid --port (expected 1..65535)";
        return false;
    }
    return true;
}

// -- psw -----------------------------------------------------------------------

struct PswArgs {
    std::string file;
    bool help = false;
};

inline bool parse_psw(const std::vector<std::string>& args, PswArgs& out,
                      std::string& error)
{
    out = PswArgs{};
    ParsedArgs parsed;
    if (!parse_args(args, {{"--info", true}}, parsed, error)) {
        return false;
    }
    out.help = parsed.help;
    if (out.help) {
        return true;
    }
    if (!require(parsed, "--info", "psw --info FILE", error)) {
        return false;
    }
    out.file = get(parsed, "--info");
    return true;
}

// -- config files --------------------------------------------------------------
// Flat JSON documents: known keys override the struct, unknown keys (device,
// data_dir, ...) are ignored.

inline void apply_run_config(const JsonObject& object, RunConfig& config)
{
    for (const auto& [key, value] : object) {
        if (key == "run_dir" && value.is_string()) {
            config.run_dir = value.string;
        } else if (key == "project_root" && value.is_string()) {
            config.project_root = value.string;
        } else if (key == "engine_path" && value.is_string()) {
            config.engine_path = value.string;
        } else if (key == "openings" && value.is_string()) {
            config.openings = value.string;
        } else if (key == "seed" && value.is_number()) {
            config.seed = static_cast<uint64_t>(value.number);
        } else if (key == "generations" && value.is_number()) {
            config.generations = static_cast<int>(value.number);
        } else if (key == "steps" && value.is_number()) {
            config.steps = static_cast<int>(value.number);
        } else if (key == "epochs_per_gen" && value.is_number()) {
            config.epochs_per_gen = static_cast<int>(value.number);
        } else if (key == "batch_size" && value.is_number()) {
            config.batch_size = static_cast<int>(value.number);
        } else if ((key == "learning_rate" || key == "lr") && value.is_number()) {
            config.learning_rate = static_cast<float>(value.number);
        } else if (key == "weight_decay" && value.is_number()) {
            config.weight_decay = static_cast<float>(value.number);
        } else if (key == "policy_weight" && value.is_number()) {
            config.policy_weight = static_cast<float>(value.number);
        } else if (key == "grad_clip" && value.is_number()) {
            config.grad_clip = static_cast<float>(value.number);
        } else if (key == "threads" && value.is_number()) {
            config.threads = static_cast<int>(value.number);
        } else if (key == "games_per_gen" && value.is_number()) {
            config.games_per_gen = static_cast<int>(value.number);
        } else if (key == "selfplay_workers" && value.is_number()) {
            config.selfplay_workers = static_cast<int>(value.number);
        } else if (key == "hash_mb" && value.is_number()) {
            config.hash_mb = static_cast<int>(value.number);
        } else if (key == "search_depth" && value.is_number()) {
            config.search_depth = static_cast<int>(value.number);
        } else if (key == "nodes_per_move" && value.is_number()) {
            config.nodes_per_move = static_cast<int>(value.number);
        } else if (key == "max_plies" && value.is_number()) {
            config.max_plies = static_cast<int>(value.number);
        } else if (key == "eval_games" && value.is_number()) {
            config.eval_games = static_cast<int>(value.number);
        } else if (key == "eval_depth" && value.is_number()) {
            config.eval_depth = static_cast<int>(value.number);
        } else if (key == "gate_min_games" && value.is_number()) {
            config.gate_min_games = static_cast<int>(value.number);
        } else if (key == "gate_threshold" && value.is_number()) {
            config.gate_threshold = value.number;
        } else if (key == "dashboard" && value.is_bool()) {
            config.dashboard = value.boolean;
        } else if (key == "dashboard_host" && value.is_string()) {
            config.dashboard_host = value.string;
        } else if (key == "dashboard_port" && value.is_number()) {
            config.dashboard_port = static_cast<int>(value.number);
        }
    }
}

inline void apply_train_config(const JsonObject& object, TrainConfig& config)
{
    for (const auto& [key, value] : object) {
        if (key == "steps" && value.is_number()) {
            config.steps = static_cast<int>(value.number);
        } else if (key == "batch_size" && value.is_number()) {
            config.batch_size = static_cast<int>(value.number);
        } else if ((key == "lr" || key == "learning_rate") && value.is_number()) {
            config.lr = static_cast<float>(value.number);
        } else if (key == "weight_decay" && value.is_number()) {
            config.weight_decay = static_cast<float>(value.number);
        } else if (key == "policy_weight" && value.is_number()) {
            config.policy_weight = static_cast<float>(value.number);
        } else if (key == "grad_clip" && value.is_number()) {
            config.grad_clip = static_cast<float>(value.number);
        } else if (key == "out_dir" && value.is_string()) {
            config.out_dir = value.string;
        } else if (key == "seed" && value.is_number()) {
            config.seed = static_cast<uint64_t>(value.number);
        } else if (key == "threads" && value.is_number()) {
            config.threads = static_cast<int>(value.number);
        }
    }
}

}  // namespace ps::cli
