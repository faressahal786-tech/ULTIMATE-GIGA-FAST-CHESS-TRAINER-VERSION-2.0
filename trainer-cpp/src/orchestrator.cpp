// Orchestrator: the training loop (self-play -> train -> export -> evaluate ->
// gate), mirroring trainer/pawnstorm_trainer/orchestrator.py. The Rust engine
// plays the games; this process drives it and owns the run files
// (state.json, metrics.jsonl, control.json, models/genNNN.*). CPU only.

#include "ps/orchestrator.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <random>
#include <regex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "ps/data.hpp"
#include "ps/gating.hpp"
#include "ps/http.hpp"
#include "ps/json.hpp"
#include "ps/metrics.hpp"
#include "ps/model.hpp"
#include "ps/optim.hpp"
#include "ps/psw.hpp"
#include "ps/spec.hpp"
#include "ps/train.hpp"
#include "ps/util.hpp"

namespace ps {
namespace {

namespace fs = std::filesystem;

// How often a paused run re-reads control.json (seconds).
constexpr double POLL_INTERVAL_S = 2.0;

// -- control.json helpers -----------------------------------------------------

// control.json with every flag false (Python metrics.make_control reset).
void reset_control(const std::string& run_dir)
{
    JsonObject control;
    for (const std::string_view action : CONTROL_ACTIONS) {
        control[std::string(action)] = JsonValue(false);
    }
    control["requested_at"] = JsonValue(unix_time());
    write_control(run_dir, control);
}

bool any_control_action(const JsonObject& control)
{
    for (const std::string_view action : CONTROL_ACTIONS) {
        if (get_bool(control, std::string(action))) {
            return true;
        }
    }
    return false;
}

void persist_state(const std::string& run_dir, JsonObject& state)
{
    state["updated_at"] = JsonValue(unix_time());
    write_state(run_dir, state);
}

// -- numbers -------------------------------------------------------------------

double round_to(double value, int digits)
{
    const double factor = std::pow(10.0, digits);
    return std::round(value * factor) / factor;
}

int16_t to_i16(long long value)
{
    return static_cast<int16_t>(std::clamp(value, -32768ll, 32767ll));
}

int8_t to_i8(long long value)
{
    return static_cast<int8_t>(std::clamp(value, -127ll, 127ll));
}

int32_t to_i32(long long value)
{
    return static_cast<int32_t>(std::clamp(
        value, static_cast<long long>(INT32_MIN),
        static_cast<long long>(INT32_MAX)));
}

// -- float -> integer export -------------------------------------------------
// psw.hpp only covers the .psw file I/O, so this simplified quantization
// lives here until an export module owns it (docs/NNUE_SPEC.md section 7):
//  * FT weights/bias: float 1.0 maps to 127 (ACT_MAX), clamped to i16;
//  * dense weights: every matrix is scaled so its largest magnitude is 127
//    (the i8 range the engine accepts);
//  * dense biases: scaled by the product of the input and weight scales;
//  * shifts: the power-of-two shift closest to those scale products, and the
//    output scales undo the remaining factor so values stay in centipawns.

float tensor_value(const Tensor& tensor, std::size_t index)
{
    // Reads as zero past the end: safe for a model that has not been fully
    // initialized yet (the module contract allows empty default tensors).
    return index < tensor.data.size() ? tensor.data[index] : 0.f;
}

double peak_abs(const Tensor& tensor)
{
    double peak = 0.0;
    for (const float value : tensor.data) {
        peak = std::max(peak, std::fabs(static_cast<double>(value)));
    }
    return peak;
}

// Scales one dense weight matrix into i8 and returns the applied scale.
float quantize_dense(const Tensor& weight, std::vector<int8_t>& out)
{
    out.assign(weight.data.size(), 0);
    const double peak = peak_abs(weight);
    const double scale = peak > 0.0 ? static_cast<double>(ACT_MAX) / peak : 1.0;
    for (std::size_t i = 0; i < weight.data.size(); ++i) {
        out[i] = to_i8(std::llround(static_cast<double>(weight.data[i]) * scale));
    }
    return static_cast<float>(scale);
}

// i32 bias = round(bias * input_scale * weight_scale).
std::vector<int32_t> quantize_bias(const Tensor& bias, int count, double scale)
{
    std::vector<int32_t> out(static_cast<std::size_t>(count), 0);
    for (int i = 0; i < count; ++i) {
        const std::size_t index = static_cast<std::size_t>(i);
        out[index] = to_i32(
            std::llround(static_cast<double>(tensor_value(bias, index)) * scale));
    }
    return out;
}

// Power-of-two shift that maps `scale` close to 1 (Python export._shift_for).
uint8_t shift_for(double scale)
{
    if (!(scale > 0.0) || !std::isfinite(scale)) {
        return 0;
    }
    return static_cast<uint8_t>(std::clamp(std::lround(std::log2(scale)), 0L, 31L));
}

// The integer network for `model` (scheme documented above).
NetworkWeights quantize_net(const PawnstormNet& model)
{
    NetworkWeights weights;
    weights.resize_to_dims();

    const double ft_scale = static_cast<double>(ACT_MAX);

    // Feature transformer: one shared scale for the weights and the bias.
    for (std::size_t i = 0; i < weights.ft_weights.size(); ++i) {
        weights.ft_weights[i] = to_i16(
            std::llround(static_cast<double>(tensor_value(model.ft.weight, i)) * ft_scale));
    }
    for (std::size_t i = 0; i < weights.ft_bias.size(); ++i) {
        weights.ft_bias[i] = to_i16(
            std::llround(static_cast<double>(tensor_value(model.ft_bias, i)) * ft_scale));
    }

    // Value head.
    const double value_s1 = quantize_dense(model.value_h1.weight, weights.value_w1);
    weights.value_b1 =
        quantize_bias(model.value_h1.bias, weights.value_hidden, ft_scale * value_s1);
    const double value_s2 = quantize_dense(model.value_h2.weight, weights.value_w2);

    weights.shift1 = shift_for(ft_scale * value_s1);
    const double value_alpha =
        ft_scale * value_s1 / std::ldexp(1.0, static_cast<int>(weights.shift1));
    weights.value_b2 = to_i32(std::llround(
        static_cast<double>(tensor_value(model.value_h2.bias, 0)) * value_s2 * value_alpha));
    weights.shift2 = shift_for(value_s2 * value_alpha);
    weights.value_scale = static_cast<float>(
        std::ldexp(1.0, static_cast<int>(weights.shift2)) / (value_s2 * value_alpha));

    // Policy head.
    const double policy_s1 = quantize_dense(model.policy_h1.weight, weights.policy_w1);
    weights.policy_b1 =
        quantize_bias(model.policy_h1.bias, weights.policy_hidden, ft_scale * policy_s1);
    const double policy_s2 = quantize_dense(model.policy_h2.weight, weights.policy_w2);
    weights.shift3 = shift_for(ft_scale * policy_s1);
    const double policy_alpha =
        ft_scale * policy_s1 / std::ldexp(1.0, static_cast<int>(weights.shift3));
    weights.policy_b2 =
        quantize_bias(model.policy_h2.bias, weights.policy_out, policy_s2 * policy_alpha);
    weights.shift4 = shift_for(policy_s2 * policy_alpha);
    weights.policy_scale = static_cast<float>(
        std::ldexp(1.0, static_cast<int>(weights.shift4)) / (policy_s2 * policy_alpha));

    return weights;
}

// -- the loop -----------------------------------------------------------------

// Internal: control.json or request_stop() asked the run to stop.
struct StopRun {
};

class Loop {
public:
    Loop(const RunConfig& config, std::atomic<bool>& stop_requested)
        : cfg_(config),
          files_(RunFiles::from_run_dir(config.run_dir)),
          stop_requested_(stop_requested),
          state_(read_state(config.run_dir))
    {
    }

    ~Loop() { stop_dashboard(); }

    Loop(const Loop&) = delete;
    Loop& operator=(const Loop&) = delete;

    int run();

private:
    // -- setup -----------------------------------------------------------
    void ensure_dirs() const;
    int bootstrap();  // returns the first generation to run, -1 on error

    // -- run files ---------------------------------------------------------
    JsonObject append_metric(JsonObject record);
    void write_state(JsonObject updates = JsonObject{});
    void update_model_json(const std::string& path, const JsonObject& updates);
    void export_model(const PawnstormNet& model, int gen, const JsonObject& extra);

    // -- control -------------------------------------------------------------
    std::string handle_control();

    // -- engine --------------------------------------------------------------
    std::string resolve_path(const std::string& path) const;
    // Runs the engine to completion; false when the run was stopped (the
    // child process tree is killed in that case).
    bool run_engine(const std::vector<std::string>& args,
                    const std::string& log_path, int& exit_code);

    // -- stages ----------------------------------------------------------
    SelfplayResult run_selfplay(int gen, int best_gen);
    std::pair<int, int> aggregate_replay(int gen);
    void train_generation(int gen, int best_gen);
    MatchResult run_match(int gen, int best_gen);
    void run_generation(int gen);

    // -- dashboard ---------------------------------------------------------
    void start_dashboard();
    void stop_dashboard();

    RunConfig cfg_;
    RunFiles files_;
    std::atomic<bool>& stop_requested_;
    JsonObject state_;

    std::unique_ptr<HttpServer> dashboard_;
    std::thread dashboard_thread_;
};

void Loop::ensure_dirs() const
{
    for (const std::string* directory : {&files_.run_dir, &files_.models,
                                        &files_.selfplay, &files_.replay,
                                        &files_.logs, &files_.cache, &files_.train}) {
        make_dirs(*directory);
    }
}

JsonObject Loop::append_metric(JsonObject record)
{
    return ps::append_metric(cfg_.run_dir, std::move(record));
}

void Loop::write_state(JsonObject updates)
{
    for (auto& [key, value] : updates) {
        state_[key] = value;
    }
    persist_state(cfg_.run_dir, state_);
}

std::string Loop::resolve_path(const std::string& path) const
{
    if (path.empty() || cfg_.project_root.empty()) {
        return path;
    }
    std::error_code error;
    if (fs::path(path).is_absolute()) {
        return path;
    }
    return path_join(cfg_.project_root, path);
}

std::string Loop::handle_control()
{
    const int best_gen = static_cast<int>(get_number(state_, "best_gen", 0.0));
    return ps::handle_control(cfg_.run_dir, state_, files_.checkpoint(best_gen),
                              path_join(files_.models, "checkpoint.ckpt"),
                              POLL_INTERVAL_S);
}

// -- bootstrap ---------------------------------------------------------------

int Loop::bootstrap()
{
    ensure_dirs();
    if (!read_state(cfg_.run_dir).empty()) {
        std::fprintf(stderr,
                     "orchestrator: %s already holds a run (state.json); "
                     "choose another run_dir\n",
                     cfg_.run_dir.c_str());
        return -1;
    }

    // Generation 0: seeded network, checkpoint and exported .psw.
    PawnstormNet model(cfg_.seed);
    model.save(files_.checkpoint(0));

    state_ = JsonObject{
        {"status", "running"},
        {"iteration", 0},
        {"gen", 0},
        {"best_gen", 0},
        {"best_elo", 0.0},
        {"started_at", unix_time()},
        {"device", "cpu"},
        {"selfplay_workers", cfg_.selfplay_workers},
        {"hash_mb", cfg_.hash_mb},
        {"games_total", 0},
        {"positions_total", 0},
    };
    reset_control(cfg_.run_dir);
    write_state();
    export_model(model, 0, JsonObject{{"records", 0}});
    std::fprintf(stderr, "initialized %s\n", cfg_.run_dir.c_str());
    return 1;
}

// -- export ------------------------------------------------------------------

void Loop::update_model_json(const std::string& path, const JsonObject& updates)
{
    JsonObject current;
    std::string text;
    if (read_file(path, text)) {
        JsonObject parsed;
        if (parse_object(text, parsed)) {
            current = std::move(parsed);
        }
    }
    for (const auto& [key, value] : updates) {
        current[key] = value;
    }
    write_file_atomic(path, dump_object(current) + "\n");
}

void Loop::export_model(const PawnstormNet& model, int gen, const JsonObject& extra)
{
    const NetworkWeights weights = quantize_net(model);
    const std::string psw_path = files_.psw(gen);
    std::string error;
    if (!write_psw(weights, psw_path, &error)) {
        throw std::runtime_error("cannot write " + psw_path + ": " + error);
    }

    // Flat sidecar (models/genNNN.json): quantization stats plus stage data.
    JsonObject stats{
        {"gen", gen},
        {"created_at", unix_time()},
        {"checkpoint", files_.checkpoint(gen)},
        {"psw", psw_path},
        {"file_size", static_cast<double>(weights.file_size())},
        {"features", weights.features},
        {"ft_out", weights.ft_out},
        {"value_hidden", weights.value_hidden},
        {"policy_hidden", weights.policy_hidden},
        {"policy_out", weights.policy_out},
        {"shift1", static_cast<int>(weights.shift1)},
        {"shift2", static_cast<int>(weights.shift2)},
        {"shift3", static_cast<int>(weights.shift3)},
        {"shift4", static_cast<int>(weights.shift4)},
        {"value_scale", static_cast<double>(weights.value_scale)},
        {"policy_scale", static_cast<double>(weights.policy_scale)},
    };
    for (const auto& [key, value] : extra) {
        stats[key] = value;
    }
    update_model_json(files_.model_json(gen), stats);
}

// -- engine processes ----------------------------------------------------------

bool Loop::run_engine(const std::vector<std::string>& args,
                      const std::string& log_path, int& exit_code)
{
    const std::string exe = resolve_path(cfg_.engine_path);
    Child child;
    // stdout and stderr are appended to the same log file.
    if (!spawn_process(exe, args, "", log_path, log_path, child)) {
        throw std::runtime_error("cannot start engine '" + exe + "'");
    }
    for (;;) {
        const int code = wait_child(child, 500);
        if (code >= 0) {
            exit_code = code;
            close_child(child);
            return true;
        }
        if (stop_requested_.load()) {
            kill_process_tree(child.pid);
            wait_child(child, 10000);
            close_child(child);
            return false;
        }
    }
}

SelfplayResult Loop::run_selfplay(int gen, int best_gen)
{
    const std::string shard_dir = files_.shard_dir(gen);
    make_dirs(shard_dir);

    std::vector<std::string> args{
        "selfplay",
        "--games", std::to_string(std::max(1, cfg_.games_per_gen)),
        "--workers", std::to_string(std::max(1, cfg_.selfplay_workers)),
        "--hash", std::to_string(std::max(1, cfg_.hash_mb)),
        "--max-ply", std::to_string(std::max(1, cfg_.max_plies)),
        "--seed",
        std::to_string(cfg_.seed + static_cast<uint64_t>(gen) * 7919),
        "--out", path_join(shard_dir, "games.bin"),
    };
    if (cfg_.search_depth > 0) {
        args.push_back("--depth");
        args.push_back(std::to_string(cfg_.search_depth));
    } else {
        args.push_back("--nodes");
        args.push_back(std::to_string(std::max(1, cfg_.nodes_per_move)));
    }
    const std::string weights = files_.psw(best_gen);
    if (file_exists(weights)) {
        args.push_back("--weights");
        args.push_back(weights);
    }
    const std::string openings = resolve_path(cfg_.openings);
    if (!openings.empty() && file_exists(openings)) {
        args.push_back("--openings");
        args.push_back(openings);
    }

    const std::string log = path_join(files_.logs, "selfplay-" + gen_name(gen) + ".log");
    int exit_code = -1;
    if (!run_engine(args, log, exit_code)) {
        throw StopRun{};
    }

    std::string output;
    read_file(log, output);
    if (exit_code != 0) {
        throw std::runtime_error("self-play failed (exit " +
                                 std::to_string(exit_code) + "): see " + log);
    }
    SelfplayResult result;
    if (!parse_selfplay_summary(output, result)) {
        throw std::runtime_error("could not parse self-play output: see " + log);
    }
    result.shards = list_files(shard_dir, ".bin");
    return result;
}

MatchResult Loop::run_match(int gen, int best_gen)
{
    const int games = std::max(1, cfg_.eval_games);
    const int depth = std::max(1, cfg_.eval_depth);

    std::vector<std::string> args{
        "arena",
        "--games", std::to_string(games),
        "--depth", std::to_string(depth),
        "--workers", std::to_string(std::max(1, std::min(cfg_.selfplay_workers, games))),
        "--hash", std::to_string(std::max(1, cfg_.hash_mb)),
        "--seed",
        std::to_string(cfg_.seed + static_cast<uint64_t>(gen) * 104729 +
                       static_cast<uint64_t>(best_gen)),
        "--a", files_.psw(gen),
        "--b", files_.psw(best_gen),
    };
    const std::string openings = resolve_path(cfg_.openings);
    if (!openings.empty() && file_exists(openings)) {
        args.push_back("--openings");
        args.push_back(openings);
    }

    const std::string log =
        path_join(files_.logs, "match-" + gen_name(gen) + "-vs-" + gen_name(best_gen) + ".log");
    int exit_code = -1;
    if (!run_engine(args, log, exit_code)) {
        throw StopRun{};
    }

    std::string output;
    read_file(log, output);
    if (exit_code != 0) {
        throw std::runtime_error("match failed (exit " + std::to_string(exit_code) +
                                 "): see " + log);
    }
    MatchResult result;
    if (!parse_arena_output(output, result)) {
        throw std::runtime_error("could not parse arena output: see " + log);
    }

    // matches.jsonl (docs/DATA_FORMAT.md section 5), same fields as Python.
    JsonObject record{
        {"gen_a", gen},
        {"gen_b", best_gen},
        {"games", result.games},
        {"wins", result.a_wins},
        {"losses", result.b_wins},
        {"draws", result.draws},
        {"score", round_to(result.score, 4)},
        {"elo_diff", round_to(result.elo, 1)},
        {"elo_err", round_to(result.elo_err, 1)},
        {"time_control", "depth" + std::to_string(depth)},
    };
    append_match_result(cfg_.run_dir, record);
    return result;
}

// -- replay / training ---------------------------------------------------------

std::pair<int, int> Loop::aggregate_replay(int gen)
{
    int linked = 0;
    int copied = 0;
    for (const std::string& shard : list_files(files_.shard_dir(gen), ".bin")) {
        // The engine names shards per worker ("games-w0.bin") identically every
        // generation, so the generation is prefixed: the replay keeps the whole
        // history instead of colliding with older shards.
        const std::string target =
            path_join(files_.replay, gen_name(gen) + "-" + path_filename(shard));
        if (file_exists(target)) {
            continue;
        }
        std::error_code error;
        fs::create_hard_link(fs::path(shard), fs::path(target), error);
        if (!error) {
            ++linked;
            continue;
        }
        if (!copy_file(shard, target)) {
            throw std::runtime_error("cannot copy shard " + shard + " into " +
                                     files_.replay);
        }
        ++copied;
    }
    return {linked, copied};
}

void Loop::train_generation(int gen, int best_gen)
{
    ReplayBuffer buffer;
    buffer.add_dir(files_.replay);
    if (buffer.size() == 0) {
        throw std::runtime_error("replay buffer is empty: no training records under " +
                                 files_.replay);
    }

    // Warm start from the best checkpoint so far.
    PawnstormNet model = PawnstormNet::load(files_.checkpoint(best_gen));

    TrainConfig train_cfg;
    train_cfg.steps = std::max(1, cfg_.epochs_per_gen) * std::max(1, cfg_.steps);
    train_cfg.batch_size = std::max(1, cfg_.batch_size);
    train_cfg.lr = cfg_.learning_rate;
    train_cfg.weight_decay = cfg_.weight_decay;
    train_cfg.policy_weight = cfg_.policy_weight;
    train_cfg.grad_clip = cfg_.grad_clip;
    train_cfg.out_dir = path_join(files_.train, gen_name(gen));
    train_cfg.seed = cfg_.seed + static_cast<uint64_t>(gen);
    train_cfg.threads = std::max(1, cfg_.threads);

    AdamW optim(train_cfg.lr, train_cfg.weight_decay);
    std::mt19937_64 rng(train_cfg.seed);

    StepMetrics last;
    for (int step = 1; step <= train_cfg.steps; ++step) {
        if (stop_requested_.load()) {
            throw StopRun{};
        }
        last = train_step(model, buffer, optim, train_cfg, rng);
        append_metric(JsonObject{
            {"phase", "train"},
            {"gen", gen},
            {"model", gen_name(gen)},
            {"step", step},
            {"loss", static_cast<double>(last.loss)},
            {"value_loss", static_cast<double>(last.value_loss)},
            {"policy_loss", static_cast<double>(last.policy_loss)},
            {"samples_per_sec", last.samples_per_sec},
        });
    }

    // Checkpoint the trained weights and export the engine .psw.
    model.save(files_.checkpoint(gen));
    export_model(model, gen,
                 JsonObject{
                     {"records", static_cast<double>(buffer.size())},
                     {"train_steps", train_cfg.steps},
                     {"train_loss", static_cast<double>(last.loss)},
                     {"train_value_loss", static_cast<double>(last.value_loss)},
                     {"train_policy_loss", static_cast<double>(last.policy_loss)},
                 });
}

// -- one generation ------------------------------------------------------------

void Loop::run_generation(int gen)
{
    const int best_gen = static_cast<int>(get_number(state_, "best_gen", 0.0));
    write_state({{"status", "running"}, {"iteration", gen}});

    // a. Self-play with the best weights so far.
    const SelfplayResult selfplay_result = run_selfplay(gen, best_gen);
    const double games_total =
        get_number(state_, "games_total", 0.0) + static_cast<double>(selfplay_result.games);
    const double positions_total = get_number(state_, "positions_total", 0.0) +
                                   static_cast<double>(selfplay_result.positions);
    state_["games_total"] = JsonValue(games_total);
    state_["positions_total"] = JsonValue(positions_total);
    append_metric(JsonObject{
        {"phase", "selfplay"},
        {"gen", gen},
        {"model", gen_name(best_gen)},
        {"games", selfplay_result.games},
        {"games_total", games_total},
        {"games_per_sec", selfplay_result.games_per_sec},
        {"positions_total", positions_total},
        {"positions_per_sec", selfplay_result.positions_per_sec},
        {"white_wins", selfplay_result.white_wins},
        {"black_wins", selfplay_result.black_wins},
        {"draws", selfplay_result.draws},
        {"elapsed_s", round_to(selfplay_result.elapsed_s, 2)},
    });
    write_state();
    if (handle_control() == "stop") {
        throw StopRun{};
    }

    // b. Aggregate the new shards into the replay directory.
    const auto [linked, copied] = aggregate_replay(gen);
    append_metric(JsonObject{
        {"phase", "replay"},
        {"gen", gen},
        {"shards", static_cast<int>(selfplay_result.shards.size())},
        {"linked", linked},
        {"copied", copied},
    });

    // c. Train (warm start from the best checkpoint) and export.
    train_generation(gen, best_gen);
    if (handle_control() == "stop") {
        throw StopRun{};
    }

    // d. Evaluate the candidate against the best generation.
    const MatchResult match = run_match(gen, best_gen);
    // The gate minimum is capped by the configured eval size so a deliberately
    // small evaluation still takes the normal branch.
    const int min_games = cfg_.eval_games > 0
                              ? std::min(cfg_.gate_min_games, cfg_.eval_games)
                              : cfg_.gate_min_games;
    const GateDecision decision =
        decide(match.elo, match.elo_err, match.games, min_games, cfg_.gate_threshold);

    // e. Gate and record.
    apply_gate(state_, gen, match.elo, decision.accept);
    const double best_elo = get_number(state_, "best_elo", 0.0);
    const int new_best = static_cast<int>(get_number(state_, "best_gen", 0.0));
    append_metric(JsonObject{
        {"phase", "eval"},
        {"gen", gen},
        {"model", gen_name(gen)},
        {"opponent", best_gen},
        {"elo", match.elo},
        {"elo_err", match.elo_err},
        {"eval_games", match.games},
        {"eval_score", match.score},
        {"best_gen", new_best},
        {"best_elo", best_elo},
        {"gate_accept", decision.accept},
        {"gate_reason", decision.reason},
    });
    update_model_json(files_.model_json(gen),
                      JsonObject{
                          {"elo", match.elo},
                          {"elo_err", match.elo_err},
                          {"gate_accept", decision.accept},
                          {"gate_reason", decision.reason},
                          {"best_gen", new_best},
                          {"best_elo", best_elo},
                      });
    write_state({{"status", "running"}, {"iteration", gen}, {"gen", gen}});
    std::fprintf(stderr,
                 "gen %d: eval %d games score %.3f Elo %+.1f +/- %.1f -> %s (%s)\n", gen,
                 match.games, match.score, match.elo, match.elo_err,
                 decision.accept ? "ACCEPT" : "reject", decision.reason.c_str());
    if (handle_control() == "stop") {
        throw StopRun{};
    }
}

// -- main loop -----------------------------------------------------------------

int Loop::run()
{
    int start_gen = 0;
    try {
        start_gen = bootstrap();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "orchestrator: bootstrap failed: %s\n", error.what());
        return 1;
    }
    if (start_gen < 0) {
        return 1;
    }

    start_dashboard();

    int exit_code = 0;
    try {
        const int last_gen = start_gen + std::max(0, cfg_.generations);
        for (int gen = start_gen; gen < last_gen; ++gen) {
            if (stop_requested_.load()) {
                throw StopRun{};
            }
            if (handle_control() == "stop") {
                throw StopRun{};
            }
            run_generation(gen);
        }
        write_state({{"status", "stopped"}, {"reason", "completed"}});
    } catch (const StopRun&) {
        if (get_string(state_, "status", "") != "stopped") {
            write_state({{"status", "stopped"}, {"reason", "stop requested"}});
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "orchestrator: %s\n", error.what());
        write_state({{"status", "error"}, {"error", error.what()}});
        exit_code = 1;
    }
    stop_dashboard();
    return exit_code;
}

// -- dashboard -----------------------------------------------------------------

void Loop::start_dashboard()
{
    if (!cfg_.dashboard || dashboard_) {
        return;
    }
    const std::string root =
        cfg_.project_root.empty() ? std::string(".") : cfg_.project_root;
    const std::string static_dir = path_join(root, path_join("trainer", "dashboard"));
    auto server = std::make_unique<HttpServer>(
        cfg_.dashboard_host, static_cast<uint16_t>(std::max(1, cfg_.dashboard_port)),
        static_dir, cfg_.run_dir);
    if (!server->start()) {
        std::fprintf(stderr, "dashboard: cannot listen on %s:%d\n",
                     cfg_.dashboard_host.c_str(), cfg_.dashboard_port);
        return;
    }
    dashboard_ = std::move(server);
    dashboard_thread_ = std::thread([this] { dashboard_->serve(); });
    std::fprintf(stderr, "dashboard: http://%s:%d/\n", cfg_.dashboard_host.c_str(),
                 cfg_.dashboard_port);
}

void Loop::stop_dashboard()
{
    if (dashboard_) {
        dashboard_->stop();
    }
    if (dashboard_thread_.joinable()) {
        dashboard_thread_.join();
    }
    dashboard_.reset();
}

}  // namespace

// -- public helpers -------------------------------------------------------------

std::string gen_name(int gen)
{
    char buffer[32];
    std::snprintf(buffer, sizeof buffer, "gen%03d", gen);
    return buffer;
}

RunFiles RunFiles::from_run_dir(const std::string& run_dir)
{
    RunFiles files;
    files.run_dir = run_dir;
    files.models = path_join(run_dir, "models");
    files.selfplay = path_join(run_dir, "selfplay");
    files.replay = path_join(run_dir, "replay");
    files.logs = path_join(run_dir, "logs");
    files.cache = path_join(run_dir, "cache");
    files.train = path_join(run_dir, "train");
    return files;
}

std::string RunFiles::checkpoint(int gen) const
{
    return path_join(models, gen_name(gen) + ".ckpt");
}

std::string RunFiles::psw(int gen) const
{
    return path_join(models, gen_name(gen) + ".psw");
}

std::string RunFiles::model_json(int gen) const
{
    return path_join(models, gen_name(gen) + ".json");
}

std::string RunFiles::shard_dir(int gen) const
{
    return path_join(selfplay, gen_name(gen));
}

bool parse_selfplay_summary(const std::string& output, SelfplayResult& out)
{
    // Rust: "selfplay: {games} games ({w}W {b}B {d}D), {positions} positions
    //        in {elapsed:.1}s = {games/s:.2} games/s, {pos/s:.0} pos/s"
    static const std::regex pattern(
        R"(selfplay:\s*(\d+)\s*games\s*\((\d+)W\s*(\d+)B\s*(\d+)D\),\s*(\d+)\s*positions\s*in\s*([\d.]+)s\s*=\s*([\d.]+)\s*games/s,\s*(\d+)\s*pos/s)");
    std::smatch match;
    if (!std::regex_search(output, match, pattern)) {
        return false;
    }
    SelfplayResult result;
    result.games = std::stoi(match[1]);
    result.white_wins = std::stoi(match[2]);
    result.black_wins = std::stoi(match[3]);
    result.draws = std::stoi(match[4]);
    result.positions = std::stoi(match[5]);
    result.elapsed_s = std::stod(match[6]);
    result.games_per_sec = std::stod(match[7]);
    result.positions_per_sec = std::stod(match[8]);
    out = std::move(result);
    return true;
}

bool parse_arena_output(const std::string& output, MatchResult& out)
{
    const std::size_t marker = output.find("arena_json");
    if (marker == std::string::npos) {
        return false;
    }
    const std::size_t open = output.find('{', marker);
    const std::size_t close = output.rfind('}');
    if (open == std::string::npos || close == std::string::npos || close < open) {
        return false;
    }
    JsonObject object;
    if (!parse_object(std::string_view(output).substr(open, close - open + 1), object)) {
        return false;
    }
    if (object.find("games") == object.end()) {
        return false;
    }
    MatchResult result;
    result.games = static_cast<int>(get_number(object, "games", 0.0));
    result.a_wins = static_cast<int>(get_number(object, "a_wins", 0.0));
    result.b_wins = static_cast<int>(get_number(object, "b_wins", 0.0));
    result.draws = static_cast<int>(get_number(object, "draws", 0.0));
    result.score = get_number(object, "score", 0.5);
    result.elo = get_number(object, "elo", 0.0);
    result.elo_err = get_number(object, "elo_err", 0.0);
    out = result;
    return true;
}

std::string handle_control(const std::string& run_dir, JsonObject& state,
                           const std::string& save_source,
                           const std::string& save_target, double poll_interval_s)
{
    JsonObject control = read_control(run_dir);
    if (!any_control_action(control)) {
        return "";
    }

    if (get_bool(control, "stop")) {
        reset_control(run_dir);
        state["status"] = JsonValue("stopped");
        state["reason"] = JsonValue("control: stop");
        persist_state(run_dir, state);
        return "stop";
    }

    if (get_bool(control, "save")) {
        if (!save_source.empty() && !save_target.empty() && file_exists(save_source)) {
            if (!copy_file(save_source, save_target)) {
                throw std::runtime_error("cannot save checkpoint to " + save_target);
            }
        }
        append_metric(run_dir,
                      JsonObject{
                          {"phase", "control"},
                          {"action", "save"},
                          {"checkpoint", save_target},
                          {"gen", static_cast<int>(get_number(state, "gen", 0.0))},
                      });
    }

    if (get_bool(control, "pause") && !get_bool(control, "resume")) {
        reset_control(run_dir);
        state["status"] = JsonValue("paused");
        persist_state(run_dir, state);
        // Poll until the dashboard asks to resume or stop. (Unlike the Python
        // loop, our own cleared control file does not end the pause: only an
        // explicit resume does.)
        const int poll_ms =
            static_cast<int>(std::lround(std::max(0.001, poll_interval_s) * 1000.0));
        for (;;) {
            sleep_ms(poll_ms);
            control = read_control(run_dir);
            if (get_bool(control, "stop")) {
                reset_control(run_dir);
                state["status"] = JsonValue("stopped");
                state["reason"] = JsonValue("control: stop");
                persist_state(run_dir, state);
                return "stop";
            }
            if (get_bool(control, "resume")) {
                break;
            }
        }
        reset_control(run_dir);
        state["status"] = JsonValue("running");
        persist_state(run_dir, state);
        return "";
    }

    reset_control(run_dir);
    return "";
}

void apply_gate(JsonObject& state, int gen, double elo, bool accepted)
{
    if (!accepted) {
        return;
    }
    state["best_gen"] = JsonValue(gen);
    state["best_elo"] = JsonValue(get_number(state, "best_elo", 0.0) + elo);
}

// -- Orchestrator ----------------------------------------------------------------

Orchestrator::Orchestrator(RunConfig config) : config_(std::move(config)) {}

int Orchestrator::run()
{
    Loop loop(config_, stop_requested_);
    return loop.run();
}

void Orchestrator::request_stop()
{
    stop_requested_.store(true);
}

const RunConfig& Orchestrator::config() const
{
    return config_;
}

}  // namespace ps
