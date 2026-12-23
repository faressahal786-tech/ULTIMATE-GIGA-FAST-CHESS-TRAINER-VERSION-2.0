#pragma once

// The training loop: self-play -> train -> export -> evaluate -> gate.
// Mirrors trainer/pawnstorm_trainer/orchestrator.py: the Rust engine plays,
// this process drives it and owns the run files (state.json, metrics.jsonl,
// control.json, models/genNNN.*).

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include "ps/json.hpp"

namespace ps {

// One training run's configuration (the C++ subset of TrainerConfig).
struct RunConfig {
    // -- directories / binaries -----------------------------------------
    std::string run_dir = "runs/default";
    // Base for relative engine_path / openings; empty = current directory.
    std::string project_root;
    std::string engine_path = "target/release/pawnstorm.exe";
    std::string openings;  // empty: no opening book

    // -- reproducibility ------------------------------------------------
    uint64_t seed = 0;

    // -- loop ------------------------------------------------------------
    int generations = 1;
    int steps = 100;         // training steps per generation
    int epochs_per_gen = 1;  // passes over the replay buffer per generation

    // -- training --------------------------------------------------------
    int batch_size = 256;
    float learning_rate = 1e-3f;
    float weight_decay = 0.f;
    float policy_weight = 1.f;
    float grad_clip = 1.f;
    int threads = 1;

    // -- self-play ---------------------------------------------------------
    int games_per_gen = 200;
    int selfplay_workers = 10;
    int hash_mb = 32;
    int search_depth = 8;
    int nodes_per_move = 0;
    int max_plies = 300;

    // -- evaluation / gating ------------------------------------------------
    int eval_games = 100;
    int eval_depth = 8;
    int gate_min_games = 50;
    double gate_threshold = 0.0;

    // -- dashboard ----------------------------------------------------------
    bool dashboard = false;
    std::string dashboard_host = "127.0.0.1";
    int dashboard_port = 8000;
};

// One self-play invocation, parsed from the engine summary line.
struct SelfplayResult {
    int games = 0;
    int positions = 0;
    int white_wins = 0;
    int black_wins = 0;
    int draws = 0;
    double elapsed_s = 0.0;
    double games_per_sec = 0.0;
    double positions_per_sec = 0.0;
    std::vector<std::string> shards;
};

// One arena match, parsed from the engine's `arena_json {...}` line.
struct MatchResult {
    int games = 0;
    int a_wins = 0;
    int b_wins = 0;
    int draws = 0;
    double score = 0.5;
    double elo = 0.0;
    double elo_err = 0.0;
};

// Canonical generation name, e.g. gen007.
std::string gen_name(int gen);

// -- run layout ----------------------------------------------------------------
// Every directory and file name of one run (mirrors Python's RunPaths).
struct RunFiles {
    std::string run_dir;
    std::string models;
    std::string selfplay;
    std::string replay;
    std::string logs;
    std::string cache;
    std::string train;

    static RunFiles from_run_dir(const std::string& run_dir);

    std::string checkpoint(int gen) const;  // models/genNNN.ckpt
    std::string psw(int gen) const;         // models/genNNN.psw
    std::string model_json(int gen) const;  // models/genNNN.json
    std::string shard_dir(int gen) const;   // selfplay/genNNN
};

// -- engine output parsing ------------------------------------------------------
// Parses the engine's self-play summary line
// ("selfplay: N games (xW yB zD), P positions in T s = ...") into `out`.
bool parse_selfplay_summary(const std::string& output, SelfplayResult& out);
// Parses the engine's `arena_json {...}` line into `out`.
bool parse_arena_output(const std::string& output, MatchResult& out);

// -- control.json ----------------------------------------------------------------
// Consumes one control request, like Orchestrator.handle_control in Python:
//  * stop  -> clears control.json, state status "stopped", returns "stop";
//  * save  -> copies save_source to save_target (when both exist) and appends
//            a "control" metric;
//  * pause -> clears control.json, state status "paused", then polls every
//            poll_interval_s until an explicit resume (or stop), and sets
//            status back to "running".
// `state` is updated and persisted to <run_dir>/state.json. Returns "stop"
// when the run must end, otherwise "".
std::string handle_control(const std::string& run_dir, JsonObject& state,
                           const std::string& save_source,
                           const std::string& save_target,
                           double poll_interval_s = 2.0);

// -- gating bookkeeping ----------------------------------------------------------
// Promotes `gen` on an accepted gate decision: best_gen = gen and
// best_elo += elo (a match Elo is relative to the current best).
void apply_gate(JsonObject& state, int gen, double elo, bool accepted);

class Orchestrator {
public:
    explicit Orchestrator(RunConfig config);

    // Runs the configured generations; returns the process exit code.
    int run();

    // Asks a running loop to stop at the next stage boundary (thread-safe).
    void request_stop();

    const RunConfig& config() const;

private:
    RunConfig config_;
    std::atomic<bool> stop_requested_{false};
};

}  // namespace ps
