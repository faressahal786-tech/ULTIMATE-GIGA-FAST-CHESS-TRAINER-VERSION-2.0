// Tests for the orchestrator: control.json handling, state/metrics files,
// gating promotion, generation path naming and the engine output parsers.
// No real training run is started: the bootstrap tests only build the
// generation-0 export, and the control tests drive handle_control directly.

#include "ps/check.hpp"
#include "ps/gating.hpp"
#include "ps/json.hpp"
#include "ps/metrics.hpp"
#include "ps/orchestrator.hpp"
#include "ps/psw.hpp"
#include "ps/util.hpp"

#include <chrono>
#include <filesystem>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;

// -- temp dirs -----------------------------------------------------------------

std::string temp_run_dir(const char* label)
{
    const fs::path dir =
        fs::temp_directory_path() /
        ("ps-orchestrator-test-" + std::string(label) + "-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ignored;
    fs::remove_all(dir, ignored);
    ps::make_dirs(dir.string());
    return dir.string();
}

void remove_dir(const std::string& dir)
{
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

// -- naming --------------------------------------------------------------------

void gen_name_is_canonical()
{
    CHECK_EQ(ps::gen_name(0), std::string("gen000"));
    CHECK_EQ(ps::gen_name(7), std::string("gen007"));
    CHECK_EQ(ps::gen_name(123), std::string("gen123"));
    CHECK_EQ(ps::gen_name(1234), std::string("gen1234"));
}

void run_files_layout()
{
    const ps::RunFiles files = ps::RunFiles::from_run_dir("runs/demo");
    CHECK_EQ(files.run_dir, std::string("runs/demo"));
    CHECK_EQ(files.models, ps::path_join("runs/demo", "models"));
    CHECK_EQ(files.selfplay, ps::path_join("runs/demo", "selfplay"));
    CHECK_EQ(files.replay, ps::path_join("runs/demo", "replay"));
    CHECK_EQ(files.logs, ps::path_join("runs/demo", "logs"));
    CHECK_EQ(files.cache, ps::path_join("runs/demo", "cache"));
    CHECK_EQ(files.train, ps::path_join("runs/demo", "train"));

    // Per-generation file names (docs/DATA_FORMAT.md section 4).
    CHECK_EQ(files.checkpoint(3), ps::path_join(files.models, "gen003.ckpt"));
    CHECK_EQ(files.psw(3), ps::path_join(files.models, "gen003.psw"));
    CHECK_EQ(files.model_json(3), ps::path_join(files.models, "gen003.json"));
    CHECK_EQ(files.shard_dir(3), ps::path_join(files.selfplay, "gen003"));
}

// -- engine output parsing -----------------------------------------------------

void selfplay_summary_parses()
{
    // Exactly the Rust engine's summary line (engine/src/selfplay.rs).
    const std::string output =
        "[engine noise]\n"
        "selfplay: 200 games (55W 60B 85D), 12000 positions in 12.5s = 16.00 games/s, 960 pos/s\n";
    ps::SelfplayResult result;
    CHECK(ps::parse_selfplay_summary(output, result));
    CHECK_EQ(result.games, 200);
    CHECK_EQ(result.white_wins, 55);
    CHECK_EQ(result.black_wins, 60);
    CHECK_EQ(result.draws, 85);
    CHECK_EQ(result.positions, 12000);
    CHECK_NEAR(result.elapsed_s, 12.5, 1e-9);
    CHECK_NEAR(result.games_per_sec, 16.0, 1e-9);
    CHECK_NEAR(result.positions_per_sec, 960.0, 1e-9);

    // Failure leaves the output untouched.
    ps::SelfplayResult untouched;
    untouched.games = 7;
    CHECK(!ps::parse_selfplay_summary("no summary here", untouched));
    CHECK_EQ(untouched.games, 7);
}

void arena_output_parses()
{
    // The two lines engine/src/arena.rs prints.
    const std::string output =
        "arena: 100 games (30W 25L 45D) in 3.2s: score 52.5%, Elo +17.4 +/- 24.0 (95%)\n"
        "arena_json {\"games\":100,\"a_wins\":30,\"b_wins\":25,\"draws\":45,"
        "\"score\":0.5250,\"elo\":17.4,\"elo_err\":24.0}\n";
    ps::MatchResult match;
    CHECK(ps::parse_arena_output(output, match));
    CHECK_EQ(match.games, 100);
    CHECK_EQ(match.a_wins, 30);
    CHECK_EQ(match.b_wins, 25);
    CHECK_EQ(match.draws, 45);
    CHECK_NEAR(match.score, 0.525, 1e-9);
    CHECK_NEAR(match.elo, 17.4, 1e-9);
    CHECK_NEAR(match.elo_err, 24.0, 1e-9);

    CHECK(!ps::parse_arena_output("arena: 10 games, no json", match));
    CHECK(!ps::parse_arena_output("arena_json {\"a_wins\":1}", match));
}

// -- control.json ----------------------------------------------------------------

void control_stop() {
    const std::string dir = temp_run_dir("control-stop");
    ps::write_control(dir, ps::make_control("stop"));

    ps::JsonObject state{{"best_gen", ps::JsonValue(0)}};
    CHECK_EQ(ps::handle_control(dir, state, "", ""), std::string("stop"));
    CHECK_EQ(ps::get_string(state, "status", ""), std::string("stopped"));
    CHECK_EQ(ps::get_string(state, "reason", ""), std::string("control: stop"));

    // The request is consumed (all flags false) and the state is persisted.
    const ps::JsonObject control = ps::read_control(dir);
    for (const std::string_view action : ps::CONTROL_ACTIONS) {
        CHECK(!ps::get_bool(control, std::string(action), true));
    }
    const ps::JsonObject persisted = ps::read_state(dir);
    CHECK_EQ(ps::get_string(persisted, "status", ""), std::string("stopped"));
    CHECK(ps::get_number(persisted, "updated_at", 0.0) > 0.0);
    remove_dir(dir);
}

void control_save_copies_checkpoint()
{
    const std::string dir = temp_run_dir("control-save");
    const std::string source = ps::path_join(dir, "gen002.ckpt");
    const std::string target = ps::path_join(dir, "checkpoint.ckpt");
    CHECK(ps::write_file(source, "weights-of-gen-2"));
    ps::write_control(dir, ps::make_control("save"));

    ps::JsonObject state{{"gen", ps::JsonValue(2)}};
    CHECK_EQ(ps::handle_control(dir, state, source, target), std::string(""));

    std::string copied;
    CHECK(ps::read_file(target, copied));
    CHECK_EQ(copied, std::string("weights-of-gen-2"));

    // A "control" metric was appended for the dashboard.
    const std::vector<ps::JsonObject> tail = ps::read_tail(dir);
    CHECK(!tail.empty());
    if (!tail.empty()) {
        CHECK_EQ(ps::get_string(tail.back(), "phase", ""), std::string("control"));
        CHECK_EQ(ps::get_string(tail.back(), "action", ""), std::string("save"));
        CHECK_EQ(ps::get_string(tail.back(), "checkpoint", ""), target);
        CHECK_EQ(static_cast<int>(ps::get_number(tail.back(), "gen", -1.0)), 2);
    }
    remove_dir(dir);
}

void control_pause_waits_for_resume()
{
    const std::string dir = temp_run_dir("control-pause");
    ps::write_control(dir, ps::make_control("pause"));

    ps::JsonObject state;
    std::string action = "unfinished";
    std::thread worker([&] { action = ps::handle_control(dir, state, "", "", 0.02); });

    // The pause is visible in state.json before the resume is requested.
    bool saw_paused = false;
    for (int i = 0; i < 300 && !saw_paused; ++i) {
        saw_paused = ps::get_string(ps::read_state(dir), "status", "") == "paused";
        if (!saw_paused) {
            ps::sleep_ms(10);
        }
    }
    CHECK(saw_paused);

    ps::write_control(dir, ps::make_control("resume"));
    worker.join();

    CHECK_EQ(action, std::string(""));
    CHECK_EQ(ps::get_string(state, "status", ""), std::string("running"));
    CHECK(!ps::get_bool(ps::read_control(dir), "pause", true));
    remove_dir(dir);
}

void control_pause_waits_for_stop()
{
    const std::string dir = temp_run_dir("control-pause-stop");
    ps::write_control(dir, ps::make_control("pause"));

    ps::JsonObject state;
    std::string action = "unfinished";
    std::thread worker([&] { action = ps::handle_control(dir, state, "", "", 0.02); });

    bool saw_paused = false;
    for (int i = 0; i < 300 && !saw_paused; ++i) {
        saw_paused = ps::get_string(ps::read_state(dir), "status", "") == "paused";
        if (!saw_paused) {
            ps::sleep_ms(10);
        }
    }
    CHECK(saw_paused);

    ps::write_control(dir, ps::make_control("stop"));
    worker.join();

    CHECK_EQ(action, std::string("stop"));
    CHECK_EQ(ps::get_string(state, "status", ""), std::string("stopped"));
    CHECK_EQ(ps::get_string(state, "reason", ""), std::string("control: stop"));
    remove_dir(dir);
}

// -- gating bookkeeping ------------------------------------------------------------

void apply_gate_promotes_only_accepted()
{
    ps::JsonObject state{{"best_gen", ps::JsonValue(0)},
                         {"best_elo", ps::JsonValue(0.0)}};

    ps::apply_gate(state, 3, 120.5, false);
    CHECK_EQ(static_cast<int>(ps::get_number(state, "best_gen", -1.0)), 0);
    CHECK_NEAR(ps::get_number(state, "best_elo", -1.0), 0.0, 1e-12);

    ps::apply_gate(state, 3, 120.5, true);
    CHECK_EQ(static_cast<int>(ps::get_number(state, "best_gen", -1.0)), 3);
    CHECK_NEAR(ps::get_number(state, "best_elo", 0.0), 120.5, 1e-9);

    // Cumulative best Elo: the match Elo is relative to the current best.
    ps::apply_gate(state, 4, -40.0, true);
    CHECK_EQ(static_cast<int>(ps::get_number(state, "best_gen", -1.0)), 4);
    CHECK_NEAR(ps::get_number(state, "best_elo", 0.0), 80.5, 1e-9);
}

void gate_decision_from_synthetic_matches()
{
    // 60 games at 60%: Elo +70.4, error 45.8 -> lower bound +24.6 -> accept.
    const double winning_elo = ps::elo_from_score(0.6);
    const double winning_err = ps::elo_error(0.6, 60);
    const ps::GateDecision win = ps::decide(winning_elo, winning_err, 60, 50, 0.0);
    CHECK(win.accept);

    // 60 games at 40%: Elo -70.4 -> lower bound negative -> reject.
    const ps::GateDecision loss =
        ps::decide(ps::elo_from_score(0.4), ps::elo_error(0.4, 60), 60, 50, 0.0);
    CHECK(!loss.accept);

    // Below the minimum game count, only strong evidence is accepted:
    // 30 games at 75% (Elo +190.8, 2*err 146.5) passes, 30 games at 60% does not.
    CHECK(ps::decide(ps::elo_from_score(0.75), ps::elo_error(0.75, 30), 30, 50, 0.0)
              .accept);
    CHECK(!ps::decide(ps::elo_from_score(0.6), ps::elo_error(0.6, 30), 30, 50, 0.0)
               .accept);

    // No games: always rejected.
    CHECK(!ps::decide(0.0, 0.0, 0, 50, 0.0).accept);
}

// -- bootstrap / state files ---------------------------------------------------------

void bootstrap_initializes_generation_zero()
{
    const std::string dir = temp_run_dir("bootstrap");
    ps::RunConfig config;
    config.run_dir = dir;
    config.generations = 0;
    config.seed = 7;

    ps::Orchestrator orchestrator(config);
    CHECK_EQ(orchestrator.run(), 0);

    // state.json.
    const ps::JsonObject state = ps::read_state(dir);
    CHECK_EQ(ps::get_string(state, "status", ""), std::string("stopped"));
    CHECK_EQ(ps::get_string(state, "reason", ""), std::string("completed"));
    CHECK_EQ(static_cast<int>(ps::get_number(state, "gen", -1.0)), 0);
    CHECK_EQ(static_cast<int>(ps::get_number(state, "best_gen", -1.0)), 0);
    CHECK_EQ(ps::get_string(state, "device", ""), std::string("cpu"));
    CHECK(ps::get_number(state, "started_at", 0.0) > 0.0);
    CHECK(ps::get_number(state, "updated_at", 0.0) >=
          ps::get_number(state, "started_at", 0.0));

    // control.json starts cleared.
    const ps::JsonObject control = ps::read_control(dir);
    for (const std::string_view action : ps::CONTROL_ACTIONS) {
        CHECK(!ps::get_bool(control, std::string(action), true));
    }

    // gen000 .psw and its sidecar JSON.
    const ps::RunFiles files = ps::RunFiles::from_run_dir(dir);
    CHECK(ps::file_exists(files.psw(0)));
    CHECK(ps::file_exists(files.model_json(0)));

    ps::NetworkWeights weights;
    std::string error;
    CHECK(ps::read_psw(weights, files.psw(0), &error));
    CHECK_EQ(weights.features, ps::FEATURES);
    CHECK_EQ(weights.ft_out, ps::FT_OUT);
    CHECK_EQ(weights.value_hidden, ps::VALUE_HIDDEN);
    CHECK_EQ(weights.policy_hidden, ps::POLICY_HIDDEN);
    CHECK_EQ(weights.policy_out, ps::POLICY_OUT);
    CHECK_EQ(weights.ft_weights.size(),
             static_cast<std::size_t>(ps::FEATURES) * ps::FT_OUT);

    std::string text;
    CHECK(ps::read_file(files.model_json(0), text));
    ps::JsonObject sidecar;
    CHECK(ps::parse_object(text, sidecar));
    CHECK_EQ(static_cast<int>(ps::get_number(sidecar, "gen", -1.0)), 0);
    CHECK(ps::get_number(sidecar, "file_size", 0.0) > 0.0);

    // A second run on the same directory is refused (no resume flag).
    ps::Orchestrator again(config);
    CHECK_EQ(again.run(), 1);

    remove_dir(dir);
}

void request_stop_ends_the_loop()
{
    const std::string dir = temp_run_dir("stop-request");
    ps::RunConfig config;
    config.run_dir = dir;
    config.generations = 1;

    ps::Orchestrator orchestrator(config);
    orchestrator.request_stop();
    CHECK_EQ(orchestrator.run(), 0);

    const ps::JsonObject state = ps::read_state(dir);
    CHECK_EQ(ps::get_string(state, "status", ""), std::string("stopped"));
    CHECK_EQ(ps::get_string(state, "reason", ""), std::string("stop requested"));
    remove_dir(dir);
}

// Full loop against the real engine; skipped when it has not been built.
// Deliberately tiny: 2 self-play games at depth 2, 4 training steps and a
// 2-game evaluation.
void end_to_end_tiny_run()
{
    std::string project_root;
    {
        std::error_code error;
        project_root = fs::weakly_canonical(
                           fs::path(ps::executable_dir()) / ".." / "..", error)
                           .string();
        if (error || project_root.empty()) {
            return;
        }
    }
    if (!ps::file_exists(
            ps::path_join(project_root, "target\\release\\pawnstorm.exe"))) {
        return;  // engine not built: nothing to drive
    }

    const std::string dir = temp_run_dir("end-to-end");
    ps::RunConfig config;
    config.run_dir = dir;
    config.project_root = project_root;
    config.engine_path = "target/release/pawnstorm.exe";
    config.openings = "openings.txt";
    config.seed = 1;
    config.generations = 1;
    config.games_per_gen = 2;
    config.selfplay_workers = 1;
    config.hash_mb = 8;
    config.search_depth = 2;
    config.max_plies = 40;
    config.steps = 4;
    config.batch_size = 8;
    config.eval_games = 2;
    config.eval_depth = 2;
    config.gate_min_games = 1;

    ps::Orchestrator orchestrator(config);
    CHECK_EQ(orchestrator.run(), 0);

    const ps::JsonObject state = ps::read_state(dir);
    CHECK_EQ(ps::get_string(state, "status", ""), std::string("stopped"));
    CHECK_EQ(static_cast<int>(ps::get_number(state, "gen", -1.0)), 1);
    const int best_gen = static_cast<int>(ps::get_number(state, "best_gen", -1.0));
    CHECK(best_gen == 0 || best_gen == 1);
    CHECK_EQ(static_cast<int>(ps::get_number(state, "games_total", 0.0)), 2);

    const ps::RunFiles files = ps::RunFiles::from_run_dir(dir);
    CHECK(ps::file_exists(files.psw(1)));
    CHECK(ps::file_exists(files.model_json(1)));
    CHECK(ps::file_exists(ps::path_join(dir, ps::MATCHES_FILE)));
    CHECK(!ps::list_files(files.shard_dir(1), ".bin").empty());

    // Every stage logged its metrics.
    bool saw_selfplay = false;
    bool saw_train = false;
    bool saw_eval = false;
    for (const ps::JsonObject& metric : ps::read_tail(dir)) {
        const std::string phase = ps::get_string(metric, "phase", "");
        saw_selfplay = saw_selfplay || phase == "selfplay";
        saw_train = saw_train || phase == "train";
        saw_eval = saw_eval || phase == "eval";
    }
    CHECK(saw_selfplay);
    CHECK(saw_train);
    CHECK(saw_eval);

    remove_dir(dir);
}

}  // namespace

RUN_TEST(gen_name_is_canonical)
RUN_TEST(run_files_layout)
RUN_TEST(selfplay_summary_parses)
RUN_TEST(arena_output_parses)
RUN_TEST(control_stop)
RUN_TEST(control_save_copies_checkpoint)
RUN_TEST(control_pause_waits_for_resume)
RUN_TEST(control_pause_waits_for_stop)
RUN_TEST(apply_gate_promotes_only_accepted)
RUN_TEST(gate_decision_from_synthetic_matches)
RUN_TEST(bootstrap_initializes_generation_zero)
RUN_TEST(request_stop_ends_the_loop)
RUN_TEST(end_to_end_tiny_run)
