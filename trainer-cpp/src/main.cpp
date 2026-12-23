// ps-trainer: command-line front end for the Pawnstorm C++ trainer.
//
// Subcommands:
//   init       bootstrap a run directory (generation-0 checkpoint + .psw)
//   loop       self-play -> train -> export -> evaluate -> gate
//   train      train the network on PSR1 shards from a replay directory
//   selfplay   generate data with the Rust engine
//   eval       arena match between two .psw networks
//   gate       Elo gate decision as JSON
//   dashboard  serve the web dashboard
//   psw        inspect a .psw weight file
//
// Argument parsing lives in include/ps/cli.hpp (exercised by
// tests/test_cli.cpp); this file wires the parsed structures to the modules
// and does the I/O.

#include <atomic>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <functional>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "ps/cli.hpp"
#include "ps/gating.hpp"
#include "ps/http.hpp"
#include "ps/json.hpp"
#include "ps/orchestrator.hpp"
#include "ps/psw.hpp"
#include "ps/spec.hpp"
#include "ps/train.hpp"
#include "ps/util.hpp"

namespace {

constexpr const char* kProgram = "ps-trainer";
constexpr const char* kVersion = "0.35.0";

// -- usage text ----------------------------------------------------------------

constexpr const char* kUsageInit = "ps-trainer init --run-dir DIR [--config FILE]";
constexpr const char* kUsageLoop =
    "ps-trainer loop --run-dir DIR --generations N [--config FILE] "
    "[--dashboard] [--port P] [--games N] [--steps N] "
    "[--device auto|cpu|cuda|gpu]";
constexpr const char* kUsageTrain =
    "ps-trainer train --data DIR --out-dir DIR --steps N [--batch N] [--lr X] "
    "[--device auto|cpu|cuda|gpu]";
constexpr const char* kUsageSelfplay =
    "ps-trainer selfplay --out FILE --games N --depth D [--workers W] "
    "[--hash MB] [--weights F] [--openings F]";
constexpr const char* kUsageEval =
    "ps-trainer eval --a FILE.psw --b FILE.psw --games N [--depth D] "
    "[--openings F]";
constexpr const char* kUsageGate =
    "ps-trainer gate --elo E --err R --games G [--threshold T] [--min-games N]";
constexpr const char* kUsageDashboard =
    "ps-trainer dashboard --run-dir DIR [--port P] [--host H]";
constexpr const char* kUsagePsw = "ps-trainer psw --info FILE";

void print_usage(std::FILE* out)
{
    std::fprintf(
        out,
        "Pawnstorm NNUE trainer (CPU only).\n\n"
        "Usage: %s <command> [options]\n\n"
        "Commands:\n"
        "  init       bootstrap a run directory (generation-0 model)\n"
        "  loop       self-play -> train -> export -> evaluate -> gate\n"
        "  train      train the network on PSR1 self-play shards\n"
        "  selfplay   generate self-play data with the Rust engine\n"
        "  eval       play a match between two .psw networks\n"
        "  gate       decide whether a match result should be accepted\n"
        "  dashboard  serve the web dashboard\n"
        "  psw        inspect a .psw weight file\n\n"
        "Global options:\n"
        "  -h, --help     show this help and exit\n"
        "  -v, --version  print the version and exit\n\n"
        "Run '%s <command> --help' for the options of one command.\n",
        kProgram, kProgram);
}

constexpr const char* kHelpInit =
    "usage: ps-trainer init --run-dir DIR [--config FILE]\n"
    "\n"
    "Bootstrap a run directory: writes the generation-0 checkpoint, the\n"
    "exported .psw weights and the dashboard files (state.json,\n"
    "control.json). Refuses a directory that already holds a run.\n"
    "\n"
    "options:\n"
    "  --run-dir DIR   run directory to initialize (required)\n"
    "  --config FILE   flat JSON config with RunConfig overrides\n"
    "  -h, --help      show this help\n";

constexpr const char* kHelpLoop =
    "usage: ps-trainer loop --run-dir DIR --generations N [--config FILE]\n"
    "                       [--dashboard] [--port P] [--games N] [--steps N]\n"
    "\n"
    "Run the training loop: self-play -> train -> export -> evaluate -> gate.\n"
    "Ctrl+C stops the run at the next stage boundary.\n"
    "\n"
    "options:\n"
    "  --run-dir DIR     run directory (required)\n"
    "  --generations N   generations to run (required)\n"
    "  --config FILE     flat JSON config with RunConfig overrides\n"
    "  --dashboard       serve the web dashboard during the run\n"
    "  --port P          dashboard port (default 8000)\n"
    "  --games N         self-play games per generation (overrides the config)\n"
    "  --steps N         training steps per generation (overrides the config)\n"
    "  --device D        auto, cpu, cuda or gpu (this trainer is CPU-only:\n"
    "                    cuda/gpu are rejected; a CUDA build would require\n"
    "                    the CUDA toolkit)\n"
    "  -h, --help        show this help\n";

constexpr const char* kHelpTrain =
    "usage: ps-trainer train --data DIR --out-dir DIR --steps N [--batch N]\n"
    "                        [--lr X] [--device cpu]\n"
    "\n"
    "Train the network on the PSR1 shards under --data and write\n"
    "metrics.jsonl and checkpoint.psm to --out-dir.\n"
    "\n"
    "options:\n"
    "  --data DIR      directory with PSR1 self-play shards (required)\n"
    "  --out-dir DIR   training output directory (required)\n"
    "  --steps N       training steps (required)\n"
    "  --batch N       batch size (default 256)\n"
    "  --lr X          learning rate (default 0.001)\n"
    "  --device D      auto, cpu, cuda or gpu (this trainer is CPU-only:\n"
    "                  cuda/gpu are rejected; a CUDA build would require the\n"
    "                  CUDA toolkit)\n"
    "  --seed N        random seed (default 0)\n"
    "  --config FILE   flat JSON config with TrainConfig overrides\n"
    "  -h, --help      show this help\n";

constexpr const char* kHelpSelfplay =
    "usage: ps-trainer selfplay --out FILE --games N --depth D [--workers W]\n"
    "                           [--hash MB] [--weights F] [--openings F]\n"
    "\n"
    "Spawn the Rust engine (target/release/pawnstorm.exe) and stream its\n"
    "self-play output.\n"
    "\n"
    "options:\n"
    "  --out FILE       output shard path (required)\n"
    "  --games N        games to play (required)\n"
    "  --depth D        search depth per move (required)\n"
    "  --workers W      parallel games (default 1)\n"
    "  --hash MB        transposition table per worker, MiB (default 32)\n"
    "  --max-ply N      adjudicate longer games as draws (default 300)\n"
    "  --weights F      .psw weights for the engine\n"
    "  --openings F     opening book\n"
    "  --engine F       engine executable (default target/release/pawnstorm.exe)\n"
    "  --seed N         engine seed (default 0)\n"
    "  -h, --help       show this help\n";

constexpr const char* kHelpEval =
    "usage: ps-trainer eval --a FILE.psw --b FILE.psw --games N [--depth D]\n"
    "                       [--openings F]\n"
    "\n"
    "Spawn the arena in the Rust engine and print the match summary and JSON.\n"
    "\n"
    "options:\n"
    "  --a FILE.psw    first network (required)\n"
    "  --b FILE.psw    second network (required)\n"
    "  --games N       games to play (required)\n"
    "  --depth D       search depth per move (default 8)\n"
    "  --workers W     parallel games (default 1)\n"
    "  --hash MB       transposition table per worker, MiB (default 32)\n"
    "  --openings F    opening book\n"
    "  --engine F      engine executable (default target/release/pawnstorm.exe)\n"
    "  --seed N        engine seed (default 0)\n"
    "  -h, --help      show this help\n";

constexpr const char* kHelpGate =
    "usage: ps-trainer gate --elo E --err R --games G [--threshold T]\n"
    "                       [--min-games N]\n"
    "\n"
    "Print the GateDecision for one match as JSON (accept, reason, elo_lower).\n"
    "\n"
    "options:\n"
    "  --elo E         Elo difference of the match (required)\n"
    "  --err R         Elo standard error (required)\n"
    "  --games G       games played (required)\n"
    "  --threshold T   minimum lower-bound Elo to accept (default 0)\n"
    "  --min-games N   games required for the normal rule (default 50)\n"
    "  -h, --help      show this help\n";

constexpr const char* kHelpDashboard =
    "usage: ps-trainer dashboard --run-dir DIR [--port P] [--host H]\n"
    "\n"
    "Serve the web dashboard for one run until Ctrl+C.\n"
    "\n"
    "options:\n"
    "  --run-dir DIR   run directory to serve (required)\n"
    "  --port P        listen port (default 8000)\n"
    "  --host H        listen address (default 127.0.0.1)\n"
    "  -h, --help      show this help\n";

constexpr const char* kHelpPsw =
    "usage: ps-trainer psw --info FILE\n"
    "\n"
    "Print the header fields and section sizes of a .psw v2 weight file.\n"
    "\n"
    "options:\n"
    "  --info FILE     .psw file to inspect (required)\n"
    "  -h, --help      show this help\n";

// -- small helpers -------------------------------------------------------------

int usage_error(const char* usage, const std::string& error)
{
    std::fprintf(stderr, "%s: %s\n", kProgram, error.c_str());
    std::fprintf(stderr, "usage: %s\n", usage);
    return 2;
}

int print_help(const char* help)
{
    std::fputs(help, stdout);
    return 0;
}

std::string current_dir()
{
    std::error_code error;
    const std::filesystem::path path = std::filesystem::current_path(error);
    return error ? std::string(".") : path.string();
}

std::string resolve_path(const std::string& base, const std::string& path)
{
    if (path.empty() || base.empty()) {
        return path;
    }
    if (std::filesystem::path(path).is_absolute()) {
        return path;
    }
    return ps::path_join(base, path);
}

// The dashboard assets: ./dashboard from the project root, or the same
// directory relative to the installed executable.
std::string find_dashboard_dir()
{
    const std::string local = "dashboard";
    if (ps::dir_exists(local)) {
        return local;
    }
    std::error_code error;
    const std::string relative =
        ps::path_join(ps::executable_dir(), "../../dashboard");
    const std::filesystem::path canonical =
        std::filesystem::weakly_canonical(relative, error);
    if (!error && ps::dir_exists(canonical.string())) {
        return canonical.string();
    }
    return local;  // the API still works without the static files
}

// -- config files --------------------------------------------------------------

bool load_json_config(const std::string& path, ps::JsonObject& object,
                      std::string& error)
{
    std::string text;
    if (!ps::read_file(path, text)) {
        error = "cannot read config file '" + path + "'";
        return false;
    }
    try {
        object = ps::parse_object_or_throw(text);
    } catch (const std::exception& exception) {
        error = "invalid config file '" + path + "': " + exception.what();
        return false;
    }
    return true;
}

bool load_run_config(const std::string& path, ps::RunConfig& config,
                     std::string& error)
{
    ps::JsonObject object;
    if (!load_json_config(path, object, error)) {
        return false;
    }
    ps::cli::apply_run_config(object, config);
    return true;
}

bool load_train_config(const std::string& path, ps::TrainConfig& config,
                       std::string& error)
{
    ps::JsonObject object;
    if (!load_json_config(path, object, error)) {
        return false;
    }
    ps::cli::apply_train_config(object, config);
    return true;
}

// -- Ctrl+C handling -----------------------------------------------------------

std::atomic<bool> g_interrupted{false};

void on_interrupt(int)
{
    g_interrupted.store(true);
}

void install_interrupt_handler()
{
    std::signal(SIGINT, on_interrupt);
#ifdef SIGTERM
    std::signal(SIGTERM, on_interrupt);
#endif
}

// Polls for Ctrl+C in the background and invokes `stop_once` once; the
// destructor joins the watcher.
class InterruptWatch {
public:
    explicit InterruptWatch(std::function<void()> stop_once)
        : thread_([this, stop = std::move(stop_once)] {
              while (!done_.load()) {
                  if (g_interrupted.load()) {
                      stop();
                      return;
                  }
                  ps::sleep_ms(50);
              }
          })
    {
    }

    ~InterruptWatch()
    {
        done_.store(true);
        if (thread_.joinable()) {
            thread_.join();
        }
    }

    InterruptWatch(const InterruptWatch&) = delete;
    InterruptWatch& operator=(const InterruptWatch&) = delete;

private:
    std::atomic<bool> done_{false};
    std::thread thread_;
};

// -- engine subprocesses -------------------------------------------------------

// Runs `exe args...`, echoing combined stdout/stderr as it arrives. Returns
// the exit code (-1 when the process could not be started) and fills
// `output` with the complete text.
int stream_process(const std::string& exe, const std::vector<std::string>& args,
                   std::string& output)
{
    output.clear();
    const std::string log = ps::path_join(ps::temp_dir(), "ps-trainer-engine.log");
    ps::remove_file(log);

    ps::Child child;
    if (!ps::spawn_process(exe, args, "", log, log, child)) {
        return -1;
    }

    std::size_t printed = 0;
    std::string text;
    const auto drain = [&] {
        if (!ps::read_file(log, text)) {
            return;
        }
        if (text.size() > printed) {
            std::fwrite(text.data() + printed, 1, text.size() - printed, stdout);
            std::fflush(stdout);
            printed = text.size();
        }
    };

    while (ps::is_child_running(child)) {
        drain();
        ps::sleep_ms(100);
    }
    const int exit_code = ps::wait_child(child, 10000);
    ps::close_child(child);
    drain();

    output = std::move(text);
    if (output.empty()) {
        ps::read_file(log, output);
    }
    return exit_code;
}

bool check_engine(const std::string& engine)
{
    if (ps::file_exists(engine)) {
        return true;
    }
    std::fprintf(stderr,
                 "%s: engine not found: %s (build it with 'cargo build --release')\n",
                 kProgram, engine.c_str());
    return false;
}

bool check_input_file(const std::string& path, const char* what)
{
    if (ps::file_exists(path)) {
        return true;
    }
    std::fprintf(stderr, "%s: %s not found: %s\n", kProgram, what, path.c_str());
    return false;
}

// -- init ----------------------------------------------------------------------

int run_init(const std::vector<std::string>& args)
{
    ps::cli::InitArgs options;
    std::string error;
    if (!ps::cli::parse_init(args, options, error)) {
        return usage_error(kUsageInit, error);
    }
    if (options.help) {
        return print_help(kHelpInit);
    }

    ps::RunConfig config;
    config.run_dir = options.run_dir;
    config.generations = 0;  // bootstrap only: no self-play/train stages
    config.dashboard = false;
    if (!options.config.empty()) {
        if (!load_run_config(options.config, config, error)) {
            return usage_error(kUsageInit, error);
        }
        // The command line wins over the config file.
        config.run_dir = options.run_dir;
        config.generations = 0;
        config.dashboard = false;
    }
    ps::Orchestrator orchestrator(std::move(config));
    return orchestrator.run();
}

// -- loop ----------------------------------------------------------------------

int run_loop(const std::vector<std::string>& args)
{
    ps::cli::LoopArgs options;
    std::string error;
    if (!ps::cli::parse_loop(args, options, error)) {
        return usage_error(kUsageLoop, error);
    }
    if (options.help) {
        return print_help(kHelpLoop);
    }
    if (options.device.auto_selected) {
        std::printf(
            "note: --device auto: the C++ trainer has no CUDA build, running on CPU\n");
        std::fflush(stdout);
    }

    ps::RunConfig config;
    config.run_dir = options.run_dir;
    config.generations = options.generations;
    config.project_root = current_dir();
    if (!options.config.empty()) {
        if (!load_run_config(options.config, config, error)) {
            return usage_error(kUsageLoop, error);
        }
    }
    // The command line wins over the config file.
    config.run_dir = options.run_dir;
    config.generations = options.generations;
    if (options.dashboard) {
        config.dashboard = true;
    }
    if (options.port) {
        config.dashboard_port = *options.port;
    }
    if (options.games) {
        config.games_per_gen = *options.games;
    }
    if (options.steps) {
        config.steps = *options.steps;
    }
    if (config.project_root.empty()) {
        config.project_root = current_dir();
    }
    if (config.openings.empty()) {
        const std::string default_openings =
            ps::path_join(config.project_root, "openings.txt");
        if (ps::file_exists(default_openings)) {
            config.openings = default_openings;
        }
    }

    const std::string engine = resolve_path(config.project_root, config.engine_path);
    if (!check_engine(engine)) {
        return 1;
    }

    install_interrupt_handler();
    ps::Orchestrator orchestrator(std::move(config));
    InterruptWatch watch([&orchestrator] { orchestrator.request_stop(); });
    return orchestrator.run();
}

// -- train ---------------------------------------------------------------------

int run_train(const std::vector<std::string>& args)
{
    ps::cli::TrainArgs options;
    std::string error;
    if (!ps::cli::parse_train(args, options, error)) {
        return usage_error(kUsageTrain, error);
    }
    if (options.help) {
        return print_help(kHelpTrain);
    }
    if (options.device.auto_selected) {
        std::printf(
            "note: --device auto: the C++ trainer has no CUDA build, running on CPU\n");
        std::fflush(stdout);
    }
    if (!ps::dir_exists(options.data)) {
        std::fprintf(stderr, "%s: data directory not found: %s\n", kProgram,
                     options.data.c_str());
        return 1;
    }

    ps::ReplayBuffer buffer;
    buffer.add_dir(options.data);
    if (buffer.size() == 0) {
        std::fprintf(stderr, "%s: no PSR1 training records under %s\n", kProgram,
                     options.data.c_str());
        return 1;
    }

    ps::TrainConfig config;
    config.out_dir = options.out_dir;
    config.steps = options.steps;
    if (!options.config.empty()) {
        if (!load_train_config(options.config, config, error)) {
            return usage_error(kUsageTrain, error);
        }
    }
    // The command line wins over the config file.
    config.out_dir = options.out_dir;
    config.steps = options.steps;
    if (options.batch) {
        config.batch_size = *options.batch;
    }
    if (options.lr) {
        config.lr = static_cast<float>(*options.lr);
    }
    if (options.seed) {
        config.seed = *options.seed;
    }

    ps::PawnstormNet net(config.seed);
    std::printf("training on %zu record(s) from %s: %d step(s), batch %d, lr %g\n",
                buffer.size(), options.data.c_str(), config.steps,
                config.batch_size, static_cast<double>(config.lr));
    std::fflush(stdout);

    const ps::StepMetrics last =
        ps::train_loop(net, buffer, config,
                       [](int step, const ps::StepMetrics& metrics) {
                           std::printf(
                               "step %4d: loss %.4f (value %.4f, policy %.4f)  "
                               "%.0f samples/s\n",
                               step, static_cast<double>(metrics.loss),
                               static_cast<double>(metrics.value_loss),
                               static_cast<double>(metrics.policy_loss),
                               metrics.samples_per_sec);
                           std::fflush(stdout);
                       });
    std::printf("done: loss %.4f, checkpoint %s\n",
                static_cast<double>(last.loss),
                ps::checkpoint_path(config).c_str());
    return 0;
}

// -- selfplay ------------------------------------------------------------------

int run_selfplay(const std::vector<std::string>& args)
{
    ps::cli::SelfplayArgs options;
    std::string error;
    if (!ps::cli::parse_selfplay(args, options, error)) {
        return usage_error(kUsageSelfplay, error);
    }
    if (options.help) {
        return print_help(kHelpSelfplay);
    }
    if (!check_engine(options.engine)) {
        return 1;
    }
    if (!options.weights.empty() && !check_input_file(options.weights, "weights")) {
        return 1;
    }
    if (!options.openings.empty() && !check_input_file(options.openings, "openings")) {
        return 1;
    }

    std::vector<std::string> engine_args{
        "selfplay",
        "--games", std::to_string(options.games),
        "--depth", std::to_string(options.depth),
        "--workers", std::to_string(options.workers),
        "--hash", std::to_string(options.hash_mb),
        "--max-ply", std::to_string(options.max_plies),
        "--seed", std::to_string(options.seed),
        "--out", options.out,
    };
    if (!options.weights.empty()) {
        engine_args.push_back("--weights");
        engine_args.push_back(options.weights);
    }
    if (!options.openings.empty()) {
        engine_args.push_back("--openings");
        engine_args.push_back(options.openings);
    }

    std::string output;
    const int exit_code = stream_process(options.engine, engine_args, output);
    if (exit_code < 0) {
        std::fprintf(stderr, "%s: cannot start engine '%s'\n", kProgram,
                     options.engine.c_str());
        return 1;
    }
    ps::SelfplayResult result;
    if (ps::parse_selfplay_summary(output, result)) {
        std::printf(
            "summary: %d games (%dW %dB %dD), %d positions in %.1fs "
            "(%.2f games/s)\n",
            result.games, result.white_wins, result.black_wins, result.draws,
            result.positions, result.elapsed_s, result.games_per_sec);
    }
    if (exit_code != 0) {
        std::fprintf(stderr, "%s: self-play failed (exit %d)\n", kProgram, exit_code);
        return 1;
    }
    return 0;
}

// -- eval ----------------------------------------------------------------------

int run_eval(const std::vector<std::string>& args)
{
    ps::cli::EvalArgs options;
    std::string error;
    if (!ps::cli::parse_eval(args, options, error)) {
        return usage_error(kUsageEval, error);
    }
    if (options.help) {
        return print_help(kHelpEval);
    }
    if (!check_engine(options.engine)) {
        return 1;
    }
    if (!check_input_file(options.a, "network A")) {
        return 1;
    }
    if (!check_input_file(options.b, "network B")) {
        return 1;
    }
    if (!options.openings.empty() && !check_input_file(options.openings, "openings")) {
        return 1;
    }

    std::vector<std::string> engine_args{
        "arena",
        "--games", std::to_string(options.games),
        "--depth", std::to_string(options.depth),
        "--workers", std::to_string(options.workers),
        "--hash", std::to_string(options.hash_mb),
        "--seed", std::to_string(options.seed),
        "--a", options.a,
        "--b", options.b,
    };
    if (!options.openings.empty()) {
        engine_args.push_back("--openings");
        engine_args.push_back(options.openings);
    }

    std::string output;
    const int exit_code = stream_process(options.engine, engine_args, output);
    if (exit_code < 0) {
        std::fprintf(stderr, "%s: cannot start engine '%s'\n", kProgram,
                     options.engine.c_str());
        return 1;
    }
    ps::MatchResult match;
    const bool parsed = ps::parse_arena_output(output, match);
    if (parsed) {
        std::printf(
            "match: %d games, A %d - B %d (%d draws), score %.3f, "
            "Elo %+.1f +/- %.1f\n",
            match.games, match.a_wins, match.b_wins, match.draws, match.score,
            match.elo, match.elo_err);
    } else {
        std::fprintf(stderr, "%s: could not parse the arena output\n", kProgram);
    }
    if (exit_code != 0) {
        std::fprintf(stderr, "%s: arena failed (exit %d)\n", kProgram, exit_code);
        return 1;
    }
    return parsed ? 0 : 1;
}

// -- gate ----------------------------------------------------------------------

int run_gate(const std::vector<std::string>& args)
{
    ps::cli::GateArgs options;
    std::string error;
    if (!ps::cli::parse_gate(args, options, error)) {
        return usage_error(kUsageGate, error);
    }
    if (options.help) {
        return print_help(kHelpGate);
    }
    const ps::GateDecision decision =
        ps::decide(options.elo, options.err, options.games, options.min_games,
                   options.threshold);
    const ps::JsonObject object{
        {"accept", decision.accept},
        {"elo_lower", decision.elo_lower},
        {"reason", decision.reason},
    };
    std::printf("%s\n", ps::dump_object(object).c_str());
    return 0;
}

// -- dashboard -----------------------------------------------------------------

int run_dashboard(const std::vector<std::string>& args)
{
    ps::cli::DashboardArgs options;
    std::string error;
    if (!ps::cli::parse_dashboard(args, options, error)) {
        return usage_error(kUsageDashboard, error);
    }
    if (options.help) {
        return print_help(kHelpDashboard);
    }
    if (!ps::dir_exists(options.run_dir)) {
        std::fprintf(stderr, "%s: run directory not found: %s\n", kProgram,
                     options.run_dir.c_str());
        return 1;
    }

    const std::string static_dir = find_dashboard_dir();
    ps::HttpServer server(options.host, static_cast<uint16_t>(options.port),
                          static_dir, options.run_dir);
    if (!server.start()) {
        std::fprintf(stderr, "%s: cannot listen on %s:%d\n", kProgram,
                     options.host.c_str(), options.port);
        return 1;
    }
    std::printf("dashboard: http://%s:%d/ (Ctrl+C to stop)\n",
                options.host.c_str(), options.port);
    std::fflush(stdout);

    install_interrupt_handler();
    InterruptWatch watch([&server] { server.stop(); });
    server.serve();
    return 0;
}

// -- psw -----------------------------------------------------------------------

int run_psw(const std::vector<std::string>& args)
{
    ps::cli::PswArgs options;
    std::string error;
    if (!ps::cli::parse_psw(args, options, error)) {
        return usage_error(kUsagePsw, error);
    }
    if (options.help) {
        return print_help(kHelpPsw);
    }

    ps::NetworkWeights weights;
    if (!ps::read_psw(weights, options.file, &error)) {
        std::fprintf(stderr, "%s: %s\n", kProgram, error.c_str());
        return 1;
    }

    std::printf("file: %s\n", options.file.c_str());
    std::printf("version: %u\n", ps::PSW_VERSION);
    std::printf("features: %d\n", weights.features);
    std::printf("ft_out: %d\n", weights.ft_out);
    std::printf("value_hidden: %d\n", weights.value_hidden);
    std::printf("policy_hidden: %d\n", weights.policy_hidden);
    std::printf("policy_out: %d\n", weights.policy_out);
    std::printf("shift1: %u\n", static_cast<unsigned>(weights.shift1));
    std::printf("shift2: %u\n", static_cast<unsigned>(weights.shift2));
    std::printf("shift3: %u\n", static_cast<unsigned>(weights.shift3));
    std::printf("shift4: %u\n", static_cast<unsigned>(weights.shift4));
    std::printf("value_scale: %g\n", static_cast<double>(weights.value_scale));
    std::printf("policy_scale: %g\n", static_cast<double>(weights.policy_scale));
    std::printf("file_size: %zu\n", weights.file_size());
    std::printf("sections:\n");
    std::printf("  ft_weights: %zu\n", weights.ft_weights.size());
    std::printf("  ft_bias: %zu\n", weights.ft_bias.size());
    std::printf("  value_w1: %zu\n", weights.value_w1.size());
    std::printf("  value_b1: %zu\n", weights.value_b1.size());
    std::printf("  value_w2: %zu\n", weights.value_w2.size());
    std::printf("  value_b2: 1\n");
    std::printf("  policy_w1: %zu\n", weights.policy_w1.size());
    std::printf("  policy_b1: %zu\n", weights.policy_b1.size());
    std::printf("  policy_w2: %zu\n", weights.policy_w2.size());
    std::printf("  policy_b2: %zu\n", weights.policy_b2.size());
    return 0;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 2) {
        print_usage(stdout);
        return 0;
    }

    const std::string command = argv[1];
    if (command == "-h" || command == "--help" || command == "help") {
        print_usage(stdout);
        return 0;
    }
    if (command == "-v" || command == "--version") {
        std::printf("%s %s\n", kProgram, kVersion);
        return 0;
    }

    const std::vector<std::string> args(argv + 2, argv + argc);
    if (command == "init") {
        return run_init(args);
    }
    if (command == "loop") {
        return run_loop(args);
    }
    if (command == "train") {
        return run_train(args);
    }
    if (command == "selfplay") {
        return run_selfplay(args);
    }
    if (command == "eval") {
        return run_eval(args);
    }
    if (command == "gate") {
        return run_gate(args);
    }
    if (command == "dashboard") {
        return run_dashboard(args);
    }
    if (command == "psw") {
        return run_psw(args);
    }

    std::fprintf(stderr, "%s: unknown command '%s'\n\n", kProgram, command.c_str());
    print_usage(stderr);
    return 2;
}
