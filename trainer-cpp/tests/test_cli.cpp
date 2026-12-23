// Tests for include/ps/cli.hpp: the pure argument parsing shared with
// src/main.cpp. No process is spawned and no file is touched.

#include "ps/check.hpp"
#include "ps/cli.hpp"

#include <string>
#include <vector>

namespace {

const std::vector<ps::cli::OptionSpec> kSpecs = {
    {"--run-dir", true},
    {"--port", true},
    {"--dashboard", false},
};

void test_parse_args_forms()
{
    ps::cli::ParsedArgs parsed;
    std::string error;
    CHECK(ps::cli::parse_args({"--run-dir", "runs/x", "--port=9000", "--dashboard"},
                              kSpecs, parsed, error));
    CHECK(error.empty());
    CHECK(!parsed.help);
    CHECK_EQ(parsed.values.at("--run-dir"), std::string("runs/x"));
    CHECK_EQ(parsed.values.at("--port"), std::string("9000"));
    CHECK_EQ(parsed.values.at("--dashboard"), std::string("true"));
}

void test_parse_args_help()
{
    ps::cli::ParsedArgs parsed;
    std::string error;
    // --help stops parsing: later garbage is not reported.
    CHECK(ps::cli::parse_args({"--help", "--bogus"}, kSpecs, parsed, error));
    CHECK(parsed.help);
    CHECK(parsed.values.empty());
}

void test_parse_args_errors()
{
    ps::cli::ParsedArgs parsed;
    std::string error;

    CHECK(!ps::cli::parse_args({"--nope"}, kSpecs, parsed, error));
    CHECK(!error.empty());

    error.clear();
    CHECK(!ps::cli::parse_args({"--run-dir"}, kSpecs, parsed, error));
    CHECK(!error.empty());

    error.clear();
    CHECK(!ps::cli::parse_args({"--dashboard=1"}, kSpecs, parsed, error));
    CHECK(!error.empty());

    error.clear();
    CHECK(!ps::cli::parse_args({"stray"}, kSpecs, parsed, error));
    CHECK(!error.empty());
}

void test_number_conversion()
{
    CHECK(ps::cli::to_int("42") == 42);
    CHECK(ps::cli::to_int("-7") == -7);
    CHECK(!ps::cli::to_int("").has_value());
    CHECK(!ps::cli::to_int("4x").has_value());
    CHECK(!ps::cli::to_int("99999999999999999999").has_value());

    CHECK_NEAR(ps::cli::to_double("0.5").value(), 0.5, 1e-12);
    CHECK_NEAR(ps::cli::to_double("1e-3").value(), 0.001, 1e-15);
    CHECK(!ps::cli::to_double("abc").has_value());
    CHECK(!ps::cli::to_double("nan").has_value());
    CHECK(!ps::cli::to_double("").has_value());
}

void test_parse_device()
{
    ps::cli::DeviceChoice choice;
    std::string error;

    CHECK(ps::cli::parse_device("cpu", choice, error));
    CHECK(choice.device == ps::cli::Device::cpu);
    CHECK(!choice.auto_selected);

    CHECK(ps::cli::parse_device("auto", choice, error));
    CHECK(choice.device == ps::cli::Device::cpu);
    CHECK(choice.auto_selected);

    // cuda/gpu are valid device names but this build has no CUDA: the error
    // explains that a CUDA build would need the CUDA toolkit.
    CHECK(!ps::cli::parse_device("cuda", choice, error));
    CHECK(choice.device == ps::cli::Device::cuda);
    CHECK(error.find("CPU-only") != std::string::npos);
    CHECK(error.find("CUDA toolkit") != std::string::npos);
    CHECK(error.find("Python") == std::string::npos);

    error.clear();
    CHECK(!ps::cli::parse_device("gpu", choice, error));
    CHECK(!error.empty());

    error.clear();
    CHECK(!ps::cli::parse_device("tpu", choice, error));
    CHECK(!error.empty());
}

void test_parse_init()
{
    ps::cli::InitArgs options;
    std::string error;
    CHECK(ps::cli::parse_init({"--run-dir", "runs/a"}, options, error));
    CHECK_EQ(options.run_dir, std::string("runs/a"));
    CHECK(options.config.empty());

    CHECK(ps::cli::parse_init({"--run-dir=runs/b", "--config", "cfg.json"}, options,
                              error));
    CHECK_EQ(options.run_dir, std::string("runs/b"));
    CHECK_EQ(options.config, std::string("cfg.json"));

    CHECK(!ps::cli::parse_init({}, options, error));
    CHECK(!error.empty());
}

void test_parse_loop()
{
    ps::cli::LoopArgs options;
    std::string error;
    CHECK(ps::cli::parse_loop({"--run-dir", "runs/a", "--generations", "3",
                               "--dashboard", "--port", "9001", "--games", "12",
                               "--steps", "34", "--config", "cfg.json"},
                              options, error));
    CHECK_EQ(options.run_dir, std::string("runs/a"));
    CHECK_EQ(options.generations, 3);
    CHECK(options.dashboard);
    CHECK(options.port.has_value());
    CHECK_EQ(*options.port, 9001);
    CHECK(options.games.has_value());
    CHECK_EQ(*options.games, 12);
    CHECK(options.steps.has_value());
    CHECK_EQ(*options.steps, 34);
    CHECK_EQ(options.config, std::string("cfg.json"));

    CHECK(ps::cli::parse_loop({"--run-dir", "r", "--generations", "0"}, options,
                              error));
    CHECK_EQ(options.generations, 0);
    CHECK(!options.dashboard);
    CHECK(!options.port.has_value());
    CHECK(!options.games.has_value());
    CHECK(!options.steps.has_value());
    CHECK(!options.device.auto_selected);

    CHECK(ps::cli::parse_loop({"--run-dir", "r", "--generations", "1",
                               "--device", "auto"},
                              options, error));
    CHECK(options.device.auto_selected);
    CHECK(ps::cli::parse_loop({"--run-dir", "r", "--generations", "1",
                               "--device", "cpu"},
                              options, error));
    CHECK(!options.device.auto_selected);
    CHECK(!ps::cli::parse_loop({"--run-dir", "r", "--generations", "1",
                                "--device", "cuda"},
                               options, error));
    CHECK(!ps::cli::parse_loop({"--run-dir", "r", "--generations", "1",
                                "--device", "gpu"},
                               options, error));

    CHECK(!ps::cli::parse_loop({"--run-dir", "r"}, options, error));
    CHECK(!ps::cli::parse_loop({"--run-dir", "r", "--generations", "-1"}, options,
                               error));
    CHECK(!ps::cli::parse_loop({"--run-dir", "r", "--generations", "x"}, options,
                               error));
    CHECK(!ps::cli::parse_loop({"--run-dir", "r", "--generations", "1", "--port",
                                "0"},
                               options, error));
    CHECK(!ps::cli::parse_loop(
        {"--run-dir", "r", "--generations", "1", "--games", "-1"}, options, error));
    CHECK(!ps::cli::parse_loop(
        {"--run-dir", "r", "--generations", "1", "--steps", "x"}, options, error));
}

void test_parse_train()
{
    ps::cli::TrainArgs options;
    std::string error;
    CHECK(ps::cli::parse_train(
        {"--data", "data", "--out-dir", "runs/t", "--steps", "20"}, options,
        error));
    CHECK_EQ(options.data, std::string("data"));
    CHECK_EQ(options.out_dir, std::string("runs/t"));
    CHECK_EQ(options.steps, 20);
    CHECK(options.device.device == ps::cli::Device::cpu);
    CHECK(!options.device.auto_selected);
    CHECK(!options.batch.has_value());
    CHECK(!options.lr.has_value());
    CHECK(!options.seed.has_value());

    CHECK(ps::cli::parse_train({"--data", "d", "--out-dir", "o", "--steps", "5",
                                "--batch", "32", "--lr", "0.01", "--device",
                                "cpu", "--seed", "7"},
                               options, error));
    CHECK_EQ(*options.batch, 32);
    CHECK_NEAR(*options.lr, 0.01, 1e-12);
    CHECK_EQ(*options.seed, 7u);

    CHECK(ps::cli::parse_train({"--data", "d", "--out-dir", "o", "--steps", "5",
                                "--device", "auto"},
                               options, error));
    CHECK(options.device.auto_selected);

    CHECK(!ps::cli::parse_train({"--data", "d", "--out-dir", "o", "--steps", "5",
                                 "--device", "cuda"},
                                options, error));
    CHECK(error.find("CPU-only") != std::string::npos);
    error.clear();
    CHECK(!ps::cli::parse_train({"--data", "d", "--out-dir", "o", "--steps", "5",
                                 "--device", "gpu"},
                                options, error));
    CHECK(error.find("CUDA toolkit") != std::string::npos);

    CHECK(!ps::cli::parse_train({"--out-dir", "o", "--steps", "5"}, options, error));
    CHECK(!ps::cli::parse_train(
        {"--data", "d", "--out-dir", "o", "--steps", "5", "--batch", "0"},
        options, error));
    CHECK(!ps::cli::parse_train(
        {"--data", "d", "--out-dir", "o", "--steps", "5", "--lr", "0"},
        options, error));
}

void test_parse_selfplay()
{
    ps::cli::SelfplayArgs options;
    std::string error;
    CHECK(ps::cli::parse_selfplay({"--out", "games.bin", "--games", "10",
                                   "--depth", "6", "--workers", "4", "--hash",
                                   "64", "--weights", "w.psw", "--openings",
                                   "openings.txt"},
                                  options, error));
    CHECK_EQ(options.out, std::string("games.bin"));
    CHECK_EQ(options.games, 10);
    CHECK_EQ(options.depth, 6);
    CHECK_EQ(options.workers, 4);
    CHECK_EQ(options.hash_mb, 64);
    CHECK_EQ(options.weights, std::string("w.psw"));
    CHECK_EQ(options.openings, std::string("openings.txt"));
    CHECK_EQ(options.engine, std::string("target/release/pawnstorm.exe"));

    CHECK(!ps::cli::parse_selfplay({"--games", "10", "--depth", "6"}, options,
                                   error));
    CHECK(!ps::cli::parse_selfplay({"--out", "g.bin", "--games", "10"}, options,
                                   error));
    CHECK(!ps::cli::parse_selfplay(
        {"--out", "g.bin", "--games", "10", "--depth", "0"}, options, error));
}

void test_parse_eval()
{
    ps::cli::EvalArgs options;
    std::string error;
    CHECK(ps::cli::parse_eval({"--a", "a.psw", "--b", "b.psw", "--games", "50",
                               "--depth", "4", "--openings", "o.txt"},
                              options, error));
    CHECK_EQ(options.a, std::string("a.psw"));
    CHECK_EQ(options.b, std::string("b.psw"));
    CHECK_EQ(options.games, 50);
    CHECK_EQ(options.depth, 4);
    CHECK_EQ(options.openings, std::string("o.txt"));

    CHECK(!ps::cli::parse_eval({"--a", "a.psw", "--b", "b.psw"}, options, error));
    CHECK(!ps::cli::parse_eval({"--a", "a.psw", "--games", "5"}, options, error));
    CHECK(!ps::cli::parse_eval(
        {"--a", "a.psw", "--b", "b.psw", "--games", "-1"}, options, error));
}

void test_parse_gate()
{
    ps::cli::GateArgs options;
    std::string error;
    CHECK(ps::cli::parse_gate({"--elo", "120.5", "--err", "35", "--games", "100"},
                              options, error));
    CHECK_NEAR(options.elo, 120.5, 1e-12);
    CHECK_NEAR(options.err, 35.0, 1e-12);
    CHECK_EQ(options.games, 100);
    CHECK_EQ(options.min_games, 50);
    CHECK_NEAR(options.threshold, 0.0, 1e-12);

    CHECK(ps::cli::parse_gate({"--elo=-50", "--err", "20", "--games", "10",
                               "--threshold", "5", "--min-games", "8"},
                              options, error));
    CHECK_NEAR(options.elo, -50.0, 1e-12);
    CHECK_EQ(options.min_games, 8);
    CHECK_NEAR(options.threshold, 5.0, 1e-12);

    CHECK(!ps::cli::parse_gate({"--elo", "1", "--games", "10"}, options, error));
    CHECK(!ps::cli::parse_gate({"--elo", "x", "--err", "1", "--games", "10"},
                               options, error));
}

void test_parse_dashboard()
{
    ps::cli::DashboardArgs options;
    std::string error;
    CHECK(ps::cli::parse_dashboard(
        {"--run-dir", "runs/a", "--port", "9000", "--host", "0.0.0.0"}, options,
        error));
    CHECK_EQ(options.run_dir, std::string("runs/a"));
    CHECK_EQ(options.port, 9000);
    CHECK_EQ(options.host, std::string("0.0.0.0"));

    CHECK(ps::cli::parse_dashboard({"--run-dir", "runs/a"}, options, error));
    CHECK_EQ(options.port, 8000);
    CHECK_EQ(options.host, std::string("127.0.0.1"));

    CHECK(!ps::cli::parse_dashboard({"--run-dir", "r", "--port", "70000"}, options,
                                    error));
    CHECK(!ps::cli::parse_dashboard({}, options, error));
}

void test_parse_psw()
{
    ps::cli::PswArgs options;
    std::string error;
    CHECK(ps::cli::parse_psw({"--info", "data/random.psw"}, options, error));
    CHECK_EQ(options.file, std::string("data/random.psw"));
    CHECK(!ps::cli::parse_psw({}, options, error));
}

void test_apply_run_config()
{
    ps::JsonObject object;
    CHECK(ps::parse_object(
        R"({"batch_size":64,"learning_rate":0.002,"games_per_gen":10,"seed":7,)"
        R"("dashboard":true,"dashboard_port":9001,"engine_path":"e.exe",)"
        R"("unknown_key":1})",
        object));
    ps::RunConfig config;
    ps::cli::apply_run_config(object, config);
    CHECK_EQ(config.batch_size, 64);
    CHECK_NEAR(config.learning_rate, 0.002, 1e-9);
    CHECK_EQ(config.games_per_gen, 10);
    CHECK_EQ(config.seed, 7u);
    CHECK(config.dashboard);
    CHECK_EQ(config.dashboard_port, 9001);
    CHECK_EQ(config.engine_path, std::string("e.exe"));
    CHECK_EQ(config.eval_games, 100);  // untouched default

    // Wrong value types are ignored, not fatal.
    ps::JsonObject bad;
    CHECK(ps::parse_object(R"({"batch_size":"many","dashboard":1})", bad));
    ps::RunConfig unchanged;
    ps::cli::apply_run_config(bad, unchanged);
    CHECK_EQ(unchanged.batch_size, 256);
    CHECK(!unchanged.dashboard);
}

void test_apply_train_config()
{
    ps::JsonObject object;
    CHECK(ps::parse_object(
        R"({"batch_size":32,"lr":0.01,"steps":5,"weight_decay":0.001,)"
        R"("out_dir":"runs/x"})",
        object));
    ps::TrainConfig config;
    ps::cli::apply_train_config(object, config);
    CHECK_EQ(config.batch_size, 32);
    CHECK_NEAR(config.lr, 0.01, 1e-9);
    CHECK_EQ(config.steps, 5);
    CHECK_NEAR(config.weight_decay, 0.001, 1e-9);
    CHECK_EQ(config.out_dir, std::string("runs/x"));
}

}  // namespace

RUN_TEST(test_parse_args_forms)
RUN_TEST(test_parse_args_help)
RUN_TEST(test_parse_args_errors)
RUN_TEST(test_number_conversion)
RUN_TEST(test_parse_device)
RUN_TEST(test_parse_init)
RUN_TEST(test_parse_loop)
RUN_TEST(test_parse_train)
RUN_TEST(test_parse_selfplay)
RUN_TEST(test_parse_eval)
RUN_TEST(test_parse_gate)
RUN_TEST(test_parse_dashboard)
RUN_TEST(test_parse_psw)
RUN_TEST(test_apply_run_config)
RUN_TEST(test_apply_train_config)
