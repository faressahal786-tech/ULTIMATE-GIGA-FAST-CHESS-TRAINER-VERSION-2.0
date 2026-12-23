// Parity tests for gating.cpp against the Python reference trainer.
//
// Every expected value below was produced by running the authoritative Python
// code (trainer/pawnstorm_trainer/gating.py::decide,
// selfplay.py::elo_from_score and evaluate.py::estimate_elo_err) on the same
// inputs - see the parity table in the module report.

#include "ps/check.hpp"
#include "ps/gating.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

// Absolute 1e-9 or 1e-12 relative, whichever is looser: libm and the Python
// math module may disagree in the last ulp for sqrt/log.
double tolerance(double expected)
{
    return std::max(1e-9, std::fabs(expected) * 1e-12);
}

struct ScoreCase {
    double score;
    double elo;
};

// python: elo_from_score(s)
const ScoreCase SCORE_CASES[] = {
    {-0.5, -1000.0},
    {0.0, -1000.0},
    {1e-12, -4799.999999999826},
    {0.01, -798.2540778390199},
    {0.1, -381.69700377572997},
    {0.25, -190.84850188786498},
    {0.4, -70.4365036222725},
    {0.5, 0.0},  // Python returns -0.0
    {0.6, 70.43650362227247},
    {0.75, 190.848501887865},
    {0.9, 381.69700377572985},
    {0.99, 798.2540778390188},
    {0.999999999999, 4799.984557073492},
    {1.0, 1000.0},
    {1.5, 1000.0},
};

struct ErrorCase {
    double score;
    int games;
    double error;
};

// python: estimate_elo_err(s, n)
const ErrorCase ERROR_CASES[] = {
    {0.0, 0, 5493438.954974934},
    {0.0, 1, 5493438.954974934},
    {0.0, 10, 1737177.9284815958},
    {0.0, 100, 549343.8954974933},
    {0.0, 1000, 173717.79284815962},
    {0.5, 0, 347.43558552260146},
    {0.5, 1, 347.43558552260146},
    {0.5, 10, 109.8687790445643},
    {0.5, 100, 34.74355855226015},
    {0.5, 1000, 10.98687790445643},
    {0.75, 0, 401.1840576550584},
    {0.75, 1, 401.1840576550584},
    {0.75, 10, 126.86553831382942},
    {0.75, 100, 40.11840576550584},
    {0.75, 1000, 12.686553831382941},
    {1.0, 0, 5493439.032657468},
    {1.0, 1, 5493439.032657468},
    {1.0, 10, 1737177.9530469703},
    {1.0, 100, 549343.9032657468},
    {1.0, 1000, 173717.79530469704},
};

struct DecideCase {
    double elo;
    double error;
    int games;
    int min_games;
    double threshold;
    bool accept;
    double lower;
    const char* reason;
};

// python: decide(elo, err, games, min_games, threshold)
const DecideCase DECIDE_CASES[] = {
    {100.0, 20.0, 100, 50, 0.0, true, 80.0,
     "100 games: lower bound +80.0 Elo > +0.0"},
    {100.0, 20.0, 100, 50, 80.0, false, 80.0,
     "100 games: lower bound +80.0 Elo <= +80.0"},  // strict: lower == threshold
    {100.0, 19.999, 100, 50, 80.0, true, 80.001,
     "100 games: lower bound +80.0 Elo > +80.0"},  // rounds to +80.0 in the text
    {100.0, 20.0, 100, 50, 80.0001, false, 80.0,
     "100 games: lower bound +80.0 Elo <= +80.0"},
    {0.0, 0.0, 50, 50, 0.0, false, 0.0,
     "50 games: lower bound +0.0 Elo <= +0.0"},  // strict: 0 > 0 is false
    {0.1, 0.0, 50, 50, 0.0, true, 0.1,
     "50 games: lower bound +0.1 Elo > +0.0"},
    {-5.0, 10.0, 200, 50, 0.0, false, -15.0,
     "200 games: lower bound -15.0 Elo <= +0.0"},
    {10.0, -5.0, 200, 50, 0.0, true, 10.0,
     "200 games: lower bound +10.0 Elo > +0.0"},  // negative error clamps to 0
    {10.0, -5.0, 200, 50, 20.0, false, 10.0,
     "200 games: lower bound +10.0 Elo <= +20.0"},
    {0.0, 0.0, 0, 50, 0.0, false, 0.0, "no games played: nothing to judge"},
    {50.0, 10.0, 0, 50, 0.0, false, 40.0, "no games played: nothing to judge"},
    {50.0, 10.0, -3, 50, 0.0, false, 40.0, "no games played: nothing to judge"},
    {50.0, 10.0, 49, 50, 0.0, true, 40.0,
     "only 49 games but strong evidence: +50.0 Elo > 2*err (20.0) and > +0.0"},
    {20.0, 10.0, 49, 50, 0.0, false, 10.0,
     "only 49 games (< 50) and weak evidence: +20.0 Elo vs error 10.0"},  // == 2*err
    {20.0001, 10.0, 49, 50, 0.0, true, 10.0001,
     "only 49 games but strong evidence: +20.0 Elo > 2*err (20.0) and > +0.0"},
    {40.0, 10.0, 10, 50, 40.0, false, 30.0,
     "only 10 games (< 50) and weak evidence: +40.0 Elo vs error 10.0"},
    {40.0, 10.0, 10, 50, 39.9, true, 30.0,
     "only 10 games but strong evidence: +40.0 Elo > 2*err (20.0) and > +39.9"},
    {40.0, 10.0, 10, 50, 40.1, false, 30.0,
     "only 10 games (< 50) and weak evidence: +40.0 Elo vs error 10.0"},
    {5.0, 10.0, 10, 50, 0.0, false, -5.0,
     "only 10 games (< 50) and weak evidence: +5.0 Elo vs error 10.0"},
    {5.0, 10.0, 10, 0, 0.0, false, -5.0,
     "10 games: lower bound -5.0 Elo <= +0.0"},  // min_games 0: lower-bound rule
    {5.0, 10.0, 10, -7, 0.0, false, -5.0,
     "10 games: lower bound -5.0 Elo <= +0.0"},  // negative min_games clamps to 0
    {123.456, 7.89, 51, 50, 0.0, true, 115.566,
     "51 games: lower bound +115.6 Elo > +0.0"},
    {-123.456, 7.89, 49, 50, -200.0, false, -131.346,
     "only 49 games (< 50) and weak evidence: -123.5 Elo vs error 7.9"},
    {1e9, 1e6, 1000, 50, 0.0, true, 999000000.0,
     "1000 games: lower bound +999000000.0 Elo > +0.0"},
};

void elo_from_score_matches_python()
{
    for (const ScoreCase& test : SCORE_CASES) {
        const double got = ps::elo_from_score(test.score);
        CHECK_NEAR(got, test.elo, tolerance(test.elo));
    }
    // Known reference points: even score is 0 Elo, 3/4 is +190.85, 1/4 -190.85.
    CHECK_NEAR(ps::elo_from_score(0.5), 0.0, 1e-12);
    CHECK_NEAR(ps::elo_from_score(0.75), 190.848501887864976, 1e-9);
    CHECK_NEAR(ps::elo_from_score(0.25), -190.848501887864976, 1e-9);
}

void elo_error_matches_python()
{
    for (const ErrorCase& test : ERROR_CASES) {
        const double got = ps::elo_error(test.score, test.games);
        CHECK_NEAR(got, test.error, tolerance(test.error));
    }
    // games < 1 is treated as one game; score is clamped away from 0 and 1.
    CHECK_EQ(ps::elo_error(0.5, 0), ps::elo_error(0.5, 1));
    CHECK_EQ(ps::elo_error(0.5, -10), ps::elo_error(0.5, 1));
}

void decide_matches_python()
{
    for (const DecideCase& test : DECIDE_CASES) {
        const ps::GateDecision got =
            ps::decide(test.elo, test.error, test.games, test.min_games,
                       test.threshold);
        CHECK(got.accept == test.accept);
        CHECK_NEAR(got.elo_lower, test.lower, tolerance(test.lower));
        CHECK_EQ(got.reason, std::string(test.reason));
    }
    // The header defaults are min_games = 50, threshold = 0.
    const ps::GateDecision defaults = ps::decide(100.0, 20.0, 100);
    CHECK(defaults.accept);
    CHECK_EQ(defaults.reason, std::string("100 games: lower bound +80.0 Elo > +0.0"));
}

void append_match_result_matches_python_fields()
{
    namespace fs = std::filesystem;
    const fs::path run_dir =
        fs::temp_directory_path() /
        ("ps-gating-test-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::remove_all(run_dir);
    CHECK(!fs::exists(run_dir));

    // The record selfplay.run_match writes in Python:
    // {"gen_a": 3, "gen_b": 2, "games": 200, "wins": 60, "losses": 50,
    //  "draws": 90, "score": 0.525, "elo_diff": 17.4, "elo_err": 24.0,
    //  "time_control": "depth8"}
    ps::JsonObject record;
    record["gen_a"] = 3;
    record["gen_b"] = 2;
    record["games"] = 200;
    record["wins"] = 60;
    record["losses"] = 50;
    record["draws"] = 90;
    record["score"] = 0.525;
    record["elo_diff"] = 17.4;
    record["elo_err"] = 24.0;
    record["time_control"] = std::string("depth8");

    const ps::JsonObject written = ps::append_match_result(run_dir.string(), record);
    CHECK_EQ(written.size(), record.size());

    const fs::path path = run_dir / ps::MATCHES_FILE;
    CHECK(fs::exists(path));

    // A second record with a timestamp and a string that needs escaping.
    ps::JsonObject second;
    second["gen_a"] = 4;
    second["gen_b"] = 3;
    second["games"] = 10;
    second["wins"] = 1;
    second["losses"] = 0;
    second["draws"] = 9;
    second["score"] = 0.55;
    second["elo_diff"] = 34.9;
    second["elo_err"] = 8.5;
    second["time_control"] = std::string("10+0.1");
    second["ts"] = 1766000000.0;
    ps::append_match_result(run_dir.string(), second);

    std::ifstream in(path, std::ios::binary);
    std::vector<std::string> lines;
    for (std::string line; std::getline(in, line);) {
        lines.push_back(line);
    }
    CHECK_EQ(lines.size(), std::size_t{2});
    if (lines.size() == 2) {
        // Keys sorted, numbers shortest round-trip (ints stay ints).
        CHECK_EQ(lines[0], std::string(
            "{\"draws\":90,\"elo_diff\":17.4,\"elo_err\":24,\"games\":200,"
            "\"gen_a\":3,\"gen_b\":2,\"losses\":50,\"score\":0.525,"
            "\"time_control\":\"depth8\",\"wins\":60}"));
        CHECK_EQ(lines[1], std::string(
            "{\"draws\":9,\"elo_diff\":34.9,\"elo_err\":8.5,\"games\":10,"
            "\"gen_a\":4,\"gen_b\":3,\"losses\":0,\"score\":0.55,"
            "\"time_control\":\"10+0.1\",\"ts\":1766000000,\"wins\":1}"));
    }

    std::error_code ignored;
    fs::remove_all(run_dir, ignored);
}

}  // namespace

RUN_TEST(elo_from_score_matches_python)
RUN_TEST(elo_error_matches_python)
RUN_TEST(decide_matches_python)
RUN_TEST(append_match_result_matches_python_fields)
