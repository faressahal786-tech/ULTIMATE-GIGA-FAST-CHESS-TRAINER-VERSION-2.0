#pragma once

// Generation gating: should a candidate replace the current best?
// The rules mirror trainer/pawnstorm_trainer/gating.py exactly.

#include <string>

#include "ps/json.hpp"

namespace ps {

struct GateDecision {
    bool accept = false;
    std::string reason;
    double elo_lower = 0.0;  // elo - max(elo_err, 0)
};

// Elo difference implied by a match score in (0, 1); +/-1000 at the ends.
double elo_from_score(double score);

// 95%-level standard error of the Elo estimate:
// (400 / ln 10) * sqrt(1 / (s (1 - s) n)).
double elo_error(double score, int games);

// Rules (same as gating.py::decide):
//  * games <= 0         -> reject ("no games played")
//  * games >= min_games -> accept iff elo - max(elo_err, 0) > threshold
//  * games <  min_games -> accept iff elo > 2 * elo_err AND elo > threshold
GateDecision decide(double elo, double elo_err, int games, int min_games = 50,
                    double threshold = 0.0);

// -- match log (docs/DATA_FORMAT.md section 5) ---------------------------------
inline constexpr const char* MATCHES_FILE = "matches.jsonl";

// Appends one arena match record to `<run_dir>/matches.jsonl` (creating the
// directory when needed) and returns the record as written, or an empty object
// when the file cannot be written. The fields mirror the Python record built by
// pawnstorm_trainer/selfplay.py::run_match: gen_a, gen_b, games, wins, losses,
// draws, score, elo_diff, elo_err, time_control (and optionally ts).
JsonObject append_match_result(const std::string& run_dir, JsonObject record);

}  // namespace ps
