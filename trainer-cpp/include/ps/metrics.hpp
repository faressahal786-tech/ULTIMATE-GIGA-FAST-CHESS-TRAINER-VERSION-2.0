#pragma once

// Dashboard files under runs/<run>/: metrics.jsonl, state.json and
// control.json (schemas in docs/DATA_FORMAT.md section 3). Mirrors
// trainer/pawnstorm_trainer/metrics.py.

#include <string>
#include <string_view>
#include <vector>

#include "ps/json.hpp"

namespace ps {

inline constexpr const char* METRICS_FILE = "metrics.jsonl";
inline constexpr const char* STATE_FILE = "state.json";
inline constexpr const char* CONTROL_FILE = "control.json";

// The four dashboard control actions.
inline constexpr std::string_view CONTROL_ACTIONS[] = {"pause", "resume", "save", "stop"};

// Appends one metric object as a JSON line (adds "ts" when absent) and
// returns the written record.
JsonObject append_metric(const std::string& run_dir, JsonObject metric);

// The last `limit` well-formed metric objects (all when limit <= 0).
std::vector<JsonObject> read_tail(const std::string& run_dir, int limit = -1);
JsonObject latest_metric(const std::string& run_dir);

// state.json (owned by the orchestrator).
JsonObject read_state(const std::string& run_dir);
JsonObject write_state(const std::string& run_dir, JsonObject state);

// control.json (written by the dashboard, consumed by the orchestrator).
JsonObject read_control(const std::string& run_dir);
JsonObject write_control(const std::string& run_dir, JsonObject control);
// All four flags present, exactly `action` true; requested_at < 0 means now.
JsonObject make_control(const std::string& action, double requested_at = -1.0);

}  // namespace ps
