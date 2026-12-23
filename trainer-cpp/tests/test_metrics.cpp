// Tests for the dashboard file helpers in src/metrics.cpp: metrics.jsonl
// append/tail, malformed line skipping, atomic state.json and control.json.

#include "ps/check.hpp"
#include "ps/metrics.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

using namespace ps;

namespace fs = std::filesystem;

// Unique, empty run directory per test; removed when the test ends.
struct TempRunDir {
    fs::path path;

    TempRunDir()
    {
        static unsigned counter = 0;
        const auto stamp =
            std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() /
               ("ps-metrics-test-" + std::to_string(stamp) + "-" +
                std::to_string(counter++));
        fs::create_directories(path);
    }

    ~TempRunDir()
    {
        std::error_code ec;
        fs::remove_all(path, ec);
    }

    TempRunDir(const TempRunDir&) = delete;
    TempRunDir& operator=(const TempRunDir&) = delete;

    std::string str() const { return path.string(); }
};

JsonObject metric(int iteration, double loss)
{
    JsonObject object;
    object["iteration"] = JsonValue(iteration);
    object["loss"] = JsonValue(loss);
    return object;
}

void write_text(const fs::path& path, std::string_view text)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << text;
}

int count_files(const fs::path& dir)
{
    int files = 0;
    for (const fs::directory_entry& entry : fs::directory_iterator(dir)) {
        if (entry.is_regular_file()) {
            ++files;
        }
    }
    return files;
}

// ---------------------------------------------------------------------------

void append_and_tail_limit()
{
    TempRunDir dir;
    for (int i = 0; i < 3; ++i) {
        const JsonObject written = append_metric(dir.str(), metric(i, 1.0 / (i + 1)));
        CHECK_EQ(get_number(written, "iteration"), i);
        CHECK(get_number(written, "ts") > 0.0);  // ts added when absent
    }

    const std::vector<JsonObject> all = read_tail(dir.str());
    CHECK_EQ(all.size(), 3);
    CHECK_EQ(get_number(all.front(), "iteration"), 0.0);

    const std::vector<JsonObject> last_two = read_tail(dir.str(), 2);
    CHECK_EQ(last_two.size(), 2);
    CHECK_EQ(get_number(last_two[0], "iteration"), 1.0);
    CHECK_EQ(get_number(last_two[1], "iteration"), 2.0);

    // A limit larger than the file returns everything.
    CHECK_EQ(read_tail(dir.str(), 99).size(), 3);

    // A caller-provided ts is kept as-is.
    JsonObject explicit_ts = metric(9, 0.5);
    explicit_ts["ts"] = JsonValue(123.5);
    const JsonObject written = append_metric(dir.str(), explicit_ts);
    CHECK_NEAR(get_number(written, "ts"), 123.5, 1e-9);
}

void append_creates_run_directory()
{
    TempRunDir dir;
    const fs::path run_dir = dir.path / "runs" / "demo";
    CHECK(!fs::exists(run_dir));

    append_metric(run_dir.string(), metric(0, 1.0));
    CHECK(fs::exists(run_dir / METRICS_FILE));

    write_state(run_dir.string(), JsonObject{});
    CHECK(fs::exists(run_dir / STATE_FILE));
}

void malformed_lines_are_skipped()
{
    TempRunDir dir;
    write_text(dir.path / METRICS_FILE,
               "{\"iteration\":1}\n"
               "\n"
               "not json\n"
               "[1, 2, 3]\n"                       // valid JSON, but not an object
               "{\"iteration\":2,\"loss\":0.5}\n"
               "{\"iteration\":3,\"loss\":");  // partially written trailing line

    const std::vector<JsonObject> tail = read_tail(dir.str());
    CHECK_EQ(tail.size(), 2);
    CHECK_EQ(get_number(tail[0], "iteration"), 1.0);
    CHECK_EQ(get_number(tail[1], "iteration"), 2.0);
    CHECK_NEAR(get_number(tail[1], "loss"), 0.5, 1e-9);

    const std::vector<JsonObject> last_one = read_tail(dir.str(), 1);
    CHECK_EQ(last_one.size(), 1);
    CHECK_EQ(get_number(last_one[0], "iteration"), 2.0);
}

void empty_and_missing_files()
{
    TempRunDir dir;
    write_text(dir.path / METRICS_FILE, "");

    CHECK(read_tail(dir.str()).empty());
    CHECK(latest_metric(dir.str()).empty());
    CHECK(read_state(dir.str()).empty());
    CHECK(read_control(dir.str()).empty());

    // Malformed documents read as empty objects, like the Python trainer.
    write_text(dir.path / STATE_FILE, "{not json");
    write_text(dir.path / CONTROL_FILE, "{\"pause\": tru}");
    CHECK(read_state(dir.str()).empty());
    CHECK(read_control(dir.str()).empty());

    // Missing run directory entirely: everything reads as empty.
    const std::string missing = (dir.path / "does-not-exist").string();
    CHECK(read_tail(missing).empty());
    CHECK(latest_metric(missing).empty());
    CHECK(read_state(missing).empty());
    CHECK(read_control(missing).empty());
}

void state_roundtrip_is_atomic()
{
    TempRunDir dir;
    JsonObject state;
    state["status"] = JsonValue("running");
    state["iteration"] = JsonValue(3);
    state["best_elo"] = JsonValue(150.5);
    state["paused"] = JsonValue(true);

    const JsonObject written = write_state(dir.str(), state);
    CHECK_EQ(get_string(written, "status"), std::string("running"));

    const JsonObject read_back = read_state(dir.str());
    CHECK_EQ(read_back.size(), state.size());
    CHECK_EQ(get_string(read_back, "status"), std::string("running"));
    CHECK_EQ(get_number(read_back, "iteration"), 3.0);
    CHECK_NEAR(get_number(read_back, "best_elo"), 150.5, 1e-9);
    CHECK(get_bool(read_back, "paused", false));

    // No temp file left behind.
    CHECK_EQ(count_files(dir.path), 1);

    // Overwriting replaces the previous document.
    state["iteration"] = JsonValue(4);
    write_state(dir.str(), state);
    CHECK_EQ(get_number(read_state(dir.str()), "iteration"), 4.0);
}

void control_roundtrip_all_actions()
{
    TempRunDir dir;
    for (std::string_view action : CONTROL_ACTIONS) {
        const JsonObject control = make_control(std::string(action), 1000.0);

        int active = 0;
        for (std::string_view name : CONTROL_ACTIONS) {
            const bool flag = get_bool(control, std::string(name), false);
            if (flag) {
                ++active;
            }
            CHECK(flag == (name == action));
        }
        CHECK_EQ(active, 1);
        CHECK_NEAR(get_number(control, "requested_at"), 1000.0, 1e-9);

        write_control(dir.str(), control);
        const JsonObject read_back = read_control(dir.str());
        CHECK_EQ(read_back.size(), control.size());
        CHECK(get_bool(read_back, std::string(action), false));
        CHECK_NEAR(get_number(read_back, "requested_at"), 1000.0, 1e-9);
    }

    // requested_at < 0 means "now".
    const JsonObject now = make_control("pause");
    CHECK(get_number(now, "requested_at") > 0.0);
}

void unknown_control_action_throws()
{
    CHECK_THROW(make_control("restart"), std::invalid_argument);
    CHECK_THROW(make_control(""), std::invalid_argument);
    CHECK_THROW(make_control("PAUSE"), std::invalid_argument);
}

void latest_metric_wins()
{
    TempRunDir dir;
    append_metric(dir.str(), metric(1, 0.9));
    append_metric(dir.str(), metric(2, 0.5));

    const JsonObject latest = latest_metric(dir.str());
    CHECK_EQ(get_number(latest, "iteration"), 2.0);
    CHECK_NEAR(get_number(latest, "loss"), 0.5, 1e-9);
}

}  // namespace

RUN_TEST(append_and_tail_limit)
RUN_TEST(append_creates_run_directory)
RUN_TEST(malformed_lines_are_skipped)
RUN_TEST(empty_and_missing_files)
RUN_TEST(state_roundtrip_is_atomic)
RUN_TEST(control_roundtrip_all_actions)
RUN_TEST(unknown_control_action_throws)
RUN_TEST(latest_metric_wins)
