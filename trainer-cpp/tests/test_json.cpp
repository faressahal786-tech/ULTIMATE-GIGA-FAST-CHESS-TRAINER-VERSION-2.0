// Tests for ps/json: the dashboard documents from docs/DATA_FORMAT.md,
// escaping, number formatting, malformed inputs and dump -> parse roundtrips.

#include "ps/check.hpp"
#include "ps/json.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

using ps::dump_object;
using ps::JsonObject;
using ps::JsonValue;
using ps::parse_object;

// Parses `text`, recording a CHECK failure when it is not a valid object.
JsonObject must_parse(std::string_view text)
{
    JsonObject object;
    CHECK(parse_object(text, object));
    return object;
}

// The input must be rejected by both parser entry points.
void expect_invalid(std::string_view text)
{
    JsonObject object;
    CHECK(!parse_object(text, object));
    CHECK(object.empty());  // `out` is untouched on failure
    CHECK_THROW(ps::parse_object_or_throw(text), std::runtime_error);
}

void parse_metrics_line()
{
    // One line of runs/<run>/metrics.jsonl, straight from docs/DATA_FORMAT.md.
    const std::string line =
        R"({"ts": 1766000000.0, "iteration": 3, "games_total": 12000, "games_per_sec": 5.2, )"
        R"("positions_total": 850000, "positions_per_sec": 3800.0, "samples_per_sec": 12000, )"
        R"("loss": 0.42, "value_loss": 0.30, "policy_loss": 1.10, "win_rate": 0.55, )"
        R"("elo": 132.0, "best_elo": 150.0, "gpu_util": 0, "cpu_util": 62.0, )"
        R"("ram_mb": 3200, "vram_mb": 0, "gen": 3, "model": "gen003", )"
        R"("eval_games": 200, "eval_score": 0.55})";
    const JsonObject metric = must_parse(line);

    CHECK_EQ(metric.size(), 21);
    CHECK_EQ(ps::get_number(metric, "ts"), 1766000000.0);
    CHECK_EQ(ps::get_number(metric, "iteration"), 3.0);
    CHECK_EQ(ps::get_number(metric, "games_total"), 12000.0);
    CHECK_NEAR(ps::get_number(metric, "games_per_sec"), 5.2, 1e-12);
    CHECK_EQ(ps::get_number(metric, "positions_total"), 850000.0);
    CHECK_EQ(ps::get_number(metric, "positions_per_sec"), 3800.0);
    CHECK_EQ(ps::get_number(metric, "samples_per_sec"), 12000.0);
    CHECK_NEAR(ps::get_number(metric, "loss"), 0.42, 1e-12);
    CHECK_NEAR(ps::get_number(metric, "value_loss"), 0.30, 1e-12);
    CHECK_NEAR(ps::get_number(metric, "policy_loss"), 1.10, 1e-12);
    CHECK_NEAR(ps::get_number(metric, "win_rate"), 0.55, 1e-12);
    CHECK_EQ(ps::get_number(metric, "elo"), 132.0);
    CHECK_EQ(ps::get_number(metric, "best_elo"), 150.0);
    CHECK_EQ(ps::get_number(metric, "gpu_util"), 0.0);
    CHECK_NEAR(ps::get_number(metric, "cpu_util"), 62.0, 1e-12);
    CHECK_EQ(ps::get_number(metric, "ram_mb"), 3200.0);
    CHECK_EQ(ps::get_number(metric, "vram_mb"), 0.0);
    CHECK_EQ(ps::get_number(metric, "gen"), 3.0);
    CHECK_EQ(ps::get_string(metric, "model"), std::string("gen003"));
    CHECK_EQ(ps::get_number(metric, "eval_games"), 200.0);
    CHECK_NEAR(ps::get_number(metric, "eval_score"), 0.55, 1e-12);
}

void parse_state_document()
{
    // state.json example from docs/DATA_FORMAT.md.
    const JsonObject state = must_parse(
        R"({"status": "running", "iteration": 3, "gen": 3, "best_gen": 2, )"
        R"("best_elo": 150.0, "started_at": 1765990000.0, "updated_at": 1766000000.0, )"
        R"("device": "cpu", "selfplay_workers": 10, "hash_mb": 64})");

    CHECK_EQ(state.size(), 10);
    CHECK_EQ(ps::get_string(state, "status"), std::string("running"));
    CHECK_EQ(ps::get_number(state, "iteration"), 3.0);
    CHECK_EQ(ps::get_number(state, "gen"), 3.0);
    CHECK_EQ(ps::get_number(state, "best_gen"), 2.0);
    CHECK_EQ(ps::get_number(state, "best_elo"), 150.0);
    CHECK_EQ(ps::get_number(state, "started_at"), 1765990000.0);
    CHECK_EQ(ps::get_number(state, "updated_at"), 1766000000.0);
    CHECK_EQ(ps::get_string(state, "device"), std::string("cpu"));
    CHECK_EQ(ps::get_number(state, "selfplay_workers"), 10.0);
    CHECK_EQ(ps::get_number(state, "hash_mb"), 64.0);
}

void parse_control_document()
{
    // control.json example from docs/DATA_FORMAT.md.
    const JsonObject control = must_parse(
        R"({"pause": false, "resume": false, "save": false, "stop": false, )"
        R"("requested_at": 1766000000.0})");

    CHECK_EQ(control.size(), 5);
    CHECK(!ps::get_bool(control, "pause", true));
    CHECK(!ps::get_bool(control, "resume", true));
    CHECK(!ps::get_bool(control, "save", true));
    CHECK(!ps::get_bool(control, "stop", true));
    CHECK_EQ(ps::get_number(control, "requested_at"), 1766000000.0);

    // A set flag reads back as true; whitespace around the document is fine.
    const JsonObject paused =
        must_parse(" \n\t{\"pause\": true, \"requested_at\": 1.5}\r\n ");
    CHECK(ps::get_bool(paused, "pause"));
    CHECK_EQ(ps::get_number(paused, "requested_at"), 1.5);
}

void string_escaping()
{
    CHECK_EQ(ps::json_escape("plain"), std::string("plain"));
    CHECK_EQ(ps::json_escape("a\"b"), std::string("a\\\"b"));
    CHECK_EQ(ps::json_escape("a\\b"), std::string("a\\\\b"));
    CHECK_EQ(ps::json_escape("line\nbreak"), std::string("line\\nbreak"));
    CHECK_EQ(ps::json_escape("tab\there"), std::string("tab\\there"));
    CHECK_EQ(ps::json_escape(std::string("\x01\x1f")), std::string("\\u0001\\u001f"));
    // UTF-8 passes through untouched (no \u escaping of non-ASCII).
    CHECK_EQ(ps::json_escape("h\xC3\xA9llo \xE2\x9C\x93"),
             std::string("h\xC3\xA9llo \xE2\x9C\x93"));

    // Escape -> dump -> parse roundtrip for a nasty string.
    const std::string nasty = std::string("quote \" backslash \\ newline \n tab \t ctrl ") +
                              '\x01' + " unicode \xC3\xA9 \xE2\x9C\x93";
    JsonObject parsed;
    CHECK(parse_object("{\"k\": " + JsonValue(nasty).dump() + "}", parsed));
    CHECK_EQ(ps::get_string(parsed, "k"), nasty);

    // Every escape form the serializer emits is decoded again...
    const JsonObject escaped = must_parse(
        R"({"a": "x\"y\\z\/\b\f\n\r\t", "u": "\u00e9\u2713", "emoji": "\ud83d\ude00"})");
    CHECK_EQ(ps::get_string(escaped, "a"), std::string("x\"y\\z/\b\f\n\r\t"));
    CHECK_EQ(ps::get_string(escaped, "u"), std::string("\xC3\xA9\xE2\x9C\x93"));
    CHECK_EQ(ps::get_string(escaped, "emoji"), std::string("\xF0\x9F\x98\x80"));
}

void number_formatting()
{
    CHECK_EQ(ps::json_number(0.0), std::string("0"));
    CHECK_EQ(ps::json_number(-0.0), std::string("0"));
    CHECK_EQ(ps::json_number(42.0), std::string("42"));
    CHECK_EQ(ps::json_number(-7.0), std::string("-7"));
    CHECK_EQ(ps::json_number(12000.0), std::string("12000"));
    CHECK_EQ(ps::json_number(3.5), std::string("3.5"));
    CHECK_EQ(ps::json_number(0.1), std::string("0.1"));
    CHECK_EQ(ps::json_number(1e20), std::string("1e+20"));

    // NaN / infinity have no JSON representation and become null.
    CHECK_EQ(ps::json_number(std::numeric_limits<double>::quiet_NaN()),
             std::string("null"));
    CHECK_EQ(ps::json_number(std::numeric_limits<double>::infinity()),
             std::string("null"));
    CHECK_EQ(ps::json_number(-std::numeric_limits<double>::infinity()),
             std::string("null"));

    // Whatever we emit parses back to bit-for-bit the same double.
    const double values[] = {
        0.0, 1.0, -1.0, 5.2, 0.42, 1e-9, 1e20, -1e20, 1766000000.0,
        123456789.123456, std::numeric_limits<double>::max(),
        std::numeric_limits<double>::min(), std::numeric_limits<double>::denorm_min(),
    };
    for (const double value : values) {
        const JsonObject parsed = must_parse("{\"v\": " + ps::json_number(value) + "}");
        CHECK_EQ(parsed.count("v"), 1);
        CHECK_EQ(ps::get_number(parsed, "v"), value);
    }

    // All JSON number syntaxes are accepted on input.
    const JsonObject numbers = must_parse(
        R"({"a": 0, "b": -12, "c": 1.5, "d": 1e3, "e": 2.5E-3, "f": -0.25})");
    CHECK_EQ(ps::get_number(numbers, "a"), 0.0);
    CHECK_EQ(ps::get_number(numbers, "b"), -12.0);
    CHECK_EQ(ps::get_number(numbers, "c"), 1.5);
    CHECK_EQ(ps::get_number(numbers, "d"), 1000.0);
    CHECK_EQ(ps::get_number(numbers, "e"), 0.0025);
    CHECK_EQ(ps::get_number(numbers, "f"), -0.25);
}

void malformed_inputs_are_rejected()
{
    expect_invalid("");
    expect_invalid("   ");
    expect_invalid("[]");
    expect_invalid("[1, 2]");
    expect_invalid("42");
    expect_invalid("\"text\"");
    expect_invalid("null");
    expect_invalid("{} {}");                    // trailing garbage
    expect_invalid("{\"a\": 1} x");             // trailing garbage
    expect_invalid("{\"a\": 1}}");              // trailing garbage
    expect_invalid("{\"a\": 1");                // unterminated object
    expect_invalid("{\"a\": 1,}");              // trailing comma
    expect_invalid("{\"a\": }");                // missing value
    expect_invalid("{\"a\" 1}");                // missing colon
    expect_invalid("{\"a\": 1 \"b\": 2}");      // missing comma
    expect_invalid("{a: 1}");                   // unquoted key
    expect_invalid("{\"a\": \"unterminated}");  // unterminated string
    expect_invalid("{\"a\": \"bad \\q escape\"}");
    expect_invalid("{\"a\": \"bad \\u12 escape\"}");
    expect_invalid("{\"a\": \"lone \\ud800 surrogate\"}");
    expect_invalid("{\"a\": \"lone \\udc00 surrogate\"}");
    expect_invalid(std::string("{\"a\": \"raw\nnewline\"}"));  // control char
    expect_invalid("{\"a\": 1.}");              // bad number
    expect_invalid("{\"a\": .5}");              // bad number
    expect_invalid("{\"a\": 01}");              // leading zero
    expect_invalid("{\"a\": -}");               // bad number
    expect_invalid("{\"a\": 1e}");              // bad exponent
    expect_invalid("{\"a\": 1e999}");           // overflows a double
    expect_invalid("{\"a\": +1}");              // plus sign
    expect_invalid("{\"a\": tru}");             // bad literal
    expect_invalid("{\"a\": {\"b\": 1}}");      // nested object
    expect_invalid("{\"a\": [1]}");             // array value
    expect_invalid("{\"a\": [1, 2]}");          // array value
}

void serialize_and_roundtrip()
{
    JsonObject object;
    object["z"] = JsonValue();  // null
    object["b"] = JsonValue(true);
    object["a"] = JsonValue(7);
    object["m"] = JsonValue(0.5);
    object["c"] = JsonValue("quote\" slash/ back\\ newline\n");
    object["u"] = JsonValue("\xE2\x9C\x93");

    // std::map keeps the keys sorted, so the output is compact and stable.
    CHECK_EQ(dump_object(object),
             std::string("{\"a\":7,\"b\":true,\"c\":\"quote\\\" slash/ back\\\\ "
                         "newline\\n\",\"m\":0.5,\"u\":\"\xE2\x9C\x93\",\"z\":null}"));

    JsonObject parsed;
    CHECK(parse_object(dump_object(object), parsed));
    CHECK_EQ(parsed.size(), object.size());
    CHECK(parsed["z"].is_null());
    CHECK(parsed["b"].is_bool());
    CHECK(parsed["b"].boolean);
    CHECK_EQ(ps::get_number(parsed, "a"), 7.0);
    CHECK_EQ(ps::get_number(parsed, "m"), 0.5);
    CHECK_EQ(ps::get_string(parsed, "c"), ps::get_string(object, "c"));
    CHECK_EQ(ps::get_string(parsed, "u"), std::string("\xE2\x9C\x93"));

    // Empty objects roundtrip too.
    CHECK_EQ(dump_object(JsonObject{}), std::string("{}"));
    JsonObject empty;
    CHECK(parse_object("{}", empty));
    CHECK(empty.empty());

    // Duplicate keys: the last one wins (same as Python's json module).
    const JsonObject duplicate = must_parse(R"({"a": 1, "a": 2})");
    CHECK_EQ(duplicate.size(), 1);
    CHECK_EQ(ps::get_number(duplicate, "a"), 2.0);
}

void accessor_fallbacks()
{
    const JsonObject object =
        must_parse(R"({"n": 1.5, "b": true, "s": "hi", "wrong": "text"})");

    CHECK_EQ(ps::get_number(object, "n"), 1.5);
    CHECK_EQ(ps::get_number(object, "missing", -3.0), -3.0);
    CHECK_EQ(ps::get_number(object, "wrong", -3.0), -3.0);  // not a number
    CHECK_EQ(ps::get_number(object, "b", -3.0), -3.0);      // bool is not a number

    CHECK(ps::get_bool(object, "b"));
    CHECK(ps::get_bool(object, "missing", true));            // fallback
    CHECK(!ps::get_bool(object, "wrong", false));            // not a bool
    CHECK(ps::get_bool(object, "wrong", true));              // fallback

    CHECK_EQ(ps::get_string(object, "s"), std::string("hi"));
    CHECK_EQ(ps::get_string(object, "missing", std::string("fallback")),
             std::string("fallback"));
    CHECK_EQ(ps::get_string(object, "n", std::string("fallback")),
             std::string("fallback"));
}

}  // namespace

RUN_TEST(parse_metrics_line)
RUN_TEST(parse_state_document)
RUN_TEST(parse_control_document)
RUN_TEST(string_escaping)
RUN_TEST(number_formatting)
RUN_TEST(malformed_inputs_are_rejected)
RUN_TEST(serialize_and_roundtrip)
RUN_TEST(accessor_fallbacks)
