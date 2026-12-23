#pragma once

// Minimal JSON support for the dashboard files (docs/DATA_FORMAT.md section
// 3): escaping/formatting helpers plus a parser for flat objects. Arrays and
// nested objects are deliberately unsupported - every metric line is flat.

#include <map>
#include <string>
#include <string_view>
#include <utility>

namespace ps {

// Escapes `text` for a JSON string; returns the content WITHOUT quotes.
std::string json_escape(std::string_view text);

// Formats a number as JSON; NaN and infinities become "null".
std::string json_number(double value);

// One JSON scalar: null, bool, number or string.
struct JsonValue {
    enum class Type { Null, Bool, Number, String };

    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string string;

    JsonValue() = default;
    JsonValue(bool value) : type(Type::Bool), boolean(value) {}
    JsonValue(int value) : type(Type::Number), number(value) {}
    JsonValue(double value) : type(Type::Number), number(value) {}
    JsonValue(const char* value)
        : type(Type::String), string(value == nullptr ? "" : value) {}
    JsonValue(std::string value) : type(Type::String), string(std::move(value)) {}

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_number() const { return type == Type::Number; }
    bool is_string() const { return type == Type::String; }

    std::string dump() const;  // serialize this value
};

using JsonObject = std::map<std::string, JsonValue>;

std::string dump_object(const JsonObject& object);
// Parses one flat JSON object; false on malformed input or nested values.
// `out` is left untouched on failure.
bool parse_object(std::string_view text, JsonObject& out);
// Same parser, but throws std::runtime_error with the byte offset and a
// description of the first error instead of returning false.
JsonObject parse_object_or_throw(std::string_view text);

// Accessors with a fallback for missing keys or wrong types.
double get_number(const JsonObject& object, const std::string& key, double fallback = 0.0);
bool get_bool(const JsonObject& object, const std::string& key, bool fallback = false);
std::string get_string(const JsonObject& object, const std::string& key,
                       const std::string& fallback = "");

}  // namespace ps
