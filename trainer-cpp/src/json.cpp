// JSON helpers for the dashboard files (docs/DATA_FORMAT.md section 3):
// escaping, number formatting and a strict parser for flat objects.
//
// Numbers are stored as double. When serializing, integral values in the
// exactly-representable range are written without a decimal point (so
// `"iteration": 3` stays `3`), everything else goes through std::to_chars,
// which produces the shortest representation that parses back to the same
// double. NaN and infinities have no JSON representation, so they are written
// as `null` (documented on json_number in the header).
//
// The parser accepts exactly what dump_object can produce: one object whose
// values are scalars. Arrays and nested objects are rejected with explicit
// errors, as are trailing garbage, unescaped control characters and numbers
// that overflow a double.

#include "ps/json.hpp"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <system_error>

namespace ps {
namespace {

bool is_digit(char c) { return c >= '0' && c <= '9'; }

int hex_value(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

// Appends one Unicode code point as UTF-8.
void append_utf8(std::string& out, uint32_t code_point)
{
    if (code_point <= 0x7F) {
        out += static_cast<char>(code_point);
    } else if (code_point <= 0x7FF) {
        out += static_cast<char>(0xC0 | (code_point >> 6));
        out += static_cast<char>(0x80 | (code_point & 0x3F));
    } else if (code_point <= 0xFFFF) {
        out += static_cast<char>(0xE0 | (code_point >> 12));
        out += static_cast<char>(0x80 | ((code_point >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (code_point & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (code_point >> 18));
        out += static_cast<char>(0x80 | ((code_point >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((code_point >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (code_point & 0x3F));
    }
}

// Recursive-descent parser for one flat JSON object. Every syntax error
// throws std::runtime_error with the byte offset where it was detected.
class Parser {
public:
    explicit Parser(std::string_view text) : text_(text) {}

    JsonObject parse_document()
    {
        JsonObject object;
        skip_ws();
        if (pos_ >= text_.size()) {
            error("expected '{' but the input is empty");
        }
        expect('{');
        skip_ws();
        if (pos_ < text_.size() && text_[pos_] == '}') {
            ++pos_;
        } else {
            for (;;) {
                skip_ws();
                if (pos_ >= text_.size() || text_[pos_] != '"') {
                    error("expected a quoted string key in the object");
                }
                std::string key = parse_string();
                skip_ws();
                expect(':');
                skip_ws();
                JsonValue value = parse_value();
                // Duplicate keys follow Python's json module: the last wins.
                object[std::move(key)] = std::move(value);
                skip_ws();
                if (pos_ >= text_.size()) {
                    error("unterminated object (expected ',' or '}')");
                }
                const char separator = text_[pos_++];
                if (separator == ',') {
                    continue;
                }
                if (separator == '}') {
                    break;
                }
                --pos_;
                error("expected ',' or '}' after an object member");
            }
        }
        skip_ws();
        if (pos_ != text_.size()) {
            error("trailing garbage after the JSON object");
        }
        return object;
    }

private:
    std::string_view text_;
    size_t pos_ = 0;

    [[noreturn]] void error(const std::string& message) const
    {
        throw std::runtime_error("JSON error at byte " + std::to_string(pos_) +
                                 ": " + message);
    }

    void skip_ws()
    {
        while (pos_ < text_.size() &&
               (text_[pos_] == ' ' || text_[pos_] == '\t' || text_[pos_] == '\n' ||
                text_[pos_] == '\r')) {
            ++pos_;
        }
    }

    void expect(char expected)
    {
        if (pos_ >= text_.size()) {
            error(std::string("expected '") + expected + "' but the input ended");
        }
        if (text_[pos_] != expected) {
            error(std::string("expected '") + expected + "' but found '" +
                  text_[pos_] + "'");
        }
        ++pos_;
    }

    void expect_literal(std::string_view literal)
    {
        if (text_.substr(pos_, literal.size()) != literal) {
            error("invalid literal (expected '" + std::string(literal) + "')");
        }
        pos_ += literal.size();
    }

    JsonValue parse_value()
    {
        if (pos_ >= text_.size()) {
            error("expected a value but the input ended");
        }
        const char c = text_[pos_];
        switch (c) {
            case '"':
                return JsonValue(parse_string());
            case 't':
                expect_literal("true");
                return JsonValue(true);
            case 'f':
                expect_literal("false");
                return JsonValue(false);
            case 'n':
                expect_literal("null");
                return JsonValue();
            case '[':
                error("arrays are not supported (only flat objects with scalar values)");
            case '{':
                error("nested objects are not supported (only flat objects)");
            default:
                if (c == '-' || is_digit(c)) {
                    return parse_number();
                }
                error(std::string("unexpected character '") + c +
                      "' while parsing a value");
        }
    }

    std::string parse_string()
    {
        expect('"');
        std::string out;
        for (;;) {
            if (pos_ >= text_.size()) {
                error("unterminated string");
            }
            const char c = text_[pos_++];
            if (c == '"') {
                return out;
            }
            if (c != '\\') {
                if (static_cast<unsigned char>(c) < 0x20) {
                    error("unescaped control character in string");
                }
                out += c;  // UTF-8 bytes pass through unchanged
                continue;
            }
            if (pos_ >= text_.size()) {
                error("unterminated escape in string");
            }
            const char escape = text_[pos_++];
            switch (escape) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': append_unicode_escape(out); break;
                default:
                    error(std::string("invalid escape '\\") + escape +
                          "' in string");
            }
        }
    }

    uint32_t parse_hex4()
    {
        uint32_t value = 0;
        for (int i = 0; i < 4; ++i) {
            if (pos_ >= text_.size()) {
                error("truncated \\u escape");
            }
            const int digit = hex_value(text_[pos_]);
            if (digit < 0) {
                error("invalid hex digit in \\u escape");
            }
            ++pos_;
            value = value * 16 + static_cast<uint32_t>(digit);
        }
        return value;
    }

    void append_unicode_escape(std::string& out)
    {
        const uint32_t code_point = parse_hex4();
        if (code_point >= 0xD800 && code_point <= 0xDBFF) {
            // High surrogate: a low surrogate must follow as another \uXXXX.
            if (pos_ + 1 >= text_.size() || text_[pos_] != '\\' ||
                text_[pos_ + 1] != 'u') {
                error("high surrogate \\u escape without a following low surrogate");
            }
            pos_ += 2;
            const uint32_t low = parse_hex4();
            if (low < 0xDC00 || low > 0xDFFF) {
                error("invalid low surrogate in \\u escape");
            }
            append_utf8(out, 0x10000 + ((code_point - 0xD800) << 10) +
                                (low - 0xDC00));
        } else if (code_point >= 0xDC00 && code_point <= 0xDFFF) {
            error("lone low surrogate in \\u escape");
        } else {
            append_utf8(out, code_point);
        }
    }

    JsonValue parse_number()
    {
        const size_t start = pos_;
        if (text_[pos_] == '-') {
            ++pos_;
        }
        if (pos_ >= text_.size() || !is_digit(text_[pos_])) {
            error("invalid number: expected a digit");
        }
        if (text_[pos_] == '0') {
            ++pos_;
            if (pos_ < text_.size() && is_digit(text_[pos_])) {
                error("invalid number: leading zeros are not allowed");
            }
        } else {
            while (pos_ < text_.size() && is_digit(text_[pos_])) {
                ++pos_;
            }
        }
        if (pos_ < text_.size() && text_[pos_] == '.') {
            ++pos_;
            if (pos_ >= text_.size() || !is_digit(text_[pos_])) {
                error("invalid number: expected a digit after '.'");
            }
            while (pos_ < text_.size() && is_digit(text_[pos_])) {
                ++pos_;
            }
        }
        if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-')) {
                ++pos_;
            }
            if (pos_ >= text_.size() || !is_digit(text_[pos_])) {
                error("invalid number: expected exponent digits");
            }
            while (pos_ < text_.size() && is_digit(text_[pos_])) {
                ++pos_;
            }
        }
        double value = 0.0;
        const char* const first = text_.data() + start;
        const char* const last = text_.data() + pos_;
        const std::from_chars_result result = std::from_chars(first, last, value);
        if (result.ec == std::errc::result_out_of_range) {
            error("number out of range for a double");
        }
        if (result.ec != std::errc{} || result.ptr != last) {
            error("invalid number");
        }
        return JsonValue(value);
    }
};

}  // namespace

std::string json_escape(std::string_view text)
{
    std::string out;
    out.reserve(text.size() + 8);
    for (const char raw : text) {
        const unsigned char c = static_cast<unsigned char>(raw);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    static constexpr char HEX[] = "0123456789abcdef";
                    out += "\\u00";
                    out += HEX[c >> 4];
                    out += HEX[c & 0x0F];
                } else {
                    out += raw;  // UTF-8 bytes pass through unchanged
                }
        }
    }
    return out;
}

std::string json_number(double value)
{
    if (!std::isfinite(value)) {
        return "null";
    }
    if (value == 0.0) {
        return "0";  // also normalizes -0.0
    }
    // Integers up to 2^53 are exact in a double: print them without a
    // decimal point so counters and timestamps stay readable.
    constexpr double MAX_EXACT_INTEGER = 9007199254740992.0;  // 2^53
    if (value == std::trunc(value) && std::fabs(value) <= MAX_EXACT_INTEGER) {
        return std::to_string(static_cast<long long>(value));
    }
    char buffer[64];
    const std::to_chars_result result =
        std::to_chars(buffer, buffer + sizeof(buffer), value);
    if (result.ec != std::errc{}) {
        return "null";  // cannot happen for a finite double in 64 chars
    }
    return std::string(buffer, result.ptr);
}

std::string JsonValue::dump() const
{
    switch (type) {
        case Type::Null: return "null";
        case Type::Bool: return boolean ? "true" : "false";
        case Type::Number: return json_number(number);
        case Type::String: return "\"" + json_escape(string) + "\"";
    }
    return "null";
}

std::string dump_object(const JsonObject& object)
{
    std::string out = "{";
    bool first = true;
    for (const auto& [key, value] : object) {
        if (!first) {
            out += ',';
        }
        first = false;
        out += '"';
        out += json_escape(key);
        out += "\":";
        out += value.dump();
    }
    out += '}';
    return out;
}

bool parse_object(std::string_view text, JsonObject& out)
{
    try {
        out = Parser(text).parse_document();
        return true;
    } catch (const std::runtime_error&) {
        return false;
    }
}

JsonObject parse_object_or_throw(std::string_view text)
{
    return Parser(text).parse_document();
}

double get_number(const JsonObject& object, const std::string& key, double fallback)
{
    const auto it = object.find(key);
    if (it == object.end() || !it->second.is_number()) {
        return fallback;
    }
    return it->second.number;
}

bool get_bool(const JsonObject& object, const std::string& key, bool fallback)
{
    const auto it = object.find(key);
    if (it == object.end() || !it->second.is_bool()) {
        return fallback;
    }
    return it->second.boolean;
}

std::string get_string(const JsonObject& object, const std::string& key,
                       const std::string& fallback)
{
    const auto it = object.find(key);
    if (it == object.end() || !it->second.is_string()) {
        return fallback;
    }
    return it->second.string;
}

}  // namespace ps
