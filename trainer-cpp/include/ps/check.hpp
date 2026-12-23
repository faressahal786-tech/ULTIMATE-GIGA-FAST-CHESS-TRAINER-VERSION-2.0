#pragma once

// Tiny test framework for the Pawnstorm C++ trainer.
//
// Usage:
//   #include "ps/check.hpp"
//   void my_test() { CHECK(1 + 1 == 2); }
//   RUN_TEST(my_test);
//
// RUN_TEST registers the function in a static registry; tests/test_main.cpp
// provides main() and runs every registered test, exiting non-zero on
// failure. The registry itself lives in tests/test_main.cpp, so this header
// is only usable inside the test executable.

#include <cmath>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace ps::test {

struct TestCase {
    std::string name;
    std::function<void()> fn;
};

// The global registry of tests (function-local static: safe init order).
std::vector<TestCase>& registry();

// Runs every registered test; returns the process exit code (0 = success).
int run_all();

// Number of CHECK-style assertions executed so far.
int& check_count();

// Number of failed assertions so far.
int& failure_count();

// Records one failure at file:line (increments failure_count()).
void fail(const char* file, int line, const std::string& message);

// Registers one test in its constructor (see RUN_TEST).
struct Registrar {
    Registrar(const char* name, void (*fn)());
};

namespace detail {

template <typename T, typename = void>
struct is_streamable : std::false_type {};

template <typename T>
struct is_streamable<T, std::void_t<decltype(std::declval<std::ostream&>()
                                             << std::declval<const T&>())>>
    : std::true_type {};

template <typename T>
std::string describe(const T& value) {
    if constexpr (is_streamable<T>::value) {
        std::ostringstream out;
        out << value;
        return out.str();
    } else {
        return "<unprintable>";
    }
}

template <typename A, typename B>
bool equal_values(const A& a, const B& b) {
    if constexpr (std::is_integral_v<A> && std::is_integral_v<B>) {
        return std::cmp_equal(a, b);  // sign-safe, avoids -Wsign-compare
    } else {
        return a == b;
    }
}

}  // namespace detail

// CHECK_EQ: compares with == (sign-safe for integers) and prints both values.
template <typename A, typename B>
void check_eq(const A& actual, const B& expected, const char* actual_expr,
              const char* expected_expr, const char* file, int line) {
    ++check_count();
    if (detail::equal_values(actual, expected)) {
        return;
    }
    std::ostringstream out;
    out << actual_expr << " == " << expected_expr << " (got "
        << detail::describe(actual) << ", expected "
        << detail::describe(expected) << ")";
    fail(file, line, out.str());
}

// CHECK_NEAR: |actual - expected| <= eps for arithmetic types.
template <typename A, typename B, typename E>
void check_near(const A& actual, const B& expected, const E& eps,
                const char* actual_expr, const char* expected_expr,
                const char* eps_expr, const char* file, int line) {
    ++check_count();
    const double a = static_cast<double>(actual);
    const double b = static_cast<double>(expected);
    const double e = static_cast<double>(eps);
    if (std::fabs(a - b) <= e) {
        return;
    }
    std::ostringstream out;
    out << "|" << actual_expr << " - " << expected_expr << "| <= " << eps_expr
        << " (got |" << a << " - " << b << "| = " << std::fabs(a - b)
        << ", eps " << e << ")";
    fail(file, line, out.str());
}

}  // namespace ps::test

#define CHECK(cond)                                                       \
    do {                                                                  \
        ++::ps::test::check_count();                                       \
        if (!(cond)) {                                                    \
            ::ps::test::fail(__FILE__, __LINE__, "CHECK failed: " #cond);  \
        }                                                                 \
    } while (0)

#define CHECK_EQ(a, b) \
    ::ps::test::check_eq((a), (b), #a, #b, __FILE__, __LINE__)

#define CHECK_NEAR(a, b, eps) \
    ::ps::test::check_near((a), (b), (eps), #a, #b, #eps, __FILE__, __LINE__)

// CHECK_THROW: the expression must throw exception_type (use an alias for
// types containing commas, e.g. `using IntPair = std::pair<int, int>;`).
#define CHECK_THROW(expr, exception_type)                                  \
    do {                                                                   \
        ++::ps::test::check_count();                                        \
        bool ps_test_caught_ = false;                                       \
        try {                                                              \
            (void)(expr);                                                  \
        } catch (const exception_type&) {                                  \
            ps_test_caught_ = true;                                        \
        } catch (...) {                                                    \
        }                                                                  \
        if (!ps_test_caught_) {                                            \
            ::ps::test::fail(__FILE__, __LINE__,                            \
                             "expected " #exception_type " from " #expr);   \
        }                                                                  \
    } while (0)

#define PS_TEST_CONCAT_INNER(a, b) a##b
#define PS_TEST_CONCAT(a, b) PS_TEST_CONCAT_INNER(a, b)

// RUN_TEST(fn): registers fn() with the test runner (no semicolon needed).
#define RUN_TEST(fn) \
    static ::ps::test::Registrar PS_TEST_CONCAT(ps_test_registrar_, __LINE__)(#fn, fn);
