// Test runner: definitions for the registry declared in include/ps/check.hpp.
// Every tests/test_*.cpp file is linked into ps-tests.exe and registers its
// tests with RUN_TEST(...).

#include "ps/check.hpp"

#include <exception>
#include <iostream>

namespace ps::test {

std::vector<TestCase>& registry()
{
    static std::vector<TestCase> tests;
    return tests;
}

int& check_count()
{
    static int count = 0;
    return count;
}

int& failure_count()
{
    static int count = 0;
    return count;
}

void fail(const char* file, int line, const std::string& message)
{
    ++failure_count();
    std::cerr << "  " << file << ":" << line << ": FAILED: " << message << "\n";
}

Registrar::Registrar(const char* name, void (*fn)())
{
    registry().push_back(TestCase{name, fn});
}

int run_all()
{
    const int total = static_cast<int>(registry().size());
    int failed_tests = 0;
    std::cout << "Running " << total << " test(s)\n";
    for (const TestCase& test : registry()) {
        const int failures_before = failure_count();
        std::cout << "[ RUN      ] " << test.name << "\n";
        try {
            test.fn();
        } catch (const std::exception& exc) {
            fail(__FILE__, __LINE__,
                 "test '" + test.name + "' threw: " + exc.what());
        } catch (...) {
            fail(__FILE__, __LINE__,
                 "test '" + test.name + "' threw a non-standard exception");
        }
        if (failure_count() != failures_before) {
            ++failed_tests;
            std::cout << "[  FAILED  ] " << test.name << "\n";
        } else {
            std::cout << "[       OK ] " << test.name << "\n";
        }
    }
    std::cout << "\n" << check_count() << " check(s), " << failure_count()
              << " failure(s), " << failed_tests << "/" << total
              << " test(s) failed\n";
    return failed_tests == 0 ? 0 : 1;
}

}  // namespace ps::test

int main()
{
    return ps::test::run_all();
}
