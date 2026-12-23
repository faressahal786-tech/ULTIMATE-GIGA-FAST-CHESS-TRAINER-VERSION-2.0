// Smoke tests: prove the check.hpp harness builds, registers and reports.

#include "ps/check.hpp"

#include <stdexcept>
#include <string>

namespace {

void arithmetic_works()
{
    CHECK(2 + 2 == 4);
    CHECK_EQ(std::string("pawn") + "storm", std::string("pawnstorm"));
    CHECK_NEAR(0.1 + 0.2, 0.3, 1e-9);
}

void exceptions_are_caught()
{
    CHECK_THROW(throw std::runtime_error("boom"), std::runtime_error);
    CHECK_EQ(6 * 7, 42);
}

}  // namespace

RUN_TEST(arithmetic_works)
RUN_TEST(exceptions_are_caught)
