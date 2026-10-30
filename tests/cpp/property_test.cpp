#include <cstdint>

#include <random>
#include <vector>

#include "../fuzz/properties.h"
#include "solver.h"
#include "gtest/gtest.h"

// The fuzz properties over seeded random inputs: the same checks as
// tests/fuzz/fuzz_game.cpp, without coverage guidance, so they run in CI
TEST(PropertyTest, RandomGames) {
  std::mt19937 rng{20261029};
  Solver solver{16};
  props::Memo memo;
  for (int32_t i = 0; i < 200; ++i) {
    std::vector<uint8_t> bytes(65);
    for (uint8_t &b : bytes)
      b = static_cast<uint8_t>(rng());
    const std::string err =
        props::checkInput(bytes.data(), bytes.size(), solver, memo);
    ASSERT_EQ(err, "") << "input " << i;
  }
}
