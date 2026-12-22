// libFuzzer driver for tests/fuzz/properties.h. Build and run with
// tests/fuzz/run.sh.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "properties.h"
#include "solver.h"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  static Solver solver{16};
  static props::Memo memo;
  // The memo only grows; drop it before it costs more than it saves
  if (memo.size() > 2000000)
    memo.clear();
  const std::string err = props::checkInput(data, size, solver, memo);
  if (!err.empty()) {
    std::fprintf(stderr, "PROPERTY FAILED: %s\n", err.c_str());
    std::abort();
  }
  return 0;
}
