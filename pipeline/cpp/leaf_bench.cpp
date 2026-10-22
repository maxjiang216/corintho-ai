// Leaf evaluation microbenchmark (worklog 2026-09-25-nn-architectures,
// entry 27): SmallNet::scoreFromParent on parent/child pairs from games
// whose moves come from a depth-3 search (30% random, the first 4 random),
// so the leaves look like the search's. Prints a checksum of every score
// (equal checksums: bit-identical evaluation) and the best of 2000 passes,
// after 0.3 s of warm-up (an idle core starts at a low clock, and a pass
// takes only ~60 us).
//
//   leaf_bench NET.bin
//
// Pin it (taskset -c 2 for a P-core, -c 12 for an E-core) and interleave
// the builds being compared: single runs vary with the machine's load.
#include <x86intrin.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "alphabeta.h"
#include "game.h"
#include "move.h"
#include "small_net.h"

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: leaf_bench NET.bin\n");
    return 1;
  }
  const SmallNet net{argv[1]};
  const int h = net.hidden();
  std::mt19937 rng{1};
  ab::AlphaBeta search{net, 16};
  struct Pair {
    int parent;
    uint64_t board, rest;
  };
  std::vector<SmallNet::Acc> accs;
  std::vector<uint64_t> pboard, prest;
  std::vector<Pair> pairs;
  const int kParents = 32;
  while (static_cast<int>(pboard.size()) < kParents) {
    Game g;
    const int len = 4 + static_cast<int>(rng() % 20);
    bool ok = true;
    for (int i = 0; i < len && ok; ++i) {
      MoveMask legal;
      g.getLegalMoves(legal);
      std::vector<int> ms;
      forEachMove(legal, [&](int m) { ms.push_back(m); });
      if (ms.empty()) {
        ok = false;
        break;
      }
      if (i < 4 || rng() % 10 < 3)
        g.doMove(ms[rng() % ms.size()]);
      else
        g.doMove(search.choose(g, 1e30, 3).move);
    }
    MoveMask legal;
    g.getLegalMoves(legal);
    if (!ok || !legal.any())
      continue;
    uint64_t b, r;
    g.key(b, r);
    const int p = static_cast<int>(pboard.size());
    pboard.push_back(b), prest.push_back(r);
    accs.resize(accs.size() + 2 * h);
    net.rootAccumulators(b, r, accs.data() + static_cast<size_t>(p) * 2 * h);
    forEachMove(legal, [&](int m) {
      Game c = g;
      c.doMove(m);
      uint64_t cb, cr;
      c.key(cb, cr);
      pairs.push_back({p, cb, cr});
    });
  }
  uint64_t checksum = 0;
  {
    volatile float sink = 0;
    const auto w0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - w0)
               .count() < 0.3)
      for (const Pair &q : pairs)
        sink = sink + net.scoreFromParent(
                          accs.data() + static_cast<size_t>(q.parent) * 2 * h,
                          pboard[q.parent], prest[q.parent], q.board, q.rest);
  }
  double best = 1e30;
  uint64_t best_tsc = ~0ULL;
  for (int rep = 0; rep < 2000; ++rep) {
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t c0 = __rdtsc();
    for (const Pair &q : pairs) {
      const float v = net.scoreFromParent(
          accs.data() + static_cast<size_t>(q.parent) * 2 * h,
          pboard[q.parent], prest[q.parent], q.board, q.rest);
      uint32_t bits;
      std::memcpy(&bits, &v, 4);
      checksum = checksum * 1000003 + bits;
    }
    const uint64_t c1 = __rdtsc();
    const double s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    best = std::min(best, s);
    best_tsc = std::min(best_tsc, c1 - c0);
  }
  std::printf("%zu leaves, checksum %016llx, best %.1f ns/leaf, %.0f TSC/leaf\n",
              pairs.size(), static_cast<unsigned long long>(checksum),
              1e9 * best / static_cast<double>(pairs.size()),
              static_cast<double>(best_tsc) / static_cast<double>(pairs.size()));
}
