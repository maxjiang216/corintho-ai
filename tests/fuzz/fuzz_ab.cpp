// libFuzzer driver for the alpha-beta engine (pipeline/cpp/alphabeta.h).
// Not in CI: it needs a network file. Build and run with
// SAN=fuzzer,address,undefined tests/fuzz/run_ab.sh; the network is AB_NET,
// by default pipeline/runs/ab-1/gen_44/net.bin.
//
// At every decoded position, fixed-depth searches (depths 1-4, one engine
// reused across positions as in a match) must give:
//   - a legal move;
//   - sound forced results: a score beyond +-1.5 comes only from game ends,
//     so a claimed win must be a win (and the move a winning move), a
//     claimed loss a loss;
//   - true distances: a claimed win at ply p (score kMate - 0.01 p) must be
//     forcible within p plies.
// The engine's own self-checks are on: AB_CHECK_LINES always,
// AB_CHECK_INCREMENTAL for one input in four.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "alphabeta.h"
#include "properties.h"
#include "small_net.h"
#include "solver.h"

namespace {

/// Whether the side to move can force a win within `plies` plies
bool winsWithin(const Game &game, int32_t plies) {
  if (plies <= 0)
    return false;
  MoveMask legal;
  game.getLegalMoves(legal);
  bool wins = false;
  forEachMove(legal, [&](int32_t m) {
    if (wins)
      return;
    Game child = game;
    child.doMove(m);
    MoveMask replies;
    const bool lines = child.getLegalMoves(replies);
    if (!replies.any()) {
      wins = lines;
      return;
    }
    if (plies < 3)
      return;
    bool all_lose = true;
    forEachMove(replies, [&](int32_t r) {
      if (!all_lose)
        return;
      Game grandchild = child;
      grandchild.doMove(r);
      all_lose = winsWithin(grandchild, plies - 2);
    });
    wins = all_lose;
  });
  return wins;
}

/// Claims are checked directly up to this many plies (the bounded search
/// grows quickly), by the solver beyond
constexpr int32_t kMaxMateCheck = 7;

std::string checkAb(ab::AlphaBeta &engine, Solver &solver, const Game &game,
                    int32_t ply) {
  MoveMask legal;
  game.getLegalMoves(legal);
  if (!legal.any())
    return "";
  for (int32_t depth = 1; depth <= 4; ++depth) {
    const std::string at = " at depth " + std::to_string(depth) + ", ply " +
                           std::to_string(ply);
    const ab::AlphaBeta::Result r = engine.choose(game, 1e30, depth);
    if (r.move < 0 || !legal.test(r.move))
      return "illegal move " + std::to_string(r.move) + at;
    if (std::abs(r.score) <= 1.5F)
      continue;
    const bool win = r.score > 0;
    // The game ends p plies below the root: kMate - 0.01 p for the winner
    const int32_t p = static_cast<int32_t>(
        std::lround((2.0F - std::abs(r.score)) / 0.01F));
    const std::string claim = std::string{win ? "win" : "loss"} + " in " +
                              std::to_string(p) + " plies (score " +
                              std::to_string(r.score) + ")";
    if (p <= kMaxMateCheck) {
      // Direct: the distance, and with it the result
      if (win && !winsWithin(game, p))
        return "claims a " + claim + ", none that fast" + at;
      if (win) {
        Game child = game;
        child.doMove(r.move);
        MoveMask replies;
        const bool lines = child.getLegalMoves(replies);
        bool all_lose = replies.any() || lines;
        forEachMove(replies, [&](int32_t m) {
          Game grandchild = child;
          grandchild.doMove(m);
          all_lose = all_lose && winsWithin(grandchild, p - 2);
        });
        if (!all_lose)
          return "claims a " + claim + ", but move " +
                 std::to_string(r.move) + " does not force it" + at;
      } else {
        bool all_lose = true;
        forEachMove(legal, [&](int32_t m) {
          Game child = game;
          child.doMove(m);
          all_lose = all_lose && winsWithin(child, p - 1);
        });
        if (!all_lose)
          return "claims a " + claim + ", but a move survives longer" + at;
      }
      continue;
    }
    // Too long to check directly: the result only, when the solver is cheap
    solver.clear();
    const int32_t exact = solver.solve(game, 200000);
    if (exact != Solver::kUnknown && exact != (win ? 1 : -1))
      return "claims a " + claim + ", exact " + std::to_string(exact) + at;
  }
  return "";
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  static const SmallNet net{[] {
    const char *path = std::getenv("AB_NET");
    return std::string{path != nullptr ? path
                                       : "pipeline/runs/ab-1/gen_44/net.bin"};
  }()};
  // The engine reads its options from the environment when constructed.
  // The incremental self-check makes searches 3.4x slower, so it is on for
  // one input in four.
  setenv("AB_CHECK_LINES", "1", 0);
  setenv("AB_CHECK_INCREMENTAL", "1", 1);
  static ab::AlphaBeta checked{net, 16};
  unsetenv("AB_CHECK_INCREMENTAL");
  static ab::AlphaBeta fast{net, 16};
  static Solver solver{18};
  // Byte 0 mod 3 is the decoder's mode; the next digit picks the engine
  ab::AlphaBeta &engine = size > 0 && data[0] / 3 % 4 == 0 ? checked : fast;
  const std::string err = props::walkInput(
      data, size, [&](const Game &game, int32_t ply, uint32_t) {
        return checkAb(engine, solver, game, ply);
      });
  if (!err.empty()) {
    std::fprintf(stderr, "PROPERTY FAILED: %s\n", err.c_str());
    std::abort();
  }
  return 0;
}
