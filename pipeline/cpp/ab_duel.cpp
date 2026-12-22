// Alpha-beta against alpha-beta with different leaf evaluators, at equal
// search (worklog 2026-09-25-nn-architectures, entry 34).
//
//   ab_duel --small NET.bin --a SPEC --b SPEC --cls "c0 c1 ... c33"
//           [--depth 5] [--seconds 1e30] [--games 400] [--threads 16]
//           [--opening 4] [--solve-p 27] [--seed 1]
//   ab_duel --check DATA.npy --b SPEC --small NET.bin --cls ... [--rows 5]
//
// SPEC: "small" (the int8 network NET.bin, incremental, as in self-play) or
// "crafted:PATH" (cpp/crafted_eval.h, float, features from scratch at every
// leaf), either with an optional "+qN" suffix: line threats at the leaves
// (AlphaBeta::setQuiesce; 1 wins only, 2 search). Both sides search to --depth (and/or --seconds per move) with the
// same engine settings. Openings: --opening random legal moves, each opening
// played twice with colours swapped; games adjudicated by the exact solver
// at P <= --solve-p, as ab_match. Per-game lines on stderr ("game N: a S"),
// for paired comparison; the summary on stdout.
// --check: tanh values of the first --rows positions with P >= 20 of an
// ab_selfplay file, to compare with PyTorch.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "alphabeta.h"
#include "crafted_eval.h"
#include "game.h"
#include "small_net.h"
#include "solver.h"
#include "util.h"

namespace {

using ab::AlphaBeta;
using ab::Clock;
using ab::since;

struct Args {
  std::map<std::string, std::string> kv;
  Args(int argc, char **argv) {
    for (int i = 1; i + 1 < argc; i += 2)
      kv[std::string(argv[i]).substr(2)] = argv[i + 1];
  }
  std::string str(const char *k, const char *d = "") const {
    auto it = kv.find(k);
    return it == kv.end() ? d : it->second;
  }
  double num(const char *k, double d) const {
    auto it = kv.find(k);
    return it == kv.end() ? d : std::atof(it->second.c_str());
  }
};

/// A spec's "+qN" suffix: AlphaBeta::setQuiesce(N), else -1 (AB_QUIESCE)
int32_t quiesceOf(std::string &spec) {
  const size_t at = spec.rfind("+q");
  if (at == std::string::npos) return -1;
  const int32_t q = std::atoi(spec.c_str() + at + 2);
  spec.resize(at);
  return q;
}

std::unique_ptr<CraftedNet> loadSpec(std::string spec,
                                     const std::vector<int8_t> &cls) {
  quiesceOf(spec);
  if (spec == "small") return nullptr;
  if (spec.rfind("crafted:", 0) == 0)
    return std::make_unique<CraftedNet>(spec.substr(8), cls);
  std::fprintf(stderr, "bad spec %s\n", spec.c_str());
  std::exit(2);
}

int check(const Args &a, const CraftedNet &net) {
  FILE *f = std::fopen(a.str("check").c_str(), "rb");
  char hdr[128];
  if (!f || std::fread(hdr, 1, 128, f) != 128) return 1;
  const int rows = static_cast<int>(a.num("rows", 5));
  std::vector<float> row(76);
  for (int n = 0; n < rows && std::fread(row.data(), 4, 76, f) == 76;) {
    if (row[73] < 20) continue;
    int32_t board[64], pieces[6];
    for (int i = 0; i < 64; ++i) board[i] = row[i] != 0;
    for (int i = 0; i < 6; ++i) pieces[i] = static_cast<int32_t>(row[64 + i]);
    const Game g{board, 0, pieces};
    std::printf("%.6f\n", net.value(g));
    ++n;
  }
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  const Args a(argc, argv);
  std::vector<int8_t> cls;
  {
    std::istringstream in(a.str("cls"));
    int c;
    while (in >> c) cls.push_back(static_cast<int8_t>(c));
  }
  if (cls.size() != 34) {
    std::fprintf(stderr, "--cls needs 34 classes\n");
    return 2;
  }
  const SmallNet small{a.str("small")};
  const auto eval_a = loadSpec(a.str("a", "small"), cls);
  const auto eval_b = loadSpec(a.str("b", "small"), cls);
  if (!a.str("check").empty()) return check(a, *eval_b);

  const int32_t games = static_cast<int32_t>(a.num("games", 400));
  const int32_t threads = static_cast<int32_t>(a.num("threads", 16));
  const int32_t depth = static_cast<int32_t>(a.num("depth", 5));
  const double seconds = a.num("seconds", 1e30);
  const int32_t opening = static_cast<int32_t>(a.num("opening", 4));
  const int32_t solve_p = static_cast<int32_t>(a.num("solve-p", 27));
  const uint32_t seed = static_cast<uint32_t>(a.num("seed", 1));
  std::vector<float> score(games, 0.0F);
  std::vector<double> secs_a(games), secs_b(games);
  std::vector<int32_t> moves_a(games), moves_b(games);
  std::atomic<int32_t> next{0};
  std::mutex print_mutex;
  const auto t0 = Clock::now();

  auto worker = [&]() {
    AlphaBeta ab_a{small, 20}, ab_b{small, 20};
    {
      std::string sa = a.str("a", "small"), sb = a.str("b", "small");
      const int32_t qa = quiesceOf(sa), qb = quiesceOf(sb);
      if (qa >= 0) ab_a.setQuiesce(qa);
      if (qb >= 0) ab_b.setQuiesce(qb);
    }
    if (eval_a) {
      const CraftedNet *e = eval_a.get();
      ab_a.setLeafEval([e](const Game &g) { return e->score(g); });
    }
    if (eval_b) {
      const CraftedNet *e = eval_b.get();
      ab_b.setLeafEval([e](const Game &g) { return e->score(g); });
    }
    Solver solver{20};
    for (int32_t g; (g = next++) < games;) {
      std::mt19937 open_rng{seed * 100003U + static_cast<uint32_t>(g / 2)};
      Game game;
      for (int32_t i = 0; i < opening; ++i) {
        MoveMask legal;
        game.getLegalMoves(legal);
        std::vector<int32_t> ms;
        forEachMove(legal, [&](int32_t m) { ms.push_back(m); });
        if (ms.empty()) break;  // a line nobody can break: scored below
        game.doMove(ms[open_rng() % ms.size()]);
      }
      const int32_t a_side = g % 2;  // 0: A moves first after the opening
      for (int32_t ply = 0;; ++ply) {
        MoveMask legal;
        const bool lines = game.getLegalMoves(legal);
        const bool a_to_move = (ply % 2) == a_side;
        if (!legal.any()) {
          const float mover = lines ? 0.0F : 0.5F;
          score[g] = a_to_move ? mover : 1.0F - mover;
          break;
        }
        if (game.horizon() <= solve_p) {
          int32_t r = solver.solve(game, 5000000);
          if (r == Solver::kUnknown) r = solver.solve(game, 100000000);
          const float mover =
              r == Solver::kUnknown ? 0.5F : (static_cast<float>(r) + 1) / 2;
          score[g] = a_to_move ? mover : 1.0F - mover;
          break;
        }
        const auto t = Clock::now();
        AlphaBeta &ab = a_to_move ? ab_a : ab_b;
        const int32_t move = ab.choose(game, seconds, depth).move;
        (a_to_move ? secs_a : secs_b)[g] += since(t);
        ++(a_to_move ? moves_a : moves_b)[g];
        game.doMove(move);
      }
      std::lock_guard<std::mutex> lock(print_mutex);
      std::fprintf(stderr,
                   "game %d: a %.1f (a %s), a %.3f s/move, b %.3f s/move, "
                   "%.0f s\n",
                   g, score[g], a_side == 0 ? "first" : "second",
                   secs_a[g] / std::max(1, moves_a[g]),
                   secs_b[g] / std::max(1, moves_b[g]), since(t0));
    }
  };
  std::vector<std::thread> pool;
  for (int32_t i = 0; i < threads; ++i) pool.emplace_back(worker);
  for (std::thread &t : pool) t.join();

  double total = 0, sa = 0, sb = 0;
  int32_t w = 0, d = 0, l = 0, ma = 0, mb = 0;
  for (int32_t g = 0; g < games; ++g) {
    total += score[g];
    w += score[g] == 1.0F;
    d += score[g] == 0.5F;
    l += score[g] == 0.0F;
    sa += secs_a[g];
    sb += secs_b[g];
    ma += moves_a[g];
    mb += moves_b[g];
  }
  int32_t pa = 0, pb = 0, ps = 0;
  for (int32_t g = 0; g + 1 < games; g += 2) {
    const float s = score[g] + score[g + 1];
    pa += s > 1.0F;
    pb += s < 1.0F;
    ps += s == 1.0F;
  }
  // standard error from the pairs (each opening's two games together)
  double m = 0, v = 0;
  const int32_t np = games / 2;
  for (int32_t g = 0; g + 1 < games; g += 2) m += (score[g] + score[g + 1]) / 2;
  m /= std::max(1, np);
  for (int32_t g = 0; g + 1 < games; g += 2) {
    const double x = (score[g] + score[g + 1]) / 2 - m;
    v += x * x;
  }
  const double se = std::sqrt(v / std::max(1, np - 1) / std::max(1, np));
  std::printf("A %s vs B %s, depth %d: A %d-%d-%d (score %.3f +- %.3f)\n",
              a.str("a", "small").c_str(), a.str("b", "small").c_str(),
              depth, w, d, l, total / games, se);
  std::printf("pairs won by A %d, by B %d, split %d; A %.3f s/move, B %.3f "
              "s/move\n",
              pa, pb, ps, sa / std::max(1, ma), sb / std::max(1, mb));
  return 0;
}
