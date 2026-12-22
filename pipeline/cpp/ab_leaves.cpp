// Positions the search evaluates (its leaves), labelled, to measure leaf
// evaluators where they are used (worklog 2026-09-25-nn-architectures,
// entry 34).
//
//   ab_leaves --small NET.bin --play SPEC --cls "c0 ... c33" --out OUT.npy
//             [--positions 50000] [--rate 0.002] [--per-move 2]
//             [--depth 5] [--label-depth 7] [--threads 18] [--seed 1]
//             [--opening 4] [--solve-p 27] [--min-p 20]
//
// Games: --opening random moves, then both sides play SPEC ("small" or
// "crafted:PATH", as ab_duel) at --depth. During each move's search every
// leaf evaluation is sampled with probability --rate (at most --per-move
// kept per move, P >= --min-p). Each kept leaf is labelled by a search of
// its own with the int8 network NET.bin at --label-depth (independent of
// the crafted features), and solved exactly if P <= --solve-p.
//
// Output: ab_selfplay's 76 columns (70 inputs x 4, search value, outcome
// NaN, exact or NaN, P, game, ply), so arch/ loaders read it unchanged.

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
#include "npy.h"
#include "small_net.h"
#include "solver.h"
#include "util.h"

namespace {

using ab::AlphaBeta;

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

float searchValue(float score) {
  if (std::abs(score) > 1.5F) return score > 0 ? 1.0F : -1.0F;
  return std::tanh(score / SmallNet::kScoreScale);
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
  if (cls.size() != 34 || a.str("out").empty()) {
    std::fprintf(stderr, "need --cls (34 classes) and --out\n");
    return 2;
  }
  const SmallNet small{a.str("small")};
  const std::string spec = a.str("play", "small");
  std::unique_ptr<CraftedNet> crafted;
  if (spec.rfind("crafted:", 0) == 0)
    crafted = std::make_unique<CraftedNet>(spec.substr(8), cls);
  else if (spec != "small") {
    std::fprintf(stderr, "bad --play %s\n", spec.c_str());
    return 2;
  }
  const int64_t positions = static_cast<int64_t>(a.num("positions", 50000));
  const double rate = a.num("rate", 0.002);
  const int32_t per_move = static_cast<int32_t>(a.num("per-move", 2));
  const int32_t depth = static_cast<int32_t>(a.num("depth", 5));
  const int32_t label_depth = static_cast<int32_t>(a.num("label-depth", 7));
  const int32_t threads = static_cast<int32_t>(a.num("threads", 18));
  const uint32_t seed = static_cast<uint32_t>(a.num("seed", 1));
  const int32_t opening = static_cast<int32_t>(a.num("opening", 4));
  const int32_t solve_p = static_cast<int32_t>(a.num("solve-p", 27));
  const int32_t min_p = static_cast<int32_t>(a.num("min-p", 20));

  NpyWriter out{a.str("out"), 76};
  std::mutex out_mutex;
  std::atomic<int64_t> written{0};
  std::atomic<int32_t> next_game{0};

  auto worker = [&]() {
    AlphaBeta player{small, 20}, labeller{small, 20};
    std::vector<Game> sampled;
    std::mt19937_64 rng;
    std::uniform_real_distribution<double> u{0, 1};
    if (crafted) {
      const CraftedNet *e = crafted.get();
      player.setLeafEval([&, e](const Game &g) {
        if (u(rng) < rate) sampled.push_back(g);
        return e->score(g);
      });
    } else {
      // the int8 network, from scratch (the incremental path has no hook)
      player.setLeafEval([&](const Game &g) {
        if (u(rng) < rate) sampled.push_back(g);
        float x[kGameStateSize];
        g.writeGameState(x);
        uint8_t st[kGameStateSize];
        for (int32_t i = 0; i < kGameStateSize; ++i)
          st[i] = static_cast<uint8_t>(x[i] * 4.0F + 0.5F);
        return small.scoreInt8(st);
      });
    }
    Solver solver{20};
    std::vector<float> rows;
    while (written.load() < positions) {
      const int32_t gi = next_game++;
      rng.seed(seed * 1000003ULL + static_cast<uint64_t>(gi));
      Game game;
      bool over = false;  // random openings can make a line nobody breaks
      for (int32_t i = 0; i < opening && !over; ++i) {
        MoveMask legal;
        game.getLegalMoves(legal);
        std::vector<int32_t> ms;
        forEachMove(legal, [&](int32_t m) { ms.push_back(m); });
        if (ms.empty())
          over = true;
        else
          game.doMove(ms[rng() % ms.size()]);
      }
      if (over) continue;
      for (int32_t ply = opening;; ++ply) {
        MoveMask legal;
        game.getLegalMoves(legal);
        if (!legal.any() || game.horizon() <= solve_p) break;
        sampled.clear();
        const int32_t move = player.choose(game, 1e30, depth).move;
        std::shuffle(sampled.begin(), sampled.end(), rng);
        int32_t kept = 0;
        for (const Game &leaf : sampled) {
          if (kept >= per_move) break;
          const int32_t p = leaf.horizon();
          if (p < min_p) continue;
          float row[76];
          float x[kGameStateSize];
          leaf.writeGameState(x);
          for (int32_t i = 0; i < 70; ++i)
            row[i] = std::round(x[i] * 4.0F);
          row[70] = searchValue(labeller.choose(leaf, 1e30, label_depth).score);
          row[71] = NAN;
          row[72] = NAN;
          if (p <= solve_p) {
            const int32_t r = solver.solve(leaf, 5000000);
            if (r != Solver::kUnknown) row[72] = static_cast<float>(r);
          }
          row[73] = static_cast<float>(p);
          row[74] = static_cast<float>(gi);
          row[75] = static_cast<float>(ply);
          rows.insert(rows.end(), row, row + 76);
          ++kept;
        }
        game.doMove(move);
      }
      if (!rows.empty()) {
        std::lock_guard<std::mutex> lock(out_mutex);
        const int64_t n = static_cast<int64_t>(rows.size() / 76);
        out.append(rows.data(), n);
        const int64_t w = written += n;
        if (gi % 50 == 0)
          std::fprintf(stderr, "game %d: %lld leaves\n", gi,
                       static_cast<long long>(w));
        rows.clear();
      }
    }
  };
  std::vector<std::thread> pool;
  for (int32_t i = 0; i < threads; ++i) pool.emplace_back(worker);
  for (std::thread &t : pool) t.join();
  out.close();
  std::printf("%lld leaves -> %s\n", static_cast<long long>(written.load()),
              a.str("out").c_str());
  return 0;
}
