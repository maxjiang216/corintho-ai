// Game and solver properties, checked on positions decoded from bytes.
//
// Shared by two drivers:
//   - tests/fuzz/fuzz_game.cpp: libFuzzer, coverage-guided, with ASan/UBSan
//   - tests/cpp/property_test.cpp: googletest, seeded random bytes (CI)
//
// Inputs are bytes, not positions: byte i picks legal move (b % n) at ply i,
// so every input decodes to a reachable position and a mutation of the input
// is a small change to the game. Unreachable states would give false failures
// (see bench/verify.cpp).
#ifndef FUZZ_PROPERTIES_H
#define FUZZ_PROPERTIES_H

#include <cstddef>
#include <cstdint>

#include <bitset>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "game.h"
#include "move.h"
#include "node.h"
#include "solver.h"
#include "trainmc.h"
#include "util.h"

namespace props {

/// @brief Positions with a horizon at most this are solved and checked
/// against minimax: P 11 keeps a fuzz iteration under a few milliseconds
constexpr int32_t kSolveMaxP = 15;

using Memo = std::map<std::pair<uint64_t, uint64_t>, int32_t>;

/// @brief Plain minimax with memoized exact values: no bounds, no ordering
/// (as in tests/cpp/solver_test.cpp)
inline int32_t minimax(const Game &game, Memo &memo) {
  std::pair<uint64_t, uint64_t> key;
  game.key(key.first, key.second);
  const auto found = memo.find(key);
  if (found != memo.end())
    return found->second;
  std::bitset<kNumMoves> legal;
  const bool lines = game.getLegalMoves(legal);
  int32_t best = lines ? -1 : 0;
  if (legal.any()) {
    best = -2;
    for (int32_t m = 0; m < kNumMoves; ++m) {
      if (!legal[m])
        continue;
      Game child = game;
      child.doMove(m);
      best = std::max(best, -minimax(child, memo));
    }
  }
  memo[key] = best;
  return best;
}

/// @brief The position under symmetry k, built the way writeSamples builds
/// a sample's symmetric copy: from the canonized state, player 0 to move
inline Game transform(const Game &game, int32_t k) {
  float state[kGameStateSize];
  game.writeGameState(state);
  int32_t board[4 * kBoardSize];
  for (int32_t j = 0; j < 4 * kBoardSize; ++j)
    board[j] = state[space_symmetries[k][j / 4] * 4 + j % 4] != 0.0F;
  int32_t pieces[6];
  for (int32_t i = 0; i < 6; ++i)
    pieces[i] = static_cast<int32_t>(state[4 * kBoardSize + i] * 4.0F + 0.5F);
  return Game{board, 0, pieces};
}

inline std::bitset<kNumMoves> toBitset(const MoveMask &mask) {
  std::bitset<kNumMoves> out;
  forEachMove(mask, [&](int32_t m) { out[m] = true; });
  return out;
}

/// @brief Every per-position property; returns "" or a description of the
/// first failure
inline std::string checkPosition(const Game &game, int32_t ply) {
  const std::string at = " at ply " + std::to_string(ply);

  // Differential: bitboard generator vs the frozen reference
  MoveMask mask;
  const bool lines = game.getLegalMoves(mask);
  std::bitset<kNumMoves> legal;
  const bool lines_bs = game.getLegalMoves(legal);
  std::bitset<kNumMoves> ref;
  const bool lines_ref = game.getLegalMovesReference(ref);
  if (lines != lines_ref || lines_bs != lines_ref)
    return "lines flag differs from reference" + at;
  if (legal != ref)
    return "legal moves differ from reference" + at;
  if (toBitset(mask) != legal)
    return "MoveMask and bitset overloads differ" + at;

  // Cheap line test agrees with the generator
  if (game.hasLine() != lines)
    return "hasLine() differs from getLegalMoves lines flag" + at;

  // Proven bound: at most 48 legal moves (util.h kMaxLegalMoves)
  if (static_cast<int32_t>(legal.count()) > kMaxLegalMoves)
    return "more than kMaxLegalMoves legal moves" + at;

  // Horizon: matches its definition from the public state
  float state[kGameStateSize];
  game.writeGameState(state);
  int32_t p = 0;
  for (int32_t s = 0; s < kBoardSize; ++s)
    p += (state[4 * s] + state[4 * s + 1] + state[4 * s + 2]) > 0.0F;
  int32_t on_board[3] = {};
  for (int32_t s = 0; s < kBoardSize; ++s)
    for (int32_t t = 0; t < 3; ++t)
      on_board[t] += state[4 * s + t] != 0.0F;
  int32_t reserve[3] = {};
  for (int32_t i = 0; i < 6; ++i) {
    const int32_t r =
        static_cast<int32_t>(state[4 * kBoardSize + i] * 4.0F + 0.5F);
    p += 2 * r;
    reserve[i % 3] += r;
  }
  if (game.horizon() != p)
    return "horizon() differs from its definition" + at;

  // Conservation: pieces are never removed, and a space holds at most one
  // of each type, so each type is on exactly as many spaces as were placed
  for (int32_t t = 0; t < 3; ++t)
    if (on_board[t] != 8 - reserve[t])
      return "piece type " + std::to_string(t) +
             " on_board != placed" + at;

  // Quiet positions: the line-free fast paths agree with the full generator
  if (!lines) {
    MoveMask quiet;
    game.getLegalMovesNoLines(quiet);
    if (toBitset(quiet) != legal)
      return "getLegalMovesNoLines differs" + at;
    const MoveMask makers = game.lineMakingMoves();
    for (int32_t m = 0; m < kNumMoves; ++m) {
      if (!legal[m])
        continue;
      Game child = game;
      child.doMove(m);
      if (makers.test(m) != child.hasLine())
        return "lineMakingMoves wrong for move " + std::to_string(m) + at;
    }
  }

  // Every legal move lowers the horizon by exactly what the rules say and
  // changes the key. A tower move empties one space and keeps the reserves:
  // P - 1. A placement takes one piece of its type from the mover's reserve
  // and fills its space if empty: P - 1 on an empty space, P - 2 on a stack.
  uint64_t kb, kr;
  game.key(kb, kr);
  for (int32_t m = 0; m < kNumMoves; ++m) {
    if (!legal[m])
      continue;
    Game child = game;
    child.doMove(m);
    const Move move{m};
    int32_t drop = 1;
    if (move.move_type() == Move::MoveType::kPlace) {
      const int32_t to = move.row_to() * 4 + move.col_to();
      const bool to_empty = state[4 * to] + state[4 * to + 1] +
                                state[4 * to + 2] ==
                            0.0F;
      drop = to_empty ? 1 : 2;
    }
    if (child.horizon() != game.horizon() - drop)
      return "move " + std::to_string(m) + " lowers horizon by " +
             std::to_string(game.horizon() - child.horizon()) + ", not " +
             std::to_string(drop) + at;
    // The child's state is canonized for the opponent: the mover's reserves
    // are its entries 3-5
    float after[kGameStateSize];
    child.writeGameState(after);
    for (int32_t t = 0; t < 3; ++t) {
      const float used = move.move_type() == Move::MoveType::kPlace &&
                                 move.piece_type() == t
                             ? 0.25F
                             : 0.0F;
      if (after[4 * kBoardSize + 3 + t] != state[4 * kBoardSize + t] - used ||
          after[4 * kBoardSize + t] != state[4 * kBoardSize + 3 + t])
        return "move " + std::to_string(m) + " changes reserves wrongly" + at;
    }
    uint64_t cb, cr;
    child.key(cb, cr);
    if (cb == kb && cr == kr)
      return "move " + std::to_string(m) + " leaves key unchanged" + at;
  }

  // Metamorphic: the rules commute with all 8 board symmetries
  for (int32_t k = 0; k < kNumSymmetries; ++k) {
    const Game sym = transform(game, k);
    std::bitset<kNumMoves> expected;
    const bool sym_lines = sym.getLegalMoves(expected);
    if (sym_lines != lines)
      return "lines flag not symmetric under " + std::to_string(k) + at;
    for (int32_t j = 0; j < kNumMoves; ++j)
      if (expected[j] != legal[move_symmetries[k][j]])
        return "symmetry " + std::to_string(k) + " move " +
               std::to_string(j) + " mismatch" + at;
  }
  return "";
}

/// @brief Solver properties for an endgame: exact vs minimax, the same
/// result with a warm table, and invariant under symmetry
inline std::string checkSolver(const Game &game, Solver &solver, Memo &memo,
                               int32_t ply) {
  const std::string at = " at ply " + std::to_string(ply);
  solver.clear();
  const int32_t cold = solver.solve(game, UINT64_MAX);
  const int32_t exact = minimax(game, memo);
  if (cold != exact)
    return "solver " + std::to_string(cold) + " vs minimax " +
           std::to_string(exact) + at;
  // Warm table (left over from the cold solve)
  if (solver.solve(game, UINT64_MAX) != exact)
    return "solver with warm table changed result" + at;
  for (int32_t k = 0; k < kNumSymmetries; ++k) {
    solver.clear();
    if (solver.solve(transform(game, k), UINT64_MAX) != exact)
      return "solver result not symmetric under " + std::to_string(k) + at;
  }

  // After a win, the table's move is the winning move the solve proved
  solver.clear();
  solver.solve(game, UINT64_MAX);
  const uint64_t full_nodes = solver.nodes();
  if (exact == 1) {
    const int32_t m = solver.tableMove(game);
    std::bitset<kNumMoves> legal;
    game.getLegalMoves(legal);
    if (m < 0 || !legal[m])
      return "won, but tableMove " + std::to_string(m) + " is not legal" + at;
    Game child = game;
    child.doMove(m);
    if (minimax(child, memo) != -1)
      return "won, but tableMove " + std::to_string(m) + " does not win" + at;
  }

  // A capped solve that gives up must leave nothing wrong in the table, and
  // one that answers must answer exactly
  const uint64_t caps[] = {1, 2, 7, full_nodes / 3, full_nodes / 2,
                           full_nodes - 1};
  for (const uint64_t cap : caps) {
    if (cap == 0)
      continue;
    solver.clear();
    const int32_t capped = solver.solve(game, cap);
    if (capped != Solver::kUnknown && capped != exact)
      return "capped solve (" + std::to_string(cap) + " nodes) answered " +
             std::to_string(capped) + ", exact " + std::to_string(exact) + at;
    if (solver.solve(game, UINT64_MAX) != exact)
      return "solve after a capped solve (" + std::to_string(cap) +
             " nodes) is wrong" + at;
  }

  // playOut: a legal line, every step valued exactly, ending the game
  std::vector<Solver::LineStep> line;
  solver.clear();
  if (!solver.playOut(game, UINT64_MAX, line))
    return "playOut failed without a node cap" + at;
  Game cur = game;
  int32_t expect = exact;
  for (size_t i = 0; i < line.size(); ++i) {
    const std::string step = " (playOut step " + std::to_string(i) + ")";
    uint64_t ab, ar, bb, br;
    line[i].game.key(ab, ar);
    cur.key(bb, br);
    if (ab != bb || ar != br)
      return "playOut step is not the position reached" + step + at;
    if (line[i].value != expect || minimax(cur, memo) != expect)
      return "playOut value " + std::to_string(line[i].value) +
             ", expected " + std::to_string(expect) + step + at;
    std::bitset<kNumMoves> legal;
    cur.getLegalMoves(legal);
    if (line[i].move < 0 || !legal[line[i].move])
      return "playOut move is not legal" + step + at;
    cur.doMove(line[i].move);
    if (minimax(cur, memo) != -expect)
      return "playOut move gives up the value" + step + at;
    expect = -expect;
  }
  std::bitset<kNumMoves> last;
  const bool last_lines = cur.getLegalMoves(last);
  if (last.any())
    return "playOut line does not end the game" + at;
  if ((last_lines ? -1 : 0) != expect)
    return "playOut line ends in the wrong result" + at;
  return "";
}

/// @brief Positions with a horizon at most this get an MCTS search whose
/// tree is checked node by node
constexpr int32_t kSearchMaxP = 20;

/// @brief The exact value of a position for the side to move, or
/// Solver::kUnknown: minimax where it is cheap, else the solver (which
/// checkSolver holds to minimax)
inline int32_t exactValue(const Game &game, Solver &solver, Memo &memo) {
  if (game.horizon() <= kSolveMaxP)
    return minimax(game, memo);
  solver.clear();
  return solver.solve(game, 2000000);
}

/// @brief MCTS properties: search from the position with random network
/// outputs, then walk the whole tree. Every child is its parent after the
/// edge's move, terminal() agrees with the rules, and every known result
/// (terminal or deduced) is the exact value.
/// @param seed Drives the random evaluations and whether the node solver
/// (entry 15) is on
inline std::string checkSearch(const Game &game, uint32_t seed, Solver &solver,
                               Memo &memo, int32_t ply) {
  const std::string at = " at ply " + std::to_string(ply);
  std::bitset<kNumMoves> root_legal;
  game.getLegalMoves(root_legal);
  if (root_legal.none())
    return "";  // TrainMC is never given a finished game
  std::mt19937 rng{seed};
  constexpr int32_t kBatch = 4;
  float to_eval[kBatch * kGameStateSize];
  // The web app constructor: the position as its canonized state, player 0
  float state[kGameStateSize];
  game.writeGameState(state);
  int32_t board[4 * kBoardSize];
  for (int32_t j = 0; j < 4 * kBoardSize; ++j)
    board[j] = state[j] != 0.0F;
  int32_t pieces[6];
  for (int32_t i = 0; i < 6; ++i)
    pieces[i] = static_cast<int32_t>(state[4 * kBoardSize + i] * 4.0F + 0.5F);
  TrainMC mc{&rng, to_eval, 200, kBatch, 1.0F, 0.25F, board, 0, pieces};
  if ((seed & 1) != 0)
    mc.set_node_solver(kSolveMaxP, 100000);
  std::uniform_real_distribution<float> unit(0.0F, 1.0F);
  float eval[kBatch];
  float probs[kBatch * kNumMoves];
  bool done = mc.doIteration(nullptr, nullptr);
  for (int32_t guard = 0; !done && guard < 10000; ++guard) {
    const int32_t n = mc.num_requests();
    for (int32_t i = 0; i < n; ++i)
      eval[i] = 2.0F * unit(rng) - 1.0F;
    for (int32_t i = 0; i < n; ++i) {
      float sum = 0.0F;
      for (int32_t j = 0; j < kNumMoves; ++j)
        sum += probs[i * kNumMoves + j] = unit(rng);
      for (int32_t j = 0; j < kNumMoves; ++j)
        probs[i * kNumMoves + j] /= sum;
    }
    done = mc.doIteration(eval, probs);
  }
  if (!done)
    return "search did not finish in 10000 iterations" + at;

  std::vector<const Node *> stack{mc.root()};
  while (!stack.empty()) {
    const Node *node = stack.back();
    stack.pop_back();
    const Game &g = node->get_game();
    const std::string where = " (node depth " +
                              std::to_string(node->depth()) + ")" + at;
    std::bitset<kNumMoves> legal;
    const bool lines = g.getLegalMoves(legal);
    if (node->terminal() != legal.none())
      return "terminal() disagrees with the rules" + where;
    if (legal.none() && node->result() != (lines ? kResultLoss : kResultDraw))
      return "terminal result " + std::to_string(node->result()) +
             " is wrong" + where;
    if (node->known()) {
      const int32_t v = exactValue(g, solver, memo);
      const int32_t claimed = node->won() ? 1 : node->lost() ? -1 : 0;
      if (v != Solver::kUnknown && v != claimed)
        return "node claims " + std::to_string(claimed) + " (result " +
               std::to_string(node->result()) + "), exact " +
               std::to_string(v) + where;
    }
    for (const Node *c = node->first_child(); c != nullptr;
         c = c->next_sibling()) {
      if (c->parent() != node)
        return "child's parent pointer is wrong" + where;
      const int32_t m = c->child_id();  // the move ID, not an edge index
      if (!legal[m])
        return "child edge move " + std::to_string(m) + " is illegal" + where;
      Game expect = g;
      expect.doMove(m);
      uint64_t eb, er, cb, cr;
      expect.key(eb, er);
      c->get_game().key(cb, cr);
      if (eb != cb || er != cr)
        return "child is not its parent after move " + std::to_string(m) +
               where;
      stack.push_back(c);
    }
  }
  return "";
}

/// @brief Whether the side to move has a move that wins at once: after it
/// the opponent has no legal move while a line stands
inline bool winsAtOnce(const Game &game) {
  MoveMask legal;
  game.getLegalMoves(legal);
  bool wins = false;
  forEachMove(legal, [&](int32_t m) {
    if (wins)
      return;
    Game child = game;
    child.doMove(m);
    MoveMask replies;
    wins = child.getLegalMoves(replies) && !replies.any();
  });
  return wins;
}

/// @brief How the decoder picks among legal moves (input byte 0, mod 3)
/// @details Measured over 500 games each (pinned P-core, -O2): random play
/// has lines standing in 15% of positions but reaches P <= 15 only 0.2
/// times a game; quiet play (skip line-making moves when another exists)
/// reaches it 3.3 times a game but has lines in only 3%; safe play (skip
/// moves the opponent answers with an immediate win) has lines in 19%, at
/// 0.36 ms a game. Filtering with the solver at a 1k or 10k node cap, or
/// looking 4 plies ahead, cost 160-1400x as much for no more coverage.
enum class Mode { kRandom, kQuiet, kSafe };

/// @brief Decode bytes into a game, calling check(game, ply, byte) on every
/// position along it until one returns an error
/// @details Byte 0 picks the Mode, byte i + 1 the move at ply i: a
/// filtered set of legal moves when the filter leaves any, else all.
/// `byte` is the input byte for this ply (its index when past the end), a
/// seed for checks that need randomness.
template <typename F>
std::string walkInput(const uint8_t *data, size_t size, F check) {
  if (size == 0)
    return "";
  const auto mode = static_cast<Mode>(data[0] % 3);
  ++data;
  --size;
  Game game;
  for (size_t ply = 0;; ++ply) {
    const uint32_t byte =
        ply < size ? data[ply] : static_cast<uint32_t>(ply);
    const std::string err = check(game, static_cast<int32_t>(ply), byte);
    if (!err.empty())
      return err;
    if (ply >= size)
      return "";
    MoveMask legal;
    const bool lines = game.getLegalMoves(legal);
    MoveMask keep{};
    if (mode == Mode::kQuiet && !lines) {
      const MoveMask makers = game.lineMakingMoves();
      keep = MoveMask{legal.lo & ~makers.lo, legal.hi & ~makers.hi};
    } else if (mode == Mode::kSafe) {
      forEachMove(legal, [&](int32_t m) {
        Game child = game;
        child.doMove(m);
        if (!winsAtOnce(child))
          keep.set(m);
      });
    }
    if (keep.any())
      legal = keep;
    const int32_t n = legal.count();
    if (n == 0)
      return "";
    int32_t pick = data[ply] % n;
    int32_t chosen = -1;
    forEachMove(legal, [&](int32_t m) {
      if (pick-- == 0)
        chosen = m;
    });
    game.doMove(chosen);
  }
}

/// @brief Every rules, solver and MCTS property along the decoded game
/// @param memo Minimax memo, reusable across inputs (positions are keyed
/// exactly)
inline std::string checkInput(const uint8_t *data, size_t size, Solver &solver,
                              Memo &memo) {
  return walkInput(data, size, [&](const Game &game, int32_t ply,
                                   uint32_t byte) {
    std::string err = checkPosition(game, ply);
    if (err.empty() && game.horizon() <= kSolveMaxP)
      err = checkSolver(game, solver, memo, ply);
    if (err.empty() && game.horizon() <= kSearchMaxP)
      err = checkSearch(game, byte * 2654435761U + static_cast<uint32_t>(ply),
                        solver, memo, ply);
    return err;
  });
}

}  // namespace props

#endif
