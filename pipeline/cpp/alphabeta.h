// Alpha-beta search with a small value network (worklog
// 2026-09-25-nn-architectures, entries 22-23), shared by ab_match and
// ab_selfplay (entry 25).
#ifndef PIPELINE_ALPHABETA_H
#define PIPELINE_ALPHABETA_H

#include <algorithm>
#include <functional>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

#include "game.h"
#include "move.h"
#include "small_net.h"
#include "util.h"

#ifdef AB_PROFILE
#include <x86intrin.h>
// Cycles by part of an alpha-beta node (worklog entry 22): move generation,
// network evaluation, move ordering, child setup; and counts
// 8: interior accumulator update, 9: key + table probe
inline thread_local uint64_t g_prof[10];
// Cutoffs by remaining depth (0-15): nodes expanded, nodes cut off, cut by
// the first move tried, moves tried before the cut, and the cutting move's
// ordering class (key >> 60: 0 history, 1 quiet, 2 line-making, 3 table)
struct OrderStats {
  uint64_t expanded[16], cut[16], cut_first[16], tried[16], by_class[16][4];
};
inline thread_local OrderStats g_order{};
#define PROF_START(v) const uint64_t v = __rdtsc()
#define PROF_ADD(i, v) (g_prof[i] += __rdtsc() - (v))
#else
#define PROF_START(v) ((void)0)
#define PROF_ADD(i, v) ((void)0)
#endif

namespace ab {

using Clock = std::chrono::steady_clock;
inline double since(Clock::time_point t) {
  return std::chrono::duration<double>(Clock::now() - t).count();
}

/// The small network's search score on a position: int8 (AB_FLOAT=1: float)
inline float evaluate(const SmallNet &net, const Game &game) {
  static const bool use_float =
      std::getenv("AB_FLOAT") != nullptr && std::atoi(std::getenv("AB_FLOAT"));
  float x[kGameStateSize];
  game.writeGameState(x);
  uint8_t state[kGameStateSize];
  for (int32_t i = 0; i < kGameStateSize; ++i)
    state[i] = static_cast<uint8_t>(x[i] * 4.0F + 0.5F);
  return use_float ? net.scoreFloat(state) : net.scoreInt8(state);
}

/// Iterative-deepening negamax with a transposition table
class AlphaBeta {
 public:
  AlphaBeta(const SmallNet &net, int32_t log2_table)
      : net_{net},
        table_(size_t{1} << log2_table), mask_{(uint64_t{1} << log2_table) -
                                               1} {}

  struct Result {
    int32_t move, depth;
    float score;
    uint64_t nodes;
  };

  /// The best move by iterative deepening, within `seconds` and up to
  /// `max_depth` plies (fixed-depth search: seconds very large)
  Result choose(const Game &root, double seconds, int32_t max_depth = 64) {
    start_ = Clock::now();
    seconds_ = seconds;
    aborted_ = false;
    nodes_ = 0;
    std::memset(history_, 0, sizeof(history_));
    std::memset(killers_, -1, sizeof(killers_));
    MoveMask legal;
    root.getLegalMoves(legal);
    std::vector<int32_t> moves;
    forEachMove(legal, [&](int32_t m) { moves.push_back(m); });
    Result best{moves[0], 0, 0.0F, 0};
    alignas(32) SmallNet::Acc root_acc[2 * SmallNet::kMaxHidden];
    uint64_t root_board, root_rest;
    root.key(root_board, root_rest);
    net_.rootAccumulators(root_board, root_rest, root_acc);
    max_depth = std::min(max_depth, max_depth_);
    for (int32_t depth = 1; depth <= max_depth; ++depth) {
      float alpha = -kInf, best_score = -kInf;
      int32_t best_move = moves[0], done = 0;
      for (int32_t m : moves) {
        Game child = root;
        child.doMove(m);
        const float s = -search(child, root_acc, root_board, root_rest,
                                depth - 1, -kInf, -alpha, 1);
        if (aborted_)
          break;
        ++done;
        if (s > best_score) {
          best_score = s;
          best_move = m;
        }
        alpha = std::max(alpha, s);
      }
      if (aborted_) {
        // Out of time mid-iteration: the previous best (searched first) and
        // any move that beat it at this depth are valid results
        if (done > 0 && best_move != best.move)
          best.move = best_move;
        break;
      }
      best = {best_move, depth, best_score, nodes_};
      // The best move first in the next iteration
      std::stable_partition(moves.begin(), moves.end(),
                            [&](int32_t m) { return m == best_move; });
      if (std::abs(best_score) > 1.5F)
        break;  // a forced result
    }
    best.nodes = nodes_;
    return best;
  }

  /// For sampling a move (self-play, entry 25): a fixed-depth search, then
  /// every other root move searched with a window just below the best, so
  /// moves within `margin` of the best get their exact scores and the rest
  /// -kInf. `best` is the fixed-depth result.
  std::vector<std::pair<int32_t, float>> rootScores(const Game &root,
                                                    int32_t depth,
                                                    float margin,
                                                    Result &best) {
    best = choose(root, 1e30, depth);
    std::vector<std::pair<int32_t, float>> out;
    if (best.depth == 0 || std::abs(best.score) > 1.5F) {
      out.emplace_back(best.move, best.score);  // forced: no choice
      return out;
    }
    alignas(32) SmallNet::Acc root_acc[2 * SmallNet::kMaxHidden];
    uint64_t root_board, root_rest;
    root.key(root_board, root_rest);
    net_.rootAccumulators(root_board, root_rest, root_acc);
    const float floor = best.score - margin;
    MoveMask legal;
    root.getLegalMoves(legal);
    forEachMove(legal, [&](int32_t m) {
      if (m == best.move) {
        out.emplace_back(m, best.score);
        return;
      }
      Game child = root;
      child.doMove(m);
      const float s = -search(child, root_acc, root_board, root_rest,
                              best.depth - 1, -kInf, -floor, 1);
      out.emplace_back(m, s > floor ? s : -kInf);
    });
    best.nodes = nodes_;
    return out;
  }

  static constexpr float kInf = 1e9F;

  /// Replace the small network at the leaves by another evaluator (a search
  /// score, below kMate in magnitude); unset by default. For comparing
  /// evaluators at equal search (ab_duel, worklog entry 34).
  void setLeafEval(std::function<float(const Game &)> f) {
    leaf_eval_ = std::move(f);
  }
  /// Line threats at the leaves (AB_QUIESCE): 0 off, 1 wins, 2 search
  void setQuiesce(int32_t mode) { quiesce_ = mode; }

 private:
  static constexpr float kMate = 2.0F;  // beyond any network value

  struct Entry {
    uint64_t board{0}, rest{~uint64_t{0}};
    float score{0};
    int8_t depth{-1}, flag{0}, move{-1};
  };
  enum : int8_t { kExact, kLower, kUpper };

  /// The child's board word as Game::doMove makes it (frozen bits do not
  /// matter to lines)
  static uint64_t childBoard(uint64_t b, int32_t m) {
    const MoveInfo &mi = kMoveTable[m];
    if (mi.is_place) {
      b |= uint64_t{1} << (mi.to * 4 + mi.piece);
    } else {
      const uint64_t stack = (b >> (mi.from * 4)) & kStackMask;
      b &= ~(kStackMask << (mi.from * 4));
      b |= stack << (mi.to * 4);
    }
    return b;
  }
  /// Whether the side to move has a piece in reserve and a space is empty
  /// (Game::key's words): then a placement is legal, unless a line stands
  static bool canPlace(uint64_t board, uint64_t rest) {
    const uint64_t nibble = 0x1111111111111111ULL;
    const uint64_t occupied = (board | board >> 1 | board >> 2) & nibble;
    const uint64_t side = rest & 1;
    const uint64_t reserve = (rest >> (4 + 12 * side)) & 0xFFF;
    return occupied != nibble && reserve != 0;
  }
  static uint64_t boardOf(const Game &game) {
    uint64_t board, rest;
    game.key(board, rest);
    return board;
  }
  /// The value at a leaf: from the incremental accumulator (AB_INCREMENTAL,
  /// default on) or the full evaluation
  float leafValue(const Game &game, const SmallNet::Acc *from_acc,
                  uint64_t from_board, uint64_t from_rest) const {
    uint64_t board, rest;
    game.key(board, rest);
    return leafValue(game, board, rest, from_acc, from_board, from_rest);
  }
  /// leafValue with the position's Game::key words
  float leafValue(const Game &game, uint64_t board, uint64_t rest,
                  const SmallNet::Acc *from_acc, uint64_t from_board,
                  uint64_t from_rest) const {
    if (leaf_eval_)
      return leaf_eval_(game);
    if (!incremental_)
      return evaluate(net_, game);
    const float v =
        net_.scoreFromParent(from_acc, from_board, from_rest, board, rest);
    if (check_incremental_ && v != evaluate(net_, game)) {
      std::fprintf(stderr, "incremental %.6f != full %.6f\n", v,
                   evaluate(net_, game));
      std::abort();
    }
    return v;
  }

  /// A leaf's value after line threats (AB_QUIESCE, worklog entry 34; off
  /// by default). v: the network's value of this leaf, where no line
  /// stands. 1: a line-making move that leaves the opponent no reply is a
  /// win (the scan's rule, at the leaf). 2: as 1, and the side to move may
  /// also make a line instead of standing pat: each line-making move is
  /// searched (the opponent's breaks, by the line extension, then the
  /// network), once per leaf (the children's leaves do not quiesce).
  float quiesce(const Game &game, uint64_t board, uint64_t rest,
                const SmallNet::Acc *from_acc, uint64_t from_board,
                uint64_t from_rest, float alpha, float beta, int32_t ply,
                float v) {
    if (v >= beta)
      return v;
    MoveMask legal;
    game.getLegalMovesNoLines(legal);
    const MoveMask making = game.lineMakingMoves();
    const uint64_t words[2] = {legal.lo & making.lo, legal.hi & making.hi};
    if ((words[0] | words[1]) == 0)
      return v;
    if (quiesce_ == 1) {
      for (int32_t w = 0; w < 2; ++w)
        for (uint64_t bits = words[w]; bits != 0; bits &= bits - 1) {
          Game child = game;
          child.doMove(__builtin_ctzll(bits) + 64 * w);
          MoveMask replies;
          child.getLegalMoves(replies);
          if (!replies.any())
            return kMate - 0.01F * static_cast<float>(ply + 1);
        }
      return v;
    }
    alignas(32) SmallNet::Acc acc[2 * SmallNet::kMaxHidden];
    if (incremental_ && !leaf_eval_)
      net_.updateAccumulators(from_acc, from_board, from_rest, board, rest,
                              acc);
    float best = v;
    alpha = std::max(alpha, v);
    for (int32_t w = 0; w < 2; ++w)
      for (uint64_t bits = words[w]; bits != 0; bits &= bits - 1) {
        Game child = game;
        child.doMove(__builtin_ctzll(bits) + 64 * w);
        const float s =
            -search(child, acc, board, rest, -1, -beta, -alpha, ply + 1);
        if (aborted_)
          return 0.0F;
        best = std::max(best, s);
        alpha = std::max(alpha, s);
        if (alpha >= beta)
          return best;
      }
    return best;
  }

  /// @param from_acc, from_board, from_rest the parent's two accumulator
  /// views (SmallNet::rootAccumulators) and Game::key words: this node's own
  /// are computed only when needed (at a leaf, in one pass; or before
  /// expanding), lazily (entry 23)
  float search(const Game &game, const SmallNet::Acc *from_acc,
               uint64_t from_board, uint64_t from_rest, int32_t depth,
               float alpha, float beta, int32_t ply) {
    if ((++nodes_ & 1023) == 0 && since(start_) > seconds_)
      aborted_ = true;
    if (aborted_)
      return 0.0F;
    PROF_START(t_gen);
    if (depth <= 0) {
      // A leaf with no line standing, where the side to move has a piece
      // in reserve and a space is empty, is not over (any piece may go on
      // an empty space): evaluated without generating its moves. 89% of
      // leaves; a standing line (11%) is extended, and needs the moves.
      uint64_t board, rest;
      game.key(board, rest);
      if (!Game::boardHasLine(board) && canPlace(board, rest)) {
        PROF_ADD(0, t_gen);
        PROF_START(t_eval);
        const float v = leafValue(game, board, rest, from_acc, from_board,
                                  from_rest);
        PROF_ADD(1, t_eval);
#ifdef AB_PROFILE
        ++g_prof[4];  // leaves evaluated
#endif
        if (quiesce_ != 0 && depth == 0)
          return quiesce(game, board, rest, from_acc, from_board, from_rest,
                         alpha, beta, ply, v);
        return v;
      }
    }
    MoveMask legal;
    const bool lines = game.getLegalMoves(legal);
    PROF_ADD(0, t_gen);
    if (!legal.any())  // lost if a line stands, else drawn; prefer quick wins
      return lines ? -(kMate - 0.01F * static_cast<float>(ply)) : 0.0F;
    // A standing line forces the side to move to break it (like check):
    // keep searching instead of evaluating mid-sequence (AB_LINE_EXTEND=0
    // turns it off)
    if (depth <= 0 && !(lines && line_extend_)) {
      PROF_START(t_eval);
      const float v = leafValue(game, from_acc, from_board, from_rest);
      PROF_ADD(1, t_eval);
#ifdef AB_PROFILE
      ++g_prof[4];  // leaves evaluated
#endif
      if (quiesce_ != 0 && depth == 0 && !lines) {
        uint64_t board, rest;
        game.key(board, rest);
        return quiesce(game, board, rest, from_acc, from_board, from_rest,
                       alpha, beta, ply, v);
      }
      return v;
    }
    PROF_START(t_tt);
    uint64_t board, rest;
    game.key(board, rest);
    Entry &e = table_[(board * 0x9E3779B97F4A7C15ULL ^ rest) & mask_];
    int32_t tt_move = -1;
    if (e.board == board && e.rest == rest) {
      tt_move = e.move;
      if (e.depth >= depth) {
        if (e.flag == kExact || (e.flag == kLower && e.score >= beta) ||
            (e.flag == kUpper && e.score <= alpha))
          return e.score;
      }
    }
    PROF_ADD(9, t_tt);
    int32_t moves[kNumMoves], n = 0;
    // Each position's ordering class: 3 the table's move, 2 a killer or a
    // move that makes a line, 1 a quiet move (the only ones LMR reduces)
    int32_t cls[kNumMoves];
    const int32_t side = static_cast<int32_t>(rest & 1);
    uint64_t key[kNumMoves];
    // The rules ordering, in two stages: stage 1 (the table's move and the
    // killers) is searched first, and the other moves are scanned
    // (scanRest) only if it does not cut off: most nodes cut off on the
    // first move tried, so most never scan (AB_STAGE=0: scan before
    // searching, the order of entry 27's first rules ordering)
    bool scanned = keys_order_;
    MoveMask taken;  // moves already in the list
    // Rules, tactics first: a line the opponent cannot break wins at once
    // (returns true); moves that make a line, fewest opponent replies
    // first; quiet moves as generated (stacks moved, then bases, columns,
    // capitals placed). No scores, no sort. History and the type rank were
    // worth ~2% of nodes and cost more than that in time.
    auto scanRest = [&]() {
      PROF_START(t_order);
      int32_t line_moves[kNumMoves], line_replies[kNumMoves], nl = 0;
      int32_t quiet_moves[kNumMoves], nq = 0;
      int32_t scarce_moves[kNumMoves], ns = 0;
      const uint64_t words[2] = {legal.lo & ~taken.lo, legal.hi & ~taken.hi};
      // With no line standing, one pass over the board says which moves
      // make one (Game::lineMakingMoves, worklog entry 26)
      const MoveMask making = lines ? MoveMask{} : game.lineMakingMoves();
      for (int32_t w = 0; w < 2; ++w) {
        for (uint64_t bits = words[w]; bits != 0; bits &= bits - 1) {
          const int32_t m = __builtin_ctzll(bits) + 64 * w;
          if (lines ? !Game::boardHasLine(childBoard(board, m))
                    : !making.test(m)) {
            // The solver's rule (worklog entry 26, AB_SCARCE): a placement
            // that would leave the mover one or none of its piece type
            // goes after the other quiet moves
            const MoveInfo &info = kMoveTable[m];
            if (scarce_order_ && info.is_place &&
                ((rest >> (4 + 4 * (side * 3 + info.piece))) & 0xF) <= 2)
              scarce_moves[ns++] = m;
            else
              quiet_moves[nq++] = m;
            continue;
          }
          Game child = game;
          child.doMove(m);
          PROF_START(t_replies);
          MoveMask replies;
          child.getLegalMoves(replies);
          const int32_t r = replies.count();
          PROF_ADD(6, t_replies);
          if (r == 0)  // the opponent is stuck with a line: a win
            return true;
          int32_t j = nl++;  // insertion, stable
          for (; j > 0 && line_replies[j - 1] > r; --j) {
            line_moves[j] = line_moves[j - 1];
            line_replies[j] = line_replies[j - 1];
          }
          line_moves[j] = m;
          line_replies[j] = r;
        }
      }
      for (int32_t i = 0; i < nl; ++i) {
        moves[n] = line_moves[i];
        cls[n++] = 2;
      }
      for (int32_t i = 0; i < nq; ++i) {
        moves[n] = quiet_moves[i];
        cls[n++] = 1;
      }
      for (int32_t i = 0; i < ns; ++i) {
        moves[n] = scarce_moves[i];
        cls[n++] = 1;
      }
      PROF_ADD(2, t_order);
      return false;
    };
    if (!keys_order_) {
      // Stage 1: the table's move, then the killers that are legal and
      // quiet here
      if (tt_move >= 0 && legal.test(tt_move)) {
        moves[n] = tt_move;
        cls[n++] = 3;
        taken.set(tt_move);
      }
      if (killers_mode_ != 0 && ply < kMaxPly) {
        for (int32_t k = 0; k < 2; ++k) {
          const int32_t m = killers_[ply][k];
          if (m >= 0 && legal.test(m) && !taken.test(m) &&
              !Game::boardHasLine(childBoard(board, m))) {
            moves[n] = m;
            cls[n++] = 2;
            taken.set(m);
          }
        }
      }
      if (!stage_ || n == 0) {
        scanned = true;
        if (scanRest())
          return kMate - 0.01F * static_cast<float>(ply + 1);
      }
    } else {
    // AB_ORDER=keys, the earlier ordering by scores: the table's move; moves
    // that make a line, fewest opponent replies first (none: an immediate
    // win); then quiet moves: move a stack, place a base, a column, a
    // capital, each group by history. AB_ORDER_DEPTH: from this depth up,
    // by the network's value of each child instead.
    forEachMove(legal, [&](int32_t m) { moves[n++] = m; });
    const uint64_t parent_board = board;
    // With no line standing, one pass over the board says which moves make
    // one (Game::lineMakingMoves, worklog entry 26)
    const MoveMask making =
        solver_order_ && !lines ? game.lineMakingMoves() : MoveMask{};
    PROF_START(t_order);
    for (int32_t i = 0; i < n; ++i) {
      const int32_t m = moves[i];
      if (m == tt_move) {
        key[m] = uint64_t{3} << 60;
        continue;
      }
      if (depth >= order_depth_) {
        Game child = game;
        child.doMove(m);
        key[m] = static_cast<uint64_t>((1.0F - evaluate(net_, child)) * 1e6F);
        key[m] = (uint64_t{2} << 60) - key[m];
        continue;
      }
      if (solver_order_) {
        // Else the child's board word as Game::doMove makes it (frozen
        // bits do not matter to lines): no Game copy, no move made unless
        // it makes a line (entry 23)
        const bool makes_line = !lines
                                    ? making.test(m)
                                    : Game::boardHasLine(childBoard(parent_board, m));
        if (check_lines_) {
          Game child = game;
          child.doMove(m);
          if (child.hasLine() != makes_line) {
            std::fprintf(stderr, "line test mismatch, move %d\n", m);
            std::abort();
          }
        }
        if (makes_line) {
          Game child = game;
          child.doMove(m);
          PROF_START(t_replies);
          MoveMask replies;
          child.getLegalMoves(replies);
          const int32_t r = replies.count();
          PROF_ADD(6, t_replies);
          if (r == 0)  // the opponent is stuck with a line: a win
            return kMate - 0.01F * static_cast<float>(ply + 1);
          key[m] =
              (uint64_t{2} << 60) + (static_cast<uint64_t>(100 - r) << 40);
          continue;
        }
        const MoveInfo &info = kMoveTable[m];
        uint64_t rank = info.is_place ? 1 + info.piece : 0;
        // The solver's rule (worklog entry 26): a placement that would
        // leave the mover one or none of its piece type goes last
        if (scarce_order_ && info.is_place &&
            ((rest >> (4 + 4 * (side * 3 + info.piece))) & 0xF) <= 2)
          rank += 4;
        key[m] =
            (uint64_t{1} << 60) + ((7 - rank) << 40) +
            std::min<uint64_t>(history_[side][m], (uint64_t{1} << 40) - 1);
        // Killers: the last two quiet moves that cut off at this ply,
        // above the line-making moves (AB_KILLERS=2, the default: first
        // moves cut off at 88% of depth-1 nodes instead of 51%, 40% fewer
        // nodes at depth 5, equal strength against MCTS); 1: above the
        // other quiet moves only; 0: off
        if (killers_mode_ != 0 && ply < kMaxPly &&
            (m == killers_[ply][0] || m == killers_[ply][1])) {
          const uint64_t slot = m == killers_[ply][0] ? 1 : 0;
          key[m] = killers_mode_ == 1
                       ? (uint64_t{1} << 60) + (uint64_t{8} << 40) + slot
                       : (uint64_t{2} << 60) + (uint64_t{200} << 40) + slot;
        }
        continue;
      }
      key[m] = static_cast<uint64_t>(history_[side][m]);
    }
    PROF_ADD(2, t_order);
    }
#ifdef AB_PROFILE
    ++g_prof[5];  // interior nodes expanded
    ++g_order.expanded[std::min(std::max(depth, 0), 15)];
#endif
    const float alpha0 = alpha;
    float best = -kInf;
    int32_t best_move = moves[0];  // n >= 1: stage 1 or the scan
    // This node's accumulator, for its children
    alignas(32) SmallNet::Acc acc[2 * SmallNet::kMaxHidden];
    PROF_START(t_acc);
    if (incremental_)
      net_.updateAccumulators(from_acc, from_board, from_rest, board, rest,
                              acc);
    PROF_ADD(8, t_acc);
    for (int32_t i = 0;; ++i) {
      if (i == n) {
        if (scanned)
          break;
        // Stage 1 did not cut off: the rest of the moves
        scanned = true;
        if (scanRest())
          return kMate - 0.01F * static_cast<float>(ply + 1);
        if (i == n)
          break;
      }
      // Pick the best remaining move only when it is needed: a cutoff
      // usually comes after one or two moves, so sorting all of them
      // first was mostly wasted (selection, stable as std::stable_sort)
      PROF_START(t_sort);
      if (keys_order_) {
        int32_t pick = i;
        for (int32_t j = i + 1; j < n; ++j)
          if (key[moves[j]] > key[moves[pick]])
            pick = j;
        if (pick != i) {
          const int32_t chosen = moves[pick];
          std::copy_backward(moves + i, moves + pick, moves + pick + 1);
          moves[i] = chosen;
        }
        cls[i] = static_cast<int32_t>(key[moves[i]] >> 60);
      }
      PROF_ADD(7, t_sort);
      PROF_START(t_child);
      Game child = game;
      child.doMove(moves[i]);
      PROF_ADD(3, t_child);
      // Principal variation search: later moves with a null window first
      float s;
      if (i == 0) {
        s = -search(child, acc, board, rest, depth - 1, -beta, -alpha,
                    ply + 1);
      } else {
        // Late-move reductions: a late quiet move is first searched
        // shallower; only one that beats alpha gets the full depth
        const bool quiet = cls[i] == 1;
        int32_t r = 0;
        if (lmr_ && quiet && depth >= 3 && i >= 3 && !lines)
          r = i >= 8 ? 2 : 1;
        s = -search(child, acc, board, rest, depth - 1 - r, -alpha - 1e-4F,
                    -alpha, ply + 1);
        if (r > 0 && s > alpha && !aborted_)
          s = -search(child, acc, board, rest, depth - 1, -alpha - 1e-4F,
                      -alpha, ply + 1);
        if (s > alpha && s < beta && !aborted_)
          s = -search(child, acc, board, rest, depth - 1, -beta, -alpha,
                      ply + 1);
      }
      if (aborted_)
        return 0.0F;
      if (s > best) {
        best = s;
        best_move = moves[i];
      }
      if (s > alpha)
        alpha = s;
      if (alpha >= beta) {
#ifdef AB_PROFILE
        {
          const int32_t d = std::min(std::max(depth, 0), 15);
          ++g_order.cut[d];
          g_order.cut_first[d] += i == 0;
          g_order.tried[d] += static_cast<uint64_t>(i + 1);
          ++g_order.by_class[d][cls[i]];
        }
#endif
        if (keys_order_)
          history_[side][moves[i]] += depth * depth;
        if (killers_mode_ != 0 && ply < kMaxPly &&
            !Game::boardHasLine(childBoard(board, moves[i])) &&
            killers_[ply][0] != moves[i]) {
          killers_[ply][1] = killers_[ply][0];
          killers_[ply][0] = static_cast<int8_t>(moves[i]);
        }
        break;
      }
    }
    e.board = board;
    e.rest = rest;
    e.score = best;
    e.depth = static_cast<int8_t>(depth);
    e.move = static_cast<int8_t>(best_move);
    e.flag = best <= alpha0 ? kUpper : best >= beta ? kLower : kExact;
    return best;
  }

  const SmallNet &net_;
  std::function<float(const Game &)> leaf_eval_;
  bool incremental_{getenv("AB_INCREMENTAL") == nullptr ||
                    atoi(getenv("AB_INCREMENTAL")) != 0};
  bool check_incremental_{getenv("AB_CHECK_INCREMENTAL") != nullptr};
  bool check_lines_{getenv("AB_CHECK_LINES") != nullptr};
  bool scarce_order_{getenv("AB_SCARCE") == nullptr ||
                     atoi(getenv("AB_SCARCE")) != 0};
  /// Iterative deepening stops after this depth (AB_MAX_DEPTH; for fixed-
  /// depth benchmarks, where node counts are deterministic)
  int32_t max_depth_{getenv("AB_MAX_DEPTH") ? atoi(getenv("AB_MAX_DEPTH"))
                                            : 64};
  bool lmr_{getenv("AB_LMR") == nullptr || atoi(getenv("AB_LMR")) != 0};
  bool line_extend_{getenv("AB_LINE_EXTEND") == nullptr ||
                    atoi(getenv("AB_LINE_EXTEND")) != 0};
  /// Line threats at the leaves (quiesce): 0 off, 1 wins only, 2 search
  int32_t quiesce_{getenv("AB_QUIESCE") ? atoi(getenv("AB_QUIESCE")) : 0};
  /// The solver's move ordering (AB_SOLVER_ORDER=0: table move and history)
  bool solver_order_{getenv("AB_SOLVER_ORDER") == nullptr ||
                     atoi(getenv("AB_SOLVER_ORDER")) != 0};
  /// Nodes with at least this depth order moves by the children's values
  int32_t order_depth_{
      getenv("AB_ORDER_DEPTH") ? atoi(getenv("AB_ORDER_DEPTH")) : 99};
  std::vector<Entry> table_;
  uint64_t mask_;
  int32_t history_[2][kNumMoves]{};
  static constexpr int32_t kMaxPly = 64;
  int8_t killers_[kMaxPly][2];
  /// The rules ordering (default), or AB_ORDER=keys: the earlier scored
  /// ordering, with history, the type rank and AB_ORDER_DEPTH /
  /// AB_SOLVER_ORDER
  bool keys_order_{getenv("AB_ORDER") != nullptr &&
                   std::strcmp(getenv("AB_ORDER"), "keys") == 0};
  /// The rules ordering's two stages (AB_STAGE=0: one, scan first)
  bool stage_{getenv("AB_STAGE") == nullptr || atoi(getenv("AB_STAGE")) != 0};
  /// Killers' place in the order (see search): 2 by default, 0 off (the
  /// rules ordering puts any nonzero mode above the line-making moves)
  int32_t killers_mode_{getenv("AB_KILLERS") ? atoi(getenv("AB_KILLERS"))
                                             : 2};
  Clock::time_point start_;
  double seconds_{0};
  bool aborted_{false};
  uint64_t nodes_{0};
};

#ifdef AB_PROFILE
/// Adds this thread's cutoff counters to `total`
inline void addOrderStats(OrderStats &total) {
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  for (int d = 0; d < 16; ++d) {
    total.expanded[d] += g_order.expanded[d];
    total.cut[d] += g_order.cut[d];
    total.cut_first[d] += g_order.cut_first[d];
    total.tried[d] += g_order.tried[d];
    for (int c = 0; c < 4; ++c)
      total.by_class[d][c] += g_order.by_class[d][c];
  }
}
inline void printOrderStats(const OrderStats &t, uint64_t nodes) {
  uint64_t e = 0, c = 0, f = 0;
  std::printf("depth  expanded  cut%%  first%%  tried/cut  cut by "
              "hist/quiet/line/table %%\n");
  for (int d = 0; d < 16; ++d) {
    if (t.expanded[d] == 0)
      continue;
    e += t.expanded[d], c += t.cut[d], f += t.cut_first[d];
    const double cut = static_cast<double>(std::max<uint64_t>(1, t.cut[d]));
    std::printf("%5d %9.1f%% %5.1f %6.1f %10.2f  %4.1f %4.1f %4.1f %4.1f\n",
                d, 100.0 * t.expanded[d] / std::max<uint64_t>(1, nodes),
                100.0 * t.cut[d] / t.expanded[d], 100.0 * t.cut_first[d] / cut,
                t.tried[d] / cut, 100.0 * t.by_class[d][0] / cut,
                100.0 * t.by_class[d][1] / cut, 100.0 * t.by_class[d][2] / cut,
                100.0 * t.by_class[d][3] / cut);
  }
  std::printf("all: %.1f%% of nodes expanded, %.1f%% of those cut, %.1f%% of "
              "cuts by the first move\n",
              100.0 * e / std::max<uint64_t>(1, nodes),
              100.0 * c / std::max<uint64_t>(1, e),
              100.0 * f / std::max<uint64_t>(1, c));
}
#endif

}  // namespace ab

#endif  // PIPELINE_ALPHABETA_H
