// Tactical features for the network analysis (worklog entry 34), computed by
// the engine's rules and called from Python through ctypes
// (pipeline/arch/nnue_analysis.py).
//
//   corintho_tactics(states, rows, out)
//
// states  uint8 [rows][70], the network inputs x 4 (board bits 0/4, reserve
//         counts 0-4, side to move first)
// out     int16 [rows][kOut]:
//   0 legal moves of the side to move
//   1 a line stands (the side to move must break it)
//   2 legal moves that leave a line standing (line-making moves)
//   3 of those, moves after which the opponent has no legal move (a win now)
//   4 legal moves after which the opponent has a win now (blunders)
//   5-7 as 0, 2, 3 for the opponent, as if it were to move now (null move,
//       frozen bits cleared)

#include <cstdint>
#include <cstring>

#include "game.h"
#include "util.h"

namespace {
constexpr int kOut = 8;

// Line-making legal moves, and how many of them win at once
void lineCounts(const Game &g, const MoveMask &legal, bool line_stands,
                int16_t &making, int16_t &winning) {
  making = winning = 0;
  forEachMove(legal, [&](int32_t m) {
    Game c = g;
    c.doMove(m);
    if (!c.hasLine())
      return;
    ++making;
    MoveMask reply;
    c.getLegalMoves(reply);
    if (!reply.any())
      ++winning;
  });
  (void)line_stands;
}

bool hasWin(const Game &g) {
  MoveMask legal;
  g.getLegalMoves(legal);
  bool win = false;
  forEachMove(legal, [&](int32_t m) {
    if (win)
      return;
    Game c = g;
    c.doMove(m);
    if (!c.hasLine())
      return;
    MoveMask reply;
    c.getLegalMoves(reply);
    if (!reply.any())
      win = true;
  });
  return win;
}
}  // namespace

extern "C" void corintho_tactics(const uint8_t *states, int64_t rows,
                                 int16_t *out) {
#pragma omp parallel for schedule(dynamic, 256)
  for (int64_t r = 0; r < rows; ++r) {
    const uint8_t *s = states + r * kGameStateSize;
    int16_t *o = out + r * kOut;
    std::memset(o, 0, kOut * sizeof(int16_t));
    int32_t board[4 * kBoardSize], open[4 * kBoardSize];
    for (int32_t i = 0; i < 4 * kBoardSize; ++i) {
      board[i] = s[i] != 0 ? 1 : 0;
      open[i] = (i % 4 == 3) ? 0 : board[i];
    }
    int32_t pieces[6];
    for (int32_t i = 0; i < 6; ++i)
      pieces[i] = s[4 * kBoardSize + i];
    const Game g{board, 0, pieces};
    MoveMask legal;
    const bool lines = g.getLegalMoves(legal);
    o[0] = static_cast<int16_t>(legal.count());
    o[1] = lines ? 1 : 0;
    lineCounts(g, legal, lines, o[2], o[3]);
    int16_t blunders = 0;
    forEachMove(legal, [&](int32_t m) {
      Game c = g;
      c.doMove(m);
      if (hasWin(c))
        ++blunders;
    });
    o[4] = blunders;
    const Game n{open, 1, pieces};
    MoveMask nl;
    const bool nlines = n.getLegalMoves(nl);
    o[5] = static_cast<int16_t>(nl.count());
    lineCounts(n, nl, nlines, o[6], o[7]);
  }
}
