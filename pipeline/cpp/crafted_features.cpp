// Crafted, symmetry-invariant features for small value models (worklog
// entry 34). Called from Python through ctypes (arch/nnue_crafted.py).
//
//   corintho_crafted(states, rows, cls, a_out, b_out)
//
// states  uint8 [rows][70]: network inputs x 4 (board bits 0/4, reserves
//         0-4, side to move first)
// cls     int8 [34]: symmetry class (0-6) of each kLineShapes entry
// a_out   float [rows][kA]: tier A, static (board + reserves)
// b_out   float [rows][kB]: tier B, one ply by the engine's rules
//
// Perspectives: S = the side to move; O = the opponent as if it were to move
// (frozen bit cleared: it would be wherever S lands).
//
// Tier A, per perspective p (S then O), 45 values:
//   [0, 21)   near-by-placement[class][type]: shapes with all but one cell
//             topped by the type, where p can place that type on the
//             remaining cell (placement rules, p's reserves, frozen)
//   [21, 42)  near-by-move[class][type]: as above, completed by moving an
//             adjacent stack (not in the shape) onto the remaining cell
//   [42, 45)  double[type]: cells where one placement or move by p completes
//             two or more shapes of the type
// then, for a standing line (S must break it), 23 values:
//   [90, 111) standing[class][type] (maximal shapes)
//   111       the standing line's cells that are unfrozen
//   112       the standing line's cells S can cover by a placement
// Tier B, per perspective p (S then O), 25 values (0 when a line stands for
// p, who must break it instead):
//   [0, 21)   line-making legal moves by the class and type of the line made
//             (single lines; a move making two counts only in 23)
//   21        of those, moves after which the opponent has no reply (win now)
//   22        moves after which the opponent has exactly one reply
//   23        moves that make two or more lines
//   24        fewest replies after a line-making move (8 if none, capped 8)
// then 50: the legal moves of S when a line stands (its exact breakers), else 0

#include <cstdint>
#include <cstring>

#include "game.h"
#include "util.h"

namespace {
constexpr int kA = 113;
constexpr int kB = 51;

struct Board {
  bool has[16][3];
  int top[16];  // -1 empty
  bool frozen[16];
};

Board decode(const uint8_t *s, bool clear_frozen) {
  Board b;
  for (int i = 0; i < 16; ++i) {
    b.top[i] = -1;
    for (int t = 0; t < 3; ++t) {
      b.has[i][t] = s[i * 4 + t] != 0;
      if (b.has[i][t]) b.top[i] = t;
    }
    b.frozen[i] = !clear_frozen && s[i * 4 + 3] != 0;
  }
  return b;
}

bool lone(const Board &b, int i, int t) {
  for (int u = 0; u < 3; ++u)
    if (b.has[i][u] != (u == t)) return false;
  return true;
}

// Can p place type t on cell i (Game::basicLegalMoves' placement rules)?
bool canPlace(const Board &b, int i, int t, int reserve) {
  if (reserve == 0) return false;
  const bool empty = b.top[i] < 0;
  if (t == 0) return empty;
  if (b.frozen[i]) return false;
  if (t == 1) return !b.has[i][1] && !b.has[i][2];
  return !b.has[i][2] && !lone(b, i, 0);
}

// Can a stack from an orthogonal neighbour (not in `shape`) move onto cell i
// and leave it topped by t? Column-bottomed stacks go onto a base top; a lone
// capital onto a column top.
bool canMoveIn(const Board &b, int i, int t, uint16_t shape) {
  if (b.top[i] < 0 || b.frozen[i]) return false;
  const int r = i / 4, c = i % 4;
  const int nb[4][2] = {{r - 1, c}, {r + 1, c}, {r, c - 1}, {r, c + 1}};
  for (auto &q : nb) {
    if (q[0] < 0 || q[0] > 3 || q[1] < 0 || q[1] > 3) continue;
    const int j = q[0] * 4 + q[1];
    if ((shape >> j) & 1U || b.frozen[j] || b.top[j] < 0) continue;
    const bool col_bottom = !b.has[j][0] && b.has[j][1];
    const bool cap_lone = lone(b, j, 2);
    if (col_bottom && b.top[i] == 0 && b.top[j] == t) return true;
    if (cap_lone && b.top[i] == 1 && t == 2) return true;
  }
  return false;
}

uint16_t mask(const LineShape &sh) {
  uint16_t m = 0;
  for (int i = 0; i < sh.count; ++i) m |= 1U << sh.cells[i];
  return m;
}

// Maximal standing shapes of a game: count, and the class/type of one
int standing(const Game &g, const int8_t *cls, int &c_out, int &t_out) {
  uint16_t by[3];
  g.lineSpaces(by);
  int n = 0;
  for (int t = 0; t < 3; ++t) {
    bool comp[kNumLineShapes];
    for (int s = 0; s < kNumLineShapes; ++s)
      comp[s] = (by[t] & mask(kLineShapes[s])) == mask(kLineShapes[s]);
    for (int s = 0; s < kNumLineShapes; ++s) {
      if (!comp[s]) continue;
      bool inside = false;
      if (kLineShapes[s].count == 3)
        for (int s4 = 0; s4 < kNumLineShapes; ++s4)
          if (kLineShapes[s4].count == 4 && comp[s4] &&
              (mask(kLineShapes[s]) & mask(kLineShapes[s4])) ==
                  mask(kLineShapes[s]))
            inside = true;
      if (inside) continue;
      ++n;
      c_out = cls[s];
      t_out = t;
    }
  }
  return n;
}

void tierA(const Board &b, const int *res, const int8_t *cls, float *o) {
  // shapes completed via cell i for type t (as masks), to find two lines
  // neither of which contains the other (a 3 inside a 4 is one line)
  uint16_t fills[16][3][8];
  int nfill[16][3];
  std::memset(nfill, 0, sizeof(nfill));
  for (int s = 0; s < kNumLineShapes; ++s) {
    const LineShape &sh = kLineShapes[s];
    const uint16_t m = mask(sh);
    for (int t = 0; t < 3; ++t) {
      int k = 0, other = -1;
      for (int q = 0; q < sh.count; ++q) {
        if (b.top[sh.cells[q]] == t)
          ++k;
        else
          other = sh.cells[q];
      }
      if (k != sh.count - 1) continue;
      const bool place = canPlace(b, other, t, res[t]);
      const bool move = canMoveIn(b, other, t, m);
      o[cls[s] * 3 + t] += place;
      o[21 + cls[s] * 3 + t] += move;
      if ((place || move) && nfill[other][t] < 8)
        fills[other][t][nfill[other][t]++] = m;
    }
  }
  for (int i = 0; i < 16; ++i)
    for (int t = 0; t < 3; ++t) {
      int maximal = 0;  // shapes not inside another completed shape
      for (int x = 0; x < nfill[i][t]; ++x) {
        const uint16_t a = fills[i][t][x];
        bool inside = false;
        for (int y = 0; y < nfill[i][t]; ++y) {
          const uint16_t b = fills[i][t][y];
          inside |= y != x && (a & b) == a && a != b;
        }
        maximal += !inside;
      }
      o[42 + t] += maximal >= 2;
    }
}

void tierB(const Game &g, const int8_t *cls, float *o) {
  o[24] = 8;
  MoveMask legal;
  if (g.getLegalMoves(legal)) return;  // a line stands: must break it
  MoveMask making = g.lineMakingMoves();
  making &= legal;
  forEachMove(making, [&](int32_t m) {
    Game c = g;
    c.doMove(m);
    int cl = 0, ty = 0;
    const int n = standing(c, cls, cl, ty);
    if (n == 0) return;
    if (n >= 2)
      ++o[23];  // its class would depend on orientation: counted here only
    else
      ++o[cl * 3 + ty];
    MoveMask r;
    c.getLegalMoves(r);
    const int k = r.count();
    o[21] += k == 0;
    o[22] += k == 1;
    if (k < o[24]) o[24] = k;
  });
}
}  // namespace

/// One position's features (both tiers): s = uint8 [70], a [kA], b [kB]
void craftedRow(const uint8_t *s, const int8_t *cls, float *a, float *bo) {
  std::memset(a, 0, kA * sizeof(float));
  std::memset(bo, 0, kB * sizeof(float));
  int res_s[3], res_o[3];
  for (int t = 0; t < 3; ++t) {
    res_s[t] = s[64 + t];
    res_o[t] = s[67 + t];
  }
  const Board bs = decode(s, false), bo_ = decode(s, true);
  tierA(bs, res_s, cls, a);
  tierA(bo_, res_o, cls, a + 45);
  // games: S as is; O to move with frozen cleared
  int32_t board[64], open[64], pieces[6];
  for (int i = 0; i < 64; ++i) {
    board[i] = s[i] != 0;
    open[i] = (i % 4 == 3) ? 0 : board[i];
  }
  for (int i = 0; i < 6; ++i) pieces[i] = s[64 + i];
  const Game gs{board, 0, pieces}, go{open, 1, pieces};
  int cl = 0, ty = 0;
  if (standing(gs, cls, cl, ty) == 1) {  // never 2 in a recorded position
    a[90 + cl * 3 + ty] = 1;
    // the standing line's cells: unfrozen, coverable by S
    uint16_t by[3];
    gs.lineSpaces(by);
    for (int i = 0; i < 16; ++i) {
      if (!((by[ty] >> i) & 1U)) continue;
      a[111] += !bs.frozen[i];
      for (int u = ty + 1; u < 3; ++u)
        if (canPlace(bs, i, u, res_s[u])) {
          a[112] += 1;
          break;
        }
    }
    MoveMask legal;
    gs.getLegalMoves(legal);
    bo[50] = static_cast<float>(legal.count());
  }
  tierB(gs, cls, bo);
  tierB(go, cls, bo + 25);
}

extern "C" void corintho_crafted(const uint8_t *states, int64_t rows,
                                 const int8_t *cls, float *a_out,
                                 float *b_out) {
#pragma omp parallel for schedule(dynamic, 256)
  for (int64_t r = 0; r < rows; ++r)
    craftedRow(states + r * kGameStateSize, cls, a_out + r * kA,
               b_out + r * kB);
}

// Tier A alone (for timing: arch/nnue_crafted.py does not use it)
extern "C" void corintho_crafted_a(const uint8_t *states, int64_t rows,
                                   const int8_t *cls, float *a_out) {
  for (int64_t r = 0; r < rows; ++r) {
    const uint8_t *s = states + r * kGameStateSize;
    float *a = a_out + r * kA;
    std::memset(a, 0, kA * sizeof(float));
    int res_s[3], res_o[3];
    for (int t = 0; t < 3; ++t) {
      res_s[t] = s[64 + t];
      res_o[t] = s[67 + t];
    }
    tierA(decode(s, false), res_s, cls, a);
    tierA(decode(s, true), res_o, cls, a + 45);
  }
}
