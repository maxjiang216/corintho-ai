#ifndef PIPELINE_POLICY_LOGITS_H
#define PIPELINE_POLICY_LOGITS_H

#include <algorithm>
#include <cmath>
#include <limits>

#include "game.h"

// Convert logits in place, with the maximum taken over legal moves only.
inline void legalPolicyFromLogits(const float *state, float *policy) {
  int32_t board[4 * kBoardSize], reserves[6];
  for (int i = 0; i < 4 * kBoardSize; ++i)
    board[i] = state[i] != 0.0F;
  for (int i = 0; i < 6; ++i)
    reserves[i] = static_cast<int32_t>(state[4 * kBoardSize + i] * 4 + 0.5F);
  MoveMask legal;
  Game{board, 0, reserves}.getLegalMoves(legal);
  float best = -std::numeric_limits<float>::infinity();
  forEachMove(legal, [&](int32_t move) {
    if (std::isfinite(policy[move]))
      best = std::max(best, policy[move]);
  });
  float sum = 0;
  for (int i = 0; i < kNumMoves; ++i) {
    policy[i] = legal.test(i) && std::isfinite(policy[i])
                    ? std::exp(policy[i] - best)
                    : 0.0F;
    sum += policy[i];
  }
  if (sum > 0)
    for (int i = 0; i < kNumMoves; ++i)
      policy[i] /= sum;
}
#endif
