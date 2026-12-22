// A float value network on the board inputs and the crafted invariant
// features (cpp/crafted_features.cpp), for comparing evaluators at equal
// search (ab_duel; worklog entry 34). Slow on purpose: full evaluation at
// every leaf, features computed from scratch. File from
// `arch/nnue_crafted.py export`.
#ifndef CRAFTED_EVAL_H
#define CRAFTED_EVAL_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "game.h"
#include "util.h"

void craftedRow(const uint8_t *s, const int8_t *cls, float *a, float *b);

class CraftedNet {
 public:
  static constexpr int kA = 113, kB = 51, kMaxH = 1024;

  /// cls: symmetry class of each kLineShapes entry (nnue_crafted.py)
  CraftedNet(const std::string &path, const std::vector<int8_t> &cls)
      : cls_(cls) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    int32_t hdr[5];
    read(f, hdr, 5);
    n_in_ = hdr[0];
    h_ = hdr[1];
    use_a_ = hdr[2];
    use_b_ = hdr[3];
    no_board_ = hdr[4];
    n_c_ = (use_a_ ? kA : 0) + (use_b_ ? kB : 0);
    if (n_in_ != 70 + n_c_ || h_ > kMaxH)
      throw std::runtime_error("bad header " + path);
    scale_.resize(n_c_);
    w1_.resize(static_cast<size_t>(h_) * n_in_);
    b1_.resize(h_);
    w2_.resize(32 * static_cast<size_t>(h_));
    b2_.resize(32);
    w3_.resize(32);
    read(f, scale_.data(), n_c_);
    read(f, w1_.data(), w1_.size());
    read(f, b1_.data(), h_);
    read(f, w2_.data(), w2_.size());
    read(f, b2_.data(), 32);
    read(f, w3_.data(), 32);
    read(f, &b3_, 1);
    std::fclose(f);
    // Transposed copies: a nonzero input adds its column of layer 1 (h
    // wide), an active hidden unit its column of layer 2 (32 wide); both
    // vectorize without fast-math, and most inputs and units are zero
    w1t_.resize(w1_.size());
    for (int u = 0; u < h_; ++u)
      for (int i = 0; i < n_in_; ++i)
        w1t_[static_cast<size_t>(i) * h_ + u] =
            w1_[static_cast<size_t>(u) * n_in_ + i];
    w2t_.resize(w2_.size());
    for (int j = 0; j < 32; ++j)
      for (int u = 0; u < h_; ++u)
        w2t_[static_cast<size_t>(u) * 32 + j] =
            w2_[static_cast<size_t>(j) * h_ + u];
  }

  /// Pre-tanh output / 8, clipped (the small network's search-score scale)
  float score(const Game &game) const {
    float x[kGameStateSize];
    game.writeGameState(x);
    uint8_t s[kGameStateSize];
    for (int i = 0; i < kGameStateSize; ++i)
      s[i] = static_cast<uint8_t>(x[i] * 4.0F + 0.5F);
    alignas(32) float in[70 + kA + kB];
    for (int i = 0; i < 70; ++i)
      in[i] = (no_board_ && i < 64) ? 0.0F : s[i] * 0.25F;
    if (n_c_) {
      float a[kA], b[kB];
      craftedRow(s, cls_.data(), a, b);
      int k = 70;
      if (use_a_)
        for (int i = 0; i < kA; ++i) in[k++] = a[i];
      if (use_b_)
        for (int i = 0; i < kB; ++i) in[k++] = b[i];
      for (int i = 0; i < n_c_; ++i) in[70 + i] /= scale_[i];
    }
    alignas(32) float h1[kMaxH];
    std::copy(b1_.begin(), b1_.end(), h1);
    for (int i = 0; i < n_in_; ++i) {
      const float xi = in[i];
      if (xi == 0.0F) continue;
      const float *__restrict w = &w1t_[static_cast<size_t>(i) * h_];
      for (int u = 0; u < h_; ++u) h1[u] += xi * w[u];
    }
    alignas(32) float z2[32];
    std::copy(b2_.begin(), b2_.end(), z2);
    for (int u = 0; u < h_; ++u) {
      const float a1 = std::clamp(h1[u], 0.0F, 1.0F);
      if (a1 == 0.0F) continue;
      const float *__restrict w = &w2t_[static_cast<size_t>(u) * 32];
      for (int j = 0; j < 32; ++j) z2[j] += a1 * w[j];
    }
    float out = b3_;
    for (int j = 0; j < 32; ++j) out += w3_[j] * std::clamp(z2[j], 0.0F, 1.0F);
    return std::clamp(out / 8.0F, -1.2F, 1.2F);
  }

  /// tanh value, for checking against PyTorch
  float value(const Game &game) const { return std::tanh(score(game) * 8); }

 private:
  template <typename T>
  static void read(FILE *f, T *p, size_t n) {
    if (std::fread(p, sizeof(T), n, f) != n)
      throw std::runtime_error("short read");
  }
  std::vector<int8_t> cls_;
  int n_in_, h_, use_a_, use_b_, no_board_, n_c_;
  std::vector<float> scale_, w1_, b1_, w2_, b2_, w3_, w1t_, w2t_;
  float b3_;
};

#endif
