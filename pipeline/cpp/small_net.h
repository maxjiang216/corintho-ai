// The small value network of arch/nnue_distill.py (70 -> H -> 32 -> 1,
// clipped ReLU, tanh) on the CPU, in float and quantized to 8 bits
// (worklog 2026-09-25-nn-architectures, entries 21-23).
//
// Inputs are the uint8 network states (the 70 inputs x 4: board bits 0/4,
// reserve counts 0-4), as Game::writeGameState writes them x 4.
//
// int8: layer 1 accumulates int32 (weights x 254, i.e. activations scaled
// 127 with 3 fractional bits), clipped to [0, 127] as uint8. Layer 2 is
// uint8 x int8 -> int32 with AVX-VNNI (vpdpbusd; AVX2 elsewhere, exact), the weights laid out
// [H/4][32][4] so that 4 activations at a time update all 32 outputs.
// Layer 3 (32 -> 1) is float.
#ifndef PIPELINE_SMALL_NET_H
#define PIPELINE_SMALL_NET_H

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

/// kNonzero[bits]: the positions of the set bits of an 8-bit mask, in order
/// (the rest 0)
struct SmallNetNonzeroTable {
  alignas(16) uint16_t idx[256][8];
  constexpr SmallNetNonzeroTable() : idx{} {
    for (int32_t b = 0; b < 256; ++b) {
      int32_t k = 0;
      for (int32_t j = 0; j < 8; ++j)
        if ((b >> j) & 1)
          idx[b][k++] = static_cast<uint16_t>(j);
    }
  }
};
inline constexpr SmallNetNonzeroTable kSmallNetNonzero{};

class SmallNet {
 public:
  static constexpr int32_t kMaxHidden = 2048;
  /// Incremental accumulators are 32-bit, the same integers as the full
  /// evaluation. They were 16-bit (entry 23: the distilled network's sums
  /// reached 11896 of 32767, and wrap-around in intermediate sums cancels),
  /// but the self-play networks' layer-1 sums grew past 16 bits: ab-1 gen
  /// 44 reaches 33382 at the start position and 50703 in its data, 11.7% of
  /// positions have a unit beyond 32767, and a wrapped sum turns a fully on
  /// unit off or the reverse (entry 27)
  using Acc = int32_t;
  explicit SmallNet(const std::string &path) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (f == nullptr || std::fread(&h_, 4, 1, f) != 1 || h_ % 64 != 0 ||
        h_ > kMaxHidden) {
      std::fprintf(stderr, "cannot read %s\n", path.c_str());
      std::exit(1);
    }
    auto read = [&](std::vector<float> &v, size_t n) {
      v.resize(n);
      if (std::fread(v.data(), 4, n, f) != n)
        std::exit(1);
    };
    std::vector<float> w2_rows;
    read(w1_, 70 * static_cast<size_t>(h_));  // input-major [70][h]
    read(b1_, h_);
    read(w2_rows, 32 * static_cast<size_t>(h_));  // [32][h]
    read(b2_, 32);
    read(w3_, 32);
    if (std::fread(&b3_, 4, 1, f) != 1)
      std::exit(1);
    std::fclose(f);
    // Float layer 2, input-major [h][32]
    w2_.resize(w2_rows.size());
    for (int32_t k = 0; k < 32; ++k)
      for (int32_t j = 0; j < h_; ++j)
        w2_[static_cast<size_t>(j) * 32 + k] =
            w2_rows[static_cast<size_t>(k) * h_ + j];
    quantize(w2_rows);
  }

  int32_t hidden() const noexcept { return h_; }

  /// Before the tanh, float
  float rawFloat(const uint8_t *state) const {
    // Stack arrays and restrict pointers: with thread_local vectors the
    // compiler could not rule out aliasing and did not vectorize
    alignas(32) float a[kMaxHidden];
    float *__restrict ap = a;
    const int32_t h = h_;
    std::copy(b1_.begin(), b1_.end(), ap);
    for (int32_t i = 0; i < 70; ++i) {
      if (state[i] == 0)
        continue;
      const float xi = 0.25F * static_cast<float>(state[i]);
      const float *__restrict w = w1_.data() + static_cast<size_t>(i) * h;
      for (int32_t j = 0; j < h; ++j)
        ap[j] += xi * w[j];
    }
    alignas(32) float h2[32];
    float *__restrict hp = h2;
    std::copy(b2_.begin(), b2_.end(), hp);
    for (int32_t j = 0; j < h; ++j) {
      const float aj = std::min(std::max(ap[j], 0.0F), 1.0F);
      if (aj == 0.0F)
        continue;
      const float *__restrict w = w2_.data() + static_cast<size_t>(j) * 32;
      for (int32_t k = 0; k < 32; ++k)
        hp[k] += aj * w[k];
    }
    return output(h2, 1.0F);
  }
  /// Value for the side to move, float
  float evalFloat(const uint8_t *state) const {
    return std::tanh(rawFloat(state));
  }

  /// Value for the side to move, 8-bit
  float evalInt8(const uint8_t *state) const {
    return std::tanh(rawInt8(state));
  }
  /// A search score: the value before the tanh, / 8. The tanh only
  /// reshapes values, and alpha-beta only compares them, so the search
  /// skips it (entry 23); / 8 keeps every score within +-0.9 (the raw output
  /// spans about -4.7..7.2), below the win and loss scores.
  static constexpr float kScoreScale = 0.125F;
  float scoreInt8(const uint8_t *state) const {
    return kScoreScale * rawInt8(state);
  }
  float scoreFloat(const uint8_t *state) const {
    return kScoreScale * rawFloat(state);
  }
  /// Before the tanh, 8-bit
  float rawInt8(const uint8_t *state) const {
    alignas(32) int32_t acc_buf[kMaxHidden];
    alignas(32) uint8_t act_buf[kMaxHidden];
    int32_t *__restrict acc = acc_buf;
    uint8_t *__restrict act = act_buf;
    const int32_t h = h_;
    std::copy(b1q_.begin(), b1q_.end(), acc);
    for (int32_t i = 0; i < 70; ++i) {
      const int32_t x = state[i];
      if (x == 0)
        continue;
      const int16_t *__restrict w = w1q_.data() + static_cast<size_t>(i) * h;
      for (int32_t j = 0; j < h; ++j)
        acc[j] += x * w[j];
    }
    return fromAccumulator(acc);
  }

  /// Incremental evaluation (entry 23). A move changes only a few of the
  /// 64 board inputs (the bits of the board word), so layer 1's board part
  /// is kept per position and updated by the changed bits; the 6 reserve
  /// inputs (counts 0-4, the side to move's first) are added at evaluation
  /// from precomputed rows. Same integers as evalInt8, so the same result.
  /// @param acc h int32: the bias plus the board bits' rows
  /// Accumulators of a position (Game::key's board and rest words): two
  /// views, [t * h, t * h + h) for side t to move, each with layer 1's bias,
  /// board rows and reserve rows (the reserve inputs list the side to
  /// move's three counts first, so the views differ only there)
  void rootAccumulators(uint64_t board, uint64_t rest, Acc *acc) const {
    for (int32_t t = 0; t < 2; ++t) {
      Acc *view = acc + static_cast<size_t>(t) * h_;
      std::copy(b1q16_.begin(), b1q16_.end(), view);
      for (uint64_t bits = board; bits != 0; bits &= bits - 1)
        addRow(view, boardRow(__builtin_ctzll(bits)));
      for (int32_t i = 0; i < 6; ++i) {
        const int32_t c = count(rest, (3 * t + i) % 6);
        for (int32_t k = 0; k < c; ++k)
          addRow(view, reserveRow(i));
      }
    }
  }
  /// A child's two views from its parent's: the changed board bits, and the
  /// changed reserve count (a placement takes one piece)
  void updateAccumulators(const Acc *parent, uint64_t parent_board,
                          uint64_t parent_rest, uint64_t board, uint64_t rest,
                          Acc *child) const {
    for (int32_t t = 0; t < 2; ++t)
      updateView(parent + static_cast<size_t>(t) * h_, parent_board,
                 parent_rest, board, rest, t,
                 child + static_cast<size_t>(t) * h_);
  }
  /// Search score (scoreInt8) of a child from its parent's views, in one
  /// pass, building only the view of the child's side to move (lazy,
  /// entry 23)
  float scoreFromParent(const Acc *parent, uint64_t parent_board,
                        uint64_t parent_rest, uint64_t board,
                        uint64_t rest) const {
    const int32_t t = static_cast<int32_t>(rest & 1);
    // The rows to add and subtract (changed board bits, the changed reserve
    // count), then the activations straight from parent + rows, a block of
    // 64 at a time in registers: no accumulator stored (fused, entry 23)
    const Acc *add[72], *sub[72];  // at most 64 board bits + 4 reserves
    int32_t na = 0, ns = 0;
    for (uint64_t on = board & ~parent_board; on != 0; on &= on - 1)
      add[na++] = boardRow(__builtin_ctzll(on));
    for (uint64_t off = parent_board & ~board; off != 0; off &= off - 1)
      sub[ns++] = boardRow(__builtin_ctzll(off));
    for (int32_t piece = 0; piece < 6; ++piece) {
      int32_t d = count(rest, piece) - count(parent_rest, piece);
      const Acc *row = reserveRow((piece - 3 * t + 6) % 6);
      for (; d > 0; --d)
        add[na++] = row;
      for (; d < 0; ++d)
        sub[ns++] = row;
    }
    const Acc *base = parent + static_cast<size_t>(t) * h_;
    alignas(32) uint8_t act[kMaxHidden];
    for (int32_t j0 = 0; j0 < h_; j0 += 64) {
      Acc v[64];
      for (int32_t j = 0; j < 64; ++j)
        v[j] = base[j0 + j];
      for (int32_t k = 0; k < na; ++k)
        for (int32_t j = 0; j < 64; ++j)
          v[j] = static_cast<Acc>(v[j] + add[k][j0 + j]);
      for (int32_t k = 0; k < ns; ++k)
        for (int32_t j = 0; j < 64; ++j)
          v[j] = static_cast<Acc>(v[j] - sub[k][j0 + j]);
      for (int32_t j = 0; j < 64; ++j)
        act[j0 + j] = static_cast<uint8_t>(
            std::min(std::max(static_cast<int32_t>(v[j]) >> 3, 0), 127));
    }
    return kScoreScale * fromActivations(act);
  }

 private:
  static int32_t count(uint64_t rest, int32_t piece) {
    return static_cast<int32_t>((rest >> (4 + 4 * piece)) & 0xF);
  }
  const Acc *boardRow(int32_t bit) const {
    return board_rows_.data() + static_cast<size_t>(bit) * h_;
  }
  /// One piece in reserve slot i (slot 0-2: the side to move's)
  const Acc *reserveRow(int32_t slot) const {
    return reserve_rows_.data() + static_cast<size_t>(slot) * h_;
  }
  void updateView(const Acc *parent, uint64_t parent_board,
                  uint64_t parent_rest, uint64_t board, uint64_t rest,
                  int32_t t, Acc *__restrict out) const {
    std::copy(parent, parent + h_, out);
    for (uint64_t on = board & ~parent_board; on != 0; on &= on - 1)
      addRow(out, boardRow(__builtin_ctzll(on)));
    for (uint64_t off = parent_board & ~board; off != 0; off &= off - 1)
      subRow(out, boardRow(__builtin_ctzll(off)));
    for (int32_t piece = 0; piece < 6; ++piece) {
      const int32_t d = count(rest, piece) - count(parent_rest, piece);
      if (d == 0)
        continue;
      const Acc *row = reserveRow((piece - 3 * t + 6) % 6);
      for (int32_t k = 0; k < d; ++k)
        addRow(out, row);
      for (int32_t k = 0; k > d; --k)
        subRow(out, row);
    }
  }
  template <typename T>
  void addRow(T *__restrict acc, const T *__restrict row) const {
    for (int32_t j = 0; j < h_; ++j)
      acc[j] = static_cast<T>(acc[j] + row[j]);
  }
  template <typename T>
  void subRow(T *__restrict acc, const T *__restrict row) const {
    for (int32_t j = 0; j < h_; ++j)
      acc[j] = static_cast<T>(acc[j] - row[j]);
  }

  /// Layers 2 and 3 from layer 1's accumulator
  template <typename T> float fromAccumulator(const T *__restrict acc) const {
    alignas(32) uint8_t act_buf[kMaxHidden];
    uint8_t *__restrict act = act_buf;
    const int32_t h = h_;
    for (int32_t j = 0; j < h; ++j)
      act[j] = static_cast<uint8_t>(
          std::min(std::max(static_cast<int32_t>(acc[j]) >> 3, 0), 127));
    return fromActivations(act_buf);
  }

  /// Layers 2 and 3 from layer 1's clipped activations (uint8, 0-127).
  /// Most groups of 4 activations are all zero (61% at search leaves), so
  /// only the nonzero ones are multiplied: their indices come from a
  /// compare and a table lookup, 8 groups at a time, with no branch on the
  /// data (a branch per group mispredicted). Three sets of the 4
  /// accumulators take the groups in turn, so three vpdpbusd chains are in
  /// flight (one set waited on each instruction's latency). The integer
  /// sums are the same in any order.
  float fromActivations(const uint8_t *act_buf) const {
    const int32_t n = h_ / 4;
    alignas(32) uint16_t nz[kMaxHidden / 4 + 8];
    int32_t count = 0;
    for (int32_t g = 0; g < n; g += 8) {
      const __m256i v = _mm256_load_si256(
          reinterpret_cast<const __m256i *>(act_buf + 4 * g));
      const uint32_t bits =
          ~static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(
              _mm256_cmpeq_epi32(v, _mm256_setzero_si256())))) &
          0xFF;
      const __m128i idx = _mm_add_epi16(
          _mm_load_si128(reinterpret_cast<const __m128i *>(kSmallNetNonzero.idx[bits])),
          _mm_set1_epi16(static_cast<int16_t>(g)));
      _mm_storeu_si128(reinterpret_cast<__m128i *>(nz + count), idx);
      count += __builtin_popcount(bits);
    }
    constexpr int32_t kSets = 3;
    __m256i sum[kSets][4];
    for (int32_t s = 0; s < kSets; ++s)
      for (int32_t r = 0; r < 4; ++r)
        sum[s][r] = _mm256_setzero_si256();
    const uint32_t *groups = reinterpret_cast<const uint32_t *>(act_buf);
    int32_t i = 0;
    for (; i + kSets <= count; i += kSets) {
      for (int32_t s = 0; s < kSets; ++s) {
        const int32_t g = nz[i + s];
        const __m256i in = _mm256_set1_epi32(static_cast<int32_t>(groups[g]));
        const __m256i *w =
            reinterpret_cast<const __m256i *>(w2q_.data() + g * 128);
        for (int32_t r = 0; r < 4; ++r)
          sum[s][r] = dotAdd(sum[s][r], in, _mm256_loadu_si256(w + r));
      }
    }
    for (; i < count; ++i) {
      const int32_t g = nz[i];
      const __m256i in = _mm256_set1_epi32(static_cast<int32_t>(groups[g]));
      const __m256i *w =
          reinterpret_cast<const __m256i *>(w2q_.data() + g * 128);
      for (int32_t r = 0; r < 4; ++r)
        sum[0][r] = dotAdd(sum[0][r], in, _mm256_loadu_si256(w + r));
    }
    alignas(32) int32_t out[32];
    for (int32_t r = 0; r < 4; ++r) {
      __m256i t = sum[0][r];
      for (int32_t s = 1; s < kSets; ++s)
        t = _mm256_add_epi32(t, sum[s][r]);
      _mm256_store_si256(reinterpret_cast<__m256i *>(out + 8 * r), t);
    }
    float h2[32];
    for (int32_t k = 0; k < 32; ++k)
      h2[k] = static_cast<float>(out[k]) + b2q_[k];
    return output(h2, w2_inverse_);
  }

  /// sum + (four uint8 x int8 products added per int32 lane): vpdpbusd
  /// where AVX-VNNI exists, else its AVX2 equivalent. maddubs saturates
  /// pairs to int16, but activations are at most 127 and weights within
  /// +-127, so a pair is at most 2 x 127 x 127 = 32258: never saturates,
  /// and the two give identical sums.
  static __m256i dotAdd(__m256i sum, __m256i u8, __m256i s8) noexcept {
#if defined(__AVXVNNI__)
    return _mm256_dpbusd_avx_epi32(sum, u8, s8);
#else
    const __m256i pairs = _mm256_maddubs_epi16(u8, s8);
    return _mm256_add_epi32(sum,
                            _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
#endif
  }

  /// Layer 3, before the tanh: b3 + sum of clamp(h2 x scale, 0, 1) x w3,
  /// one fused multiply-add at a time in order. The clamps are vector
  /// max/min with std::max/std::min's operand order (the same values, signs
  /// of zero included); terms with a zero factor leave the sum unchanged, so
  /// only the nonzero ones are added (a bit mask, no branch per term; the
  /// compiler had branched on every clamp)
  float output(const float *h2, float scale) const {
    alignas(32) float c[32];
    uint32_t nonzero = 0;
    const __m256 s = _mm256_set1_ps(scale), zero = _mm256_setzero_ps(),
                 one = _mm256_set1_ps(1.0F);
    for (int32_t r = 0; r < 4; ++r) {
      __m256 x = _mm256_mul_ps(_mm256_loadu_ps(h2 + 8 * r), s);
      x = _mm256_min_ps(one, _mm256_max_ps(zero, x));
      _mm256_store_ps(c + 8 * r, x);
      nonzero |= static_cast<uint32_t>(_mm256_movemask_ps(
                     _mm256_cmp_ps(x, zero, _CMP_NEQ_UQ)))
                 << (8 * r);
    }
    float out = b3_;
    for (; nonzero != 0; nonzero &= nonzero - 1) {
      const int32_t k = __builtin_ctz(nonzero);
      out = std::fma(c[k], w3_[k], out);
    }
    return out;
  }

  void quantize(const std::vector<float> &w2_rows) {
    // Layer 1: accumulator units of 1/(127 * 8); inputs are x 4
    w1q_.resize(w1_.size());
    for (size_t i = 0; i < w1_.size(); ++i)
      w1q_[i] = static_cast<int16_t>(std::lround(w1_[i] * 254.0F));
    b1q_.resize(h_);
    for (int32_t j = 0; j < h_; ++j)
      b1q_[j] = static_cast<int32_t>(std::lround(b1_[j] * 1016.0F));
    // Incremental rows: a board bit is input 4; reserve slot i with count c
    board_rows_.resize(64 * static_cast<size_t>(h_));
    for (int32_t b = 0; b < 64; ++b)
      for (int32_t j = 0; j < h_; ++j)
        board_rows_[static_cast<size_t>(b) * h_ + j] =
            static_cast<Acc>(4 * w1q_[static_cast<size_t>(b) * h_ + j]);
    reserve_rows_.resize(6 * static_cast<size_t>(h_));
    for (int32_t i = 0; i < 6; ++i)
      for (int32_t j = 0; j < h_; ++j)
        reserve_rows_[static_cast<size_t>(i) * h_ + j] =
            static_cast<Acc>(w1q_[static_cast<size_t>(64 + i) * h_ + j]);
    b1q16_.assign(b1q_.begin(), b1q_.end());
    // Layer 2: weights x 64, saturated at +-127 (|w| <= 1.98, as NNUE
    // clips them in training); SMALL_NET_W2_SCALE overrides the scale
    const char *env = std::getenv("SMALL_NET_W2_SCALE");
    w2_scale_ = env != nullptr ? static_cast<float>(std::atof(env)) : 64.0F;
    w2q_.resize(w2_rows.size());
    for (int32_t g = 0; g < h_ / 4; ++g)
      for (int32_t k = 0; k < 32; ++k)
        for (int32_t b = 0; b < 4; ++b)
          w2q_[static_cast<size_t>(g) * 128 + k * 4 + b] =
              static_cast<int8_t>(std::clamp<long>(
                  std::lround(
                      w2_rows[static_cast<size_t>(k) * h_ + 4 * g + b] *
                      w2_scale_),
                  -127, 127));
    for (int32_t k = 0; k < 32; ++k)
      b2q_[k] = b2_[k] * 127.0F * w2_scale_;
    w2_inverse_ = 1.0F / (127.0F * w2_scale_);
  }

  int32_t h_{0};
  std::vector<float> w1_, b1_, w2_, b2_, w3_;
  float b3_{0};
  std::vector<int16_t> w1q_;
  std::vector<int32_t> b1q_;
  std::vector<Acc> board_rows_, reserve_rows_, b1q16_;
  std::vector<int8_t> w2q_;
  float b2q_[32]{};
  float w2_scale_{1};
  float w2_inverse_{1};  // 1 / (127 x w2_scale_), layer 2's output scale
};

#endif
