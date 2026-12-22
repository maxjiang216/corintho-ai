#include "trainmc.h"
#include "solver.h"
#include <atomic>
#include <chrono>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>

#include <fstream>
#include <random>
#include <vector>

#include <gsl/gsl>

#include "move.h"
#include "node.h"

namespace {

/// @brief condition != 0 ? a : b, for floats, with integer bit masks
/// @details Under GCC's default -ftrapping-math a float ?: stays a branch,
/// and a branch in a loop stops it from vectorizing. The same selection on
/// the bit patterns becomes a vector blend (worklog entry 26).
inline float selectFloat(uint32_t condition, float a, float b) noexcept {
  const uint32_t mask = 0U - static_cast<uint32_t>(condition != 0);
  uint32_t ab, bb;
  std::memcpy(&ab, &a, sizeof(ab));
  std::memcpy(&bb, &b, sizeof(bb));
  const uint32_t rb = (ab & mask) | (bb & ~mask);
  float r;
  std::memcpy(&r, &rb, sizeof(r));
  return r;
}

}  // namespace

TrainMC::TrainMC(std::mt19937 *generator, float *to_eval, int32_t max_searches,
                 int32_t searches_per_eval, float c_puct, float epsilon,
                 bool testing)
    : max_searches_{max_searches}, searches_per_eval_{searches_per_eval},
      c_puct_{c_puct}, epsilon_{epsilon}, to_eval_{to_eval}, testing_{testing},
      generator_{generator} {
  // We cannot have only 1 search as
  // choosing a move requires having visited at least one child
  assert(max_searches_ > 0);
  assert(searches_per_eval_ > 0);
  assert(c_puct_ > 0.0);
  assert(epsilon_ >= 0.0 && epsilon_ <= 1.0);
  assert(generator_ != nullptr);
  // Two 32-bit outputs make one 64-bit seed. Two statements, so the order in
  // which they are drawn is defined.
  noise_state_ = static_cast<uint64_t>((*generator_)()) << 32;
  noise_state_ |= (*generator_)();
  // seached_ will only ever need this many elements
  searched_.reserve(searches_per_eval_);
}

TrainMC::~TrainMC() {
  delete root_;
}

TrainMC::TrainMC(std::mt19937 *generator, float *to_eval, int32_t max_searches,
                 int32_t searches_per_eval, float c_puct, float epsilon,
                 int32_t board[4 * kBoardSize], int32_t to_play,
                 int32_t pieces[6])
    : TrainMC{generator, to_eval, max_searches, searches_per_eval,
              c_puct,    epsilon, true} {
  createRoot(Game{board, to_play, pieces}, 0);
}

Node *TrainMC::root() const noexcept {
  return root_;
}

float TrainMC::eval() const noexcept {
  return root_->evaluation();
}

int32_t TrainMC::num_requests() const noexcept {
  return searched_.size();
}

bool TrainMC::no_requests() const noexcept {
  return searched_.size() == 0;
}

bool TrainMC::uninitialized() const noexcept {
  return root_ == nullptr;
}

int32_t TrainMC::num_nodes() const noexcept {
  if (root_ == nullptr) {
    return 0;
  }
  return root_->countNodes();
}

bool TrainMC::done() const noexcept {
  return root_->terminal();
}

bool TrainMC::drawn() const noexcept {
  return root_->drawn();
}

void TrainMC::null_root() noexcept {
  assert(root_ != nullptr);
  delete root_;
  root_ = nullptr;
  cur_ = nullptr;
}

void TrainMC::writeRequests(float *game_states) const noexcept {
  assert(searched_.size() <= searches_per_eval_);
  for (size_t i = 0; i < searched_.size(); ++i) {
    searched_[i]->writeGameState(game_states + i * kGameStateSize);
  }
}

void TrainMC::getLegalMoves(int32_t legal_moves[kNumMoves]) const noexcept {
  assert(!uninitialized());
  assert(searched_.size() <= searches_per_eval_);
  std::bitset<kNumMoves> legal;
  root_->getLegalMoves(legal);
  for (int32_t i = 0; i < kNumMoves; ++i) {
    if (legal[i]) {
      legal_moves[i] = 1;
    } else {
      legal_moves[i] = 0;
    }
  }
}

int32_t TrainMC::chooseMove(float game_state[kGameStateSize],
                            float prob_sample[kNumMoves],
                            int32_t *visit_count) noexcept {
  assert(!uninitialized());
  assert(searched_.size() == 0);
  if (!testing_) {  // Write samples if we are not testing
    // Before moving down, read the samples from the root node
    root_->writeGameState(game_state);
    // Clear the probability sample
    // We will write the probabilities when we determine which move to do
    std::memset(prob_sample, 0, kNumMoves * sizeof(float));
  }
  // Winning position. Will choose the first winning move.
  if (root_->won()) {
    return chooseMoveWon(prob_sample);
  }
  // Losing or drawn position. Will choose the best move with the most
  // searches.
  if (root_->lost() || root_->drawn()) {
    return chooseMoveLostDrawn(prob_sample);
  }
  // The sampling temperature affects the move played, independently of
  // the policy target. Preserve all child visits on unresolved roots.
  int32_t total = 0;
  if (prob_sample != nullptr) {
    for (const Node *child = root_->first_child(); child;
         child = child->next_sibling()) {
      total += child->visits();
      prob_sample[child->child_id()] = static_cast<float>(child->visits());
    }
  }
  const int32_t choice = root_->depth() < kNumOpeningMoves && !testing_
                             ? chooseMoveOpening()
                             : chooseMoveNormal();
  if (prob_sample != nullptr) {
    if (total > 0)
      for (int32_t i = 0; i < kNumMoves; ++i)
        prob_sample[i] /= static_cast<float>(total);
    else
      prob_sample[choice] = 1.0F;
  }
  if (visit_count != nullptr)
    *visit_count = total;
  return choice;
}

bool TrainMC::budgetLeft() const noexcept {
  return searches_done_ < max_searches_ && root_->visits() < kMaxRootVisits;
}

bool TrainMC::doIteration(float eval[], float probs[]) {
  assert(to_eval_ != nullptr);
  assert(searches_done_ <= max_searches_);
  // This is the first iteration of a game
  if (uninitialized()) {
    // Initialize the Monte Carlo search tree
    root_ = new Node();
    cur_ = root_;
    // "Search" the root node
    searches_done_ = 1;
    // Request an evaluation
    // The result is not deduced at this point
    cur_->writeGameState(to_eval_);
    searched_.push_back(cur_);
    assert(searched_.size() <= searches_per_eval_);
    return false;
  }
  // This occurs when we receive a new root from the opponent
  // We should ignore the all_visited and not increment visit count
  if (searches_done_ == 0 && root_->visits() == 1 && root_->all_visited()) {
    searches_done_ = 1;
    // We need an evaluation
    cur_->writeGameState(to_eval_);
    searched_.push_back(cur_);
    assert(searched_.size() <= searches_per_eval_);
    return false;
  }
  // At the start of a turn, there are no evaluations
  if (searched_.size() > 0)
    receiveEval(eval, probs);
  while (static_cast<int32_t>(searched_.size()) < searches_per_eval_ &&
         budgetLeft() && !root_->known() && !root_->all_visited()) {
    search();
  }
  // Add a check for the number of requests
  // We should only choose a move if we have received all evaluations
  return (!budgetLeft() || root_->known()) && searched_.size() == 0;
}

bool TrainMC::receiveOpponentMove(int32_t move_choice, const Game &game,
                                  int32_t depth) {
  Node *cur = root_->first_child();
  Node *prev = nullptr;
  while (cur != nullptr) {
    if (cur->child_id() == move_choice) {
      // A leaf the node solver proved has no children and was never given
      // network priors, so it cannot serve as a root; rebuild it below
      // like an unsearched move (entry 15)
      if (cur->known() && !cur->terminal() && cur->first_child() == nullptr)
        break;
      moveDown(prev);
      return false;
    }
    prev = cur;
    cur = cur->next_sibling();
  }
  // Haven't searched this move yet (or it was a proven leaf)
  // The current tree is not needed
  delete root_;
  // Copy opponent game state into our root
  root_ = nullptr;
  createRoot(game, depth);
  // We need an evaluation
  cur_->writeGameState(to_eval_);
  searched_.push_back(cur_);
  assert(searched_.size() <= searches_per_eval_);
  searches_done_ = 1;
  return true;
}

void TrainMC::createRoot(const Game &game, int32_t depth) {
  assert(root_ == nullptr);
  root_ = new Node(game, depth);
  cur_ = root_;
}

void TrainMC::getFilteredProbs(float probs[kNumMoves],
                               float filtered_probs[]) const noexcept {
  // The edges already hold the legal move IDs (still in ascending order here;
  // setProbs reorders them afterwards), so index them directly instead of
  // scanning all 96 moves looking for matches.
  const int32_t num_edges = cur_->num_legal_moves();
  float sum = 0.0;
  for (int32_t i = 0; i < num_edges; ++i) {
    const float prior = probs[cur_->move_id(i)];
    filtered_probs[i] = std::isfinite(prior) && prior > 0 ? prior : 0;
    sum += filtered_probs[i];
  }
  // Factoring this out saves division operations
  if (!(sum > 0.0F) || !std::isfinite(sum)) {
    std::fill_n(filtered_probs, num_edges, (1 - epsilon_) / num_edges);
    return;
  }
  float scalar = 1.0F / sum * (1 - epsilon_);
  for (int32_t i = 0; i < num_edges; ++i) {
    filtered_probs[i] *= scalar;
  }
}

uint64_t TrainMC::nextNoiseBits() noexcept {
  // splitmix64 (Steele, Lea and Flood; constants from Vigna's reference
  // implementation). Passes BigCrush; period 2^64.
  uint64_t z = (noise_state_ += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

void TrainMC::generateDirichlet(float dirichlet[]) noexcept {
  const int32_t num_edges = cur_->num_legal_moves();
  // A bucket index needs 10 bits, so each 64-bit draw supplies six. Leftover
  // indices at the end of a node are discarded, so the stream consumed
  // depends only on num_edges and stays reproducible for a seed.
  constexpr int32_t kGammaBits = 10;
  constexpr int32_t kIndicesPerDraw = 64 / kGammaBits;
  static_assert(kNumGammaBuckets == 1 << kGammaBits,
                "bucket index width must match the gamma table size");
  float sum = 0.0;
  for (int32_t i = 0; i < num_edges; i += kIndicesPerDraw) {
    uint64_t bits = nextNoiseBits();
    const int32_t end = std::min(i + kIndicesPerDraw, num_edges);
    for (int32_t j = i; j < end; ++j) {
      dirichlet[j] = gamma_samples[bits & (kNumGammaBuckets - 1)];
      bits >>= kGammaBits;
      sum += dirichlet[j];
    }
  }
  float scalar = 1.0F / sum * epsilon_;
  for (int32_t i = 0; i < num_edges; ++i) {
    dirichlet[i] *= scalar;
  }
}

void TrainMC::setProbs(float filtered_probs[], float dirichlet[]) noexcept {
  // Combine probabilities and Dirichlet noise
  const int32_t num_edges = cur_->num_legal_moves();
  float weighted_probs[num_edges];
  float max_prob = 0.0;
  for (int32_t j = 0; j < num_edges; ++j) {
    weighted_probs[j] = filtered_probs[j] + dirichlet[j];
    max_prob = std::max(weighted_probs[j], max_prob);
  }
  // Scale up probabilities and convert to integers
  float denom = Node::kMaxProbability / max_prob;
  int32_t final_sum = 0;
  for (int32_t j = 0; j < num_edges; ++j) {
    // Make all probabilities positive
    // Round to nearest by adding 0.5 and truncating. This is two inline
    // instructions; lround is a libm call (~30 instructions) because it must
    // handle NaN, overflow and negative halves, none of which occur here: the
    // value is always in (0, 511]. Over every float in (0, 511.5] the result
    // matches lround except x = 0.49999997, which the clamp to 1 absorbs.
    int32_t prob =
        std::max(1, static_cast<int32_t>(weighted_probs[j] * denom + 0.5f));
    cur_->set_probability(j, prob);
    final_sum += prob;
  }
  cur_->set_denominator(1.0F / static_cast<float>(final_sum));
}

void TrainMC::receiveEval(float eval[], float probs[]) noexcept {
  assert(eval != nullptr);
  assert(probs != nullptr);
  for (size_t i = 0; i < searched_.size(); ++i) {
    cur_ = searched_[i];
    float filtered_probs[cur_->num_legal_moves()];
    getFilteredProbs(probs + kNumMoves * i, filtered_probs);
    // Generate Dirichlet noise
    float dirichlet[cur_->num_legal_moves()];
    generateDirichlet(dirichlet);
    // Set probabilities
    setProbs(filtered_probs, dirichlet);
    // A fresh root has no provisional value to remove.
    if (cur_ == root_) {
      cur_->set_evaluation(eval[i]);
      continue;
    }
    float cur_eval = eval[i];
    while (cur_->parent() != nullptr) {
      // Correct default +1 evaluation
      cur_->increase_evaluation(cur_eval - 1.0F);
      // Reset this marker
      cur_->set_all_visited(false);
      cur_eval *= -1.0F;
      cur_ = cur_->parent();
    }
    // Propagate to the root
    cur_->increase_evaluation(cur_eval - 1.0F);
  }
  root_->set_all_visited(false);
  searched_.clear();
}

int32_t TrainMC::chooseHighProbMove() const noexcept {
  float max_prob = 0.0F;
  int32_t choice = 0;
  for (int32_t i = 0; i < root_->num_legal_moves(); ++i) {
    if (root_->probability(i) > max_prob) {
      max_prob = root_->probability(i);
      choice = root_->move_id(i);
    }
  }
  return choice;
}

int32_t TrainMC::chooseMoveWon(float prob_sample[kNumMoves]) noexcept {
  Node *cur = root_->first_child();
  Node *prev = nullptr;
  Node *best_prev = nullptr;
  int32_t choice = 0;
  // If the root is a deduced win, find the first winning move
  // There should only ever be 1 winning move, since after it is found,
  // the node is not searched again
  // Temperature is 0 in this case, even in the opening.
  while (cur != nullptr) {
    // Winning moves lead to lost positions
    if (cur->lost()) {
      choice = cur->child_id();
      best_prev = prev;
      break;
    }
    prev = cur;
    cur = cur->next_sibling();
  }
  // Set the probability of the winning move to 1
  if (prob_sample != nullptr)
    prob_sample[choice] = 1.0;
  // Move down the tree
  moveDown(best_prev);
  return choice;
}

int32_t TrainMC::chooseMoveLostDrawn(float prob_sample[kNumMoves]) noexcept {
  int32_t max_visits = 0;
  Node *cur = root_->first_child();
  Node *prev = nullptr;
  Node *best_prev = nullptr;
  int32_t choice = 0;
  // For losing and drawn positions, find the move with the most searches
  // The most searched line is likely the one with the longest and/or hardest
  // to find win or draw which is practically better. The logic is the same in
  // both cases except we avoid choosing losing moves in a drawn position.
  // Temperature is 0 in this case, even in the opening.
  while (cur != nullptr) {
    if (cur->visits() > max_visits && (root_->lost() || !cur->won())) {
      choice = cur->child_id();
      best_prev = prev;
      max_visits = cur->visits();
    }
    prev = cur;
    cur = cur->next_sibling();
  }
  if (prob_sample != nullptr)
    prob_sample[choice] = 1.0;
  moveDown(best_prev);
  return choice;
}

int32_t TrainMC::chooseMoveOpening() noexcept {
  assert(root_->depth() < kNumOpeningMoves);
  assert(!testing_);
  assert(!root_->known());
  Node *best_prev = nullptr;
  int32_t choice = chooseHighProbMove();
  // Count the number of visits to non-losing moves
  // Which will be the denominator for the probabilities
  int32_t visits = 0;
  Node *cur = root_->first_child();
  while (cur != nullptr) {
    // Exclude losing moves
    if (!cur->won()) {
      visits += cur->visits();
    }
    cur = cur->next_sibling();
  }
  // 1 search or all losing moves
  if (visits == 0) {
    // Reset tree (we likely won't use any of it anyways)
    Node *new_root =
        new Node(root_->game(), nullptr, nullptr, choice, root_->depth() + 1);
    delete root_;
    root_ = new_root;
    cur_ = root_;
    searches_done_ = 0;
    return choice;
  }
  // Choose a random move weighted by the number of visits
  int32_t target = (*generator_)() % visits;
  int32_t total = 0;
  cur = root_->first_child();
  best_prev = nullptr;
  while (cur != nullptr) {
    // Exclude losing moves
    if (!cur->won()) {
      total += cur->visits();
      if (total > target) {
        choice = cur->child_id();
        break;
      }
    }
    best_prev = cur;
    cur = cur->next_sibling();
  }
  moveDown(best_prev);
  return choice;
}

int32_t TrainMC::chooseMoveNormal() noexcept {
  assert(!root_->known());
  int32_t max_visits = 0;
  float max_eval = 0.0;
  Node *cur = root_->first_child();
  Node *prev = nullptr;
  Node *best_prev = nullptr;
  // If there are no children (1 search) or all children are losing moves,
  // choose based on probabilities
  int32_t choice = chooseHighProbMove();
  // Choose the move with the most searches.
  // Break ties with evaluation.
  // We never choose losing moves and treat draws as having evaluation 0.
  while (cur != nullptr) {
    if (!cur->won()) {
      float eval = -cur->evaluation();
      if (cur->result() == kResultDraw || cur->result() == kDeducedDraw) {
        eval = 0.0;
      }
      if (cur->visits() > max_visits ||
          (cur->visits() == max_visits && eval > max_eval)) {
        choice = cur->child_id();
        best_prev = prev;
        max_visits = cur->visits();
        max_eval = eval;
      }
    }
    prev = cur;
    cur = cur->next_sibling();
  }
  // 1 search or all losing moves
  if (max_visits == 0) {
    // Reset tree (we likely won't use any of it anyways)
    Node *new_root =
        new Node(root_->game(), nullptr, nullptr, choice, root_->depth() + 1);
    delete root_;
    root_ = new_root;
    cur_ = root_;
    searches_done_ = 0;
    return choice;
  }

  moveDown(best_prev);
  return choice;
}

void TrainMC::moveDown(Node *prev) noexcept {
  // Extricate the node we want
  Node *new_root;
  // Chosen node is first child
  if (prev == nullptr) {
    new_root = root_->first_child();
    root_->set_first_child(new_root->next_sibling());
  } else {
    new_root = prev->next_sibling();
    prev->set_next_sibling(new_root->next_sibling());
  }
  // Remove new root from the tree
  // So that it is not deleted with the old root
  new_root->null_next_sibling();
  new_root->null_parent();
  delete root_;
  root_ = new_root;
  cur_ = root_;
  searches_done_ = 0;
  assert(searched_.size() == 0);
}

void TrainMC::propagateTerminal() noexcept {
  // Results are from the point of view of the player to move. A position is
  // won if any move leads to a lost position, lost if every move leads to a
  // won position, and drawn if every move leads to a won or drawn position
  // and at least one to a drawn one. Otherwise it is unknown.
  // We can only deduce more results from new terminal nodes, or from new
  // leaves the node solver proved (entry 15)
  assert(cur_->known());
  Node *cur = cur_;
  while (cur != root_) {
    // We only need one loss to deduce a win
    if (cur->lost()) {
      cur = cur->parent();
      cur->set_result(kDeducedWin);
    } else {
      cur = cur->parent();
      Node *cur_child = cur->first_child();
      // Position has a drawing move
      bool has_draw = false;
      int32_t edge_index = 0;
      while (cur_child != nullptr) {
        // If there is an unknown or unvisited move, we can deduce no further
        if (cur_child->child_id() != cur->move_id(edge_index) ||
            !cur_child->known()) {
          return;
        }
        // A lost child would already have made this position won, so a
        // known child here is either won or drawn
        if (cur_child->drawn()) {
          has_draw = true;
        }
        cur_child = cur_child->next_sibling();
        ++edge_index;
      }
      // There are unvisited moves after the last visited move
      if (edge_index < cur->num_legal_moves())
        return;
      // No winning or unknown moves
      // If there are any drawing moves, the position is a draw
      if (has_draw) {
        cur->set_result(kDeducedDraw);
      }
      // Otherwise, there are only losing moves, so the position is a loss
      else {
        cur->set_result(kDeducedLoss);
      }
    }
  }
}

TrainMC::ChooseNextOutput TrainMC::chooseNext() noexcept {
  // An unvisited edge scores prior * c_puct * sqrt(N), in which only the prior
  // varies, so among unvisited edges only the highest prior can win. The
  // visited edges are kept as a prefix of the edge array, in the order they
  // were expanded, and the first edge after them is always the best
  // unvisited one (promoteBestEdge, below, maintains this). So score the
  // children, then that one edge; the other unvisited edges cannot win.
  //
  // The children are scored from the statistics this node keeps for them
  // (Node::child_stats), contiguous arrays that each child keeps equal to its
  // own fields. Walking the child list instead meant one dependent load per
  // child through nodes scattered across the arena.
  float max_eval = kNegInf;
  int32_t best = -1;
  // Factor this value out, as it is expense to compute
  const float v_sqrt = c_puct_ * std::sqrt(static_cast<float>(cur_->visits()));
  const Node::ChildStats stats = cur_->child_stats();
  const int32_t num_children = stats.count;
  // First descent into this node. The best edge is only put in place now,
  // not when the priors arrive: two thirds of evaluated nodes never get here.
  // Every later position is lined up when the edge before it is expanded.
  if (num_children == 0)
    cur_->promoteBestEdge(0);
#ifndef NDEBUG
  {
    // The mirrored statistics must match the children, in list order
    int32_t i = 0;
    for (Node *child = cur_->first_child(); child != nullptr;
         child = child->next_sibling(), ++i) {
      assert(i < num_children && stats.child[i] == child);
      assert(child->child_id() == cur_->move_id(i));
      assert(stats.evaluation[i] == child->evaluation());
      assert(stats.visits[i] == static_cast<float>(child->visits()));
      assert(((stats.flags[i] & Node::kSkipChild) != 0) ==
             ((child->known() && !child->drawn()) || child->all_visited()));
      assert(((stats.flags[i] & Node::kDrawnChild) != 0) == child->drawn());
    }
    assert(i == num_children);
  }
#endif
  // Score every child without branching, then take the first maximum. The
  // scores are computed in float throughout; double literals used to promote
  // them (removed in worklog/2026-09-25-nn-architectures, entry 02, which
  // changes some choices between near-equal children). Taking the first
  // index holding the maximum reproduces the old strict > scan. Without
  // branches the scoring loop vectorizes, and the flag tests no longer
  // mispredict. Nodes with many children dominate this loop: 70% of the
  // children scored belong to nodes with 20 or more (worklog entry 26).
  float score[Node::kMaxEdges];
  for (int32_t i = 0; i < num_children; ++i) {
    // Same as cur_->probability(i) * v_sqrt, read through stats
    const float weighted = static_cast<float>(stats.edges[i].probability()) *
                           stats.denominator * v_sqrt;
    const float visits = stats.visits[i];
    const float normal =
        -1.0F * stats.evaluation[i] / visits + weighted / (visits + 1.0F);
    // Known draw, use evaluation 0
    const float u =
        selectFloat(stats.flags[i] & Node::kDrawnChild, weighted, normal);
    // Don't all_visited nodes or won or lost positions
    // We search draws since the number of searches they have
    // makes a difference in choose_move
    // as they are not automatically chosen or excluded
    score[i] = selectFloat(stats.flags[i] & Node::kSkipChild, kNegInf, u);
  }
  for (int32_t i = 0; i < num_children; ++i) {
    if (score[i] > max_eval) {
      max_eval = score[i];
      best = i;
    }
  }
  // The best unvisited edge, if any
  const int32_t num_edges = cur_->num_legal_moves();
  if (num_children < num_edges) {
    const float u = cur_->probability(num_children) * v_sqrt;
    if (u > max_eval) {
      const int32_t choice = cur_->move_id(num_children);
      // This edge is about to become a child; line up its successor.
      if (num_children + 1 < num_edges)
        cur_->promoteBestEdge(num_children + 1);
      // A new node is inserted after the last child
      Node *last = num_children > 0 ? stats.child[num_children - 1] : nullptr;
      return ChooseNextOutput{ChooseNextOutput::Type::kNew, choice, last};
    }
  }
  // No possible moves
  if (best < 0) {
    return ChooseNextOutput{ChooseNextOutput::Type::kNone, -1, nullptr};
  }
  // Existing node
  return ChooseNextOutput{ChooseNextOutput::Type::kVisited,
                          stats.child[best]->child_id(), stats.child[best]};
}

void TrainMC::search() {
  // I feel that this should be the case anyways
  // but it is sometimes not, so we set it here.
  // It's insignificant and too hard to debug
  cur_ = root_;
  ++searches_done_;
  while (!cur_->terminal()) {
    // Choose the next node to move down to
    ChooseNextOutput res = chooseNext();
    // Count the visit and add the default evaluation below in one update.
    // We use a default evaluation of 1.0 before we have a neural net
    // evaluation This helps diversify the searches. In particular, the second
    // player has a large advantage in Corintho, so most positions the first
    // player plays has only losing moves. In such a position, a move getting
    // a 0.0 evaluation search will improve its evaluation and will very
    // likely be searched again before neural net evaluations are received.
    // This drastically decreases the effective number of searches. Most
    // pessimistically, with 1600 searches and 16 searches per evaluation, we
    // effectively get 100 searches. Change the default value from 0.0 to 1.0
    // empirically drastically improved improvement rate. Note that every node
    // visited gets this default, as opposed to a leaf node getting it and
    // having it propagate the normal way. This ensures that visited nodes are
    // maximally unlikely to get visited again.
    cur_->add_visit(1.0);
    // If no nodes were searched, this means all nodes are all_visited
    // or won or lost positions
    // This node is then all_visited
    if (res.type == ChooseNextOutput::Type::kNone) {
      cur_->set_all_visited();
      // Since no search was done
      // We need to undo the visit count and default 1.0 evaluation
      while (cur_->parent() != nullptr) {
        cur_->decrement_visits();
        cur_->decrease_evaluation(1.0);
        cur_ = cur_->parent();
      }
      // Remove search from root
      cur_->decrement_visits();
      cur_->decrease_evaluation(1.0);
      --searches_done_;
      return;
    }
    // New node at the beginning of the list
    if (res.type == ChooseNextOutput::Type::kNew && res.node == nullptr) {
      cur_->set_first_child(new Node(cur_->get_game(), cur_,
                                     cur_->first_child(), res.choice,
                                     cur_->depth() + 1));
      cur_ = cur_->first_child();
      break;
    }
    // New node somewhere else in the list
    if (res.type == ChooseNextOutput::Type::kNew) {
      res.node->set_next_sibling(new Node(cur_->get_game(), cur_,
                                          res.node->next_sibling(), res.choice,
                                          cur_->depth() + 1));
      cur_ = res.node->next_sibling();
      break;
    }
    // Existing node, continue searching
    cur_ = res.node;
  }
  // Terminal node
  // This is usually a new node
  // But may be a drawn node that has been searched before
  if (cur_->terminal()) {
    // Propagate the result
    propagateTerminal();
    // In a decisive terminal state, the person to play is always the loser
    // Otherwise the evaluation is 0.0 for a draw.
    float cur_eval = -1.0;
    if (cur_->drawn()) {
      cur_eval = 0.0;
    }
    cur_->set_evaluation(cur_eval);
    while (cur_->parent() != nullptr) {
      cur_ = cur_->parent();
      cur_eval = -cur_eval;
      cur_->increase_evaluation(cur_eval - 1.0F);
    }
  }
  // A new leaf near the end of the game: solve it exactly (entry 15)
  else if (node_horizon_ > 0 && solveLeaf()) {
  }
  // Otherwise, request an evaluation for the new node
  else {
    // Default +1 evaluation for new node
    cur_->set_evaluation(1.0);
    // Write game in correct position
    cur_->writeGameState(to_eval_ + searched_.size() * kGameStateSize);
    // Record the node in searched_
    searched_.push_back(cur_);
    assert(searched_.size() <= searches_per_eval_);
  }
  // Reset cur for next search
  // Try not doing this?
  cur_ = root_;
}

namespace {
std::atomic<uint64_t> g_node_attempts{0}, g_node_solved{0}, g_node_nanos{0};
}  // namespace

void TrainMC::nodeSolveStats(uint64_t &attempts, uint64_t &solved,
                             double &seconds) noexcept {
  attempts = g_node_attempts.load();
  solved = g_node_solved.load();
  seconds = static_cast<double>(g_node_nanos.load()) * 1e-9;
}

bool TrainMC::solveLeaf() {
  const Game &game = cur_->get_game();
  if (game.horizon() > node_horizon_)
    return false;
  // One solver per engine thread; its table is never cleared (results and
  // bounds are facts about positions), so it stays warm across searches and
  // games
  thread_local Solver solver{20};
  const auto t0 = std::chrono::steady_clock::now();
  const int32_t r = solver.solve(game, node_cap_);
  g_node_nanos.fetch_add(
      static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now() - t0)
              .count()),
      std::memory_order_relaxed);
  g_node_attempts.fetch_add(1, std::memory_order_relaxed);
  if (r == Solver::kUnknown)
    return false;
  g_node_solved.fetch_add(1, std::memory_order_relaxed);
  // Proven: known like a terminal node, and backed up with its exact value
  // instead of a network evaluation (as the terminal branch above)
  cur_->set_result(r > 0 ? kDeducedWin : r == 0 ? kDeducedDraw : kDeducedLoss);
  propagateTerminal();
  float cur_eval = static_cast<float>(r);
  cur_->set_evaluation(cur_eval);
  while (cur_->parent() != nullptr) {
    cur_ = cur_->parent();
    cur_eval = -cur_eval;
    cur_->increase_evaluation(cur_eval - 1.0F);
  }
  return true;
}
