#ifndef SELFPLAYER_H
#define SELFPLAYER_H

#include <cassert>
#include <cstdint>

#include <array>
#include <fstream>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "solver_pool.h"
#include "trainmc.h"
#include "util.h"

/// @brief A training sample for the neural network
/// @details The evaluation sample is not store as it is computed only when the
/// game is complete.
struct Sample {
  Sample(std::array<float, kGameStateSize> game_state,
         std::array<float, kNumMoves> probabilities, int32_t visits = 0)
      : game_state{game_state}, probabilities{probabilities}, visits{visits} {}
  std::array<float, kGameStateSize> game_state;
  std::array<float, kNumMoves> probabilities;
  int32_t visits;
};

/// @brief A training match with 2 TrainMC players
class SelfPlayer {
 public:
  /// @brief Root of the tree now being searched (the player to move's),
  /// or nullptr. For measurements (worklog 2026-09-25-nn-architectures,
  /// entry 08).
  const Node *searchRoot() const noexcept {
    return players_[tree(to_play_)].root();
  }
  SelfPlayer(int32_t random_seed, int32_t max_searches = 1600,
             int32_t searches_per_eval = 16, float c_puct = 1.0,
             float epsilon = 0.25,
             std::unique_ptr<std::ofstream> log_file = nullptr,
             bool testing = false, int32_t parity = 0,
             float *to_eval = nullptr);
  SelfPlayer(SelfPlayer &&other) = default;
  ~SelfPlayer() = default;

  int32_t to_play() const noexcept;
  int32_t parity() const noexcept;
  /// @brief Return the number of requests for evaluations
  /// @return The number of requests for evaluations
  int32_t num_requests() const noexcept;
  /// @brief Return the number of training samples
  /// @return The number of training samples
  int32_t num_samples() const noexcept;
  /// @brief The first player score
  /// @return The first player score
  /// @details 1.0 for a win, 0.0 for a loss, and 0.5 for a draw
  float score() const noexcept;
  /// @brief The length of the longest mating sequence found by a player
  /// @details Number of plies in the mating sequence. Also includes drawing
  /// sequences in a drawn position.
  int32_t mate_length() const noexcept;

  /// @brief Write the game states for which evaluations are requested
  /// @param game_states The array to write the game states to
  /// This is the input to the neural network
  void writeRequests(float *game_states) const noexcept;
  /// @brief Write the training samples
  /// @details This includes the game state, game outcome, and final move
  /// probabilities
  void writeSamples(float *game_states, float *eval_samples,
                    float *prob_samples,
                    float *metadata = nullptr) const noexcept;

  /// @brief Move this game's network inputs to another buffer
  /// @details The caller copies any pending rows first. Used by Trainer to
  /// keep the slots of active games a dense prefix of its batch.
  void set_to_eval(float *to_eval) noexcept;
  /// @brief Do an iteration of searches for the current player
  /// @return If the game is complete
  bool doIteration(float eval[] = nullptr, float probs[] = nullptr);

  /// @brief End games by exact solution once the position's horizon P is at
  /// most max_horizon (worklog 2026-09-25-nn-architectures, entry 14)
  /// @details The position is submitted to `pool` and the game ends at once
  /// (its trees and slot are freed); finalize() collects the result. In
  /// training, the solver also plays the game out from there and its
  /// positions become samples (entry 19); so do positions the search has
  /// proven.
  void set_solver(SolverPool *pool, int32_t max_horizon) noexcept {
    solver_pool_ = pool;
    solve_horizon_ = max_horizon;
  }
  /// @brief Label training samples with exact values (entry 20): games are
  /// played out as usual, every sample at horizon P <= max_horizon gets its
  /// position's exact value, and the earlier samples the first of these
  /// values, flipped back. Policy targets are unchanged. Not with set_solver.
  void set_relabel(SolverPool *pool, int32_t max_horizon) noexcept {
    assert(solver_pool_ == nullptr);
    relabel_pool_ = pool;
    relabel_horizon_ = max_horizon;
  }
  /// @brief After finalize: samples given an exact label, and of them the
  /// ones whose game outcome label differed
  int32_t num_relabelled() const noexcept { return num_relabelled_; }
  int32_t num_relabel_changed() const noexcept { return num_relabel_changed_; }
  /// @brief Solve search leaves with horizon P <= max_horizon (entry 15)
  /// @param model In test games, only the player of this model (0 new, 1
  /// best); -1 both
  void set_node_solver(int32_t max_horizon, uint64_t max_nodes,
                       int32_t model = -1) noexcept {
    for (int32_t p = 0; p < 2; ++p)
      if (model < 0 || p == (model + parity_) % 2)
        players_[p].set_node_solver(max_horizon, max_nodes);
  }
  /// @brief Both sides search one tree (training only; worklog
  /// 2026-09-25-nn-architectures, entry 17); call before the first iteration
  /// @details Both sides use the same network in training, and with a tree
  /// each ~20% of evaluations repeated positions the other side's tree had
  /// already evaluated. Each move still gets max_searches new searches.
  void set_shared_tree(bool shared) noexcept {
    assert(!testing_ || !shared);
    shared_tree_ = shared;
  }
  /// @brief Whether the game ended by an exact solution
  bool adjudicated() const noexcept { return adjudicated_; }
  /// @brief Wait for a submitted solve and apply its result; call before
  /// writeSamples, score and the result counts. A capped solve is retried
  /// once with 20x the nodes; still unknown, the game counts as a draw.
  /// @return false if the result stayed unknown
  bool finalize();

 private:
  /// @brief Write the evaluation of the given node
  void writeEval(Node *node) const noexcept;
  /// @brief Write the legal movesof the root
  /// @details Also write entire main line and sort other moves by visits
  void writeMoves() const noexcept;
  /// @brief Logs information immediately before a move is chosen
  void writePreMoveLogs() const noexcept;
  /// @brief Log information about move choice immediately after it is done
  void writeMoveChoice(int32_t choice) const noexcept;
  /// @brief Clean up when game is complete
  void endGame() noexcept;
  /// @brief End the game with the exact result `value` (1, 0, -1 for the
  /// side to move at the current position, at horizon `horizon`; `how`
  /// for the log: PROVEN or SOLVED)
  void adjudicate(int32_t value, int32_t horizon, const char *how) noexcept;
  /// @brief In solver mode, end the game at `position` (to_play_ to move) if
  /// its outcome is proven or it is within the solve horizon
  bool tryEnd(const Node &position);
  /// @brief Collect the relabelling solves into labels_ (in finalize)
  void finalizeRelabel();
  /// @brief At the start of an iteration: tryEnd on the current position
  bool solveStep();
  /// @brief Choose a move and write the training sample
  /// @return The ID of the chosen move
  int32_t chooseMove();
  /// @brief Choose a move and then do an iteration of searches
  bool chooseMoveAndContinue();
  /// @brief Index in players_ of player p's tree
  int32_t tree(int32_t p) const noexcept { return shared_tree_ ? 0 : p; }
  /// @brief Random generator for all operations
  /// @details Shared with the TrainMC objects
  std::mt19937 generator_{};
  /// @brief Buffer owned by this game when none was passed in
  std::unique_ptr<float[]> owned_to_eval_{};
  /// @brief Positions needing evaluation, searches_per_eval rows
  /// @details Either owned_to_eval_ or a slot in a buffer the caller owns
  /// (Trainer's batch, in training), in which case the rows are written
  /// straight into the network input and never copied.
  float *to_eval_{nullptr};
  /// @brief Monte Carlo search trees for each player
  /// @details With shared_tree_, both sides use players_[0]
  TrainMC players_[2];
  bool shared_tree_{false};
  /// @brief Whose turn it is
  int32_t to_play_{0};
  /// @brief Training samples
  std::vector<Sample> samples_{};
  int32_t exact_relabel_from_ = 0;
  /// @brief Game result for the first player
  Result result_{kResultNone};
  /// @brief Value target of the last sample (its player's result): 1 when
  /// the last mover won, 0 for a draw, -1 when an adjudicated game was lost
  float last_mover_value_{1.0F};
  SolverPool *solver_pool_{nullptr};
  int32_t solve_horizon_{0};
  std::shared_ptr<SolveJob> solve_job_{};
  /// @brief In training, the value the search proved for the position sent
  /// to the solver for its line, else Solver::kUnknown
  int32_t proven_value_{Solver::kUnknown};
  SolverPool *relabel_pool_{nullptr};
  int32_t relabel_horizon_{0};
  /// @brief Solves of the samples at P <= relabel_horizon_, by sample index
  std::vector<std::pair<int32_t, std::shared_ptr<SolveJob>>> relabel_jobs_{};
  /// @brief Exact value target per sample after finalize (NaN: none, the
  /// game outcome is used); empty without relabelling
  std::vector<float> labels_{};
  int32_t num_relabelled_{0};
  int32_t num_relabel_changed_{0};

  bool adjudicated_{false};
  /// @brief File where all logs are written to
  /// @details We use a pointer so that no memory is allocated if there is no
  /// logging file (which is true most of the time).
  std::unique_ptr<std::ofstream> log_file_{};
  /// @brief Number of the turn at which some player finds a mating sequence
  /// (or draw)
  /// TODO: Test this, as it is currently very inaccurate.
  int32_t mate_turn_{0};
  /// @brief Parity for which model corresponds to which player during testing
  int32_t parity_{0};
  /// @brief If we are testing
  /// @details If we are testing, we do not write training samples
  bool testing_{false};
};

#endif