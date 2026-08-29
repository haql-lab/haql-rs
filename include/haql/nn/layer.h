#ifndef RESPIN_NN_LAYER_H
#define RESPIN_NN_LAYER_H

#include "haql/autograd/autograd.h"
#include "haql/core/tensor.h"
#include <memory>
#include <random>
#include <vector>

namespace haql {

/// A linear (dense) layer: y = W * x + b, where all elements are ValuePtr.
class Dense {
public:
  /// Construct with fan-in and fan-out.
  Dense(Index in_features, Index out_features, bool use_bias = true);

  /// Forward pass: compute output Values from input Values.
  std::vector<ValuePtr> forward(const std::vector<ValuePtr>& inputs);

  /// Get parameters (weights and biases) for gradient-based optimisation.
  std::vector<ValuePtr>& parameters() noexcept { return params_; }
  [[nodiscard]] const std::vector<ValuePtr>& parameters() const noexcept {
    return params_;
  }

  /// Initialise weights using Xavier uniform.
  void init_xavier();

  /// Raw forward pass: plain Real arithmetic, no autograd graph.
  /// Stores intermediates for backward_raw().
  std::vector<Real> forward_raw(const std::vector<Real>& inputs);

  /// Raw backward pass: given dL/doutput, compute and accumulate gradients
  /// into the contiguous raw gradient buffers. Returns dL/dinput for previous layer.
  std::vector<Real> backward_raw(const std::vector<Real>& grad_output);

  /// Copy autograd Values' data into the contiguous raw weight mirrors.
  /// Call after every optimizer step (Values are the source of truth).
  void sync_weights();

  /// Push accumulated raw gradients into the autograd Values' grad fields.
  /// Call before the optimizer step.
  void flush_grads();

  /// Zero the contiguous raw gradient accumulators (cheap, no Value churn).
  void zero_grad_raw();

  /// Copy raw weight/bias mirrors from another layer (thread-worker sync).
  void copy_raw_weights_from(const Dense& other);

  /// Add another layer's raw gradient accumulators into ours (reduction).
  void accumulate_raw_grads_from(const Dense& other);

  Index in_features() const noexcept { return in_features_; }
  Index out_features() const noexcept { return out_features_; }

  /// Access cached pre-activations from last forward_raw call.
  const std::vector<Real>& get_raw_preact() const noexcept { return raw_preact_; }

private:
  Index in_features_;
  Index out_features_;
  bool use_bias_;

  /// Flattened parameter vector (weights then optionally biases).
  std::vector<ValuePtr> params_;

  /// Weight matrix as [out_features, in_features] stored row-major.
  std::vector<ValuePtr> weights_;

  /// Bias vector as [out_features].
  std::vector<ValuePtr> biases_;

  /// Raw activations cache for backward_raw().
  std::vector<Real> raw_inputs_;
  std::vector<Real> raw_preact_;  // pre-activation (before tanh, i.e. W*x + b)

  /// Contiguous raw mirrors of weights_/biases_ and gradient accumulators.
  /// forward_raw/backward_raw operate on these so the hot path never
  /// dereferences per-scalar heap Values (shared_ptr cache misses).
  std::vector<Real> raw_w_;
  std::vector<Real> raw_b_;
  std::vector<Real> raw_gw_;
  std::vector<Real> raw_gb_;

  /// Random number generator for init.
  std::mt19937 rng_{42};
};

/// A simple MLP built from sequential Dense + Tanh layers.
class MLP {
public:
  /// Construct with layer sizes: [input_dim, hidden1, hidden2, ..., output_dim].
  explicit MLP(const std::vector<Index>& layer_sizes);

  /// Forward pass (autograd).
  std::vector<ValuePtr> forward(const std::vector<ValuePtr>& inputs);

  /// Raw forward: (x, y, t) → scalar pressure prediction. No autograd.
  Real forward_raw(Real x, Real y, Real t);

  /// Raw backward: given dL/d_output, compute gradients for all params.
  void backward_raw(Real dL_doutput);

  /// Get all parameters across all layers.
  std::vector<ValuePtr> parameters();

  /// Set all parameters to zero gradient.
  void zero_grad();

  /// Copy Values' data into contiguous raw mirrors (after optimizer step).
  void sync_weights();

  /// Push raw gradient accumulators into the autograd Values (before optimizer step).
  void flush_grads();

private:
  std::vector<std::unique_ptr<Dense>> layers_;
  std::vector<Index> layer_sizes_;
};

/// NY Branched MLP: shared hidden layers → separate output branches.
/// (Wahyudi et al. 2025) Shared layers extract common features,
/// then dedicated branches predict pressure / saturation independently.
class BranchedMLP {
public:
  /// Construct with shared layers then pressure branch.
  /// Example: shared={3,20,20,20}, pressure={20,20,1}
  /// shared_sizes.back() must equal pressure_sizes.front().
  BranchedMLP(const std::vector<Index>& shared_sizes,
              const std::vector<Index>& pressure_sizes);

  /// Raw forward: (x, y, t) → scalar pressure. No autograd.
  Real forward_raw(Real x, Real y, Real t);

  /// Raw backward: accumulate gradients from dL/d_output through
  /// pressure branch + shared layers.
  void backward_raw(Real dL_doutput);

  /// Get all parameters (shared + branch).
  std::vector<ValuePtr> parameters();

  /// Zero all parameter gradients.
  void zero_grad();

  /// Copy Values' data into contiguous raw mirrors (after optimizer step).
  void sync_weights();

  /// Push raw gradient accumulators into the autograd Values (before optimizer step).
  void flush_grads();

private:
  std::vector<std::unique_ptr<Dense>> shared_layers_;
  std::vector<std::unique_ptr<Dense>> pressure_branch_;
  std::vector<Index> shared_sizes_;
  std::vector<Index> pressure_sizes_;
};

} // namespace haql

#endif
