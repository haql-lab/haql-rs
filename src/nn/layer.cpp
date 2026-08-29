#include "haql/nn/layer.h"
#include <cmath>
#include <random>

namespace haql {

// ── Dense ────────────────────────────────────────────────────────────────

Dense::Dense(Index in_features, Index out_features, bool use_bias)
  : in_features_(in_features),
    out_features_(out_features),
    use_bias_(use_bias) {
  weights_.resize(out_features_ * in_features_);
  if (use_bias_) {
    biases_.resize(out_features_);
  }
  init_xavier();
}

void Dense::init_xavier() {
  Real limit = std::sqrt(6.0 / static_cast<Real>(in_features_ + out_features_));
  std::uniform_real_distribution<Real> dist(-limit, limit);

  for (auto& w : weights_) {
    w = make_value(dist(rng_), "weight");
    params_.push_back(w);
  }
  if (use_bias_) {
    for (auto& b : biases_) {
      b = make_value(0.0, "bias");
      params_.push_back(b);
    }
  }
  sync_weights();
}

/// Copy autograd Values' data into the contiguous raw weight mirrors.
void Dense::sync_weights() {
  raw_w_.resize(weights_.size());
  for (std::size_t i = 0; i < weights_.size(); ++i)
    raw_w_[i] = weights_[i]->data();
  raw_gw_.resize(weights_.size());
  if (use_bias_) {
    raw_b_.resize(biases_.size());
    for (std::size_t i = 0; i < biases_.size(); ++i)
      raw_b_[i] = biases_[i]->data();
    raw_gb_.resize(biases_.size());
  }
}

/// Push accumulated raw gradients into the autograd Values' grad fields.
void Dense::flush_grads() {
  for (std::size_t i = 0; i < weights_.size(); ++i)
    weights_[i]->set_grad(raw_gw_[i]);
  if (use_bias_)
    for (std::size_t i = 0; i < biases_.size(); ++i)
      biases_[i]->set_grad(raw_gb_[i]);
}

/// Zero the contiguous raw gradient accumulators.
void Dense::zero_grad_raw() {
  std::fill(raw_gw_.begin(), raw_gw_.end(), 0.0);
  std::fill(raw_gb_.begin(), raw_gb_.end(), 0.0);
}

void Dense::copy_raw_weights_from(const Dense& other) {
  if (in_features_ != other.in_features_ ||
      out_features_ != other.out_features_ ||
      use_bias_ != other.use_bias_)
    throw std::invalid_argument(
      "Dense::copy_raw_weights_from: layer shape mismatch");
  raw_w_ = other.raw_w_;
  raw_b_ = other.raw_b_;
}

void Dense::accumulate_raw_grads_from(const Dense& other) {
  if (raw_gw_.size() != other.raw_gw_.size() ||
      raw_gb_.size() != other.raw_gb_.size())
    throw std::invalid_argument(
      "Dense::accumulate_raw_grads_from: layer shape mismatch");
  for (std::size_t i = 0; i < raw_gw_.size(); ++i) raw_gw_[i] += other.raw_gw_[i];
  for (std::size_t i = 0; i < raw_gb_.size(); ++i) raw_gb_[i] += other.raw_gb_[i];
}

std::vector<ValuePtr> Dense::forward(const std::vector<ValuePtr>& inputs) {
  if (inputs.size() != in_features_) {
    throw std::invalid_argument(
      "Dense::forward: input size mismatch. Expected " +
      std::to_string(in_features_) + ", got " +
      std::to_string(inputs.size()));
  }

  std::vector<ValuePtr> outputs(out_features_, nullptr);

  for (Index j = 0; j < out_features_; ++j) {
    // Dot product: sum_i weights[j][i] * inputs[i]
    ValuePtr sum = make_value(0.0, "sum");
    for (Index i = 0; i < in_features_; ++i) {
      ValuePtr term = (*weights_[j * in_features_ + i]) * inputs[i];
      sum = (*sum) + term;
    }
    if (use_bias_) {
      sum = (*sum) + biases_[j];
    }
    outputs[j] = sum;
  }
  return outputs;
}

// ── Raw forward/backward (no autograd) ────────────────────────────────────

std::vector<Real> Dense::forward_raw(const std::vector<Real>& inputs) {
  raw_inputs_ = inputs;
  raw_preact_.resize(out_features_);

  std::vector<Real> outputs(out_features_, 0.0);
  for (Index j = 0; j < out_features_; ++j) {
    Real sum = 0.0;
    const Real* wrow = raw_w_.data() + static_cast<std::size_t>(j) * in_features_;
    for (Index i = 0; i < in_features_; ++i) {
      sum += wrow[i] * inputs[i];
    }
    if (use_bias_) {
      sum += raw_b_[j];
    }
    raw_preact_[j] = sum;
    outputs[j] = sum;
  }
  return outputs;
}

std::vector<Real> Dense::backward_raw(const std::vector<Real>& grad_output) {
  std::vector<Real> grad_input(in_features_, 0.0);

  // dL/dW_ji = grad_output_j * input_i
  // dL/db_j  = grad_output_j
  for (Index j = 0; j < out_features_; ++j) {
    Real go = grad_output[j];
    if (use_bias_) {
      raw_gb_[j] += go;
    }
    const Real* wrow = raw_w_.data() + static_cast<std::size_t>(j) * in_features_;
    Real* grow = raw_gw_.data() + static_cast<std::size_t>(j) * in_features_;
    for (Index i = 0; i < in_features_; ++i) {
      grow[i] += go * raw_inputs_[i];
      grad_input[i] += go * wrow[i];
    }
  }

  return grad_input;
}

// ── MLP ──────────────────────────────────────────────────────────────────

MLP::MLP(const std::vector<Index>& layer_sizes)
  : layer_sizes_(layer_sizes) {
  if (layer_sizes.size() < 2) {
    throw std::invalid_argument("MLP: need at least 2 layer sizes");
  }
  for (Index i = 0; i + 1 < layer_sizes.size(); ++i) {
    layers_.push_back(
      std::make_unique<Dense>(layer_sizes[i], layer_sizes[i + 1]));
  }
}

// ── Raw forward/backward for MLP ─────────────────────────────────────────

Real MLP::forward_raw(Real x, Real y, Real t) {
  std::vector<Real> current = {x, y, t};
  for (Index i = 0; i < layers_.size(); ++i) {
    current = layers_[i]->forward_raw(current);
    if (i + 1 < layers_.size()) {
      // Tanh activation on hidden layers.
      for (auto& v : current) {
        v = std::tanh(v);
      }
    }
  }
  return current.empty() ? 0.0 : current[0];
}

void MLP::backward_raw(Real dL_doutput) {
  // Start with gradient w.r.t. the final output.
  std::vector<Real> grad = {dL_doutput};

  // Backprop through layers in reverse order.
  for (Index i = layers_.size(); i > 0; --i) {
    Index layer_idx = i - 1;
    // If this is a hidden layer (not the output layer), apply tanh' first.
    if (layer_idx + 1 < layers_.size()) {
      // grad = grad * (1 - tanh(preact)^2)
      // We need the pre-activation from the last forward_raw call.
      // The pre-activations are stored in Dense::raw_preact_.
      // We re-run forward through this layer to get pre-activations,
      // but since inputs are stored, we can directly access raw_preact_.
      // Actually, raw_preact_ was set by the last forward_raw call.
      // But if forward_raw was called multiple times, only the last
      // pre-activations are stored. We need to ensure single forward_raw.
      auto& preact = layers_[layer_idx]->get_raw_preact();
      for (Index j = 0; j < grad.size() && j < preact.size(); ++j) {
        Real t = std::tanh(preact[j]);
        grad[j] *= (1.0 - t * t);
      }
    }
    grad = layers_[layer_idx]->backward_raw(grad);
  }
}

std::vector<ValuePtr> MLP::forward(const std::vector<ValuePtr>& inputs) {
  auto current = inputs;
  for (Index i = 0; i < layers_.size(); ++i) {
    current = layers_[i]->forward(current);
    if (i + 1 < layers_.size()) {
      // Apply tanh activation (except on final layer).
      for (auto& v : current) {
        v = v->tanh();
      }
    }
  }
  return current;
}

void MLP::zero_grad() {
  for (auto& layer : layers_) {
    layer->zero_grad_raw();
  }
}

void MLP::sync_weights() {
  for (auto& layer : layers_) {
    layer->sync_weights();
  }
}

void MLP::flush_grads() {
  for (auto& layer : layers_) {
    layer->flush_grads();
  }
}

std::vector<ValuePtr> MLP::parameters() {
  std::vector<ValuePtr> all;
  for (auto& layer : layers_) {
    auto& lp = layer->parameters();
    all.insert(all.end(), lp.begin(), lp.end());
  }
  return all;
}

// ── BranchedMLP ─────────────────────────────────────────────────────────

BranchedMLP::BranchedMLP(const std::vector<Index>& shared_sizes,
                         const std::vector<Index>& pressure_sizes)
  : shared_sizes_(shared_sizes), pressure_sizes_(pressure_sizes) {
  if (shared_sizes.size() < 2) {
    throw std::invalid_argument("BranchedMLP: shared_sizes needs >= 2 layers");
  }
  if (pressure_sizes.size() < 2) {
    throw std::invalid_argument("BranchedMLP: pressure_sizes needs >= 2 layers");
  }
  if (shared_sizes.back() != pressure_sizes.front()) {
    throw std::invalid_argument(
      "BranchedMLP: shared_sizes.back() must equal pressure_sizes.front()");
  }

  for (Index i = 0; i + 1 < static_cast<Index>(shared_sizes.size()); ++i) {
    shared_layers_.push_back(
      std::make_unique<Dense>(shared_sizes[i], shared_sizes[i + 1]));
  }
  for (Index i = 0; i + 1 < static_cast<Index>(pressure_sizes.size()); ++i) {
    pressure_branch_.push_back(
      std::make_unique<Dense>(pressure_sizes[i], pressure_sizes[i + 1]));
  }
}

Real BranchedMLP::forward_raw(Real x, Real y, Real t) {
  std::vector<Real> current = {x, y, t};

  // Shared layers
  for (Index i = 0; i < static_cast<Index>(shared_layers_.size()); ++i) {
    current = shared_layers_[i]->forward_raw(current);
    if (i + 1 < static_cast<Index>(shared_layers_.size())) {
      for (auto& v : current) v = std::tanh(v);
    }
  }

  // Pressure branch
  for (Index i = 0; i < static_cast<Index>(pressure_branch_.size()); ++i) {
    current = pressure_branch_[i]->forward_raw(current);
    if (i + 1 < static_cast<Index>(pressure_branch_.size())) {
      for (auto& v : current) v = std::tanh(v);
    }
  }

  return current.empty() ? 0.0 : current[0];
}

void BranchedMLP::backward_raw(Real dL_doutput) {
  std::vector<Real> grad = {dL_doutput};

  // Backprop through pressure branch (reverse)
  for (Index i = static_cast<Index>(pressure_branch_.size()); i > 0; --i) {
    Index idx = i - 1;
    if (idx + 1 < static_cast<Index>(pressure_branch_.size())) {
      auto& preact = pressure_branch_[idx]->get_raw_preact();
      for (Index j = 0; j < static_cast<Index>(grad.size()) && j < static_cast<Index>(preact.size()); ++j) {
        Real t = std::tanh(preact[j]);
        grad[j] *= (1.0 - t * t);
      }
    }
    grad = pressure_branch_[idx]->backward_raw(grad);
  }

  // Backprop through shared layers (reverse)
  for (Index i = static_cast<Index>(shared_layers_.size()); i > 0; --i) {
    Index idx = i - 1;
    if (idx + 1 < static_cast<Index>(shared_layers_.size())) {
      auto& preact = shared_layers_[idx]->get_raw_preact();
      for (Index j = 0; j < static_cast<Index>(grad.size()) && j < static_cast<Index>(preact.size()); ++j) {
        Real t = std::tanh(preact[j]);
        grad[j] *= (1.0 - t * t);
      }
    }
    grad = shared_layers_[idx]->backward_raw(grad);
  }
}

std::vector<ValuePtr> BranchedMLP::parameters() {
  std::vector<ValuePtr> all;
  for (auto& l : shared_layers_) {
    auto& p = l->parameters();
    all.insert(all.end(), p.begin(), p.end());
  }
  for (auto& l : pressure_branch_) {
    auto& p = l->parameters();
    all.insert(all.end(), p.begin(), p.end());
  }
  return all;
}

void BranchedMLP::zero_grad() {
  for (auto& layer : shared_layers_) {
    layer->zero_grad_raw();
  }
  for (auto& layer : pressure_branch_) {
    layer->zero_grad_raw();
  }
}

void BranchedMLP::sync_weights() {
  for (auto& layer : shared_layers_) {
    layer->sync_weights();
  }
  for (auto& layer : pressure_branch_) {
    layer->sync_weights();
  }
}

void BranchedMLP::flush_grads() {
  for (auto& layer : shared_layers_) {
    layer->flush_grads();
  }
  for (auto& layer : pressure_branch_) {
    layer->flush_grads();
  }
}

} // namespace haql
