#ifndef RESPIN_NN_ACTIVATION_H
#define RESPIN_NN_ACTIVATION_H

#include "haql/autograd/autograd.h"
#include "haql/core/tensor.h"
#include <vector>

namespace haql {

/// Apply tanh element-wise to a vector of Values.
inline std::vector<ValuePtr> activation_tanh(const std::vector<ValuePtr>& xs) {
  std::vector<ValuePtr> out;
  out.reserve(xs.size());
  for (auto& x : xs) {
    out.push_back(x->tanh());
  }
  return out;
}

/// Apply sigmoid element-wise.
inline std::vector<ValuePtr> activation_sigmoid(const std::vector<ValuePtr>& xs) {
  std::vector<ValuePtr> out;
  out.reserve(xs.size());
  for (auto& x : xs) {
    out.push_back(x->sigmoid());
  }
  return out;
}

/// Apply ReLU element-wise.
inline std::vector<ValuePtr> activation_relu(const std::vector<ValuePtr>& xs) {
  std::vector<ValuePtr> out;
  out.reserve(xs.size());
  for (auto& x : xs) {
    out.push_back(x->relu());
  }
  return out;
}

} // namespace haql

#endif
