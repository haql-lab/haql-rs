#ifndef RESPIN_NN_LOSS_H
#define RESPIN_NN_LOSS_H

#include "haql/autograd/autograd.h"
#include <vector>

namespace haql {

/// Mean squared error: (1/n) * sum((pred - target)^2).
inline ValuePtr loss_mse(const std::vector<ValuePtr>& pred,
                         const std::vector<ValuePtr>& target) {
  if (pred.size() != target.size()) {
    throw std::invalid_argument("loss_mse: size mismatch");
  }
  ValuePtr loss = make_value(0.0, "mse_loss");
  Real n = static_cast<Real>(pred.size());
  for (std::size_t i = 0; i < pred.size(); ++i) {
    ValuePtr diff = (*pred[i]) - target[i];
    loss = (*loss) + (diff->pow(2.0));
  }
  loss = (*loss) / make_value(n);
  return loss;
}

/// Mean absolute error: (1/n) * sum(|pred - target|).
inline ValuePtr loss_mae(const std::vector<ValuePtr>& pred,
                         const std::vector<ValuePtr>& target) {
  if (pred.size() != target.size()) {
    throw std::invalid_argument("loss_mae: size mismatch");
  }
  ValuePtr loss = make_value(0.0, "mae_loss");
  Real n = static_cast<Real>(pred.size());
  for (std::size_t i = 0; i < pred.size(); ++i) {
    ValuePtr diff = (*pred[i]) - target[i];
    // abs via sqrt(x^2)
    loss = (*loss) + (diff->pow(2.0)->sqrt());
  }
  loss = (*loss) / make_value(n);
  return loss;
}

} // namespace haql

#endif
