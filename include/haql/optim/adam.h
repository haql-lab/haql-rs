#ifndef RESPIN_OPTIM_ADAM_H
#define RESPIN_OPTIM_ADAM_H

#include "haql/autograd/autograd.h"
#include <unordered_map>
#include <vector>

namespace haql {

/// Adam optimizer (Kingma & Ba, 2014).
class Adam {
public:
  /// @param parameters   The list of trainable parameters.
  /// @param learning_rate
  /// @param beta1        Exponential decay rate for 1st moment.
  /// @param beta2        Exponential decay rate for 2nd moment.
  /// @param epsilon      Small constant for numerical stability.
  /// @param weight_decay L2 regularisation coefficient.
  Adam(std::vector<ValuePtr> parameters,
       Real learning_rate = 0.001,
       Real beta1 = 0.9,
       Real beta2 = 0.999,
       Real epsilon = 1e-8,
       Real weight_decay = 0.0);

  /// Perform a single optimisation step.
  void step();

  /// Zero all parameter gradients.
  void zero_grad();

  void set_lr(Real lr) noexcept { lr_ = lr; }
  Real lr() const noexcept { return lr_; }

private:
  std::vector<ValuePtr> parameters_;
  Real lr_;
  Real beta1_;
  Real beta2_;
  Real eps_;
  Real weight_decay_;
  Size t_{0};

  // State: first and second moment estimates.
  std::unordered_map<Value*, Real> m_;
  std::unordered_map<Value*, Real> v_;
};

} // namespace haql

#endif
