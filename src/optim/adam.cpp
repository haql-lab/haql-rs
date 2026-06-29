#include "haql/optim/adam.h"
#include "haql/core/math.h"

namespace haql {

Adam::Adam(std::vector<ValuePtr> parameters,
           Real learning_rate,
           Real beta1,
           Real beta2,
           Real epsilon,
           Real weight_decay)
  : parameters_(std::move(parameters)),
    lr_(learning_rate),
    beta1_(beta1),
    beta2_(beta2),
    eps_(epsilon),
    weight_decay_(weight_decay) {}

void Adam::step() {
  ++t_;
  Real bias_corr1 = 1.0 - math_pow(beta1_, static_cast<Real>(t_));
  Real bias_corr2 = 1.0 - math_pow(beta2_, static_cast<Real>(t_));

  for (auto& param : parameters_) {
    Real g = param->grad();
    if (g == 0.0) continue;

    // Weight decay (L2 regularisation).
    if (weight_decay_ > 0.0) {
      g += weight_decay_ * param->data();
    }

    // Get or initialise moment estimates.
    auto it_m = m_.find(param.get());
    if (it_m == m_.end()) {
      m_[param.get()] = (1.0 - beta1_) * g;
    } else {
      it_m->second = beta1_ * it_m->second + (1.0 - beta1_) * g;
    }

    auto it_v = v_.find(param.get());
    if (it_v == v_.end()) {
      v_[param.get()] = (1.0 - beta2_) * g * g;
    } else {
      it_v->second = beta2_ * it_v->second + (1.0 - beta2_) * g * g;
    }

    Real m_hat = m_[param.get()] / bias_corr1;
    Real v_hat = v_[param.get()] / bias_corr2;
    Real update = lr_ * m_hat / (math_sqrt(v_hat) + eps_);

    param->set_data(param->data() - update);
  }
}

void Adam::zero_grad() {
  for (auto& p : parameters_) {
    p->set_grad(0.0);
  }
}

} // namespace haql
