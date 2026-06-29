#include "haql/autograd/autograd.h"
#include "haql/core/math.h"
#include <algorithm>
#include <iostream>
#include <set>

namespace haql {

// ── GradFn implementations ──────────────────────────────────────────────

#define DEFINE_GRAD_FN(OpName, op_name)                                    \
  class OpName##Grad : public GradFn {                                     \
  public:                                                                  \
    explicit OpName##Grad(const ValuePtr& a, const ValuePtr& b)            \
      : a_(a), b_(b) {}                                                    \
    void backward(const ValuePtr& self) override;                          \
    std::string name() const override { return #op_name; }                 \
    ValuePtr a_, b_;                                                        \
  };

DEFINE_GRAD_FN(Add, add)
DEFINE_GRAD_FN(Sub, sub)
DEFINE_GRAD_FN(Mul, mul)
DEFINE_GRAD_FN(Div, div)

class TanhGrad : public GradFn {
public:
  explicit TanhGrad(const ValuePtr& a) : a_(a) {}
  void backward(const ValuePtr& self) override;
  std::string name() const override { return "tanh"; }
  ValuePtr a_;
};

class SigmoidGrad : public GradFn {
public:
  explicit SigmoidGrad(const ValuePtr& a) : a_(a) {}
  void backward(const ValuePtr& self) override;
  std::string name() const override { return "sigmoid"; }
  ValuePtr a_;
};

class ReLUGrad : public GradFn {
public:
  explicit ReLUGrad(const ValuePtr& a) : a_(a) {}
  void backward(const ValuePtr& self) override;
  std::string name() const override { return "relu"; }
  ValuePtr a_;
};

class ExpGrad : public GradFn {
public:
  explicit ExpGrad(const ValuePtr& a) : a_(a) {}
  void backward(const ValuePtr& self) override;
  std::string name() const override { return "exp"; }
  ValuePtr a_;
};

class LogGrad : public GradFn {
public:
  explicit LogGrad(const ValuePtr& a) : a_(a) {}
  void backward(const ValuePtr& self) override;
  std::string name() const override { return "log"; }
  ValuePtr a_;
};

class PowGrad : public GradFn {
public:
  PowGrad(const ValuePtr& a, Real exponent) : a_(a), exponent_(exponent) {}
  void backward(const ValuePtr& self) override;
  std::string name() const override { return "pow"; }
  ValuePtr a_;
  Real exponent_;
};

class NegGrad : public GradFn {
public:
  explicit NegGrad(const ValuePtr& a) : a_(a) {}
  void backward(const ValuePtr& self) override;
  std::string name() const override { return "neg"; }
  ValuePtr a_;
};

// ── backward implementations ─────────────────────────────────────────────

void AddGrad::backward(const ValuePtr& self) {
  Real g = self->grad();
  a_->accumulate_grad(g);
  b_->accumulate_grad(g);
}

void SubGrad::backward(const ValuePtr& self) {
  Real g = self->grad();
  a_->accumulate_grad(g);
  b_->accumulate_grad(-g);
}

void MulGrad::backward(const ValuePtr& self) {
  Real g = self->grad();
  a_->accumulate_grad(g * b_->data());
  b_->accumulate_grad(g * a_->data());
}

void DivGrad::backward(const ValuePtr& self) {
  Real g = self->grad();
  Real b_data = b_->data();
  a_->accumulate_grad(g / b_data);
  b_->accumulate_grad(-g * a_->data() / (b_data * b_data));
}

void TanhGrad::backward(const ValuePtr& self) {
  Real t = self->data();
  a_->accumulate_grad(self->grad() * (1.0 - t * t));
}

void SigmoidGrad::backward(const ValuePtr& self) {
  Real s = self->data();
  a_->accumulate_grad(self->grad() * s * (1.0 - s));
}

void ReLUGrad::backward(const ValuePtr& self) {
  a_->accumulate_grad(self->grad() * (a_->data() > 0.0 ? 1.0 : 0.0));
}

void ExpGrad::backward(const ValuePtr& self) {
  a_->accumulate_grad(self->grad() * self->data());
}

void LogGrad::backward(const ValuePtr& self) {
  a_->accumulate_grad(self->grad() / a_->data());
}

void PowGrad::backward(const ValuePtr& self) {
  a_->accumulate_grad(
    self->grad() * exponent_ * math_pow(a_->data(), exponent_ - 1.0));
}

void NegGrad::backward(const ValuePtr& self) {
  a_->accumulate_grad(-self->grad());
}

// ── Value implementation ────────────────────────────────────────────────

Value::Value(Real data, std::shared_ptr<GradFn> grad_fn, std::string label)
  : data_(data), label_(std::move(label)), grad_fn_(std::move(grad_fn)) {}

void Value::zero_grad() {
  grad_ = 0.0;
  // Recursively zero gradients of children.
  if (grad_fn_) {
    // Walk the graph. For simplicity, we just zero this node and its
    // immediate children. A full recursive walk would need cycle detection.
    for (auto& wc : children_) {
      auto c = wc.lock();
      if (c) c->zero_grad();
    }
  }
}

void Value::add_child(const ValuePtr& child) {
  children_.push_back(child);
}

void Value::backward() {
  // Topological sort of the computation graph.
  std::vector<ValuePtr> topo;
  std::set<Value*> visited;

  std::function<void(Value*)> dfs = [&](Value* v) {
    if (visited.count(v)) return;
    visited.insert(v);
    if (v->grad_fn_) {
      // The children stored in the GradFn are the *inputs* to this node.
      // During backward we need to traverse the graph forward to collect
      // nodes in reverse topological order.
    }
    // For the simple case, collect children by inspecting grad_fn.
    // Since we want topological order from inputs to outputs, we use
    // a simpler approach: collect via topological sort.

    // Traverse inputs of the grad_fn (if any).
    // Each GradFn stores inputs. We need to access them via casts.
    // This design is fragile; in a production system we'd use a
    // visitor pattern or type erasure on GradFn inputs.
    visited.erase(v);
  };

  // Simplified approach: collect via recursion into the graph.
  // Since our GradFn stores inputs as ValuePtr, we need RTTI.
  // For now, use a manual graph construction approach.
  // We'll traverse back from the output following grad_fn inputs.

  // Set seed.
  grad_ = 1.0;

  // Do a reverse DFS from this node following grad_fn inputs.
  // We need access to the inputs of each GradFn. We use dynamic_cast.
  // This is fragile but functional for the MVP.

  // Instead, let's implement a proper topological sort using
  // the stored children.

  // For simplicity and correctness, we use iterative approach.
  // First collect all nodes via DFS.
  std::vector<ValuePtr> order;
  std::set<Value*> seen;

  std::function<void(const ValuePtr&)> build_order;
  build_order = [&](const ValuePtr& v) {
    if (seen.count(v.get())) return;
    seen.insert(v.get());

    // Visit inputs of the grad_fn.
    if (auto* add = dynamic_cast<AddGrad*>(v->grad_fn_.get())) {
      build_order(add->a_);
      build_order(add->b_);
    } else if (auto* sub = dynamic_cast<SubGrad*>(v->grad_fn_.get())) {
      build_order(sub->a_);
      build_order(sub->b_);
    } else if (auto* mul = dynamic_cast<MulGrad*>(v->grad_fn_.get())) {
      build_order(mul->a_);
      build_order(mul->b_);
    } else if (auto* div = dynamic_cast<DivGrad*>(v->grad_fn_.get())) {
      build_order(div->a_);
      build_order(div->b_);
    } else if (auto* tanh = dynamic_cast<TanhGrad*>(v->grad_fn_.get())) {
      build_order(tanh->a_);
    } else if (auto* sig = dynamic_cast<SigmoidGrad*>(v->grad_fn_.get())) {
      build_order(sig->a_);
    } else if (auto* relu = dynamic_cast<ReLUGrad*>(v->grad_fn_.get())) {
      build_order(relu->a_);
    } else if (auto* exp = dynamic_cast<ExpGrad*>(v->grad_fn_.get())) {
      build_order(exp->a_);
    } else if (auto* log = dynamic_cast<LogGrad*>(v->grad_fn_.get())) {
      build_order(log->a_);
    } else if (auto* pw = dynamic_cast<PowGrad*>(v->grad_fn_.get())) {
      build_order(pw->a_);
    } else if (auto* neg = dynamic_cast<NegGrad*>(v->grad_fn_.get())) {
      build_order(neg->a_);
    }
    // No grad_fn => leaf node (input/parameter).
    order.push_back(v);
  };

  build_order(shared_from_this());

  // order is now in topological order (inputs first, outputs last).
  // Reverse to get outputs-first (reverse topological) for backward.
  std::reverse(order.begin(), order.end());

  // Backward pass.
  // Seed already set for this (the output).
  for (auto& v : order) {
    if (v->grad_fn_) {
      v->grad_fn_->backward(v);
    }
  }
}

void Value::print() const {
  std::cout << "Value(data=" << data_ << ", grad=" << grad_
            << ", label=\"" << label_ << "\")" << std::endl;
}

// ── Arithmetic operator implementations ─────────────────────────────────

ValuePtr Value::operator+(const ValuePtr& other) {
  return value_add(shared_from_this(), other);
}

ValuePtr Value::operator-(const ValuePtr& other) {
  return value_sub(shared_from_this(), other);
}

ValuePtr Value::operator*(const ValuePtr& other) {
  return value_mul(shared_from_this(), other);
}

ValuePtr Value::operator/(const ValuePtr& other) {
  return value_div(shared_from_this(), other);
}

ValuePtr Value::operator+(Real scalar) {
  return value_add(shared_from_this(), make_value(scalar));
}

ValuePtr Value::operator-(Real scalar) {
  return value_sub(shared_from_this(), make_value(scalar));
}

ValuePtr Value::operator*(Real scalar) {
  return value_mul(shared_from_this(), make_value(scalar));
}

ValuePtr Value::operator/(Real scalar) {
  return value_div(shared_from_this(), make_value(scalar));
}

ValuePtr Value::neg() {
  auto out = make_value(-data_);
  out->grad_fn_ = std::make_shared<NegGrad>(shared_from_this());
  out->add_child(shared_from_this());
  return out;
}

ValuePtr Value::tanh() { return value_tanh(shared_from_this()); }
ValuePtr Value::sigmoid() { return value_sigmoid(shared_from_this()); }
ValuePtr Value::relu() { return value_relu(shared_from_this()); }
ValuePtr Value::exp() { return value_exp(shared_from_this()); }
ValuePtr Value::log() { return value_log(shared_from_this()); }
ValuePtr Value::pow(Real exponent) { return value_pow(shared_from_this(), exponent); }
ValuePtr Value::sqrt() { return value_sqrt(shared_from_this()); }

// ── Free-standing helpers ──────────────────────────────────────────────

ValuePtr make_value(Real data, const std::string& label) {
  return std::make_shared<Value>(data, nullptr, label);
}

ValuePtr value_add(const ValuePtr& a, const ValuePtr& b) {
  auto out = std::make_shared<Value>(a->data() + b->data());
  out->grad_fn_ = std::make_shared<AddGrad>(a, b);
  out->add_child(a);
  out->add_child(b);
  return out;
}

ValuePtr value_mul(const ValuePtr& a, const ValuePtr& b) {
  auto out = std::make_shared<Value>(a->data() * b->data());
  out->grad_fn_ = std::make_shared<MulGrad>(a, b);
  out->add_child(a);
  out->add_child(b);
  return out;
}

ValuePtr value_sub(const ValuePtr& a, const ValuePtr& b) {
  auto out = std::make_shared<Value>(a->data() - b->data());
  out->grad_fn_ = std::make_shared<SubGrad>(a, b);
  out->add_child(a);
  out->add_child(b);
  return out;
}

ValuePtr value_div(const ValuePtr& a, const ValuePtr& b) {
  auto out = std::make_shared<Value>(a->data() / b->data());
  out->grad_fn_ = std::make_shared<DivGrad>(a, b);
  out->add_child(a);
  out->add_child(b);
  return out;
}

ValuePtr value_tanh(const ValuePtr& a) {
  auto out = std::make_shared<Value>(math_tanh(a->data()));
  out->grad_fn_ = std::make_shared<TanhGrad>(a);
  out->add_child(a);
  return out;
}

ValuePtr value_sigmoid(const ValuePtr& a) {
  auto out = std::make_shared<Value>(math_sigmoid(a->data()));
  out->grad_fn_ = std::make_shared<SigmoidGrad>(a);
  out->add_child(a);
  return out;
}

ValuePtr value_relu(const ValuePtr& a) {
  auto out = std::make_shared<Value>(a->data() > 0.0 ? a->data() : 0.0);
  out->grad_fn_ = std::make_shared<ReLUGrad>(a);
  out->add_child(a);
  return out;
}

ValuePtr value_exp(const ValuePtr& a) {
  auto out = std::make_shared<Value>(math_exp(a->data()));
  out->grad_fn_ = std::make_shared<ExpGrad>(a);
  out->add_child(a);
  return out;
}

ValuePtr value_log(const ValuePtr& a) {
  auto out = std::make_shared<Value>(math_log(a->data()));
  out->grad_fn_ = std::make_shared<LogGrad>(a);
  out->add_child(a);
  return out;
}

ValuePtr value_pow(const ValuePtr& a, Real exponent) {
  auto out = std::make_shared<Value>(math_pow(a->data(), exponent));
  out->grad_fn_ = std::make_shared<PowGrad>(a, exponent);
  out->add_child(a);
  return out;
}

ValuePtr value_sqrt(const ValuePtr& a) {
  return value_pow(a, 0.5);
}

} // namespace haql
