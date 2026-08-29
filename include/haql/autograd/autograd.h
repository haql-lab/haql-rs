#ifndef RESPIN_AUTOGRAD_AUTOGRAD_H
#define RESPIN_AUTOGRAD_AUTOGRAD_H

#include "haql/core/types.h"
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace haql {

// ── Forward declarations ─────────────────────────────────────────────────
class Value;
using ValuePtr = std::shared_ptr<Value>;

/// Gradient function: base class for all gradient operations.
class GradFn {
public:
  virtual ~GradFn() = default;
  /// Compute gradients for this operation and propagate to inputs.
  virtual void backward(const ValuePtr& self) = 0;
  [[nodiscard]] virtual std::string name() const = 0;
};

/// A node in the computational graph holding a scalar value and its gradient.
class Value : public std::enable_shared_from_this<Value> {
public:
  explicit Value(Real data,
                 std::shared_ptr<GradFn> grad_fn = nullptr,
                 std::string label = "");

  [[nodiscard]] Real data() const noexcept { return data_; }
  [[nodiscard]] Real grad() const noexcept { return grad_; }
  [[nodiscard]] const std::string& label() const noexcept { return label_; }
  [[nodiscard]] const std::shared_ptr<GradFn>& grad_fn() const noexcept {
    return grad_fn_;
  }

  void set_data(Real d) noexcept { data_ = d; }
  void set_label(const std::string& lbl) { label_ = lbl; }

  /// Zero the gradient of this node and all its children (recursive).
  void zero_grad();

  /// Set gradient value directly.
  void set_grad(Real g) noexcept { grad_ = g; }

  /// Accumulate gradient.
  void accumulate_grad(Real g) noexcept { grad_ += g; }

  // ── Arithmetic ───────────────────────────────────────────────────────
  ValuePtr operator+(const ValuePtr& other);
  ValuePtr operator-(const ValuePtr& other);
  ValuePtr operator*(const ValuePtr& other);
  ValuePtr operator/(const ValuePtr& other);
  ValuePtr operator+(Real scalar);
  ValuePtr operator-(Real scalar);
  ValuePtr operator*(Real scalar);
  ValuePtr operator/(Real scalar);

  /// Negation.
  ValuePtr neg();

  /// Unary minus.
  ValuePtr operator-() { return neg(); }

  // ── Activation / Math operations (preserving gradient graph) ─────────
  ValuePtr tanh();
  ValuePtr sigmoid();
  ValuePtr relu();
  ValuePtr exp();
  ValuePtr log();
  ValuePtr pow(Real exponent);
  ValuePtr sqrt();

  /// Compute gradient for this node and propagate backwards.
  void backward();

  /// Print the value.
  void print() const;

  // ── Public internals (accessible by autograd free functions) ──────────
  Real data_;
  Real grad_{0.0};
  std::string label_;
  std::shared_ptr<GradFn> grad_fn_;

  /// Store outgoing edges (children) for gradient propagation.
  std::vector<std::weak_ptr<Value>> children_;
  void add_child(const ValuePtr& child);
};

// ── Free-standing helpers for auto-diff ──────────────────────────────────
ValuePtr make_value(Real data, const std::string& label = "");
ValuePtr value_add(const ValuePtr& a, const ValuePtr& b);
ValuePtr value_mul(const ValuePtr& a, const ValuePtr& b);
ValuePtr value_sub(const ValuePtr& a, const ValuePtr& b);
ValuePtr value_div(const ValuePtr& a, const ValuePtr& b);
ValuePtr value_tanh(const ValuePtr& a);
ValuePtr value_sigmoid(const ValuePtr& a);
ValuePtr value_relu(const ValuePtr& a);
ValuePtr value_exp(const ValuePtr& a);
ValuePtr value_log(const ValuePtr& a);
ValuePtr value_pow(const ValuePtr& a, Real exponent);
ValuePtr value_sqrt(const ValuePtr& a);

// ── Free operators for ValuePtr (ergonomic: a + b where a,b are ValuePtr) ──
inline ValuePtr operator+(const ValuePtr& a, const ValuePtr& b) { return value_add(a, b); }
inline ValuePtr operator-(const ValuePtr& a, const ValuePtr& b) { return value_sub(a, b); }
inline ValuePtr operator*(const ValuePtr& a, const ValuePtr& b) { return value_mul(a, b); }
inline ValuePtr operator/(const ValuePtr& a, const ValuePtr& b) { return value_div(a, b); }

} // namespace haql

#endif
