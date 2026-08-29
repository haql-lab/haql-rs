#include "haql/autograd/autograd.h"
#include "haql/core/math.h"
#include <cmath>
#include <iostream>

using namespace haql;

int failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    ++failures;
  }
}

void check_close(Real a, Real b, Real tol, const char* msg) {
  if (std::abs(a - b) > tol) {
    std::cerr << "FAIL: " << msg << " expected " << b << " got " << a << "\n";
    ++failures;
  }
}

int main() {
  // ── Basic add backward ──────────────────────────────────────────────
  {
    auto a = make_value(2.0, "a");
    auto b = make_value(3.0, "b");
    auto c = a + b;  // c = 5
    c->backward();
    check_close(a->grad(), 1.0, 1e-10, "add grad a");
    check_close(b->grad(), 1.0, 1e-10, "add grad b");
  }

  // ── Mul backward ────────────────────────────────────────────────────
  {
    auto a = make_value(3.0, "a");
    auto b = make_value(4.0, "b");
    auto c = a * b;  // c = 12
    c->backward();
    // dc/da = b = 4
    check_close(a->grad(), 4.0, 1e-10, "mul grad a");
    // dc/db = a = 3
    check_close(b->grad(), 3.0, 1e-10, "mul grad b");
  }

  // ── Chain: (a + b) * c ─────────────────────────────────────────────
  {
    auto a = make_value(1.0, "a");
    auto b = make_value(2.0, "b");
    auto c = make_value(3.0, "c");
    auto d = (a + b) * c;  // d = 9
    d->backward();
    // dd/da = c = 3
    check_close(a->grad(), 3.0, 1e-10, "chain grad a");
    // dd/db = c = 3
    check_close(b->grad(), 3.0, 1e-10, "chain grad b");
    // dd/dc = a + b = 3
    check_close(c->grad(), 3.0, 1e-10, "chain grad c");
  }

  // ── Complex expression ──────────────────────────────────────────────
  {
    // f(a,b) = (a + b)^2 / a
    // df/da = (2(a+b)*a - (a+b)^2) / a^2
    // df/db = 2(a+b) / a
    auto a = make_value(3.0, "a");
    auto b = make_value(2.0, "b");
    auto f = ((a + b)->pow(2.0)) / a;
    f->backward();

    Real a_val = 3.0, b_val = 2.0;
    Real dfda = (2.0 * (a_val + b_val) * a_val - (a_val + b_val) * (a_val + b_val))
                / (a_val * a_val);
    Real dfdb = 2.0 * (a_val + b_val) / a_val;

    check_close(a->grad(), dfda, 1e-4, "complex grad a");
    check_close(b->grad(), dfdb, 1e-4, "complex grad b");
  }

  // ── Tanh backward ───────────────────────────────────────────────────
  {
    auto a = make_value(0.5, "a");
    auto c = a->tanh();
    c->backward();
    // d/dx tanh(x) = 1 - tanh^2(x)
    Real t = std::tanh(0.5);
    Real expected = 1.0 - t * t;
    check_close(a->grad(), expected, 1e-4, "tanh grad");
  }

  // ── Exp backward ────────────────────────────────────────────────────
  {
    auto a = make_value(1.5, "a");
    auto c = a->exp();
    c->backward();
    check_close(a->grad(), std::exp(1.5), 1e-4, "exp grad");
  }

  // ── Log backward ────────────────────────────────────────────────────
  {
    auto a = make_value(2.0, "a");
    auto c = a->log();
    c->backward();
    check_close(a->grad(), 1.0 / 2.0, 1e-10, "log grad");
  }

  // ── Multi-step chain ────────────────────────────────────────────────
  {
    auto x = make_value(0.75, "x");
    auto h1 = x * make_value(2.0);
    auto h2 = h1->tanh();
    auto h3 = h2 + make_value(1.0);
    auto y = h3 * h3;  // y = (tanh(2x) + 1)^2
    y->backward();

    // Manual derivative: dy/dx = 2*(tanh(2x)+1) * (1 - tanh^2(2x)) * 2
    Real xv = 0.75;
    Real t = std::tanh(2.0 * xv);
    Real manual = 2.0 * (t + 1.0) * (1.0 - t * t) * 2.0;
    check_close(x->grad(), manual, 1e-4, "multi-step chain grad");
  }

  // ── Gradient reuse: zero_grad ───────────────────────────────────────
  {
    auto a = make_value(2.0, "a");
    auto b = make_value(3.0, "b");
    auto c = a * b;
    c->backward();
    check_close(a->grad(), 3.0, 1e-10, "first backward");
    // Zero and recompute.
    a->set_grad(0.0);
    b->set_grad(0.0);
    // Need to recompute. The graph is consumed, so create a new one.
    auto c2 = a * b;
    c2->backward();
    check_close(a->grad(), 3.0, 1e-10, "second backward");
  }

  if (failures == 0) {
    std::cout << "All autograd tests passed.\n";
  } else {
    std::cerr << failures << " test(s) FAILED.\n";
  }
  return failures;
}
