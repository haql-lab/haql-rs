#include "haql/core/tensor.h"
#include "haql/core/math.h"
#include <cassert>
#include <limits>
#include <cmath>
#include <iostream>
#include <sstream>

using namespace haql;

int failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    ++failures;
  }
}

int main() {
  // ── Construction ─────────────────────────────────────────────────────
  {
    Tensor t({2, 3});
    check(t.ndim() == 2, "ndim");
    check(t.shape(0) == 2, "shape(0)");
    check(t.shape(1) == 3, "shape(1)");
    check(t.numel() == 6, "numel");
  }

  // ── Fill and access ─────────────────────────────────────────────────
  {
    Tensor t({3, 4});
    t.fill(3.14);
    check(t.at(0, 0) == 3.14, "fill and at 2d");
    check(t.at(2, 3) == 3.14, "fill and at 2d corner");
  }

  // ── 1-D access ──────────────────────────────────────────────────────
  {
    Tensor t({5});
    t.fill(42.0);
    check(t.at(0) == 42.0, "1d at");
    check(t.at(4) == 42.0, "1d at end");
  }

  // ── Scalar ops ───────────────────────────────────────────────────────
  {
    Tensor a({2, 2}, 2.0);
    auto b = a + 3.0;
    check(b.at(0, 0) == 5.0, "add scalar");
    auto c = a * 2.0;
    check(c.at(0, 0) == 4.0, "mul scalar");
    auto d = a / 2.0;
    check(d.at(0, 0) == 1.0, "div scalar");
  }

  // ── Element-wise ops ────────────────────────────────────────────────
  {
    Tensor a({2}, {1.0, 2.0});
    Tensor b({2}, {3.0, 4.0});
    auto s = a + b;
    check(s.at(0) == 4.0, "ew add");
    check(s.at(1) == 6.0, "ew add 2");
    auto m = a * b;
    check(m.at(0) == 3.0, "ew mul");
    check(m.at(1) == 8.0, "ew mul 2");
  }

  // ── matmul ──────────────────────────────────────────────────────────
  {
    Tensor A({2, 3}, {1.0, 2.0, 3.0,
                      4.0, 5.0, 6.0});
    Tensor B({3, 2}, {7.0,  8.0,
                      9.0,  10.0,
                      11.0, 12.0});
    auto C = A.matmul(B);
    check(C.shape(0) == 2, "matmul shape 0");
    check(C.shape(1) == 2, "matmul shape 1");
    // C[0,0] = 1*7 + 2*9 + 3*11 = 7+18+33 = 58
    check(std::abs(C.at(0, 0) - 58.0) < 1e-10, "matmul (0,0)");
    // C[0,1] = 1*8 + 2*10 + 3*12 = 8+20+36 = 64
    check(std::abs(C.at(0, 1) - 64.0) < 1e-10, "matmul (0,1)");
    // C[1,0] = 4*7 + 5*9 + 6*11 = 28+45+66 = 139
    check(std::abs(C.at(1, 0) - 139.0) < 1e-10, "matmul (1,0)");
    // C[1,1] = 4*8 + 5*10 + 6*12 = 32+50+72 = 154
    check(std::abs(C.at(1, 1) - 154.0) < 1e-10, "matmul (1,1)");
  }

  // ── Transpose ───────────────────────────────────────────────────────
  {
    Tensor A({2, 3}, {1.0, 2.0, 3.0,
                      4.0, 5.0, 6.0});
    auto T = A.transpose();
    check(T.shape(0) == 3, "transpose shape 0");
    check(T.shape(1) == 2, "transpose shape 1");
    check(T.at(0, 0) == 1.0, "transpose (0,0)");
    check(T.at(1, 0) == 2.0, "transpose (1,0)");
    check(T.at(0, 1) == 4.0, "transpose (0,1)");
    check(T.at(2, 0) == 3.0, "transpose (2,0)");
  }

  // ── Reshape ─────────────────────────────────────────────────────────
  {
    Tensor t({6}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
    auto r = t.reshaped({2, 3});
    check(r.shape(0) == 2, "reshape dim0");
    check(r.shape(1) == 3, "reshape dim1");
    check(r.at(1, 2) == 6.0, "reshape value");
  }

  // ── from_vectors ────────────────────────────────────────────────────
  {
    auto t = tensor_from_vectors({{1.0, 2.0}, {3.0, 4.0}});
    check(t.shape(0) == 2, "from_vec shape0");
    check(t.shape(1) == 2, "from_vec shape1");
    check(t.at(1, 0) == 3.0, "from_vec value");
  }

  // ── Math primitives ─────────────────────────────────────────────────
  {
    check(std::abs(math_exp(0.0) - 1.0) < 1e-10, "exp(0)");
    check(std::abs(math_exp(1.0) - std::exp(1.0)) < 1e-6, "exp(1)");
    check(std::abs(math_log(1.0) - 0.0) < 1e-10, "log(1)");
    check(std::abs(math_log(std::exp(2.0)) - 2.0) < 1e-4, "log(exp(2))");
    check(std::abs(math_sqrt(4.0) - 2.0) < 1e-10, "sqrt(4)");
    check(std::abs(math_sqrt(2.0) - std::sqrt(2.0)) < 1e-8, "sqrt(2)");
    check(std::abs(math_tanh(0.0) - 0.0) < 1e-10, "tanh(0)");
    check(std::abs(math_tanh(1.0) - std::tanh(1.0)) < 1e-6, "tanh(1)");
    check(std::abs(math_sigmoid(0.0) - 0.5) < 1e-10, "sigmoid(0)");
    check(std::abs(math_sin(0.0) - 0.0) < 1e-10, "sin(0)");
    check(std::abs(math_cos(0.0) - 1.0) < 1e-10, "cos(0)");
    check(std::abs(math_pow(2.0, 3.0) - 8.0) < 1e-5, "pow(2,3)");
    // More rigorous: check against std::exp for larger values.
    Real val = math_exp(3.5);
    Real ref = std::exp(3.5);
    Real rel_err = std::abs(val - ref) / ref;
    check(rel_err < 1e-4, "exp(3.5) relative error");
  }

  // ── Safe math ───────────────────────────────────────────────────────
  {
    check(safe_mul(5, 7) == 35, "safe_mul");
    bool caught = false;
    try {
      safe_mul(std::numeric_limits<Size>::max(), 2);
    } catch (const std::overflow_error&) {
      caught = true;
    }
    check(caught, "safe_mul overflow");
  }

  if (failures == 0) {
    std::cout << "All tensor/math tests passed.\n";
  } else {
    std::cerr << failures << " test(s) FAILED.\n";
  }
  return failures;
}
