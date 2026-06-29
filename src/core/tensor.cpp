#include "haql/core/tensor.h"
#include <iomanip>
#include <sstream>

namespace haql {

// ── Element-wise ops ────────────────────────────────────────────────────

static void check_broadcast(const Tensor& a, const Tensor& b) {
  if (a.same_shape(b)) return;
  // Simple broadcast: one must be scalar (numel == 1).
  if (a.numel() != 1 && b.numel() != 1) {
    throw std::invalid_argument(
      "Tensor broadcast: only scalar broadcasting supported");
  }
}

#define DEFINE_BINARY_OP(op, op_name)                                    \
  Tensor Tensor::operator op(const Tensor& other) const {                \
    check_broadcast(*this, other);                                       \
    Tensor result(shape_);                                               \
    if (other.numel() == 1) {                                           \
      Real s = other.data_[0];                                           \
      for (Size i = 0; i < numel(); ++i) {                               \
        result.data_[i] = data_[i] op s;                                 \
      }                                                                   \
    } else if (numel() == 1) {                                           \
      Real s = data_[0];                                                  \
      for (Size i = 0; i < other.numel(); ++i) {                         \
        result.data_[i] = s op other.data_[i];                           \
      }                                                                   \
    } else {                                                              \
      for (Size i = 0; i < numel(); ++i) {                               \
        result.data_[i] = data_[i] op other.data_[i];                    \
      }                                                                   \
    }                                                                     \
    return result;                                                        \
  }

DEFINE_BINARY_OP(+, +)
DEFINE_BINARY_OP(-, -)
DEFINE_BINARY_OP(*, *)
DEFINE_BINARY_OP(/, /)

#define DEFINE_SCALAR_OP(op, op_name)                                     \
  Tensor Tensor::operator op(Real scalar) const {                         \
    Tensor result(shape_);                                                \
    for (Size i = 0; i < numel(); ++i) {                                  \
      result.data_[i] = data_[i] op scalar;                               \
    }                                                                     \
    return result;                                                        \
  }

DEFINE_SCALAR_OP(+, +)
DEFINE_SCALAR_OP(-, -)
DEFINE_SCALAR_OP(*, *)
DEFINE_SCALAR_OP(/, /)

#define DEFINE_INPLACE_OP(op, op_name)                                    \
  Tensor& Tensor::operator op(const Tensor& other) {                      \
    check_broadcast(*this, other);                                        \
    if (other.numel() == 1) {                                             \
      Real s = other.data_[0];                                            \
      for (auto& v : data_) { v op s; }                                   \
    } else {                                                              \
      for (Size i = 0; i < numel(); ++i) { data_[i] op other.data_[i]; } \
    }                                                                     \
    return *this;                                                         \
  }

DEFINE_INPLACE_OP(+=, +=)
DEFINE_INPLACE_OP(-=, -=)
DEFINE_INPLACE_OP(*=, *=)
DEFINE_INPLACE_OP(/=, /=)

#define DEFINE_SCALAR_INPLACE(op)                                        \
  Tensor& Tensor::operator op(Real scalar) {                             \
    for (auto& v : data_) { v op scalar; }                                 \
    return *this;                                                         \
  }

DEFINE_SCALAR_INPLACE(+=)
DEFINE_SCALAR_INPLACE(-=)
DEFINE_SCALAR_INPLACE(*=)
DEFINE_SCALAR_INPLACE(/=)

// ── matmul ──────────────────────────────────────────────────────────────
Tensor Tensor::matmul(const Tensor& other) const {
  if (ndim() != 2 || other.ndim() != 2) {
    throw std::invalid_argument("Tensor::matmul: both tensors must be 2-D");
  }
  Index M = shape_[0];
  Index K = shape_[1];
  Index K2 = other.shape_[0];
  Index N = other.shape_[1];
  if (K != K2) {
    throw std::invalid_argument(
      "Tensor::matmul: inner dimensions must match: (" +
      std::to_string(M) + "," + std::to_string(K) + ") x (" +
      std::to_string(K2) + "," + std::to_string(N) + ")");
  }
  Tensor result({M, N}, 0.0);
  // Simple triple-loop with cache-friendly ordering (i,k,j).
  // For production, a tiled implementation would be used.
  for (Index i = 0; i < M; ++i) {
    for (Index k = 0; k < K; ++k) {
      Real aik = data_[i * strides_[0] + k * strides_[1]];
      if (aik == 0.0) continue;
      Index r_base = i * result.strides_[0];
      Index b_base = k * other.strides_[0];
      for (Index j = 0; j < N; ++j) {
        result.data_[r_base + j] += aik * other.data_[b_base + j];
      }
    }
  }
  return result;
}

// ── transpose ───────────────────────────────────────────────────────────
Tensor Tensor::transpose() const {
  if (ndim() != 2) {
    throw std::invalid_argument("Tensor::transpose: only 2-D supported");
  }
  Index M = shape_[0];
  Index N = shape_[1];
  Tensor result({N, M});
  for (Index i = 0; i < M; ++i) {
    for (Index j = 0; j < N; ++j) {
      result.at(j, i) = at(i, j);
    }
  }
  return result;
}

// ── sum ─────────────────────────────────────────────────────────────────
Real Tensor::sum() const {
  Real s = 0.0;
  for (auto v : data_) s += v;
  return s;
}

// ── mean ───────────────────────────────────────────────────────────────
Real Tensor::mean() const {
  if (data_.empty()) return 0.0;
  return sum() / static_cast<Real>(data_.size());
}

// ── slice ──────────────────────────────────────────────────────────────
Tensor Tensor::slice(const std::vector<Index>& start,
                     const std::vector<Index>& slice_shape) const {
  if (start.size() != shape_.size() || slice_shape.size() != shape_.size()) {
    throw std::invalid_argument("Tensor::slice: rank mismatch");
  }
  Tensor result(slice_shape);
  // Deep copy approach (not a view).
  std::vector<Index> idx(shape_.size(), 0);
  std::vector<Index> src_idx(shape_.size(), 0);
  std::vector<Index> dst_idx(shape_.size(), 0);

  std::function<void(Index)> copy_dim = [&](Index d) {
    if (d == shape_.size()) {
      result.at(dst_idx) = at(src_idx);
      return;
    }
    Index limit = start[d] + slice_shape[d];
    if (limit > shape_[d]) {
      throw std::out_of_range("Tensor::slice: slice exceeds tensor bounds");
    }
    for (Index i = start[d]; i < limit; ++i) {
      src_idx[d] = i;
      dst_idx[d] = i - start[d];
      copy_dim(d + 1);
    }
  };
  copy_dim(0);
  return result;
}

// ── set_slice ──────────────────────────────────────────────────────────
void Tensor::set_slice(const std::vector<Index>& start, const Tensor& value) {
  if (start.size() != shape_.size() || value.shape_.size() != shape_.size()) {
    throw std::invalid_argument("Tensor::set_slice: rank mismatch");
  }
  std::vector<Index> src_idx(shape_.size(), 0);
  std::vector<Index> dst_idx(shape_.size(), 0);

  std::function<void(Index)> copy_dim = [&](Index d) {
    if (d == shape_.size()) {
      at(dst_idx) = value.at(src_idx);
      return;
    }
    Index limit = start[d] + value.shape_[d];
    if (limit > shape_[d]) {
      throw std::out_of_range("Tensor::set_slice: slice exceeds tensor bounds");
    }
    for (Index i = start[d]; i < limit; ++i) {
      dst_idx[d] = i;
      src_idx[d] = i - start[d];
      copy_dim(d + 1);
    }
  };
  copy_dim(0);
}

// ── print ──────────────────────────────────────────────────────────────
void Tensor::print(std::ostream& os, const std::string& indent) const {
  if (data_.empty()) {
    os << indent << "[]\n";
    return;
  }
  if (ndim() == 1) {
    os << indent << "[";
    for (Index i = 0; i < shape_[0]; ++i) {
      if (i > 0) os << ", ";
      os << std::setw(12) << std::setprecision(6) << data_[i];
    }
    os << "]\n";
  } else if (ndim() == 2) {
    for (Index i = 0; i < shape_[0]; ++i) {
      os << indent << "[";
      for (Index j = 0; j < shape_[1]; ++j) {
        if (j > 0) os << ", ";
        os << std::setw(12) << std::setprecision(6) << at(i, j);
      }
      os << "]\n";
    }
  } else {
    os << indent << "Tensor(shape=[";
    for (Index d = 0; d < shape_.size(); ++d) {
      if (d > 0) os << ",";
      os << shape_[d];
    }
    os << "])\n";
  }
}

// ── Global helpers ──────────────────────────────────────────────────────
Tensor tensor_from_vectors(const std::vector<std::vector<Real>>& rows) {
  if (rows.empty()) return Tensor({0, 0});
  Index nrows = static_cast<Index>(rows.size());
  Index ncols = static_cast<Index>(rows[0].size());
  for (const auto& row : rows) {
    if (row.size() != ncols) {
      throw std::invalid_argument("tensor_from_vectors: ragged rows");
    }
  }
  Tensor result({nrows, ncols});
  for (Index i = 0; i < nrows; ++i) {
    for (Index j = 0; j < ncols; ++j) {
      result.at(i, j) = rows[i][j];
    }
  }
  return result;
}

Tensor tensor_from_vector(const std::vector<Real>& vec) {
  Index n = static_cast<Index>(vec.size());
  Tensor result({n});
  for (Index i = 0; i < n; ++i) {
    result.at(i) = vec[i];
  }
  return result;
}

} // namespace haql
