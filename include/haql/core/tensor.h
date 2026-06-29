#ifndef RESPIN_CORE_TENSOR_H
#define RESPIN_CORE_TENSOR_H

#include "haql/core/types.h"
#include <algorithm>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <numeric>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace haql {

// ── Tensor: N-dimensional array with contiguous row-major storage ─────────
class Tensor {
public:
  // ── Constructors ──────────────────────────────────────────────────────
  Tensor() = default;

  explicit Tensor(std::initializer_list<Index> dims)
    : shape_(dims.begin(), dims.end()),
      strides_(shape_.size()),
      data_(compute_size(shape_)) {
    compute_strides();
    sanity_check();
  }

  Tensor(const std::vector<Index>& shape)
    : shape_(shape),
      strides_(shape.size()),
      data_(compute_size(shape)) {
    compute_strides();
    sanity_check();
  }

  Tensor(std::vector<Index> shape, Real value)
    : shape_(std::move(shape)),
      strides_(shape_.size()),
      data_(compute_size(shape_), value) {
    compute_strides();
  }

  Tensor(std::vector<Index> shape, std::vector<Real> data)
    : shape_(std::move(shape)),
      strides_(shape_.size()),
      data_(std::move(data)) {
    if (data_.size() != compute_size(shape_)) {
      throw std::invalid_argument("Tensor: data size does not match shape");
    }
    compute_strides();
  }

  // ── Accessors ─────────────────────────────────────────────────────────
  [[nodiscard]] Index ndim() const noexcept { return shape_.size(); }

  [[nodiscard]] const std::vector<Index>& shape() const noexcept { return shape_; }

  [[nodiscard]] Index shape(Index d) const {
    if (d >= shape_.size()) {
      throw std::out_of_range("Tensor::shape(d): dimension out of range");
    }
    return shape_[d];
  }

  [[nodiscard]] const std::vector<Index>& strides() const noexcept { return strides_; }

  [[nodiscard]] Size numel() const noexcept {
    return data_.size();
  }

  [[nodiscard]] bool empty() const noexcept { return data_.empty(); }

  // ── Element access (bounds-checked) ──────────────────────────────────
  Real& at(const std::vector<Index>& indices) {
    return data_.at(linear_index(indices));
  }

  const Real& at(const std::vector<Index>& indices) const {
    return data_.at(linear_index(indices));
  }

  Real& at(Index i) {
    if (shape_.size() != 1) {
      throw std::invalid_argument("Tensor::at(i): not a 1-D tensor");
    }
    return data_.at(i);
  }

  const Real& at(Index i) const {
    if (shape_.size() != 1) {
      throw std::invalid_argument("Tensor::at(i): not a 1-D tensor");
    }
    return data_.at(i);
  }

  Real& at(Index i, Index j) {
    if (shape_.size() != 2) {
      throw std::invalid_argument("Tensor::at(i,j): not a 2-D tensor");
    }
    return data_.at(i * strides_[0] + j * strides_[1]);
  }

  const Real& at(Index i, Index j) const {
    if (shape_.size() != 2) {
      throw std::invalid_argument("Tensor::at(i,j): not a 2-D tensor");
    }
    return data_.at(i * strides_[0] + j * strides_[1]);
  }

  Real& at(Index i, Index j, Index k) {
    if (shape_.size() != 3) {
      throw std::invalid_argument("Tensor::at(i,j,k): not a 3-D tensor");
    }
    return data_.at(i * strides_[0] + j * strides_[1] + k * strides_[2]);
  }

  const Real& at(Index i, Index j, Index k) const {
    if (shape_.size() != 3) {
      throw std::invalid_argument("Tensor::at(i,j,k): not a 3-D tensor");
    }
    return data_.at(i * strides_[0] + j * strides_[1] + k * strides_[2]);
  }

  /// Raw pointer to underlying data (use with extreme care).
  [[nodiscard]] Real* data() noexcept { return data_.data(); }
  [[nodiscard]] const Real* data() const noexcept { return data_.data(); }

  // ── Fill ─────────────────────────────────────────────────────────────
  void fill(Real value) noexcept {
    std::fill(data_.begin(), data_.end(), value);
  }

  // ── Reshape ──────────────────────────────────────────────────────────
  Tensor reshaped(const std::vector<Index>& new_shape) const {
    Index new_size = compute_size(new_shape);
    if (static_cast<Size>(new_size) != numel()) {
      throw std::invalid_argument("Tensor::reshaped: size mismatch");
    }
    return Tensor(new_shape, data_);
  }

  // ── Resize ───────────────────────────────────────────────────────────
  void resize(const std::vector<Index>& new_shape) {
    Index new_size = compute_size(new_shape);
    shape_ = new_shape;
    strides_.resize(shape_.size());
    data_.resize(new_size);
    compute_strides();
  }

  // ── Arithmetic ───────────────────────────────────────────────────────
  Tensor operator+(const Tensor& other) const;
  Tensor operator-(const Tensor& other) const;
  Tensor operator*(const Tensor& other) const;
  Tensor operator/(const Tensor& other) const;
  Tensor operator+(Real scalar) const;
  Tensor operator-(Real scalar) const;
  Tensor operator*(Real scalar) const;
  Tensor operator/(Real scalar) const;

  Tensor& operator+=(const Tensor& other);
  Tensor& operator-=(const Tensor& other);
  Tensor& operator*=(const Tensor& other);
  Tensor& operator/=(const Tensor& other);
  Tensor& operator+=(Real scalar);
  Tensor& operator-=(Real scalar);
  Tensor& operator*=(Real scalar);
  Tensor& operator/=(Real scalar);

  /// Matrix-multiply: (MxK) * (KxN) = (MxN). Throws if not 2-D or dim mismatch.
  Tensor matmul(const Tensor& other) const;

  /// Transpose a 2-D tensor.
  Tensor transpose() const;

  /// Sum all elements.
  Real sum() const;

  /// Mean of all elements.
  Real mean() const;

  // ── Slicing (basic) ──────────────────────────────────────────────────
  /// Slice a sub-tensor: start indices, shape of slice. Stride=1.
  Tensor slice(const std::vector<Index>& start,
               const std::vector<Index>& slice_shape) const;

  /// Set slice from another tensor.
  void set_slice(const std::vector<Index>& start, const Tensor& value);

  // ── IO ───────────────────────────────────────────────────────────────
  void print(std::ostream& os = std::cout, const std::string& indent = "") const;

  // ── Shape utilities ──────────────────────────────────────────────────
  /// True if shape_ matches other.shape_ exactly.
  [[nodiscard]] bool same_shape(const Tensor& other) const noexcept {
    return shape_ == other.shape_;
  }

private:
  std::vector<Index> shape_;
  std::vector<Index> strides_; // row-major
  std::vector<Real>  data_;

  /// Compute total number of elements from shape.
  static Size compute_size(const std::vector<Index>& shape) {
    if (shape.empty()) return 0;
    Size sz = 1;
    for (auto d : shape) {
      sz = safe_mul(sz, static_cast<Size>(d));
    }
    return sz;
  }

  void compute_strides() noexcept {
    if (shape_.empty()) return;
    strides_.back() = 1;
    for (Index i = shape_.size(); i > 1; --i) {
      strides_[i - 2] = strides_[i - 1] * shape_[i - 1];
    }
  }

  Index linear_index(const std::vector<Index>& indices) const {
    if (indices.size() != shape_.size()) {
      throw std::out_of_range(
        "Tensor::linear_index: index rank does not match tensor rank");
    }
    Index idx = 0;
    for (Index d = 0; d < shape_.size(); ++d) {
      if (indices[d] >= shape_[d]) {
        throw std::out_of_range(
          "Tensor::linear_index: index out of bounds");
      }
      idx += indices[d] * strides_[d];
    }
    return idx;
  }

  void sanity_check() const {
#ifndef NDEBUG
    if (!data_.empty() && shape_.empty()) {
      throw std::logic_error("Tensor: non-empty data but empty shape");
    }
#endif
  }
};

// ── Global helpers ────────────────────────────────────────────────────────
inline Tensor operator+(Real scalar, const Tensor& t) { return t + scalar; }
inline Tensor operator-(Real scalar, const Tensor& t) { return Tensor(t.shape(), scalar) - t; }
inline Tensor operator*(Real scalar, const Tensor& t) { return t * scalar; }
inline Tensor operator/(Real scalar, const Tensor& t) { return Tensor(t.shape(), scalar) / t; }

/// 2-D tensor from vector of vectors.
Tensor tensor_from_vectors(const std::vector<std::vector<Real>>& rows);

/// 1-D tensor from vector.
Tensor tensor_from_vector(const std::vector<Real>& vec);

} // namespace haql

#endif
