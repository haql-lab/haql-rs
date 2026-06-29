#ifndef HAQL_PINN_COLLOCATION_H
#define HAQL_PINN_COLLOCATION_H

#include "haql/core/tensor.h"
#include <random>
#include <vector>

namespace haql {

/// Generates collocation points for PINN training.
class CollocationSampler {
public:
  /// @param seed  RNG seed for reproducibility.
  explicit CollocationSampler(unsigned seed = 42);

  /// Generate random points uniformly in a box domain [xmin, xmax] x [ymin, ymax] x [tmin, tmax].
  /// @param n_interior   Number of interior collocation points.
  /// @param n_boundary   Number of boundary points (per boundary face).
  /// @param n_initial    Number of initial condition points.
  /// Returns tuple of tensors: (interior, boundary, initial).
  struct CollocationSet {
    Tensor interior;   // [n_interior, 3] columns: (x, y, t)
    Tensor boundary;   // [n_boundary, 3]
    Tensor initial;    // [n_initial, 3]
  };

  CollocationSet sample_2d(
    Index n_interior,
    Index n_boundary,
    Index n_initial,
    Real xmin, Real xmax,
    Real ymin, Real ymax,
    Real tmin, Real tmax);

  /// Generate collocation points with higher density near well locations.
  /// Uses a mixture: (1-ratio)*n points are uniform, ratio*n are Gaussian-clustered
  /// around each well location. Clustering is in (x,y) only; t is uniform.
  /// @param wells  List of (x, y) well locations to refine near.
  /// @param cluster_ratio  Fraction of points to cluster near wells (0-1).
  /// @param cluster_sigma  Standard deviation of Gaussian clustering (in [0,1]).
  CollocationSet sample_with_well_refinement(
    Index n_interior, Index n_boundary, Index n_initial,
    Real xmin, Real xmax, Real ymin, Real ymax, Real tmin, Real tmax,
    const std::vector<std::pair<Real,Real>>& wells,
    Real cluster_ratio = 0.5, Real cluster_sigma = 0.02);

  /// Generate Latin Hypercube points in the interior.
  Tensor latin_hypercube(Index n, const std::vector<Real>& lo,
                         const std::vector<Real>& hi);

  /// Generate 2-D grid points.
  Tensor grid_2d(Index nx, Index ny, Real xmin, Real xmax,
                 Real ymin, Real ymax);

private:
  std::mt19937 rng_;
};

} // namespace haql

#endif
