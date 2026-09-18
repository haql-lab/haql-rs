#ifndef HAQL_PINN_COLLOCATION_H
#define HAQL_PINN_COLLOCATION_H

#include "haql/core/tensor.h"
#include <functional>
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
  /// Uses a mixture: (1-ratio)*n points are uniform, ratio*n are well-refined:
  /// half Gaussian-clustered and half inverse-square radial (p(r)∝1/r² on
  /// [1e-4,0.25]) to match the 1/L² Darcy source singularity q*Bo/(h·L²).
  /// Clustering is in (x,y) only; t is uniform.
  /// If well_frac > 0, an additional guaranteed fraction of interior points is
  /// drawn as uniform disks of radius well_radius around each well, so a hard
  /// minimum of near-well coverage always exists (uniform random sampling
  /// alone cannot resolve a localized well source). Behavior is identical to
  /// the previous signature when well_frac == 0.
  /// @param wells  List of (x, y) well locations to refine near.
  /// @param cluster_ratio  Fraction of points to cluster near wells (0-1).
  /// @param cluster_sigma  Standard deviation of Gaussian clustering (in [0,1]).
  /// @param well_frac  Guaranteed fraction of interior points inside well disks (0-1).
  /// @param well_radius  Disk radius around each well (in [0,1]).
  CollocationSet sample_with_well_refinement(
    Index n_interior, Index n_boundary, Index n_initial,
    Real xmin, Real xmax, Real ymin, Real ymax, Real tmin, Real tmax,
    const std::vector<std::pair<Real,Real>>& wells,
    Real cluster_ratio = 0.5, Real cluster_sigma = 0.02,
    Real well_frac = 0.0, Real well_radius = 0.15);

  /// Residual-based Adaptive Refinement (RAR).
  ///
  /// Draws a large uniform pool of candidate points, scores each with the
  /// user-supplied residual functional |r(x,y,t)|, and keeps the top-`n`
  /// candidates (optionally mixing in a fraction of uniform points to retain
  /// global coverage). This concentrates collocation where the PDE is worst
  /// resolved — e.g. localized well sources — which uniform random sampling
  /// cannot achieve.
  ///
  /// @param n             Number of interior points to return.
  /// @param residual_fn   Functional returning the absolute PDE residual at (x,y,t).
  /// @param pool_factor   Candidate pool size = pool_factor * n.
  /// @param keep_uniform  Fraction (0-1) of returned points drawn uniformly.
  Tensor sample_rar(
    Index n,
    const std::function<Real(Real, Real, Real)>& residual_fn,
    Real xmin, Real xmax, Real ymin, Real ymax, Real tmin, Real tmax,
    Index pool_factor = 5,
    Real keep_uniform = 0.2);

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
