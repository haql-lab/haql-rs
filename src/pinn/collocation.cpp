#include "haql/pinn/collocation.h"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace haql {

CollocationSampler::CollocationSampler(unsigned seed)
  : rng_(seed) {}

CollocationSampler::CollocationSet CollocationSampler::sample_2d(
  Index n_interior, Index n_boundary, Index n_initial,
  Real xmin, Real xmax, Real ymin, Real ymax, Real tmin, Real tmax)
{
  Tensor interior({n_interior, 3});
  std::uniform_real_distribution<Real> dist_x(xmin, xmax);
  std::uniform_real_distribution<Real> dist_y(ymin, ymax);
  std::uniform_real_distribution<Real> dist_t(tmin, tmax);

  for (Index i = 0; i < n_interior; ++i) {
    interior.at(i, 0) = dist_x(rng_);
    interior.at(i, 1) = dist_y(rng_);
    interior.at(i, 2) = dist_t(rng_);
  }

  // deliberately skip boundary/initial sampling here; caller handles it

  Index n_per_edge = n_boundary / 4;
  if (n_per_edge == 0) n_per_edge = 1;
  Index actual_n_boundary = n_per_edge * 4;
  Tensor boundary({actual_n_boundary, 3});

  auto fill_edge = [&](Index start, Real x_fixed, Real y_fixed,
                        bool vary_x, Real t) {
    for (Index i = 0; i < n_per_edge; ++i) {
      Index row = start + i;
      Real val = (vary_x)
        ? std::uniform_real_distribution<Real>(xmin, xmax)(rng_)
        : std::uniform_real_distribution<Real>(ymin, ymax)(rng_);
      boundary.at(row, 0) = vary_x ? val : x_fixed;
      boundary.at(row, 1) = vary_x ? y_fixed : val;
      boundary.at(row, 2) = t;
    }
  };

  fill_edge(0,           xmin, 0.0, false, dist_t(rng_));
  fill_edge(n_per_edge,  xmax, 0.0, false, dist_t(rng_));
  fill_edge(2*n_per_edge, 0.0, ymin, true,  dist_t(rng_));
  fill_edge(3*n_per_edge, 0.0, ymax, true,  dist_t(rng_));

  Tensor initial({n_initial, 3});
  for (Index i = 0; i < n_initial; ++i) {
    initial.at(i, 0) = dist_x(rng_);
    initial.at(i, 1) = dist_y(rng_);
    initial.at(i, 2) = tmin;
  }

  return {std::move(interior), std::move(boundary), std::move(initial)};
}

CollocationSampler::CollocationSet CollocationSampler::sample_with_well_refinement(
  Index n_interior, Index n_boundary, Index n_initial,
  Real xmin, Real xmax, Real ymin, Real ymax, Real tmin, Real tmax,
  const std::vector<std::pair<Real,Real>>& wells,
  Real cluster_ratio, Real cluster_sigma,
  Real well_frac, Real well_radius)
{
  if (wells.empty())
    return sample_2d(n_interior, n_boundary, n_initial,
                     xmin, xmax, ymin, ymax, tmin, tmax);

  Tensor interior({n_interior, 3});
  std::uniform_real_distribution<Real> dist_x(xmin, xmax);
  std::uniform_real_distribution<Real> dist_y(ymin, ymax);
  std::uniform_real_distribution<Real> dist_t(tmin, tmax);
  std::uniform_real_distribution<Real> uni01(0.0, 1.0);
  std::normal_distribution<Real> gauss(0.0, cluster_sigma);
  // 1/L^2 singularity: radial pdf p(r) ∝ 1/r^2 truncated to [r_min, r_max].
  // Inverse CDF: r = 1 / (1/r_min - U*(1/r_min - 1/r_max)).
  // This biases density ∝ 1/L^2 toward the well, matching the Darcy
  // Gaussian source's Jacobian weight q*Bo/(h*L^2) singularity.
  const Real r_min = 1e-4; // ~1 ft / L (10000 ft)
  const Real r_max = 0.25; // covers near-well region (~2500 ft)
  const Real inv_r_min = 1.0 / r_min;
  const Real inv_r_max = 1.0 / r_max;
  const Real inv_range = inv_r_min - inv_r_max;

  // Guaranteed well-disk points: a hard floor of near-well coverage.
  // Drawn first so well-PDE/RAR overwrites (at/beyond the well) cannot
  // remove the disk minimum from the sampled interior region.
  Index n_guaranteed = 0;
  if (well_frac > 0.0) {
    n_guaranteed = static_cast<Index>(std::floor(well_frac * static_cast<Real>(n_interior)));
    if (n_guaranteed > n_interior / 2) n_guaranteed = n_interior / 2;
  }
  Index n_rest = n_interior - n_guaranteed;
  Index n_uniform = static_cast<Index>((1.0 - cluster_ratio) * static_cast<Real>(n_rest));
  Index n_clustered = n_rest - n_uniform;
  Index n_per_well = wells.empty() ? 0 : n_clustered / static_cast<Index>(wells.size());
  Index n_disk_per_well = wells.empty() ? 0 : n_guaranteed / static_cast<Index>(wells.size());

  Index idx = 0;
  // Uniform disks of radius well_radius around each well: r = radius*sqrt(U).
  for (const auto& w : wells) {
    for (Index j = 0; j < n_disk_per_well && idx < n_interior; ++j, ++idx) {
      Real U = uni01(rng_);
      Real r = well_radius * std::sqrt(U);
      Real theta = 2.0 * 3.14159265358979323846 * uni01(rng_);
      Real xc = w.first + r * std::cos(theta);
      Real yc = w.second + r * std::sin(theta);
      xc = std::max(xmin, std::min(xmax, xc));
      yc = std::max(ymin, std::min(ymax, yc));
      interior.at(idx, 0) = xc;
      interior.at(idx, 1) = yc;
      interior.at(idx, 2) = dist_t(rng_);
    }
  }
  for (; idx < n_guaranteed + n_uniform && idx < n_interior; ++idx) {
    interior.at(idx, 0) = dist_x(rng_);
    interior.at(idx, 1) = dist_y(rng_);
    interior.at(idx, 2) = dist_t(rng_);
  }
  for (const auto& w : wells) {
    for (Index j = 0; j < n_per_well && idx < n_interior; ++j, ++idx) {
      Real xc, yc;
      // 50% inverse-square radial, 50% Gaussian — combined gives both
      // 1/r^2 singular density and smooth Gaussian coverage at sigma.
      if ((j & 1) == 0) {
        Real U = uni01(rng_);
        // clamp U away from 1 to avoid r==r_max edge pile-up
        if (U > 0.9999) U = 0.9999;
        Real r = 1.0 / (inv_r_min - U * inv_range);
        Real theta = 2.0 * 3.14159265358979323846 * uni01(rng_);
        xc = w.first + r * std::cos(theta);
        yc = w.second + r * std::sin(theta);
      } else {
        xc = w.first + gauss(rng_);
        yc = w.second + gauss(rng_);
      }
      xc = std::max(xmin, std::min(xmax, xc));
      yc = std::max(ymin, std::min(ymax, yc));
      interior.at(idx, 0) = xc;
      interior.at(idx, 1) = yc;
      interior.at(idx, 2) = dist_t(rng_);
    }
  }
  // Fill remaining with uniform points
  for (; idx < n_interior; ++idx) {
    interior.at(idx, 0) = dist_x(rng_);
    interior.at(idx, 1) = dist_y(rng_);
    interior.at(idx, 2) = dist_t(rng_);
  }

  // Boundary points: cluster near well projections on edges
  Index n_per_edge = n_boundary / 4;
  if (n_per_edge == 0) n_per_edge = 1;
  Index actual_n_boundary = n_per_edge * 4;
  Tensor boundary({actual_n_boundary, 3});

  auto fill_edge = [&](Index start, Real x_fixed, Real y_fixed,
                        bool vary_x, Real t) {
    for (Index i = 0; i < n_per_edge; ++i) {
      Index row = start + i;
      Real val = (vary_x)
        ? std::uniform_real_distribution<Real>(xmin, xmax)(rng_)
        : std::uniform_real_distribution<Real>(ymin, ymax)(rng_);
      boundary.at(row, 0) = vary_x ? val : x_fixed;
      boundary.at(row, 1) = vary_x ? y_fixed : val;
      boundary.at(row, 2) = t;
    }
  };

  fill_edge(0,           xmin, 0.0, false, dist_t(rng_));
  fill_edge(n_per_edge,  xmax, 0.0, false, dist_t(rng_));
  fill_edge(2*n_per_edge, 0.0, ymin, true,  dist_t(rng_));
  fill_edge(3*n_per_edge, 0.0, ymax, true,  dist_t(rng_));

  Tensor initial({n_initial, 3});
  for (Index i = 0; i < n_initial; ++i) {
    initial.at(i, 0) = dist_x(rng_);
    initial.at(i, 1) = dist_y(rng_);
    initial.at(i, 2) = tmin;
  }

  return {std::move(interior), std::move(boundary), std::move(initial)};
}

Tensor CollocationSampler::sample_rar(
  Index n,
  const std::function<Real(Real, Real, Real)>& residual_fn,
  Real xmin, Real xmax, Real ymin, Real ymax, Real tmin, Real tmax,
  Index pool_factor, Real keep_uniform)
{
  if (n <= 0) return Tensor({0, 3});
  if (pool_factor < 1) pool_factor = 1;

  std::uniform_real_distribution<Real> dist_x(xmin, xmax);
  std::uniform_real_distribution<Real> dist_y(ymin, ymax);
  std::uniform_real_distribution<Real> dist_t(tmin, tmax);

  Index n_uniform = 0;
  if (keep_uniform > 0) {
    n_uniform = static_cast<Index>(keep_uniform * static_cast<Real>(n));
    if (n_uniform > n) n_uniform = n;
  }
  Index n_adaptive = n - n_uniform;

  // Build candidate pool and score by |residual|.
  Index pool_size = pool_factor * n_adaptive;
  struct Cand { Real x, y, t, score; };
  std::vector<Cand> pool;
  pool.reserve(static_cast<size_t>(pool_size));

  for (Index i = 0; i < pool_size; ++i) {
    Real x = dist_x(rng_);
    Real y = dist_y(rng_);
    Real t = dist_t(rng_);
    Real s = std::abs(residual_fn(x, y, t));
    pool.push_back({x, y, t, s});
  }

  // Partial sort: highest-residual candidates first.
  Index keep = std::min<Index>(n_adaptive, static_cast<Index>(pool.size()));
  std::partial_sort(
    pool.begin(),
    pool.begin() + static_cast<std::ptrdiff_t>(keep),
    pool.end(),
    [](const Cand& a, const Cand& b) { return a.score > b.score; });

  Tensor out({n, 3});
  Index row = 0;
  for (Index i = 0; i < keep && row < n; ++i, ++row) {
    out.at(row, 0) = pool[i].x;
    out.at(row, 1) = pool[i].y;
    out.at(row, 2) = pool[i].t;
  }
  // Remaining rows: fresh uniform points for global coverage.
  for (; row < n; ++row) {
    out.at(row, 0) = dist_x(rng_);
    out.at(row, 1) = dist_y(rng_);
    out.at(row, 2) = dist_t(rng_);
  }
  return out;
}

Tensor CollocationSampler::grid_2d(Index nx, Index ny,
                                    Real xmin, Real xmax,
                                    Real ymin, Real ymax) {
  Tensor g({nx * ny, 2});
  for (Index i = 0; i < nx; ++i) {
    for (Index j = 0; j < ny; ++j) {
      Real x = xmin + (xmax - xmin) * static_cast<Real>(i) / static_cast<Real>(nx - 1);
      Real y = ymin + (ymax - ymin) * static_cast<Real>(j) / static_cast<Real>(ny - 1);
      g.at(i * ny + j, 0) = x;
      g.at(i * ny + j, 1) = y;
    }
  }
  return g;
}

Tensor CollocationSampler::latin_hypercube(
  Index n, const std::vector<Real>& lo, const std::vector<Real>& hi)
{
  Index dim = static_cast<Index>(lo.size());
  if (hi.size() != dim) {
    throw std::invalid_argument("latin_hypercube: bounds size mismatch");
  }
  Tensor points({n, dim});

  for (Index d = 0; d < dim; ++d) {
    std::vector<Real> samples(n);
    Real step = (hi[d] - lo[d]) / static_cast<Real>(n);
    std::uniform_real_distribution<Real> dist(0.0, step);
    for (Index i = 0; i < n; ++i) {
      samples[i] = lo[d] + static_cast<Real>(i) * step + dist(rng_);
    }
    std::shuffle(samples.begin(), samples.end(), rng_);
    for (Index i = 0; i < n; ++i) {
      points.at(i, d) = samples[i];
    }
  }
  return points;
}

} // namespace haql
