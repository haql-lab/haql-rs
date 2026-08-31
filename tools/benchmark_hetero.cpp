/// ────────────────────────────────────────────────────────────────────────
/// haql — Heterogeneous Permeability Benchmark
/// Demonstrates the PINN solver with a spatially varying k(x,y) field.
/// Uses a layered permeability: high-perm bottom, low-perm top.
/// ────────────────────────────────────────────────────────────────────────

#include "haql/haql.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace haql;

struct FDMConfig {
  Index nx{51};
  Index ny{51};
  Real dt_nd{1e-5};
  Real t_max_nd{0.5};
  Real well_x{0.5};
  Real well_y{0.5};
  Real well_sigma{0.02};
};

class FDMSolver {
public:
  FDMSolver(const FDMConfig& cfg, ReservoirPhysics& physics)
    : cfg_(cfg), physics_(physics) {}

  Tensor solve() {
    Real dx = 1.0 / static_cast<Real>(cfg_.nx - 1);
    Real inv_dx2 = 1.0 / (dx * dx);

    Index n = cfg_.nx * cfg_.ny;
    auto idx = [&](Index i, Index j) { return i * cfg_.ny + j; };

    Real Q_nd = physics_.nd_well_strength();
    Real sigma2 = cfg_.well_sigma * cfg_.well_sigma;
    Real norm = 1.0 / (2.0 * 3.14159265358979323846 * sigma2);
    std::vector<Real> src(n, 0.0);
    for (Index i = 0; i < cfg_.nx; ++i) {
      Real x = static_cast<Real>(i) * dx;
      for (Index j = 0; j < cfg_.ny; ++j) {
        Real y = static_cast<Real>(j) * dx;
        Real dxw = x - cfg_.well_x;
        Real dyw = y - cfg_.well_y;
        Real g = std::exp(-(dxw*dxw + dyw*dyw) / (2.0 * sigma2)) * norm;
        src[idx(i, j)] = -Q_nd * g;
      }
    }

    std::vector<Real> p(n, 1.0);
    std::vector<Real> lap(n);
    Index nt = static_cast<Index>(cfg_.t_max_nd / cfg_.dt_nd);

    for (Index step = 0; step < nt; ++step) {
      // Compute ∇·(k̃∇p) with central differences
      // Uses arithmetic average for interface permeability.
      for (Index i = 0; i < cfg_.nx; ++i) {
        for (Index j = 0; j < cfg_.ny; ++j) {
          Index ij = idx(i, j);

          // x-direction flux
          Real k_left = (i > 0)
            ? physics_.nd_permeability(
                (static_cast<Real>(i) - 0.5) * dx,
                static_cast<Real>(j) * dx)
            : physics_.nd_permeability(
                (static_cast<Real>(i) + 0.5) * dx,
                static_cast<Real>(j) * dx);
          Real k_right = (i + 1 < cfg_.nx)
            ? physics_.nd_permeability(
                (static_cast<Real>(i) + 0.5) * dx,
                static_cast<Real>(j) * dx)
            : physics_.nd_permeability(
                (static_cast<Real>(i) - 0.5) * dx,
                static_cast<Real>(j) * dx);

          Real p_left = (i > 0) ? p[idx(i-1, j)] : p[idx(i+1, j)];
          Real p_right = (i + 1 < cfg_.nx) ? p[idx(i+1, j)] : p[idx(i-1, j)];

          Real flux_x = k_right * (p_right - p[ij]) - k_left * (p[ij] - p_left);

          // y-direction flux
          Real k_down = (j > 0)
            ? physics_.nd_permeability(
                static_cast<Real>(i) * dx,
                (static_cast<Real>(j) - 0.5) * dx)
            : physics_.nd_permeability(
                static_cast<Real>(i) * dx,
                (static_cast<Real>(j) + 0.5) * dx);
          Real k_up = (j + 1 < cfg_.ny)
            ? physics_.nd_permeability(
                static_cast<Real>(i) * dx,
                (static_cast<Real>(j) + 0.5) * dx)
            : physics_.nd_permeability(
                static_cast<Real>(i) * dx,
                (static_cast<Real>(j) - 0.5) * dx);

          Real p_down = (j > 0) ? p[idx(i, j-1)] : p[idx(i, j+1)];
          Real p_up = (j + 1 < cfg_.ny) ? p[idx(i, j+1)] : p[idx(i, j-1)];

          Real flux_y = k_up * (p_up - p[ij]) - k_down * (p[ij] - p_down);

          lap[ij] = (flux_x + flux_y) * inv_dx2;
        }
      }

      for (Index k = 0; k < n; ++k) {
        p[k] += cfg_.dt_nd * (lap[k] + src[k]);
      }
    }

    Tensor result({n, 3});
    for (Index i = 0; i < cfg_.nx; ++i) {
      Real xi = static_cast<Real>(i) * dx;
      for (Index j = 0; j < cfg_.ny; ++j) {
        Real yj = static_cast<Real>(j) * dx;
        result.at(idx(i, j), 0) = xi;
        result.at(idx(i, j), 1) = yj;
        result.at(idx(i, j), 2) = p[idx(i, j)];
      }
    }
    return result;
  }

private:
  FDMConfig cfg_;
  ReservoirPhysics& physics_;
};

int main(int argc, char* argv[]) {
  Index n_epochs = 500;
  if (argc > 1) n_epochs = static_cast<Index>(std::atol(argv[1]));

  ReservoirParams params;
  params.porosity = 0.2;
  params.permeability = 10.0;
  params.viscosity = 1.0;
  params.compressibility = 1e-6;
  params.initial_pressure = 3000.0;
  params.well_rate = 200.0;
  params.well_x = 0.5;
  params.well_y = 0.5;

  ReservoirPhysics physics(params);

  // Smooth sinusoidal permeability: k(y) = 10 + 9*sin(2πy), range [1, 19] md.
  // Continuous and differentiable — no gradient explosion.
  physics.set_perm_function([](Real x, Real y) -> Real {
    (void)x;
    return 10.0 + 9.0 * std::sin(2.0 * 3.14159265358979323846 * y);
  });

  std::cout << "haql — Heterogeneous Permeability Benchmark\n"
            << "===============================================\n"
            << "k₀=" << params.permeability << " md\n"
            << "Layered: k_bottom=100 md, k_top=1 md (y=0.5 interface)\n"
            << "Q_nd=" << physics.nd_well_strength() << "\n"
            << "Well at (" << params.well_x << ", " << params.well_y << ")\n\n";

  // ── FDM Reference ────────────────────────────────────────────────────
  std::cout << "Running FDM (forward Euler, heterogeneous)... " << std::flush;
  FDMConfig fdm_cfg;
  FDMSolver fdm(fdm_cfg, physics);
  Tensor fdm_result = fdm.solve();
  std::cout << "done.\n";

  Real p_min = 1e10, p_max = -1e10;
  for (Index i = 0; i < fdm_result.shape(0); ++i) {
    Real val = fdm_result.at(i, 2);
    if (val < p_min) p_min = val;
    if (val > p_max) p_max = val;
  }
  std::cout << "  FDM pressure range: " << (p_min * 3000) << " - "
            << (p_max * 3000) << " psi\n\n";

  // ── PINN ─────────────────────────────────────────────────────────────
  std::cout << "Creating PINN (NY branched)... " << std::flush;
  PINNSolver solver({3, 64, 64, 64}, {64, 64, 1}, physics, 0.001);
  std::cout << "done.\n";
  std::cout << "Training " << n_epochs << " epochs...\n";

  // Fix: use RAR for well singularity, needed for 99.9%
  solver.train_adaptive(200, 50, 30, n_epochs, 50, 5, 0.2, 1.0, 2.0, 5.0, 1.0,
               std::max(Index(1), n_epochs / 20));

  // ── Compare ──────────────────────────────────────────────────────────
  std::cout << "\nEvaluating on " << fdm_cfg.nx << "×" << fdm_cfg.ny
            << " grid at t_nd=0.5...\n";

  Real rmse = 0.0, mae = 0.0, max_err = 0.0;
  Index n_valid = 0;

  Real dx = 1.0 / static_cast<Real>(fdm_cfg.nx - 1);
  std::vector<Real> fdm_grid(fdm_cfg.nx * fdm_cfg.ny, 0.0);
  for (Index i = 0; i < fdm_result.shape(0); ++i) {
    Real x = fdm_result.at(i, 0);
    Real y = fdm_result.at(i, 1);
    Index ix = static_cast<Index>(std::round(x / dx));
    Index iy = static_cast<Index>(std::round(y / dx));
    if (ix < fdm_cfg.nx && iy < fdm_cfg.ny)
      fdm_grid[ix * fdm_cfg.ny + iy] = fdm_result.at(i, 2);
  }

  for (Index i = 0; i < fdm_cfg.nx; ++i) {
    Real x = static_cast<Real>(i) / static_cast<Real>(fdm_cfg.nx - 1);
    for (Index j = 0; j < fdm_cfg.ny; ++j) {
      Real y = static_cast<Real>(j) / static_cast<Real>(fdm_cfg.ny - 1);
      Real p_fdm = fdm_grid[i * fdm_cfg.ny + j];
      Real p_nn = solver.predict(x, y, 0.5);
      Real diff = p_nn - p_fdm;

      rmse += diff * diff;
      mae += std::abs(diff);
      if (std::abs(diff) > max_err) max_err = std::abs(diff);
      ++n_valid;
    }
  }

  rmse = std::sqrt(rmse / static_cast<Real>(n_valid));
  mae /= static_cast<Real>(n_valid);

  std::cout << "\n════════════════════════════════════════════════\n"
            << "  RESULTS (Heterogeneous k)\n"
            << "════════════════════════════════════════════════\n"
            << "  RMSE (psi):    " << std::setprecision(1)
            << (rmse * params.initial_pressure) << "\n"
            << "  MAE  (psi):    " << (mae * params.initial_pressure) << "\n"
            << "  Max err (psi): " << (max_err * params.initial_pressure) << "\n"
            << "  PINN params:   " << solver.model().parameters().size() << "\n"
            << "  FDM grid:      " << fdm_cfg.nx << "×" << fdm_cfg.ny << "\n"
            << "  Epochs:        " << n_epochs << "\n"
            << "════════════════════════════════════════════════\n";

  // Cross-section along y=0.5 (interface between layers)
  std::cout << "\nPressure at y=0.5 (layer interface):\n"
            << "    x    FDM(psi)    NN(psi)    Diff(psi)    Diff%\n";
  for (Index i = 0; i < fdm_cfg.nx; i += 5) {
    Real x = static_cast<Real>(i) / static_cast<Real>(fdm_cfg.nx - 1);
    Index j = fdm_cfg.ny / 2;
    Real p_fdm = fdm_grid[i * fdm_cfg.ny + j];
    Real p_nn = solver.predict(x, 0.5, 0.5);
    Real p_fdm_psi = p_fdm * params.initial_pressure;
    Real p_nn_psi = p_nn * params.initial_pressure;
    Real diff_psi = p_nn_psi - p_fdm_psi;
    Real pct = 100.0 * diff_psi / p_fdm_psi;
    std::cout << "  " << std::fixed << std::setprecision(2) << x
              << "  " << std::setprecision(0) << p_fdm_psi
              << "       " << p_nn_psi
              << "      " << std::setprecision(1) << diff_psi
              << "    " << pct << "\n";
  }

  // Cross-section at x=0.5 (well x-location) — shows layering effect
  std::cout << "\nPressure profile at x=0.5 (through well, y varies):\n"
            << "    y    FDM(psi)    NN(psi)    Diff(psi)    k(x,y)\n";
  for (Index j = 0; j < fdm_cfg.ny; j += 5) {
    Real y = static_cast<Real>(j) / static_cast<Real>(fdm_cfg.ny - 1);
    Index i = fdm_cfg.nx / 2;
    Real p_fdm = fdm_grid[i * fdm_cfg.ny + j];
    Real p_nn = solver.predict(0.5, y, 0.5);
    Real p_fdm_psi = p_fdm * params.initial_pressure;
    Real p_nn_psi = p_nn * params.initial_pressure;
    Real diff_psi = p_nn_psi - p_fdm_psi;
    Real k_val = physics.nd_permeability(0.5, y) * params.permeability;
    std::cout << "  " << std::fixed << std::setprecision(2) << y
              << "  " << std::setprecision(0) << p_fdm_psi
              << "       " << p_nn_psi
              << "      " << std::setprecision(1) << diff_psi
              << "    " << std::setprecision(0) << k_val << " md\n";
  }

  return 0;
}