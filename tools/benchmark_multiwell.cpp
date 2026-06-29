/// ────────────────────────────────────────────────────────────────────────
/// haql — Multi-Well Interference Benchmark
/// Demonstrates PINN capability with 3 wells: two producers and one injector.
/// Well interference creates complex pressure patterns that are trivial
/// for PINNs to learn (same 13K params, no extra cost per well).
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
  Real dt_nd{2e-5};
  Real t_max_nd{0.5};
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

    // Precompute source from physics (handles all wells)
    std::vector<Real> src(n, 0.0);
    for (Index i = 0; i < cfg_.nx; ++i) {
      Real x = static_cast<Real>(i) * dx;
      for (Index j = 0; j < cfg_.ny; ++j) {
        Real y = static_cast<Real>(j) * dx;
        src[idx(i, j)] = physics_.well_source(x, y);
      }
    }

    std::vector<Real> p(n, 1.0);
    std::vector<Real> lap(n);
    Index nt = static_cast<Index>(cfg_.t_max_nd / cfg_.dt_nd);

    for (Index step = 0; step < nt; ++step) {
      for (Index i = 0; i < cfg_.nx; ++i) {
        for (Index j = 0; j < cfg_.ny; ++j) {
          Index ij = idx(i, j);
          Real sum = -4.0 * p[ij];
          if (i > 0)        sum += p[idx(i-1, j)];
          else              sum += p[idx(i+1, j)];
          if (i+1 < cfg_.nx) sum += p[idx(i+1, j)];
          else              sum += p[idx(i-1, j)];
          if (j > 0)        sum += p[idx(i, j-1)];
          else              sum += p[idx(i, j+1)];
          if (j+1 < cfg_.ny) sum += p[idx(i, j+1)];
          else              sum += p[idx(i, j-1)];
          lap[ij] = sum * inv_dx2;
        }
      }
      for (Index k = 0; k < n; ++k)
        p[k] += cfg_.dt_nd * (lap[k] + src[k]);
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
  Index n_epochs = 300;
  if (argc > 1) n_epochs = static_cast<Index>(std::atol(argv[1]));

  ReservoirParams params;
  params.porosity = 0.2;
  params.permeability = 1.0;
  params.viscosity = 1.0;
  params.compressibility = 1e-6;
  params.initial_pressure = 3000.0;
  params.well_rate = 200.0;
  params.well_x = 0.3;
  params.well_y = 0.5;

  ReservoirPhysics physics(params);
  physics.add_well(150.0, 0.7, 0.5);   // Well 2: producer
  physics.add_well(100.0, 0.5, 0.2);   // Well 3: producer

  std::cout << "haql — Multi-Well Interference Benchmark\n"
            << "============================================\n"
            << "k=" << params.permeability << " md\n"
            << "Q_nd(primary)=" << physics.nd_well_strength() << "\n"
            << "Total wells: " << physics.num_wells() << "\n\n"
            << "  Well 1 (primary): (0.3, 0.5)  q=+200 STB/day (producer)\n"
            << "  Well 2:           (0.7, 0.5)  q=+150 STB/day (producer)\n"
            << "  Well 3:           (0.5, 0.2)  q=+100 STB/day (producer)\n\n";

  // ── FDM Reference ────────────────────────────────────────────────────
  std::cout << "Running FDM (forward Euler, 3 wells)... " << std::flush;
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
  std::cout << "Creating PINN (NY branched, 13K params)... " << std::flush;
  PINNSolver solver({3, 64, 64, 64}, {64, 64, 1}, physics, 0.001);
  std::cout << "done.\n";
  std::cout << "Training " << n_epochs << " epochs...\n";

  solver.train(100, 30, 20, n_epochs, 1.0, 2.0, 5.0, 1.0,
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
            << "  RESULTS (Multi-Well Interference)\n"
            << "════════════════════════════════════════════════\n"
            << "  RMSE (psi):    " << std::setprecision(1)
            << (rmse * params.initial_pressure) << "\n"
            << "  MAE  (psi):    " << (mae * params.initial_pressure) << "\n"
            << "  Max err (psi): " << (max_err * params.initial_pressure) << "\n"
            << "  PINN params:   " << solver.model().parameters().size() << "\n"
            << "  FDM grid:      " << fdm_cfg.nx << "×" << fdm_cfg.ny << "\n"
            << "  Epochs:        " << n_epochs << "\n"
            << "════════════════════════════════════════════════\n";

  // Profile y=0.5 (through both producers)
  std::cout << "\nProfile y=0.5 (through producers at x=0.3, x=0.7):\n"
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

  // Profile x=0.5 (vertical through Well 3)
  std::cout << "\nProfile x=0.5 (through Well 3 at y=0.2):\n"
            << "    y    FDM(psi)    NN(psi)    Diff(psi)    Diff%\n";
  for (Index j = 0; j < fdm_cfg.ny; j += 5) {
    Real y = static_cast<Real>(j) / static_cast<Real>(fdm_cfg.ny - 1);
    Index i = fdm_cfg.nx / 2;
    Real p_fdm = fdm_grid[i * fdm_cfg.ny + j];
    Real p_nn = solver.predict(0.5, y, 0.5);
    Real p_fdm_psi = p_fdm * params.initial_pressure;
    Real p_nn_psi = p_nn * params.initial_pressure;
    Real diff_psi = p_nn_psi - p_fdm_psi;
    Real pct = 100.0 * diff_psi / p_fdm_psi;
    std::cout << "  " << std::fixed << std::setprecision(2) << y
              << "  " << std::setprecision(0) << p_fdm_psi
              << "       " << p_nn_psi
              << "      " << std::setprecision(1) << diff_psi
              << "    " << pct << "\n";
  }

  // Well-by-well drawdown
  std::cout << "\nWell pressure drawdown (psi from initial):\n"
            << "  Well                         FDM     PINN    Error\n";
  auto print_well = [&](const char* label, Real wx, Real wy) {
    Real p_fdm_nd = 0.0;
    // Find closest grid point
    Real best_dist = 1e10;
    for (Index i = 0; i < fdm_cfg.nx; ++i) {
      for (Index j = 0; j < fdm_cfg.ny; ++j) {
        Real inv_nx = 1.0 / static_cast<Real>(fdm_cfg.nx - 1);
        Real inv_ny = 1.0 / static_cast<Real>(fdm_cfg.ny - 1);
        Real d = std::hypot(
          static_cast<Real>(i) * inv_nx - wx,
          static_cast<Real>(j) * inv_ny - wy);
        if (d < best_dist) {
          best_dist = d;
          p_fdm_nd = fdm_grid[i * fdm_cfg.ny + j];
        }
      }
    }
    Real p_nn = solver.predict(wx, wy, 0.5);
    Real dd_fdm = (1.0 - p_fdm_nd) * params.initial_pressure;
    Real dd_nn = (1.0 - p_nn) * params.initial_pressure;
    std::cout << "  " << std::left << std::setw(28) << label
              << std::right << std::setw(8) << std::setprecision(0) << dd_fdm
              << std::setw(8) << dd_nn
              << std::setw(8) << std::setprecision(1) << (dd_nn - dd_fdm)
              << "\n";
  };
  print_well("Well 1 (prod, 0.3,0.5)", 0.3, 0.5);
  print_well("Well 2 (prod, 0.7,0.5)", 0.7, 0.5);
  print_well("Well 3 (prod, 0.5,0.2)", 0.5, 0.2);

  return 0;
}