/// ────────────────────────────────────────────────────────────────────────
/// haql — PINN vs FDM benchmark
/// Compares the PINN solution against a finite difference reference
/// for the 2-D single-phase diffusion equation.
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
  Real well_x{0.5};
  Real well_y{0.5};
  Real well_sigma{0.02};
};

class FDMSolver {
public:
  FDMSolver(const FDMConfig& cfg, const ReservoirPhysics& physics)
    : cfg_(cfg), physics_(physics) {}

  /// Solve using explicit forward Euler.
  /// ∂p/∂t = ∇²p + src
  /// p^{n+1} = p^n + dt * (∇²p^n + src)
  /// Stability: dt/dx² <= 0.25 (2D diffusion)
  Tensor solve() {
    Real dx = 1.0 / static_cast<Real>(cfg_.nx - 1);
    Real r = cfg_.dt_nd / (dx * dx);
    if (r > 0.25) {
      std::cerr << "Warning: dt/dx² = " << r << " > 0.25 (unstable!)\n";
    }

    Index n = cfg_.nx * cfg_.ny;
    auto idx = [&](Index i, Index j) { return i * cfg_.ny + j; };

    // Source term (Gaussian well approximation)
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
        src[idx(i, j)] = -Q_nd * g;  // production = negative source
      }
    }

    // Time integration
    std::vector<Real> p(n, 1.0);   // p̃ = 1 initially
    std::vector<Real> lap(n);
    Index nt = static_cast<Index>(cfg_.t_max_nd / cfg_.dt_nd);
    Real inv_dx2 = 1.0 / (dx * dx);

    for (Index step = 0; step < nt; ++step) {
      // Compute Laplacian (5-point, no-flux BC)
      for (Index i = 0; i < cfg_.nx; ++i) {
        for (Index j = 0; j < cfg_.ny; ++j) {
          Index ij = idx(i, j);
          Real sum = -4.0 * p[ij];
          if (i > 0)        sum += p[idx(i-1, j)];
          else              sum += p[idx(i+1, j)];   // no-flux: mirror
          if (i+1 < cfg_.nx) sum += p[idx(i+1, j)];
          else              sum += p[idx(i-1, j)];   // no-flux: mirror
          if (j > 0)        sum += p[idx(i, j-1)];
          else              sum += p[idx(i, j+1)];   // no-flux: mirror
          if (j+1 < cfg_.ny) sum += p[idx(i, j+1)];
          else              sum += p[idx(i, j-1)];   // no-flux: mirror
          lap[ij] = sum * inv_dx2;
        }
      }

      // Update
      for (Index k = 0; k < n; ++k) {
        p[k] += cfg_.dt_nd * (lap[k] + src[k]);
      }
    }

    // Pack result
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
  ReservoirPhysics physics_;
};

int main(int argc, char* argv[]) {
  Index n_epochs = 200;
  if (argc > 1) n_epochs = static_cast<Index>(std::atol(argv[1]));

  ReservoirParams params;
  params.porosity = 0.2;
  params.permeability = 1.0;
  params.viscosity = 1.0;
  params.compressibility = 1e-6;
  params.initial_pressure = 3000.0;
  params.well_rate = 200.0;
  params.well_x = 0.5;
  params.well_y = 0.5;

  ReservoirPhysics physics(params);
  std::cout << "haql — PINN vs FDM Benchmark\n"
            << "================================\n"
            << "k=" << params.permeability << " md, q=" << params.well_rate << " stb/d\n"
            << "Alpha=" << params.diffusivity() << "\n"
            << "Q_nd=" << physics.nd_well_strength() << "\n\n";

  // ── FDM Reference ────────────────────────────────────────────────────
  std::cout << "Running FDM (forward Euler)... " << std::flush;
  FDMConfig fdm_cfg;
  FDMSolver fdm(fdm_cfg, physics);
  Tensor fdm_result = fdm.solve();
  std::cout << "done.\n"
            << "  Grid: " << fdm_cfg.nx << "×" << fdm_cfg.ny
            << " (" << fdm_cfg.nx * fdm_cfg.ny << " cells)\n"
            << "  dt=" << fdm_cfg.dt_nd << ", steps="
            << static_cast<Index>(fdm_cfg.t_max_nd / fdm_cfg.dt_nd) << "\n\n";

  // Check FDM pressure range
  Real p_min = 1e10, p_max = -1e10;
  for (Index i = 0; i < fdm_result.shape(0); ++i) {
    Real val = fdm_result.at(i, 2);
    if (val < p_min) p_min = val;
    if (val > p_max) p_max = val;
  }
  std::cout << "  FDM pressure range: " << p_min << " - " << p_max
            << " (non-dim)\n"
            << "  FDM pressure range: " << (p_min * 3000) << " - "
            << (p_max * 3000) << " psi\n\n";

  // ── PINN ─────────────────────────────────────────────────────────────
  std::cout << "Creating PINN (NY branched)... " << std::flush;
  PINNSolver solver({3, 64, 64, 64}, {64, 64, 1}, physics, 0.001);
  std::cout << "done.\n";
  std::cout << "Training " << n_epochs << " epochs...\n";

  solver.train(200, 50, 30, n_epochs, 1.0, 2.0, 5.0, 1.0,
               std::max(Index(1), n_epochs / 20));

  // ── Compare on Evaluation Grid ───────────────────────────────────────
  std::cout << "\nEvaluating on " << fdm_cfg.nx << "×" << fdm_cfg.ny
            << " grid at t_nd=0.5...\n";

  Real rmse = 0.0, mae = 0.0, max_err = 0.0;
  Index n_valid = 0;

  // Build lookup for FDM
  std::vector<Real> fdm_grid(fdm_cfg.nx * fdm_cfg.ny, 0.0);
  Real dx = 1.0 / static_cast<Real>(fdm_cfg.nx - 1);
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

  std::cout << "\n══════════════════════════════════════════════\n"
            << "  RESULTS\n"
            << "══════════════════════════════════════════════\n"
            << "  RMSE (non-dim):       " << std::setprecision(6) << rmse << "\n"
            << "  RMSE (psi):           " << std::setprecision(1)
            << (rmse * params.initial_pressure) << "\n"
            << "  MAE  (psi):           " << (mae * params.initial_pressure) << "\n"
            << "  Max error (psi):      " << (max_err * params.initial_pressure) << "\n"
            << "  PINN params:          " << solver.model().parameters().size() << "\n"
            << "  FDM grid:             " << fdm_cfg.nx << "×" << fdm_cfg.ny << "\n"
            << "  Epochs:               " << n_epochs << "\n"
            << "══════════════════════════════════════════════\n";

  // Analytic pressure comparison
  Real ana_rmse = 0.0;
  for (Index i = 0; i < fdm_cfg.nx; ++i) {
    Real x = static_cast<Real>(i) / static_cast<Real>(fdm_cfg.nx - 1);
    for (Index j = 0; j < fdm_cfg.ny; ++j) {
      Real y = static_cast<Real>(j) / static_cast<Real>(fdm_cfg.ny - 1);
      Real p_fdm = fdm_grid[i * fdm_cfg.ny + j];
      Real p_ana = physics.analytic_pressure_nd(x, y, 0.5);
      Real diff = p_fdm - p_ana;
      ana_rmse += diff * diff;
    }
  }
  ana_rmse = std::sqrt(ana_rmse / static_cast<Real>(n_valid));
  std::cout << "\n  Analytic vs FDM RMSE: " << std::setprecision(1)
            << (ana_rmse * params.initial_pressure) << " psi\n";

  // Pressure profile (FDM vs analytic vs PINN)
  std::cout << "\nPressure profile at y=0.5 (t_nd=0.5):\n"
            << "    x    FDM(psi)    Analytic(psi)    NN(psi)    NN_err%\n";
  for (Index i = 0; i < fdm_cfg.nx; i += 5) {
    Real x = static_cast<Real>(i) / static_cast<Real>(fdm_cfg.nx - 1);
    Index j = fdm_cfg.ny / 2;
    Real p_fdm = fdm_grid[i * fdm_cfg.ny + j];
    Real p_ana = physics.analytic_pressure_nd(x, 0.5, 0.5);
    Real p_nn = solver.predict(x, 0.5, 0.5);
    Real p_fdm_psi = p_fdm * params.initial_pressure;
    Real p_ana_psi = p_ana * params.initial_pressure;
    Real p_nn_psi = p_nn * params.initial_pressure;
    Real err_pct = 100.0 * (p_nn_psi - p_fdm_psi) / p_fdm_psi;
    std::cout << "  " << std::fixed << std::setprecision(2) << x
              << "  " << std::setprecision(0) << p_fdm_psi
              << "        " << p_ana_psi
              << "         " << p_nn_psi
              << "      " << std::setprecision(1) << err_pct << "\n";
  }

  return 0;
}