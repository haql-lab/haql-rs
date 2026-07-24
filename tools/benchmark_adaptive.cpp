/// ────────────────────────────────────────────────────────────────────────
/// haql — Adaptive Collocation (RAR) Benchmark
///
/// Compares uniform random collocation against Residual-based Adaptive
/// Refinement (RAR) for a single-phase problem with a localized well source.
///
/// Motivation: uniform random collocation under-samples the sharp pressure
/// gradient near wells, so the PINN cannot resolve the localized source. RAR
/// scores a large candidate pool by |PDE residual| and keeps the worst points,
/// concentrating training effort where it matters.
///
/// Both PINNs use identical architecture, optimizer, epochs, and point budget;
/// only the collocation strategy differs. The FDM solution is the reference.
/// ────────────────────────────────────────────────────────────────────────

#include "haql/haql.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace haql;

// ── FDM reference (forward Euler, no-flow BCs) ────────────────────────────
struct FDMConfig {
  Index nx{51};
  Index ny{51};
  Real dt_nd{5e-5};
  Real t_max_nd{0.3};
};

static std::vector<Real> fdm_solve(const FDMConfig& cfg,
                                   const ReservoirPhysics& physics) {
  Real dx = 1.0 / static_cast<Real>(cfg.nx - 1);
  Real inv_dx2 = 1.0 / (dx * dx);
  Index n = cfg.nx * cfg.ny;
  auto idx = [&](Index i, Index j) { return i * cfg.ny + j; };

  std::vector<Real> src(static_cast<size_t>(n), 0.0);
  for (Index i = 0; i < cfg.nx; ++i) {
    Real x = static_cast<Real>(i) * dx;
    for (Index j = 0; j < cfg.ny; ++j) {
      Real y = static_cast<Real>(j) * dx;
      src[static_cast<size_t>(idx(i, j))] = physics.well_source(x, y);
    }
  }

  std::vector<Real> p(static_cast<size_t>(n), 1.0);
  std::vector<Real> lap(static_cast<size_t>(n));
  Index nt = static_cast<Index>(cfg.t_max_nd / cfg.dt_nd);

  for (Index step = 0; step < nt; ++step) {
    for (Index i = 0; i < cfg.nx; ++i) {
      for (Index j = 0; j < cfg.ny; ++j) {
        Index ij = idx(i, j);
        Real sum = -4.0 * p[static_cast<size_t>(ij)];
        sum += (i > 0)          ? p[static_cast<size_t>(idx(i-1, j))]
                                : p[static_cast<size_t>(idx(i+1, j))];
        sum += (i+1 < cfg.nx)   ? p[static_cast<size_t>(idx(i+1, j))]
                                : p[static_cast<size_t>(idx(i-1, j))];
        sum += (j > 0)          ? p[static_cast<size_t>(idx(i, j-1))]
                                : p[static_cast<size_t>(idx(i, j+1))];
        sum += (j+1 < cfg.ny)   ? p[static_cast<size_t>(idx(i, j+1))]
                                : p[static_cast<size_t>(idx(i, j-1))];
        lap[static_cast<size_t>(ij)] = sum * inv_dx2;
      }
    }
    for (Index k = 0; k < n; ++k)
      p[static_cast<size_t>(k)] +=
        cfg.dt_nd * (lap[static_cast<size_t>(k)] + src[static_cast<size_t>(k)]);
  }
  return p;
}

// ── Compute RMSE (in psi) of a PINN against the FDM grid ──────────────────
static Real eval_rmse(PINNSolver& solver, const std::vector<Real>& fdm,
                      const FDMConfig& cfg, Real t_nd, Real p_char) {
  Real dx = 1.0 / static_cast<Real>(cfg.nx - 1);
  auto idx = [&](Index i, Index j) { return i * cfg.ny + j; };
  Real rmse = 0.0;
  Index n_valid = 0;
  for (Index i = 0; i < cfg.nx; ++i) {
    Real x = static_cast<Real>(i) * dx;
    for (Index j = 0; j < cfg.ny; ++j) {
      Real y = static_cast<Real>(j) * dx;
      Real diff = solver.predict(x, y, t_nd)
                - fdm[static_cast<size_t>(idx(i, j))];
      rmse += diff * diff;
      ++n_valid;
    }
  }
  rmse = std::sqrt(rmse / static_cast<Real>(n_valid));
  return rmse * p_char;
}

int main(int argc, char* argv[]) {
  Index n_epochs = 400;
  if (argc > 1) n_epochs = static_cast<Index>(std::atol(argv[1]));

  std::cout << "╔══════════════════════════════════════════════════════════╗\n"
            << "║  haql — Adaptive Collocation (RAR) Benchmark            ║\n"
            << "║  Uniform random vs residual-based refinement           ║\n"
            << "╚══════════════════════════════════════════════════════════╝\n\n";

  // ── Reservoir with a single localized producer at center ────────────────
  ReservoirParams params;
  params.porosity = 0.2;
  params.permeability = 100.0;
  params.viscosity = 1.0;
  params.compressibility = 3.0e-6;
  params.initial_pressure = 4000.0;
  params.well_rate = 150.0;   // producer
  params.well_x = 0.5;
  params.well_y = 0.5;

  ReservoirPhysics physics(params);

  const FDMConfig fdm_cfg;
  std::cout << "Running FDM reference (" << fdm_cfg.nx << "×" << fdm_cfg.ny
            << ")... " << std::flush;
  std::vector<Real> fdm = fdm_solve(fdm_cfg, physics);
  std::cout << "done.\n";

  Real p_min = 1e10, p_max = -1e10;
  for (Real v : fdm) { p_min = std::min(p_min, v); p_max = std::max(p_max, v); }
  std::cout << "  FDM pressure range: "
            << std::setprecision(0) << std::fixed
            << (p_min * params.initial_pressure) << " - "
            << (p_max * params.initial_pressure) << " psi\n\n";

  const std::vector<Index> shared{3, 64, 64, 64};
  const std::vector<Index> phead{64, 64, 1};
  const Index n_int = 200, n_bc = 50, n_ic = 30;
  const Real t_eval = 0.3;
  const Index verbose = std::max(Index(1), n_epochs / 8);

  // ── Baseline: uniform random collocation ────────────────────────────────
  std::cout << "── Training UNIFORM PINN (" << n_epochs << " epochs) ──\n";
  PINNSolver uniform_solver(shared, phead, physics, 0.001);
  uniform_solver.train(n_int, n_bc, n_ic, n_epochs,
                       1.0, 2.0, 5.0, 1.0, verbose);
  Real rmse_uniform =
    eval_rmse(uniform_solver, fdm, fdm_cfg, t_eval, params.initial_pressure);

  // ── Adaptive: residual-based refinement ─────────────────────────────────
  std::cout << "\n── Training ADAPTIVE PINN (RAR, " << n_epochs
            << " epochs) ──\n";
  PINNSolver adaptive_solver(shared, phead, physics, 0.001);
  adaptive_solver.train_adaptive(
    n_int, n_bc, n_ic, n_epochs,
    /*refine_every=*/25, /*pool_factor=*/6, /*keep_uniform=*/0.5,
    1.0, 2.0, 5.0, 1.0, verbose);
  Real rmse_adaptive =
    eval_rmse(adaptive_solver, fdm, fdm_cfg, t_eval, params.initial_pressure);

  // ── Results ─────────────────────────────────────────────────────────────
  Real improvement =
    100.0 * (rmse_uniform - rmse_adaptive) / rmse_uniform;

  std::cout << "\n══════════════════════════════════════════════════\n"
            << "  ADAPTIVE COLLOCATION RESULTS\n"
            << "══════════════════════════════════════════════════\n"
            << std::setprecision(1) << std::fixed
            << "  Uniform  RMSE:   " << rmse_uniform  << " psi\n"
            << "  Adaptive RMSE:   " << rmse_adaptive << " psi\n"
            << "  Improvement:     " << improvement   << " %\n"
            << "  Epochs:          " << n_epochs << "\n"
            << "  Point budget:    " << n_int << " interior (identical)\n"
            << "══════════════════════════════════════════════════\n";

  // ── Well drawdown comparison ────────────────────────────────────────────
  Real dx = 1.0 / static_cast<Real>(fdm_cfg.nx - 1);
  Index iw = static_cast<Index>(std::round(0.5 / dx));
  Real p_well_fdm = fdm[static_cast<size_t>(iw * fdm_cfg.ny + iw)];
  Real p_well_u = uniform_solver.predict(0.5, 0.5, t_eval);
  Real p_well_a = adaptive_solver.predict(0.5, 0.5, t_eval);

  std::cout << "\nWell bottom-hole pressure at (0.5,0.5), t_nd=" << t_eval << ":\n"
            << std::setprecision(0)
            << "  FDM:      " << (p_well_fdm * params.initial_pressure) << " psi\n"
            << "  Uniform:  " << (p_well_u   * params.initial_pressure) << " psi\n"
            << "  Adaptive: " << (p_well_a   * params.initial_pressure) << " psi\n";

  return 0;
}
