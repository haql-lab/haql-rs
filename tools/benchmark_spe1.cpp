/// ────────────────────────────────────────────────────────────────────────
/// haql — SPE-1 Comparative Solution Project Benchmark
///
/// SPE-1 (Odeh, 1981): 3-D black-oil gas injection problem.
/// Grid: 10×10×3 (300 cells), 1000 ft blocks, 3 layers (20/30/50 ft),
/// one gas injector (layer 1), one oil producer (layer 3).
///
/// NOTE: haql currently solves single-phase diffusivity, so this benchmark
/// uses a 2-D areal approximation with kh-weighted upscaled properties.
/// Two-phase black-oil physics will be added in a future release.
/// ────────────────────────────────────────────────────────────────────────

#include "haql/haql.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace haql;

// ── SPE-1 Layer Properties ───────────────────────────────────────────────
// From Odeh (1981), Table 1:
//   Layer   h (ft)   k (md)    φ    top depth (ft)
//   1       20       500       0.30  8325
//   2       30        50       0.19  8345
//   3       50       200       0.25  8375
//   Total: 100 ft, 1000 ft radius (10×10×100 grid)
struct Layer {
  Real h;     // thickness (ft)
  Real k;     // permeability (md)
  Real phi;   // porosity
};

static constexpr int NLAYERS = 3;
static const Layer SPE1_LAYERS[NLAYERS] = {
  {20.0, 500.0, 0.30},
  {30.0,  50.0, 0.19},
  {50.0, 200.0, 0.25}
};

// Upscaled single-phase properties (kh-weighted).
static Real upscaled_permeability() {
  Real kh = 0.0, h_total = 0.0;
  for (auto& l : SPE1_LAYERS) {
    kh += l.k * l.h;
    h_total += l.h;
  }
  return kh / h_total;
}

static Real upscaled_porosity() {
  Real phih = 0.0, h_total = 0.0;
  for (auto& l : SPE1_LAYERS) {
    phih += l.phi * l.h;
    h_total += l.h;
  }
  return phih / h_total;
}

// ── SPE-1 Domain ─────────────────────────────────────────────────────────
// Areal: 10,000 × 10,000 ft (10 blocks × 1000 ft each direction)
// Wells: injector at (1,1) in layer 1, producer at (10,10) in layer 3.
// In non-dim [0,1]²: injector near (0.05, 0.05), producer near (0.95, 0.95)
static constexpr Real SPE1_L = 10000.0;   // reservoir length (ft)
static constexpr Real SPE1_H = 100.0;     // total thickness (ft)

static constexpr Real INJ_X = 0.05;
static constexpr Real INJ_Y = 0.05;
static constexpr Real PROD_X = 0.95;
static constexpr Real PROD_Y = 0.95;

struct FDMConfig {
  Index nx{50};
  Index ny{50};
  Real dt_nd{5e-5};
  Real t_max_nd{0.3};
  Real well_sigma{0.02};
};

class FDMSolver {
public:
  FDMSolver(const FDMConfig& cfg, const ReservoirPhysics& physics)
    : cfg_(cfg), physics_(physics) {}

  Tensor solve() {
    Real dx = 1.0 / static_cast<Real>(cfg_.nx - 1);
    Real inv_dx2 = 1.0 / (dx * dx);

    Index n = cfg_.nx * cfg_.ny;
    auto idx = [&](Index i, Index j) { return i * cfg_.ny + j; };

    // Precompute source at each FDM grid point
    std::vector<Real> src(n, 0.0);
    for (Index i = 0; i < cfg_.nx; ++i) {
      Real x = static_cast<Real>(i) * dx;
      for (Index j = 0; j < cfg_.ny; ++j) {
        Real y = static_cast<Real>(j) * dx;
        src[idx(i, j)] = physics_.well_source(x, y);
      }
    }

    std::vector<Real> p(n, 1.0);   // initial p̃ = 1
    std::vector<Real> lap(n);
    Index nt = static_cast<Index>(cfg_.t_max_nd / cfg_.dt_nd);

    for (Index step = 0; step < nt; ++step) {
      for (Index i = 0; i < cfg_.nx; ++i) {
        for (Index j = 0; j < cfg_.ny; ++j) {
          Index ij = idx(i, j);
          Real sum = -4.0 * p[ij];
          if (i > 0)              sum += p[idx(i-1, j)];
          else                    sum += p[idx(i+1, j)];
          if (i+1 < cfg_.nx)      sum += p[idx(i+1, j)];
          else                    sum += p[idx(i-1, j)];
          if (j > 0)              sum += p[idx(i, j-1)];
          else                    sum += p[idx(i, j+1)];
          if (j+1 < cfg_.ny)      sum += p[idx(i, j+1)];
          else                    sum += p[idx(i, j-1)];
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
  ReservoirPhysics physics_;
};

int main(int argc, char* argv[]) {
  Index n_epochs = 300;
  if (argc > 1) n_epochs = static_cast<Index>(std::atol(argv[1]));

  // ── SPE-1 Summary ──────────────────────────────────────────────────────
  Real k_eff = upscaled_permeability();
  Real phi_eff = upscaled_porosity();

  std::cout << "╔══════════════════════════════════════════════════════════╗\n"
            << "║  haql — SPE-1 Comparative Solution Benchmark          ║\n"
            << "║  Single-phase areal approximation (kh-weighted)        ║\n"
            << "╚══════════════════════════════════════════════════════════╝\n"
            << "\n"
            << "SPE-1 Layer Properties (Odeh 1981):\n"
            << "  Layer   h(ft)   k(md)    φ\n";
  for (int i = 0; i < NLAYERS; ++i) {
    std::cout << "  " << (i+1) << "       "
              << std::setw(5) << SPE1_LAYERS[i].h << "  "
              << std::setw(5) << SPE1_LAYERS[i].k << "  "
              << std::setw(5) << SPE1_LAYERS[i].phi << "\n";
  }
  std::cout << "  ───────────────────────────\n"
            << "  Upscaled: k_eff=" << k_eff << " md, φ_eff=" << phi_eff << "\n"
            << "  Domain: " << SPE1_L << "×" << SPE1_L
            << " ft, h=" << SPE1_H << " ft\n"
            << "  Injector: (" << INJ_X << ", " << INJ_Y << ") [layer 1]\n"
            << "  Producer: (" << PROD_X << ", " << PROD_Y << ") [layer 3]\n\n";

  // ── Reservoir Parameters ──────────────────────────────────────────────
  ReservoirParams params;
  params.porosity = phi_eff;
  params.permeability = k_eff;
  params.viscosity = 1.0;
  params.compressibility = 3.0e-6;   // typical oil compressibility
  params.initial_pressure = 4800.0;  // SPE-1 initial pressure (psi)
  params.well_rate = -200.0;         // STB/day — negative = injector
  params.well_x = INJ_X;
  params.well_y = INJ_Y;

  ReservoirPhysics physics(params);

  // Producer: positive rate = production (removes fluid)
  physics.add_well(200.0, PROD_X, PROD_Y);

  std::cout << "h α=" << physics.params().diffusivity() << " ft²/day\n"
            << "Q_nd(inj)=" << physics.nd_well_strength() << "\n"
            << "Total wells: " << physics.num_wells()
            << " (1 injector + 1 producer)\n\n";

  // ── FDM Reference ──────────────────────────────────────────────────────
  std::cout << "Running FDM (forward Euler)... " << std::flush;
  FDMConfig fdm_cfg;
  FDMSolver fdm(fdm_cfg, physics);
  Tensor fdm_result = fdm.solve();
  std::cout << "done.\n"
            << "  Grid: " << fdm_cfg.nx << "×" << fdm_cfg.ny
            << " (" << fdm_cfg.nx * fdm_cfg.ny << " cells)\n"
            << "  dt_nd=" << fdm_cfg.dt_nd << ", steps="
            << static_cast<Index>(fdm_cfg.t_max_nd / fdm_cfg.dt_nd) << "\n\n";

  Real p_min = 1e10, p_max = -1e10;
  for (Index i = 0; i < fdm_result.shape(0); ++i) {
    Real val = fdm_result.at(i, 2);
    if (val < p_min) p_min = val;
    if (val > p_max) p_max = val;
  }
  std::cout << "  FDM pressure range: " << (p_min * 4800) << " - "
            << (p_max * 4800) << " psi\n\n";

  // ── PINN ──────────────────────────────────────────────────────────────
  std::cout << "Creating PINN (NY branched)... " << std::flush;
  PINNSolver solver({3, 64, 64, 64}, {64, 64, 1}, physics, 0.001);
  std::cout << "done.\n";
  std::cout << "Training " << n_epochs << " epochs...\n";

  solver.train(200, 50, 30, n_epochs, 1.0, 2.0, 5.0, 1.0,
               std::max(Index(1), n_epochs / 10));

  // ── Compare ────────────────────────────────────────────────────────────
  std::cout << "\nEvaluating on " << fdm_cfg.nx << "×" << fdm_cfg.ny
            << " grid at t_nd=0.3...\n";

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
      Real p_nn = solver.predict(x, y, 0.3);
      Real diff = p_nn - p_fdm;
      rmse += diff * diff;
      mae += std::abs(diff);
      if (std::abs(diff) > max_err) max_err = std::abs(diff);
      ++n_valid;
    }
  }

  rmse = std::sqrt(rmse / static_cast<Real>(n_valid));
  mae /= static_cast<Real>(n_valid);

  std::cout << "\n══════════════════════════════════════════════════\n"
            << "  SPE-1 RESULTS (single-phase approximation)\n"
            << "══════════════════════════════════════════════════\n"
            << "  RMSE (non-dim):       " << std::setprecision(6) << rmse << "\n"
            << "  RMSE (psi):           " << std::setprecision(1)
            << (rmse * params.initial_pressure) << "\n"
            << "  MAE  (psi):           " << (mae * params.initial_pressure) << "\n"
            << "  Max error (psi):      " << (max_err * params.initial_pressure) << "\n"
            << "  PINN params:          " << solver.model().parameters().size() << "\n"
            << "  FDM grid:             " << fdm_cfg.nx << "×" << fdm_cfg.ny << "\n"
            << "  Epochs:               " << n_epochs << "\n"
            << "══════════════════════════════════════════════════\n";

  // ── Well drawdown (analogous to BHP in single-phase) ──────────────────
  Real p_inj = solver.predict(INJ_X, INJ_Y, 0.3);
  Real p_prod = solver.predict(PROD_X, PROD_Y, 0.3);

  // FDM well drawdown
  Index ix_inj = static_cast<Index>(std::round(INJ_X / dx));
  Index iy_inj = static_cast<Index>(std::round(INJ_Y / dx));
  Index ix_prod = static_cast<Index>(std::round(PROD_X / dx));
  Index iy_prod = static_cast<Index>(std::round(PROD_Y / dx));

  Real p_inj_fdm = fdm_grid[ix_inj * fdm_cfg.ny + iy_inj];
  Real p_prod_fdm = fdm_grid[ix_prod * fdm_cfg.ny + iy_prod];

  std::cout << "\nWell Results (non-dim pressure at t_nd=0.3):\n"
            << "  Well              FDM      PINN     Diff(psi)\n"
            << "  Injector (0.05,0.05)  "
            << std::setprecision(4) << p_inj_fdm << "  " << p_inj
            << "  " << std::setprecision(1)
            << ((p_inj - p_inj_fdm) * params.initial_pressure) << "\n"
            << "  Producer (0.95,0.95)  "
            << std::setprecision(4) << p_prod_fdm << "  " << p_prod
            << "  " << std::setprecision(1)
            << ((p_prod - p_prod_fdm) * params.initial_pressure) << "\n";

  // ── Pressure profile along injector-producer diagonal ─────────────────
  std::cout << "\nPressure profile: injector (0.05,0.05) → producer (0.95,0.95)"
            << "\n    step        x         y   FDM(psi)   NN(psi)   Diff(psi)  Err(%)\n";
  for (Index s = 0; s <= 10; ++s) {
    Real frac = static_cast<Real>(s) / 10.0;
    Real x = INJ_X + frac * (PROD_X - INJ_X);
    Real y = INJ_Y + frac * (PROD_Y - INJ_Y);
    Index ix = static_cast<Index>(std::round(x / dx));
    Index iy = static_cast<Index>(std::round(y / dx));
    Real p_fdm_nd = fdm_grid[ix * fdm_cfg.ny + iy];
    Real p_nn_nd = solver.predict(x, y, 0.3);
    Real p_fdm_psi = p_fdm_nd * params.initial_pressure;
    Real p_nn_psi = p_nn_nd * params.initial_pressure;
    Real diff_psi = p_nn_psi - p_fdm_psi;
    Real pct = 100.0 * diff_psi / p_fdm_psi;
    std::cout << "  " << std::setw(4) << s
              << "  " << std::fixed << std::setprecision(2)
              << std::setw(9) << x << std::setw(9) << y
              << "  " << std::setprecision(0) << p_fdm_psi
              << "  " << p_nn_psi
              << "  " << std::setprecision(1) << diff_psi
              << "    " << pct << "\n";
  }

  std::cout << "\nNOTE: Full SPE-1 requires two-phase black-oil physics.\n"
            << "This benchmark uses a single-phase areal approximation\n"
            << "with kh-weighted upscaled properties. Upgrade planned.\n";

  return 0;
}
