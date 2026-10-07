#include "haql/haql.h"
#include "haql/pinn/twophase.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <fstream>
#include <vector>

using namespace haql;

/// Explicit two-phase (oil-gas) FDM solver using IMPES-like update.
/// Works in the same non-dimensional (x̃,ỹ) and real-time (days) as the PINN.
class TwoPhaseFDMSolver {
public:
  TwoPhaseFDMSolver(Index nx, Index ny, Real dt, Real t_max,
                    const TwoPhaseReservoir& res)
    : nx_(nx), ny_(ny), dt_(dt), t_max_(t_max), res_(res)
  {
    dx_ = 1.0 / static_cast<Real>(nx_ - 1);
    inv_dx2_ = 1.0 / (dx_ * dx_);
    n_cells_ = nx_ * ny_;

    p_.resize({n_cells_, 1});
    Sg_.resize({n_cells_, 1});
    A_o_.resize({n_cells_, 1});
    A_g_.resize({n_cells_, 1});

    // Initial condition
    for (Index i = 0; i < nx_; ++i) {
      for (Index j = 0; j < ny_; ++j) {
        Index id = idx(i, j);
        p_.at(id, 0) = 1.0;
        Sg_.at(id, 0) = 0.0;
        A_o_.at(id, 0) = res_.phi() * (1.0 - 0.0) / res_.Bo(1.0);
        A_g_.at(id, 0) = res_.phi() * (0.0 + res_.Rs(1.0) * 1.0 / res_.Bo(1.0));
      }
    }

    // Precompute well source distribution
    well_oil_.resize(n_cells_, 0.0);
    well_gas_.resize(n_cells_, 0.0);
    Real inv_V = res_.inv_volume();
    for (Index i = 0; i < nx_; ++i) {
      Real x = static_cast<Real>(i) * dx_;
      for (Index j = 0; j < ny_; ++j) {
        Real y = static_cast<Real>(j) * dx_;
        Index id = idx(i, j);
        // Oil producer (surface → reservoir → well source)
        Real g_prod = res_.producer_well().control == WellControl::RATE
          ? std::exp(-((x - 0.95)*(x - 0.95) + (y - 0.95)*(y - 0.95))
                     / (2.0 * res_.sigma() * res_.sigma()))
            / (2.0 * HAQL_PI * res_.sigma() * res_.sigma())
          : 0.0;
        well_oil_[id] = g_prod * inv_V;
        // Gas injector
        Real g_inj = std::exp(-((x - 0.05)*(x - 0.05) + (y - 0.05)*(y - 0.05))
                              / (2.0 * res_.sigma() * res_.sigma()))
          / (2.0 * HAQL_PI * res_.sigma() * res_.sigma());
        well_gas_[id] = g_inj * inv_V;
      }
    }
  }

  void set_ts_wells(Index i_inj, Index j_inj, Index i_prod, Index j_prod) {
    ts_i_inj_ = i_inj; ts_j_inj_ = j_inj;
    ts_i_prod_ = i_prod; ts_j_prod_ = j_prod;
  }

  void solve() {
    Index nt = static_cast<Index>(t_max_ / dt_);

    for (Index step = 0; step < nt; ++step) {
      // Compute flux divergence for oil and gas at current state
      for (Index i = 0; i < nx_; ++i) {
        for (Index j = 0; j < ny_; ++j) {
          Index id = idx(i, j);
          Real div_o = compute_div_T_grad_p(i, j, false);
          Real div_g = compute_div_T_grad_p(i, j, true);

          // Well source (updated with current pressure)
          Real p_here = p_.at(id, 0);
          Real src_o = 0.0;
          Real src_g = 0.0;

          // Producer (oil removal): q_o_RB = rate * Bo(p) → ft³/day via 5.615
          // (1 RB = 5.615 ft³; well_oil_ is 1/ft³ so src is 1/day like PINN)
          if (res_.producer_well().control == WellControl::RATE) {
            Real q_o_RB = res_.producer_well().rate * res_.Bo(p_here);
            src_o = well_oil_[id] * q_o_RB * 5.615;
          }

          // Injector (gas addition): q_g_RB = rate * 1000 * Bg(p) → ft³/day
          if (res_.injector_well().rate > 0.0) {
            Real q_g_RB = res_.injector_well().rate * 1000.0 * res_.Bg(p_here);
            src_g = -well_gas_[id] * q_g_RB * 5.615;  // negative = addition
          }

          // Update accumulation
          // ∂A_o/∂t = div(T_o∇p) - src_o (PINN sign convention)
          // ∂A_g/∂t = div(T_g∇p) - src_g
          A_o_.at(id, 0) += dt_ * (div_o - src_o);
          A_g_.at(id, 0) += dt_ * (div_g - src_g);
        }
      }

      // Solve for (p, Sg) from updated (A_o, A_g)
      for (Index i = 0; i < nx_; ++i) {
        for (Index j = 0; j < ny_; ++j) {
          Index id = idx(i, j);
          auto [p_new, Sg_new] = solve_phase_state(
            A_o_.at(id, 0), A_g_.at(id, 0));
          p_.at(id, 0) = p_new;
          Sg_.at(id, 0) = Sg_new;
        }
      }

      // Time-series diagnostics: well-block values after this step.
      ts_log.push_back({
        (step + 1) * dt_,
        p_.at(ts_i_inj_ * ny_ + ts_j_inj_, 0),
        p_.at(ts_i_prod_ * ny_ + ts_j_prod_, 0),
        Sg_.at(ts_i_prod_ * ny_ + ts_j_prod_, 0)
      });
    }
  }

  const Tensor& pressure() const { return p_; }
  const Tensor& saturation() const { return Sg_; }

  Real dx() const { return dx_; }

private:
  Index idx(Index i, Index j) const { return i * ny_ + j; }

  /// Solve for (p_nd, Sg) from (A_o, A_g) using 1-D Newton on p.
  std::pair<Real, Real> solve_phase_state(Real A_o, Real A_g) const {
    Real phi = res_.phi();
    Real p = p_.at(0, 0);  // initial guess: previous cell value
    // Safeguard: start from the initial pressure and bound it
    p = 1.0;

    for (Index iter = 0; iter < 20; ++iter) {
      Real Bo = res_.Bo(p);
      Real Bg = res_.Bg(p);
      Real Rs = res_.Rs(p);

      // f(p) = φ/Bg - A_o·Bo/Bg + Rs·A_o - A_g
      Real f = phi / Bg - A_o * Bo / Bg + Rs * A_o - A_g;

      if (std::abs(f) < 1e-12) break;

      // Numerical derivative
      Real dp = 1e-4;
      Real p2 = p + dp;
      Real Bo2 = res_.Bo(p2);
      Real Bg2 = res_.Bg(p2);
      Real Rs2 = res_.Rs(p2);
      Real f2 = phi / Bg2 - A_o * Bo2 / Bg2 + Rs2 * A_o - A_g;
      Real dfdp = (f2 - f) / dp;

      if (std::abs(dfdp) < 1e-20) break;
      Real dp_new = -f / dfdp;
      // Limit step
      if (dp_new > 0.1) dp_new = 0.1;
      if (dp_new < -0.1) dp_new = -0.1;
      p += dp_new;

      // Pressure bounds
      if (p > 1.5) p = 1.5;
      if (p < 0.003) p = 0.003;  // ~14.7 psi
    }

    // Compute Sg from A_o
    Real Sg = 1.0 - A_o * res_.Bo(p) / phi;
    if (Sg < 0.0) Sg = 0.0;
    if (Sg > 0.8) Sg = 0.8;

    return {p, Sg};
  }

  /// Flux divergence at cell (i,j), upstream mobility + harmonic k.
  /// Matches the PINN residual: T_face = flux_scale * k_harm * mob_upwind.
  Real compute_div_T_grad_p(Index i, Index j, bool gas) const {
    auto get_k = [&](Index ii, Index jj) -> Real {
      return res_.nd_permeability(
        static_cast<Real>(ii) * dx_,
        static_cast<Real>(jj) * dx_);
    };
    auto get_mob = [&](Index ii, Index jj) -> Real {
      Real p_val = p_.at(idx(ii, jj), 0);
      Real Sg_val = Sg_.at(idx(ii, jj), 0);
      if (!gas) {
        return res_.kro(Sg_val) / (res_.muo(p_val) * res_.Bo(p_val));
      } else {
        return res_.krg(Sg_val) / (res_.mug(p_val) * res_.Bg(p_val))
             + res_.Rs(p_val) * res_.kro(Sg_val)
               / (res_.muo(p_val) * res_.Bo(p_val));
      }
    };
    auto k_harm = [](Real a, Real b) -> Real {
      Real d = a + b;
      return (d < 1e-30) ? 0.0 : 2.0 * a * b / d;
    };

    Real k_here = get_k(i, j);
    Real k_xp = (i + 1 < nx_) ? get_k(i + 1, j) : k_here;
    Real k_xm = (i > 0) ? get_k(i - 1, j) : k_here;
    Real k_yp = (j + 1 < ny_) ? get_k(i, j + 1) : k_here;
    Real k_ym = (j > 0) ? get_k(i, j - 1) : k_here;

    Real m_here = get_mob(i, j);
    Real m_xp = (i + 1 < nx_) ? get_mob(i + 1, j) : m_here;
    Real m_xm = (i > 0) ? get_mob(i - 1, j) : m_here;
    Real m_yp = (j + 1 < ny_) ? get_mob(i, j + 1) : m_here;
    Real m_ym = (j > 0) ? get_mob(i, j - 1) : m_here;

    Real p_here = p_.at(idx(i, j), 0);
    Real p_xp = (i + 1 < nx_) ? p_.at(idx(i + 1, j), 0) : p_here;
    Real p_xm = (i > 0) ? p_.at(idx(i - 1, j), 0) : p_here;
    Real p_yp = (j + 1 < ny_) ? p_.at(idx(i, j + 1), 0) : p_here;
    Real p_ym = (j > 0) ? p_.at(idx(i, j - 1), 0) : p_here;

    // Upstream: flow xp→here if p_xp > p_here.
    Real T_x_plus  = res_.flux_scale() * k_harm(k_here, k_xp) * (p_xp >= p_here ? m_xp : m_here);
    Real T_x_minus = res_.flux_scale() * k_harm(k_here, k_xm) * (p_here >= p_xm ? m_here : m_xm);
    Real T_y_plus  = res_.flux_scale() * k_harm(k_here, k_yp) * (p_yp >= p_here ? m_yp : m_here);
    Real T_y_minus = res_.flux_scale() * k_harm(k_here, k_ym) * (p_here >= p_ym ? m_here : m_ym);

    Real flux_x_plus  = T_x_plus  * (p_xp  - p_here);
    Real flux_x_minus = T_x_minus * (p_here - p_xm);
    Real flux_y_plus  = T_y_plus  * (p_yp  - p_here);
    Real flux_y_minus = T_y_minus * (p_here - p_ym);

    return (flux_x_plus - flux_x_minus + flux_y_plus - flux_y_minus) * inv_dx2_;
  }

  Index nx_, ny_, n_cells_;
  Real dt_, t_max_, dx_, inv_dx2_;
  const TwoPhaseReservoir& res_;

  Index ts_i_inj_ = 0, ts_j_inj_ = 0, ts_i_prod_ = 0, ts_j_prod_ = 0;
public:
  // rows of {t_days, p_inj_nd, p_prod_nd, sg_prod}
  std::vector<std::array<Real, 4>> ts_log;
private:

  Tensor p_, Sg_, A_o_, A_g_;
  std::vector<Real> well_oil_, well_gas_;
};

int main(int argc, char* argv[]) {
  // CLI: --inj <Mscf/day> --prod <STB/day> --grid <n> --quiet
  //      --pvt spe1|punq --p-init <psi> --perm <md> --poro <frac>
  //      --thick <ft> --x-inj <v> --y-inj <v> --x-prod <v> --y-prod <v>
  //      --dump <csv-path>   write x,y,p_psi,Sg grid (also in quiet mode)
  Real inj = 10000.0, prod = 20000.0;
  Index nx = 51, ny = 51;
  bool quiet = false;
  const char* dump_path = nullptr;
  const char* ts_path = nullptr;
  Real t_max_ov = 0.0;
  int pvt_sel = 0;
  Real p_i_ov = 0.0, k_ov = 0.0, phi_ov = 0.0, h_ov = 0.0;
  Real x_inj = 0.05, y_inj = 0.05, x_prod = 0.95, y_prod = 0.95;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--inj" && i + 1 < argc) inj = std::atof(argv[++i]);
    else if (a == "--prod" && i + 1 < argc) prod = std::atof(argv[++i]);
    else if (a == "--grid" && i + 1 < argc) nx = ny = static_cast<Index>(std::atoi(argv[++i]));
    else if (a == "--pvt" && i + 1 < argc) pvt_sel = (std::string(argv[++i]) == "punq") ? 1 : 0;
    else if (a == "--p-init" && i + 1 < argc) p_i_ov = std::atof(argv[++i]);
    else if (a == "--perm" && i + 1 < argc) k_ov = std::atof(argv[++i]);
    else if (a == "--poro" && i + 1 < argc) phi_ov = std::atof(argv[++i]);
    else if (a == "--thick" && i + 1 < argc) h_ov = std::atof(argv[++i]);
    else if (a == "--x-inj" && i + 1 < argc) x_inj = std::atof(argv[++i]);
    else if (a == "--y-inj" && i + 1 < argc) y_inj = std::atof(argv[++i]);
    else if (a == "--x-prod" && i + 1 < argc) x_prod = std::atof(argv[++i]);
    else if (a == "--y-prod" && i + 1 < argc) y_prod = std::atof(argv[++i]);
    else if (a == "--dump" && i + 1 < argc) dump_path = argv[++i];
    else if (a == "--ts" && i + 1 < argc) ts_path = argv[++i];
    else if (a == "--t-max" && i + 1 < argc) t_max_ov = std::atof(argv[++i]);
    else if (a == "--quiet") quiet = true;
  }

  if (!quiet) {
    std::cout << "╔══════════════════════════════════════════════╗\n"
              << "║  Haql — Two-Phase FDM Reference Solver       ║\n"
              << "╚══════════════════════════════════════════════╝\n";
  }

  // ── Reservoir parameters (PUNQ-S3 overridable) ────────────────────
  PVTTable pvt(pvt_sel == 1 ? punq_pvt_data() : spe1_pvt_data());
  RelPerm rp = spe1_relperm();

  Real phi = phi_ov > 0 ? phi_ov : 0.2;
  Real k_abs = k_ov > 0 ? k_ov : 215.0;    // md
  Real p_i = p_i_ov > 0 ? p_i_ov : 4800.0; // psia
  Real h = h_ov > 0 ? h_ov : 1000.0;       // ft

  TwoPhaseReservoir res(pvt, rp, phi, k_abs, p_i, h, 0.05);
  res.set_producer_rate(prod, x_prod, y_prod);
  res.set_injector(inj, x_inj, y_inj);

  // Diagnostic output
  res.update_well_state(1.0, 0.0, 1.0);
  if (!quiet) {
    std::cout << "  Producer rate: " << res.producer_well().rate
              << " STB/day\n  Gas injector: " << res.injector_well().rate
              << " Mscf/day\n\n";
  }

  // ── Solver ──────────────────────────────────────────────────────────
  Real dt = 2.0;     // days
  Real t_max = 100.0; // days
  if (t_max_ov > 0.0) t_max = t_max_ov;
  if (t_max < dt) dt = t_max / 10.0;

  if (!quiet) {
    std::cout << "Grid: " << nx << "×" << ny << "\n"
              << "dt = " << dt << " days, steps = "
              << static_cast<Index>(t_max / dt) << "\n";
  }

  TwoPhaseFDMSolver fdm(nx, ny, dt, t_max, res);
  // Well indices for the time-series log (recorded every step).
  {
    Real dxr = 1.0 / static_cast<Real>(nx - 1);
    Index ii = static_cast<Index>(std::round(x_inj / dxr));
    Index ij = static_cast<Index>(std::round(y_inj / dxr));
    Index pi_ = static_cast<Index>(std::round(x_prod / dxr));
    Index pj_ = static_cast<Index>(std::round(y_prod / dxr));
    ii = std::max(Index(0), std::min(ii, nx - 1));
    ij = std::max(Index(0), std::min(ij, ny - 1));
    pi_ = std::max(Index(0), std::min(pi_, nx - 1));
    pj_ = std::max(Index(0), std::min(pj_, ny - 1));
    fdm.set_ts_wells(ii, ij, pi_, pj_);
  }
  if (!quiet) {
    std::cout << "Solving... " << std::flush;
    fdm.solve();
    std::cout << "done.\n\n";
  } else {
    fdm.solve();
  }

  // ── Results ─────────────────────────────────────────────────────────
  Real dx_fdm = fdm.dx();
  const auto& p_fdm = fdm.pressure();
  const auto& Sg_fdm = fdm.saturation();

  // Well block values
  Index i_prod = static_cast<Index>(std::round(x_prod / dx_fdm));
  Index j_prod = static_cast<Index>(std::round(y_prod / dx_fdm));
  Index i_inj  = static_cast<Index>(std::round(x_inj / dx_fdm));
  Index j_inj  = static_cast<Index>(std::round(y_inj / dx_fdm));
  if (i_prod >= nx) i_prod = nx - 1;
  if (j_prod >= ny) j_prod = ny - 1;
  if (i_inj >= nx) i_inj = 0;
  if (j_inj >= ny) j_inj = 0;

  Real p_prod = p_fdm.at(i_prod * ny + j_prod, 0) * p_i;
  Real Sg_prod = Sg_fdm.at(i_prod * ny + j_prod, 0);
  Real p_inj = p_fdm.at(i_inj * ny + j_inj, 0) * p_i;
  Real Sg_inj = Sg_fdm.at(i_inj * ny + j_inj, 0);

  Real p_min_fdm = 1e10, p_max_fdm = -1e10;
  Real Sg_min = 1e10, Sg_max = -1e10;
  for (Index i = 0; i < p_fdm.shape(0); ++i) {
    Real pv = p_fdm.at(i, 0) * p_i;
    Real sv = Sg_fdm.at(i, 0);
    if (pv < p_min_fdm) p_min_fdm = pv;
    if (pv > p_max_fdm) p_max_fdm = pv;
    if (sv < Sg_min) Sg_min = sv;
    if (sv > Sg_max) Sg_max = sv;
  }

  // ── Grid dump (explicit path; also honoured in quiet mode) ──────────
  if (dump_path) {
    std::ofstream csv(dump_path);
    csv << "x,y,p_psi,Sg\n";
    for (Index i = 0; i < nx; ++i) {
      Real x = static_cast<Real>(i) * dx_fdm;
      for (Index j = 0; j < ny; ++j) {
        Real y = static_cast<Real>(j) * dx_fdm;
        Real pv = p_fdm.at(i * ny + j, 0) * p_i;
        Real sv = Sg_fdm.at(i * ny + j, 0);
        csv << x << "," << y << "," << pv << "," << sv << "\n";
      }
    }
  }

  // ── Time-series dump: t, well pressures (psi), producer Sg ─────────
  if (ts_path) {
    std::ofstream ts(ts_path);
    ts << "# meta: bo_init=" << res.Bo(1.0)
       << " dt=" << dt << " t_max=" << t_max << "\n";
    ts << "t_days,p_inj_psi,p_prod_psi,sg_prod\n";
    for (const auto& r : fdm.ts_log) {
      ts << r[0] << "," << r[1] * p_i << "," << r[2] * p_i
         << "," << r[3] << "\n";
    }
  }

  if (quiet) {
    std::cout << "FDM inj=" << p_inj << " prod=" << p_prod
              << " sg=" << Sg_prod << " pmin=" << p_min_fdm
              << " pmax=" << p_max_fdm << "\n";
    return 0;
  }

  std::cout << "FDM Results at t=" << t_max << " days:\n"
            << "  Pressure range: " << p_min_fdm << " - " << p_max_fdm << " psi\n"
            << "  Saturation range: " << Sg_min << " - " << Sg_max << "\n"
            << "  Producer: p=" << p_prod << " psi, Sg=" << Sg_prod << "\n"
            << "  Injector: p=" << p_inj << " psi, Sg=" << Sg_inj << "\n\n";

  // Diagonal profile
  std::cout << "Diagonal profile at t=" << t_max << " days:\n"
            << "  step    x      y    p(psi)    S_g\n";
  for (Index k = 0; k < nx; k += 5) {
    Real x = static_cast<Real>(k) * dx_fdm;
    Real y = x;
    Index ik = std::min(k, nx - 1);
    Index jk = std::min(k, ny - 1);
    Real pv = p_fdm.at(ik * ny + jk, 0) * p_i;
    Real sv = Sg_fdm.at(ik * ny + jk, 0);
    std::cout << "  " << std::setw(4) << k << "  "
              << std::fixed << std::setprecision(2) << x << "  "
              << std::setprecision(2) << y << "  "
              << std::setprecision(0) << pv << "  "
              << std::setprecision(6) << sv << "\n";
  }

  // ── Legacy fixed-name CSV (verbose mode only, when no --dump) ───────
  if (!dump_path) {
  std::ofstream csv("fdm_2p_results.csv");
  csv << "x,y,p_psi,Sg\n";
  for (Index i = 0; i < nx; ++i) {
    Real x = static_cast<Real>(i) * dx_fdm;
    for (Index j = 0; j < ny; ++j) {
      Real y = static_cast<Real>(j) * dx_fdm;
      Real pv = p_fdm.at(i * ny + j, 0) * p_i;
      Real sv = Sg_fdm.at(i * ny + j, 0);
      csv << x << "," << y << "," << pv << "," << sv << "\n";
    }
  }
  std::cout << "\nWrote fdm_2p_results.csv\n";
  }

  return 0;
}
