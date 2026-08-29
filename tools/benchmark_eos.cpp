/// ── haql-eos Benchmark ──────────────────────────────────────────────
/// P-R EOS phase envelope + Z-factor for a synthetic gas mixture.
/// Usage: benchmark_eos [n_pts]

#include "haql/haql.h"
#include <iostream>
#include <iomanip>
#include <cmath>

using namespace haql;

int main(int argc, char* argv[]) {
  Index n_pts = 10;
  if (argc > 1) n_pts = static_cast<Index>(std::stoi(argv[1]));

  // ── Build a rich gas mixture ──────────────────────────────────────────
  // 30% C1, 20% C3, 25% nC4, 15% nC5, 10% C6 — clear phase envelope
  std::vector<Component> comps = {
    Components::C1(), Components::C3(), Components::nC4(),
    Components::nC5(), Components::C6()
  };
  std::vector<Real> z = {0.30, 0.20, 0.25, 0.15, 0.10};

  for (auto& c : comps) c.bip = Components::default_bip(5);

  PR78 eos(comps, z);
  Real T_ref = 559.67; // 100°F in °R

  // ── 1. Z-factor at reference pressure ─────────────────────────────────
  std::cout << "╔══════════════════════════════════════════════╗\n";
  std::cout << "║  haql-eos  —  Peng-Robinson 78  Benchmark   ║\n";
  std::cout << "╚══════════════════════════════════════════════╝\n\n";

  std::cout << "Mixture:  C1 " << z[0]*100 << "%  C3 " << z[1]*100 << "%"
            << "  nC4 " << z[2]*100 << "%  nC5 " << z[3]*100 << "%"
            << "  C6 " << z[4]*100 << "%\n\n";

  // ── 2. Z-factor table ────────────────────────────────────────────────
  std::cout << "Z-factor at " << std::setprecision(0) << std::fixed
            << (T_ref - 459.67) << " °F:\n";
  std::cout << "  Pressure(psia)   Z_gas      Z_liq\n";
  std::cout << "  ───────────────────────────────────\n";

  std::vector<Real> pressures = {200, 500, 1000, 1500, 2000, 2500, 3000, 4000, 5000};
  for (Real P : pressures) {
    Real Zv = eos.Z_factor(P, T_ref, Phase::Vapor);
    Real Zl = eos.Z_factor(P, T_ref, Phase::Liquid);
    std::cout << "  " << std::setw(8) << std::setprecision(1)
              << P << "    "
              << std::setprecision(5) << Zv << "   "
              << std::setprecision(5) << Zl << "\n";
  }

  // ── 3. Phase envelope ────────────────────────────────────────────────
  std::cout << "\nPhase envelope (range spans mix critical region):\n";
  std::cout << "  Temp(°F)  Pbub(psia)  Pdew(psia)\n";
  std::cout << "  ───────────────────────────────────\n";

  Real T_min = 419.67; // -40°F
  Real T_max = 759.67; // 300°F

  for (Index i = 0; i < n_pts; ++i) {
    Real T = T_min + (T_max - T_min) * static_cast<Real>(i) / static_cast<Real>(n_pts - 1);
    Real Tf = T - 459.67;
    try {
      Real Pb = eos.bubble_point(T);
      Real Pd = eos.dew_point(T);
      std::cout << "  " << std::setw(6) << std::setprecision(1) << Tf
                << "   " << std::setw(8) << std::setprecision(1) << Pb
                << "   " << std::setw(8) << std::setprecision(1) << Pd << "\n";
    } catch (const std::exception& e) {
      std::cout << "  " << std::setw(6) << std::setprecision(1) << Tf
                << "   error: " << e.what() << "\n";
    }
  }

// ── 4. Two-phase flash at conditions within envelope ─────────────────
  Real P_flash = 800.0;
  Real T_flash = 559.67; // 100°F
  if (P_flash >= 100.0) {
  std::cout << "\nTwo-phase flash at " << P_flash << " psia, "
            << (T_flash - 459.67) << " °F:\n";

  auto flash = eos.flash(P_flash, T_flash);
  std::cout << "  Vapor fraction β = " << std::setprecision(5) << flash.beta << "\n";
  std::cout << "  Z_L = " << flash.Z_L << "  Z_V = " << flash.Z_V << "\n";
  std::cout << "  Converged = " << (flash.converged ? "yes" : "no")
            << " (" << flash.iterations << " iters)\n";

  // ── 5. Density comparison ────────────────────────────────────────────
  std::cout << "\nDensity at " << P_flash << " psia, "
            << (T_flash - 459.67) << " °F:\n";
  auto state_v = eos.compute(flash.y, P_flash, T_flash, Phase::Vapor);
  auto state_l = eos.compute(flash.x, P_flash, T_flash, Phase::Liquid);
  std::cout << "  Gas density:  " << std::setprecision(4)
            << state_v.rho << " lbmol/ft³\n";
  std::cout << "  Liquid density: " << std::setprecision(4)
            << state_l.rho << " lbmol/ft³\n";

  // ── Fugacity check (x_i·φ_i^L should equal y_i·φ_i^V at equilibrium) ────
  std::cout << "\nFugacity check (ln f_i^L vs ln f_i^V at equilibrium):\n";
  std::cout << "  Component   ln f_L   ln f_V   diff\n";
  std::cout << "  ──────────────────────────────────────\n";
  bool equilibrated = true;
  for (Index i = 0; i < eos.ncomp(); ++i) {
    Real lnfL = std::log(flash.x[i]) + eos.ln_fugacity(i, flash.x, P_flash, T_flash, Phase::Liquid);
    Real lnfV = std::log(flash.y[i]) + eos.ln_fugacity(i, flash.y, P_flash, T_flash, Phase::Vapor);
    Real diff = lnfL - lnfV;
    if (std::abs(diff) > 1e-3) equilibrated = false;
    std::cout << "  " << std::setw(8) << eos.component(i).name
              << "  " << std::setprecision(5) << lnfL
              << "  " << std::setprecision(5) << lnfV
              << "  " << std::setprecision(3) << diff << "\n";
  }
  std::cout << "  Equilibrium " << (equilibrated ? "reached" : "not fully reached")
            << " (β=" << std::setprecision(4) << flash.beta
            << ", " << flash.iterations << " iters)\n";
  } else {
    std::cout << "\n(Flash skipped — no valid envelope region at these conditions)\n";
  }

  return 0;
}