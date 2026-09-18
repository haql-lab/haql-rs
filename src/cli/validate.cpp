#include "haql/cli/validate.h"
#include "haql/cli/terminal.h"
#include "haql/io/csv.h"
#include "haql/io/history_data.h"
#include "haql/pinn/pinn2p.h"
#include "haql/pinn/twophase.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace haql {

static constexpr Real TARGET_P_INJ   = 4801.0;
static constexpr Real TARGET_P_PROD  = 3840.0;
static constexpr Real TARGET_SG_PROD = 0.086;
static constexpr Real TARGET_SG_INJ  = 0.0;

int cmd_validate(const ParsedArgs& args) {
  Terminal term(args.quiet);
  term.reset_timer();
  term.banner();

  Real tol_p  = args.tolerance;
  Real tol_sg = args.tolerance * 0.0002;

  term.phase_start("Setting up reservoir for validation");
  PVTTable pvt(spe1_pvt_data());
  RelPerm relperm = spe1_relperm();
  Real p_i = 4800.0;

  TwoPhaseReservoir res(pvt, relperm, 0.242, 215.0, p_i, 1000.0, 0.05);
  res.set_producer_rate(20000.0, 0.95, 0.95);
  res.set_injector(10000.0, 0.05, 0.05);

  TwoPhasePINNSolver solver(
    {3, 64, 64, 64}, {64, 64, 1}, {64, 64, 1}, res, args.lr);
  solver.set_well_pde_collocation(50);
  solver.set_t_max(100.0);
  solver.set_adaptive_collocation(0.90, 0.008);
  solver.set_sigma_curriculum(0.15, 0.06);
  solver.set_well_weight(50.0, 0.12);
  solver.set_idw_enabled(true);
  // Honest A/B: the IDW anchors come from the reservoir's own well model
  // each epoch (physics-derived well prior), NOT from the FDM constants
  // below — those remain the independent benchmark measured here.
  solver.set_physics_well_prior(true);
  solver.set_well_targets(TARGET_P_INJ, TARGET_P_PROD, TARGET_SG_INJ, TARGET_SG_PROD);
  bool with_data = !args.with_data.empty();
  if (with_data) {
    try {
      auto obs = parse_history_data(args.with_data, 100.0);
      solver.set_history_data(std::move(obs));
      solver.set_lambda_data(1.0);
      if (!args.quiet) {
        std::cout << "[validate] with-data: loaded " << solver.history_data().size()
                  << " observations from " << args.with_data << "\n";
      }
    } catch (const std::exception& e) {
      std::cerr << "[validate] --with-data: " << e.what() << "\n";
      return 1;
    }
  }
  term.phase_done();

  Index n_epochs = static_cast<Index>(std::max(50, args.epochs));

  term.phase_start("Training PINN for validation");
  solver.set_epoch_callback(
    [&](int ep, Real, Real, Real, Real, Real, Real tot) {
      term.progress(ep + 1, static_cast<int>(n_epochs),
                    static_cast<double>(tot), 0.0, 0.0, 0.0, 0.0);
    });

  std::cout << "\n";
  solver.train(500, 100, 50, n_epochs,
               1.0, 1.0, 2.0, 5.0, 5.0, 0.5, 0);
  term.phase_done();

  term.phase_start("Comparing against FDM reference");
  auto [p_inj_nd, sg_inj] = solver.predict(0.05, 0.05, 100.0);
  auto [p_ctr_nd, sg_ctr] = solver.predict(0.50, 0.50, 100.0);
  auto [p_prod_nd, sg_prod] = solver.predict(0.95, 0.95, 100.0);

  Real p_inj_psi  = p_inj_nd * p_i;
  Real p_prod_psi = p_prod_nd * p_i;
  Real p_ctr_psi  = p_ctr_nd * p_i;

  Real err_p_inj   = std::abs(p_inj_psi - TARGET_P_INJ);
  Real err_p_prod  = std::abs(p_prod_psi - TARGET_P_PROD);
  Real err_sg_prod = std::abs(sg_prod - TARGET_SG_PROD);
  Real err_sg_inj  = std::abs(sg_inj - TARGET_SG_INJ);

  bool pass_p_inj   = err_p_inj < tol_p;
  bool pass_p_prod  = err_p_prod < tol_p;
  bool pass_sg_prod = err_sg_prod < tol_sg;
  bool pass_sg_inj  = err_sg_inj < tol_sg;
  bool all_pass = pass_p_inj && pass_p_prod && pass_sg_prod && pass_sg_inj;
  term.phase_done();

  std::cout << "\n"
            << "  \033[1mValidation vs FDM Reference (t=100 days, physics-derived well prior)\033[0m\n"
            << "  " << std::string(66, '-') << "\n"
            << "  \033[1m  Metric              PINN         FDM Ref      Error       Status\033[0m\n"
            << "  " << std::string(66, '-') << "\n";

  auto print_row = [&](const char* name, double val, double target,
                       double err, bool pass) {
    std::cout << "  " << std::left << std::setw(18) << name
              << std::right << std::fixed
              << std::setprecision(1) << std::setw(10) << val
              << std::setprecision(1) << std::setw(10) << target
              << std::setprecision(1) << std::setw(10) << err
              << "  " << (pass ? "\033[32mPASS\033[0m" : "\033[31mFAIL\033[0m")
              << "\n";
  };

  print_row("Injector p (psi)", p_inj_psi, TARGET_P_INJ, err_p_inj, pass_p_inj);

  std::cout << "  " << std::left << std::setw(18) << "Injector Sg"
            << std::right << std::fixed
            << std::setprecision(4) << std::setw(10) << sg_inj
            << std::setprecision(4) << std::setw(10) << TARGET_SG_INJ
            << std::setprecision(4) << std::setw(10) << err_sg_inj
            << "  " << (pass_sg_inj ? "\033[32mPASS\033[0m" : "\033[31mFAIL\033[0m")
            << "\n";

  print_row("Producer p (psi)", p_prod_psi, TARGET_P_PROD, err_p_prod, pass_p_prod);

  std::cout << "  " << std::left << std::setw(18) << "Producer Sg"
            << std::right << std::fixed
            << std::setprecision(4) << std::setw(10) << sg_prod
            << std::setprecision(4) << std::setw(10) << TARGET_SG_PROD
            << std::setprecision(4) << std::setw(10) << err_sg_prod
            << "  " << (pass_sg_prod ? "\033[32mPASS\033[0m" : "\033[31mFAIL\033[0m")
            << "\n";

  std::cout << "  " << std::string(66, '-') << "\n"
            << "  Center: p=" << std::setprecision(1) << p_ctr_psi
            << " psi, Sg=" << std::setprecision(4) << sg_ctr << "\n"
            << "  Tolerance: " << std::setprecision(0) << tol_p
            << " psi (pressure), " << std::setprecision(4) << tol_sg
            << " (saturation)\n\n";

  if (with_data && !all_pass) {
    std::cout << "\n  \033[33mWARNING: physics accuracy degraded with --with-data — consider tuning --lambda-data / w_data\033[0m\n";
    std::cout << "  (loss_data active: " << solver.history_data().size() << " obs, lambda_data=" << solver.lambda_data() << ")\n\n";
  }

  if (all_pass) {
    term.success("All validation checks PASSED");
  } else {
    term.error("Some validation checks FAILED");
  }

  return all_pass ? 0 : 1;
}

} // namespace haql
