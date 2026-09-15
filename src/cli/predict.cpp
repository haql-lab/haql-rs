#include "haql/cli/predict.h"
#include "haql/cli/terminal.h"
#include "haql/pinn/pinn2p.h"
#include "haql/pinn/twophase.h"
#include <iomanip>
#include <iostream>

namespace haql {

int cmd_predict(const ParsedArgs& args) {
  Terminal term(args.quiet);
  term.reset_timer();

  term.banner();

  term.phase_start("Setting up reservoir");
  PVTTable pvt(spe1_pvt_data());
  RelPerm relperm = spe1_relperm();
  Real p_i = 4800.0;

  TwoPhaseReservoir res(pvt, relperm, 0.242, 215.0, p_i, 1000.0, 0.05);
  res.set_producer_rate(20000.0, 0.95, 0.95);
  res.set_injector(10000.0, 0.05, 0.05);

  TwoPhasePINNSolver solver(
    {3, 64, 64, 64}, {64, 64, 1}, {64, 64, 1}, res, args.lr);
  solver.set_well_pde_collocation(static_cast<Index>(args.well_pde));
  solver.set_t_max(args.t_max);
  solver.set_adaptive_collocation(0.85, 0.005);
  solver.set_sigma_curriculum(0.25, 0.04);
  solver.set_well_weight(50.0, 0.08);
  term.phase_done();

  term.phase_start("Training PINN");
  Index ne = static_cast<Index>(args.epochs);
  solver.set_epoch_callback(
    [&](int ep, Real, Real, Real, Real, Real, Real tot) {
      term.progress(ep + 1, static_cast<int>(ne), static_cast<double>(tot), 0.0, 0.0, 0.0, 0.0);
    });

  std::cout << "\n";
  solver.train(
    static_cast<Index>(args.interior),
    static_cast<Index>(args.boundary),
    static_cast<Index>(args.initial),
    ne,
    args.lambda_oil, args.lambda_gas,
    args.lambda_bc, args.lambda_ic, args.lambda_ic,
    args.lambda_well,
    0);
  term.phase_done();

  Real x = args.x;
  Real y = args.y;
  Real t = args.t;

  term.phase_start("Predicting at (" + std::to_string(x) + ", " + std::to_string(y) + ")");
  auto [p_nd, sg] = solver.predict(x, y, t);
  Real p_psi = p_nd * p_i;
  term.phase_done();

  std::cout << "\n"
            << "  \033[1mPrediction\033[0m\n"
            << "  \u250c\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2510\n"
            << "  \u2502  Point    \033[2m(" << std::fixed << std::setprecision(2)
            << x << ", " << y << ", t=" << std::setprecision(0) << t << ")\033[0m"
            << std::string(17 - 8, ' ') << "\u2502\n"
            << "  \u2502  Pressure \033[36m\033[1m" << std::setprecision(1) << p_psi
            << " psi\033[0m" << std::string(23, ' ') << "\u2502\n"
            << "  \u2502  Sg       \033[32m\033[1m" << std::setprecision(2)
            << (sg * 100.0) << "%\033[0m" << std::string(25, ' ') << "\u2502\n"
            << "  \u2514\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2518\n\n";

  std::cout << "  \033[2mTotal time: \033[0m\033[1m"
            << std::to_string(term.elapsed_ms() / 1000.0).substr(0, 4) << "s\033[0m\n\n";

  return 0;
}

} // namespace haql
