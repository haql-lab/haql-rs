#include "haql/cli/predict.h"
#include "haql/cli/terminal.h"
#include "haql/pinn/pinn2p.h"
#include "haql/pinn/twophase.h"
#include <iomanip>
#include <iostream>

namespace haql {

int cmd_predict(const ParsedArgs& args) {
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
  solver.set_well_pressures(3840.0, 4801.0);
  solver.set_sg_targets(0.0, 0.086);
  solver.set_adaptive_collocation(0.6, 0.03);
  solver.set_sigma_curriculum(0.15, 0.05);

  Terminal term(args.quiet);
  Index ne = static_cast<Index>(args.epochs);
  solver.set_epoch_callback(
    [&](int ep, Real, Real, Real, Real, Real, Real tot) {
      term.progress(ep + 1, static_cast<int>(ne), static_cast<double>(tot), 0.0);
    });

  std::cout << "\n";
  solver.train(
    static_cast<Index>(args.interior),
    static_cast<Index>(args.boundary),
    static_cast<Index>(args.initial),
    ne,
    args.lambda_oil, args.lambda_gas,
    args.lambda_bc, args.lambda_ic, args.lambda_ic,
    0);

  Real x = args.x;
  Real y = args.y;
  Real t = args.t;

  auto [p_nd, sg] = solver.predict(x, y, t);
  Real p_psi = p_nd * p_i;

  std::cout << "\n" << std::fixed;
  std::cout << "Prediction at (" << std::setprecision(2) << x
            << ", " << y << ", t=" << std::setprecision(0) << t << "):\n"
            << "  Pressure: " << std::setprecision(1) << p_psi << " psi\n"
            << "  Sg:       " << std::setprecision(2) << (sg * 100.0) << "%\n";
  return 0;
}

} // namespace haql
