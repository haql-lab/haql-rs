#include "haql/cli/run.h"
#include "haql/cli/terminal.h"
#include "haql/io/csv.h"
#include "haql/pinn/pinn2p.h"
#include "haql/pinn/twophase.h"
#include <cmath>
#include <iomanip>
#include <iostream>

namespace haql {

int cmd_run(const ParsedArgs& args) {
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

  // Capture last-epoch losses for the results table
  struct { Real oil{}, gas{}, bc{}, ic{}, bounds{}, total{}; } last;
  solver.set_epoch_callback(
    [&](int ep, Real lo, Real lg, Real lbc, Real lic, Real lbnd, Real tot) {
      last = {lo, lg, lbc, lic, lbnd, tot};
      term.progress(ep + 1, static_cast<int>(ne), static_cast<double>(tot),
                    static_cast<double>(lg));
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

  // ── Evaluate ──────────────────────────────────────────────────────────
  Real eval_time = args.eval_time;
  PINNResults r;
  r.loss_oil = static_cast<double>(last.oil);
  r.loss_gas = static_cast<double>(last.gas);
  r.loss_bc = static_cast<double>(last.bc);
  r.loss_ic = static_cast<double>(last.ic);
  r.loss_bounds = static_cast<double>(last.bounds);
  r.total_loss = static_cast<double>(last.total);
  r.epochs = args.epochs;

  auto eval = [&](Real x, Real y) -> std::pair<Real, Real> {
    auto [p_nd, sg] = solver.predict(x, y, eval_time);
    return {p_nd * p_i, sg};
  };

  r.p_inj_psi  = eval(0.05, 0.05).first;
  r.sg_inj     = eval(0.05, 0.05).second;
  auto cp      = eval(0.50, 0.50);
  r.p_center_psi = cp.first;
  r.sg_center    = cp.second;
  r.p_prod_psi = eval(0.95, 0.95).first;
  r.sg_prod    = eval(0.95, 0.95).second;

  r.wells = {
    {"Injector", r.p_inj_psi, r.sg_inj, 4801.0, 0.0},
    {"Center",   r.p_center_psi, r.sg_center, 0.0, -1.0},
    {"Producer", r.p_prod_psi, r.sg_prod, 3840.0, 0.086},
  };

  FDMTargets fdm{4801.0, 3840.0, 0.086};
  term.results_table(r, fdm);

  // ── Write CSV ─────────────────────────────────────────────────────────
  if (!args.output.empty()) {
    Tensor out({11, 4});
    auto write_csv = [&]() {
      for (Index s = 0; s <= 10; ++s) {
        Real frac = static_cast<Real>(s) / 10.0;
        Real x = 0.05 + frac * 0.90;
        Real y = 0.05 + frac * 0.90;
        auto [p_nd, sg] = solver.predict(x, y, eval_time);
        out.at(s, 0) = x;
        out.at(s, 1) = y;
        out.at(s, 2) = p_nd * p_i;
        out.at(s, 3) = sg;
      }
      haql::write_csv(out, args.output);
    };
    write_csv();
    if (!args.quiet)
      std::cout << "Results written to " << args.output << "\n";
  }

  return 0;
}

} // namespace haql
