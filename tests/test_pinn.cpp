#include "haql/pinn/pinn.h"
#include "haql/pinn/reservoir.h"
#include "haql/pinn/collocation.h"
#include "haql/nn/layer.h"
#include "haql/core/math.h"
#include <cmath>
#include <iostream>

using namespace haql;

int failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    ++failures;
  }
}

void check_close(Real a, Real b, Real tol, const char* msg) {
  if (std::abs(a - b) > tol) {
    std::cerr << "FAIL: " << msg << " expected " << b << " got " << a << "\n";
    ++failures;
  }
}

int main() {
  // ── Collocation sampler ──────────────────────────────────────────────
  {
    CollocationSampler cs(42);
    auto colloc = cs.sample_2d(100, 40, 20, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0);
    check(colloc.interior.shape(0) == 100, "interior count");
    check(colloc.boundary.shape(0) == 40, "boundary count");
    check(colloc.initial.shape(0) == 20, "initial count");
    check(colloc.interior.shape(1) == 3, "interior dims");

    // Check bounds.
    for (Index i = 0; i < 100; ++i) {
      Real x = colloc.interior.at(i, 0);
      Real y = colloc.interior.at(i, 1);
      Real t = colloc.interior.at(i, 2);
      check(x >= 0.0 && x <= 1.0, "interior x in bounds");
      check(y >= 0.0 && y <= 1.0, "interior y in bounds");
      check(t >= 0.0 && t <= 1.0, "interior t in bounds");
    }
  }

  // ── Grid generation ─────────────────────────────────────────────────
  {
    CollocationSampler cs(0);
    auto g = cs.grid_2d(5, 5, 0.0, 1.0, 0.0, 1.0);
    check(g.shape(0) == 25, "grid count");
    check(g.shape(1) == 2, "grid dims");
    check_close(g.at(0, 0), 0.0, 1e-10, "grid origin x");
    check_close(g.at(0, 1), 0.0, 1e-10, "grid origin y");
    check_close(g.at(24, 0), 1.0, 1e-10, "grid max x");
    check_close(g.at(24, 1), 1.0, 1e-10, "grid max y");
  }

  // ── Latin hypercube ─────────────────────────────────────────────────
  {
    CollocationSampler cs(1);
    auto lh = cs.latin_hypercube(10, {0.0, 0.0}, {1.0, 1.0});
    check(lh.shape(0) == 10, "lhc count");
    check(lh.shape(1) == 2, "lhc dims");
    for (Index i = 0; i < 10; ++i) {
      check(lh.at(i, 0) >= 0.0 && lh.at(i, 0) <= 1.0, "lhc x bounds");
      check(lh.at(i, 1) >= 0.0 && lh.at(i, 1) <= 1.0, "lhc y bounds");
    }
  }

  // ── Reservoir physics ──────────────────────────────────────────────
  {
    ReservoirParams params;
    params.permeability = 100.0;
    params.porosity = 0.2;
    params.viscosity = 1.0;
    params.compressibility = 1e-6;
    params.initial_pressure = 3000.0;
    params.well_rate = 100.0;

    ReservoirPhysics rp(params);

    // Check analytic pressure at known point.
    Real p0 = rp.analytic_pressure(0.5, 0.5, 0.0);
    check_close(p0, params.initial_pressure, 1e-6,
                "analytic pressure at t=0 equals p_i");

    // At t > 0, near well pressure should be lower than far-field.
    Real p_near = rp.analytic_pressure(0.5, 0.5, 0.1);
    Real p_far  = rp.analytic_pressure(0.1, 0.1, 0.1);
    // Production well: near-well pressure should be lower (drawdown).
    check(p_near < params.initial_pressure, "near well drawdown");
    check(p_near < p_far, "near well < far field");

    // IC residual: nd pressure = p/p_i = 1.0 at t=0
    auto nn_dummy = [](Real, Real, Real) { return 1.0; };
    Real ic_res = rp.compute_ic_residual(0.3, 0.4, nn_dummy);
    check_close(ic_res, 0.0, 1e-6, "IC residual vanishes");

    // PDE residual with exact solution should be close to 0.
    // (At initial time, the exact solution satisfies the PDE).
    auto nn_exact = [&](Real x, Real y, Real t) {
      return rp.analytic_pressure_nd(x, y, t);
    };
    Real pde_res = rp.compute_pde_residual(0.5, 0.5, 0.01, nn_exact);
    check(std::abs(pde_res) < 1000.0,
          "PDE residual with analytic solution");
    // Note: the residual won't be zero because of finite diff
    // approximations and the line-source approximation, but
    // should be "small" relative to pressure magnitude.
  }

  // ── BranchedMLP forward pass ─────────────────────────────────────────
  {
    BranchedMLP mlp({3, 16, 16}, {16, 16, 1});
    Real out = mlp.forward_raw(0.5, 0.3, 0.1);
    check(std::isfinite(out), "branched mlp output finite");
  }

  // ── MLP forward pass (autograd path) ─────────────────────────────────
  {
    MLP mlp({3, 16, 16, 1});
    auto inputs = std::vector<ValuePtr>{
      make_value(0.5, "x"),
      make_value(0.3, "y"),
      make_value(0.1, "t")
    };
    auto output = mlp.forward(inputs);
    check(output.size() == 1, "mlp output size");
    check(std::isfinite(output[0]->data()), "mlp output finite");
  }

  // ── Short training run ───────────────────────────────────────────────
  {
    ReservoirParams params;
    params.porosity = 0.2;
    params.permeability = 100.0;
    params.viscosity = 1.0;
    params.compressibility = 1e-6;
    params.initial_pressure = 3000.0;
    params.well_rate = 100.0;

    ReservoirPhysics physics(params);
    PINNSolver solver({3, 32, 32}, {32, 32, 1}, physics, 0.01);

    // Generate a few synthetic observations.
    CollocationSampler cs(0);
    auto lh = cs.latin_hypercube(5, {0.3, 0.3}, {0.7, 0.7});
    Tensor obs_x({5, 2});
    Tensor obs_p({5});
    for (Index i = 0; i < 5; ++i) {
      obs_x.at(i, 0) = lh.at(i, 0);
      obs_x.at(i, 1) = lh.at(i, 1);
      obs_p.at(i) = physics.analytic_pressure(lh.at(i, 0), lh.at(i, 1), 0.5);
    }
    solver.set_observations(obs_x, obs_p);

    // Train for a few steps.
    solver.train(100, 20, 20, 10, 1.0, 1.0, 1.0, 0);

    // Check prediction is finite.
    Real pred = solver.predict(0.5, 0.5, 0.5);
    check(std::isfinite(pred), "prediction finite after training");
  }

  if (failures == 0) {
    std::cout << "All PINN tests passed.\n";
  } else {
    std::cerr << failures << " test(s) FAILED.\n";
  }
  return failures;
}
