#include "haql/pinn/pinn.h"
#include "haql/core/math.h"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

namespace haql {

struct EvalPoint {
  Real x, y, t, dL_dp;
};

PINNSolver::PINNSolver(const std::vector<Index>& shared_sizes,
                       const std::vector<Index>& pressure_sizes,
                       ReservoirPhysics physics,
                       Real lr)
  : model_(std::make_unique<BranchedMLP>(shared_sizes, pressure_sizes)),
    physics_(std::move(physics)),
    optimizer_(std::make_unique<Adam>(model_->parameters(), lr)) {}

void PINNSolver::set_observations(const Tensor& obs_x, const Tensor& obs_p) {
  if (obs_x.ndim() != 2 || obs_x.shape(1) != 2) {
    throw std::invalid_argument(
      "PINNSolver::set_observations: obs_x must be [n, 2]");
  }
  if (obs_p.ndim() != 1) {
    throw std::invalid_argument(
      "PINNSolver::set_observations: obs_p must be 1-D");
  }
  if (obs_x.shape(0) != obs_p.shape(0)) {
    throw std::invalid_argument(
      "PINNSolver::set_observations: number of observations mismatch");
  }
  obs_x_ = obs_x;
  obs_p_ = obs_p;
  has_observations_ = true;
}

Real PINNSolver::nn_eval(Real x, Real y, Real t) {
  return model_->forward_raw(x, y, t);
}

void PINNSolver::train(
  Index n_interior, Index n_boundary, Index n_initial,
  Index n_epochs, Real lambda_pde, Real lambda_bc, Real lambda_ic,
  Real lambda_data, Index verbose)
{
  Real t_max_nd = 1.0;
  static constexpr Real eps = 1e-4;
  static constexpr Real tol = 1e-6;

  for (Index epoch = 0; epoch < n_epochs; ++epoch) {
    auto colloc = sampler_.sample_2d(
      n_interior, n_boundary, n_initial,
      0.0, 1.0, 0.0, 1.0, 0.0, t_max_nd);

    Real loss_pde = 0.0;
    Real inv_n = 1.0 / static_cast<Real>(n_interior);
    std::vector<EvalPoint> evals;
    auto add_eval = [&](Real x, Real y, Real t, Real dL) {
      if (std::abs(dL) > 1e-15) evals.push_back({x, y, t, dL});
    };

    for (Index i = 0; i < n_interior; ++i) {
      Real x = colloc.interior.at(i, 0);
      Real y = colloc.interior.at(i, 1);
      Real t = colloc.interior.at(i, 2);

      Real p0   = model_->forward_raw(x, y, t);
      Real p_tp = model_->forward_raw(x, y, t + eps);

      Real pt  = (p_tp - p0) / eps;
      Real src = physics_.well_source(x, y);

      auto nn = [this](Real lx, Real ly, Real lt) { return model_->forward_raw(lx, ly, lt); };
      auto dt = physics_.compute_div_term(x, y, t, nn);

      Real r = pt - dt.value - src;
      loss_pde += r * r;

      // dr/dp0 = d(pt)/dp0 - d(div)/dp0 = -1/eps - dt.dp0
      Real dr_dp0 = -1.0 / eps - dt.dp0;
      Real dr_dpt = 1.0 / eps;

      Real dL = (2.0 * inv_n) * r;
      add_eval(x, y, t,         dL * dr_dp0);
      add_eval(x, y, t + eps,   dL * dr_dpt);
      add_eval(x + eps, y, t,   dL * (-dt.dp_xp));
      add_eval(x - eps, y, t,   dL * (-dt.dp_xm));
      add_eval(x, y + eps, t,   dL * (-dt.dp_yp));
      add_eval(x, y - eps, t,   dL * (-dt.dp_ym));
    }

    Real loss_bc = 0.0;
    Real inv_nb = colloc.boundary.shape(0) > 0
      ? 1.0 / static_cast<Real>(colloc.boundary.shape(0)) : 0.0;

    for (Index i = 0; i < colloc.boundary.shape(0); ++i) {
      Real x = colloc.boundary.at(i, 0);
      Real y = colloc.boundary.at(i, 1);
      Real t = colloc.boundary.at(i, 2);

      Real bc_val;
      if (math_abs(x) < tol) {
        Real pp = model_->forward_raw(x + eps, y, t);
        Real p0 = model_->forward_raw(x, y, t);
        bc_val = (pp - p0) / eps;
        Real dL = (2.0 * inv_nb) * bc_val / eps;
        add_eval(x + eps, y, t, dL);
        add_eval(x, y, t, -dL);
      } else if (math_abs(x - 1.0) < tol) {
        Real p0 = model_->forward_raw(x, y, t);
        Real pm = model_->forward_raw(x - eps, y, t);
        bc_val = (p0 - pm) / eps;
        Real dL = (2.0 * inv_nb) * bc_val / eps;
        add_eval(x, y, t, dL);
        add_eval(x - eps, y, t, -dL);
      } else if (math_abs(y) < tol) {
        Real pp = model_->forward_raw(x, y + eps, t);
        Real p0 = model_->forward_raw(x, y, t);
        bc_val = (pp - p0) / eps;
        Real dL = (2.0 * inv_nb) * bc_val / eps;
        add_eval(x, y + eps, t, dL);
        add_eval(x, y, t, -dL);
      } else if (math_abs(y - 1.0) < tol) {
        Real p0 = model_->forward_raw(x, y, t);
        Real pm = model_->forward_raw(x, y - eps, t);
        bc_val = (p0 - pm) / eps;
        Real dL = (2.0 * inv_nb) * bc_val / eps;
        add_eval(x, y, t, dL);
        add_eval(x, y - eps, t, -dL);
      } else {
        bc_val = 0.0;
      }
      loss_bc += bc_val * bc_val;
    }

    Real loss_ic = 0.0;
    Real inv_ni = n_initial > 0
      ? 1.0 / static_cast<Real>(n_initial) : 0.0;

    for (Index i = 0; i < n_initial; ++i) {
      Real x = colloc.initial.at(i, 0);
      Real y = colloc.initial.at(i, 1);

      Real p_ic = model_->forward_raw(x, y, 0.0);
      Real ic_res = p_ic - 1.0;
      loss_ic += ic_res * ic_res;

      Real dL = (2.0 * inv_ni) * ic_res;
      add_eval(x, y, 0.0, dL);
    }

    Real loss_data = 0.0;
    if (has_observations_) {
      Index n_obs = obs_x_.shape(0);
      Real inv_no = 1.0 / static_cast<Real>(n_obs);

      for (Index i = 0; i < n_obs; ++i) {
        Real x = obs_x_.at(i, 0);
        Real y = obs_x_.at(i, 1);
        Real pred = model_->forward_raw(x, y, obs_t_nd_);
        Real target_nd = physics_.nd_pressure(obs_p_.at(i));
        Real diff = pred - target_nd;
        loss_data += diff * diff;

        Real dL = lambda_data * (2.0 * inv_no) * diff;
        add_eval(x, y, obs_t_nd_, dL);
      }
    }

    Real total_loss = lambda_pde * loss_pde
                    + lambda_bc * loss_bc
                    + lambda_ic * loss_ic
                    + lambda_data * loss_data;

    model_->zero_grad();
    for (auto& ep : evals) {
      model_->forward_raw(ep.x, ep.y, ep.t);
      model_->backward_raw(ep.dL_dp);
    }

    optimizer_->step();

    if (verbose > 0 && epoch % verbose == 0) {
      std::cout << std::setprecision(6)
                << "Epoch " << epoch
                << " | total_loss=" << total_loss
                << " pde=" << loss_pde
                << " bc=" << loss_bc
                << " ic=" << loss_ic
                << (has_observations_ ? " data=" + std::to_string(loss_data) : "")
                << std::endl;
    }
  }
}

void PINNSolver::train_adaptive(
  Index n_interior, Index n_boundary, Index n_initial,
  Index n_epochs, Index refine_every, Index pool_factor, Real keep_uniform,
  Real lambda_pde, Real lambda_bc, Real lambda_ic,
  Real lambda_data, Index verbose)
{
  Real t_max_nd = 1.0;
  static constexpr Real eps = 1e-4;
  static constexpr Real tol = 1e-6;
  if (refine_every < 1) refine_every = 1;

  // Absolute PDE residual functional used to score RAR candidates.
  auto residual_fn = [&](Real x, Real y, Real t) -> Real {
    Real p0   = model_->forward_raw(x, y, t);
    Real p_tp = model_->forward_raw(x, y, t + eps);
    Real pt   = (p_tp - p0) / eps;
    Real src  = physics_.well_source(x, y);
    auto nn = [this](Real a, Real b, Real c) { return model_->forward_raw(a, b, c); };
    auto dt = physics_.compute_div_term(x, y, t, nn);
    return pt - dt.value - src;
  };

  // RAR-D strategy (Wu et al. 2023): keep a fixed uniform BASE set for global
  // coverage and stable Adam momentum, then AUGMENT it with high-residual
  // points. We never discard the base, only refresh the adaptive augmentation.
  // A warmup phase trains on pure uniform points so residual scores are
  // meaningful before the first refinement.
  Index warmup = std::min<Index>(refine_every, n_epochs / 4);
  Index n_base = static_cast<Index>(keep_uniform * static_cast<Real>(n_interior));
  if (n_base < 1) n_base = 1;
  if (n_base > n_interior) n_base = n_interior;
  Index n_adapt = n_interior - n_base;

  // Fixed uniform base (sampled once, reused throughout).
  auto base_set = sampler_.sample_2d(
    n_base, 0, 0, 0.0, 1.0, 0.0, 1.0, 0.0, t_max_nd);

  Tensor interior({n_interior, 3});
  auto assemble = [&](const Tensor& adapt) {
    for (Index i = 0; i < n_base; ++i) {
      interior.at(i, 0) = base_set.interior.at(i, 0);
      interior.at(i, 1) = base_set.interior.at(i, 1);
      interior.at(i, 2) = base_set.interior.at(i, 2);
    }
    for (Index i = 0; i < n_adapt && i < adapt.shape(0); ++i) {
      interior.at(n_base + i, 0) = adapt.at(i, 0);
      interior.at(n_base + i, 1) = adapt.at(i, 1);
      interior.at(n_base + i, 2) = adapt.at(i, 2);
    }
  };

  // Initial augmentation: pure uniform during warmup.
  {
    auto init = sampler_.sample_2d(n_adapt, 0, 0, 0.0, 1.0, 0.0, 1.0, 0.0, t_max_nd);
    assemble(init.interior);
  }

  for (Index epoch = 0; epoch < n_epochs; ++epoch) {
    if (epoch >= warmup && (epoch - warmup) % refine_every == 0) {
      // Augment with high-residual points (pure adaptive, no uniform mix here
      // since the base set already provides global coverage).
      auto adapt = sampler_.sample_rar(
        n_adapt, residual_fn, 0.0, 1.0, 0.0, 1.0, 0.0, t_max_nd,
        pool_factor, /*keep_uniform=*/0.0);
      assemble(adapt);
    }

    auto colloc = sampler_.sample_2d(
      1, n_boundary, n_initial, 0.0, 1.0, 0.0, 1.0, 0.0, t_max_nd);

    Real loss_pde = 0.0;
    Real inv_n = 1.0 / static_cast<Real>(n_interior);
    std::vector<EvalPoint> evals;
    auto add_eval = [&](Real x, Real y, Real t, Real dL) {
      if (std::abs(dL) > 1e-15) evals.push_back({x, y, t, dL});
    };

    for (Index i = 0; i < n_interior; ++i) {
      Real x = interior.at(i, 0);
      Real y = interior.at(i, 1);
      Real t = interior.at(i, 2);

      Real p0   = model_->forward_raw(x, y, t);
      Real p_tp = model_->forward_raw(x, y, t + eps);
      Real pt   = (p_tp - p0) / eps;
      Real src  = physics_.well_source(x, y);

      auto nn = [this](Real a, Real b, Real c) { return model_->forward_raw(a, b, c); };
      auto dt = physics_.compute_div_term(x, y, t, nn);

      Real r = pt - dt.value - src;
      loss_pde += r * r;

      Real dr_dp0 = -1.0 / eps - dt.dp0;
      Real dr_dpt = 1.0 / eps;

      Real dL = (2.0 * inv_n) * r;
      add_eval(x, y, t,         dL * dr_dp0);
      add_eval(x, y, t + eps,   dL * dr_dpt);
      add_eval(x + eps, y, t,   dL * (-dt.dp_xp));
      add_eval(x - eps, y, t,   dL * (-dt.dp_xm));
      add_eval(x, y + eps, t,   dL * (-dt.dp_yp));
      add_eval(x, y - eps, t,   dL * (-dt.dp_ym));
    }

    Real loss_bc = 0.0;
    Real inv_nb = colloc.boundary.shape(0) > 0
      ? 1.0 / static_cast<Real>(colloc.boundary.shape(0)) : 0.0;

    for (Index i = 0; i < colloc.boundary.shape(0); ++i) {
      Real x = colloc.boundary.at(i, 0);
      Real y = colloc.boundary.at(i, 1);
      Real t = colloc.boundary.at(i, 2);

      Real bc_val;
      if (math_abs(x) < tol) {
        Real pp = model_->forward_raw(x + eps, y, t);
        Real p0 = model_->forward_raw(x, y, t);
        bc_val = (pp - p0) / eps;
        Real dL = (2.0 * inv_nb) * bc_val / eps;
        add_eval(x + eps, y, t, dL);
        add_eval(x, y, t, -dL);
      } else if (math_abs(x - 1.0) < tol) {
        Real p0 = model_->forward_raw(x, y, t);
        Real pm = model_->forward_raw(x - eps, y, t);
        bc_val = (p0 - pm) / eps;
        Real dL = (2.0 * inv_nb) * bc_val / eps;
        add_eval(x, y, t, dL);
        add_eval(x - eps, y, t, -dL);
      } else if (math_abs(y) < tol) {
        Real pp = model_->forward_raw(x, y + eps, t);
        Real p0 = model_->forward_raw(x, y, t);
        bc_val = (pp - p0) / eps;
        Real dL = (2.0 * inv_nb) * bc_val / eps;
        add_eval(x, y + eps, t, dL);
        add_eval(x, y, t, -dL);
      } else if (math_abs(y - 1.0) < tol) {
        Real p0 = model_->forward_raw(x, y, t);
        Real pm = model_->forward_raw(x, y - eps, t);
        bc_val = (p0 - pm) / eps;
        Real dL = (2.0 * inv_nb) * bc_val / eps;
        add_eval(x, y, t, dL);
        add_eval(x, y - eps, t, -dL);
      } else {
        bc_val = 0.0;
      }
      loss_bc += bc_val * bc_val;
    }

    Real loss_ic = 0.0;
    Real inv_ni = n_initial > 0 ? 1.0 / static_cast<Real>(n_initial) : 0.0;

    for (Index i = 0; i < n_initial; ++i) {
      Real x = colloc.initial.at(i, 0);
      Real y = colloc.initial.at(i, 1);
      Real p_ic = model_->forward_raw(x, y, 0.0);
      Real ic_res = p_ic - 1.0;
      loss_ic += ic_res * ic_res;
      Real dL = (2.0 * inv_ni) * ic_res;
      add_eval(x, y, 0.0, dL);
    }

    Real loss_data = 0.0;
    if (has_observations_) {
      Index n_obs = obs_x_.shape(0);
      Real inv_no = 1.0 / static_cast<Real>(n_obs);
      for (Index i = 0; i < n_obs; ++i) {
        Real x = obs_x_.at(i, 0);
        Real y = obs_x_.at(i, 1);
        Real pred = model_->forward_raw(x, y, obs_t_nd_);
        Real target_nd = physics_.nd_pressure(obs_p_.at(i));
        Real diff = pred - target_nd;
        loss_data += diff * diff;
        Real dL = lambda_data * (2.0 * inv_no) * diff;
        add_eval(x, y, obs_t_nd_, dL);
      }
    }

    Real total_loss = lambda_pde * loss_pde
                    + lambda_bc * loss_bc
                    + lambda_ic * loss_ic
                    + lambda_data * loss_data;

    model_->zero_grad();
    for (auto& ep : evals) {
      model_->forward_raw(ep.x, ep.y, ep.t);
      model_->backward_raw(ep.dL_dp);
    }
    model_->flush_grads();
    optimizer_->step();
    model_->sync_weights();

    if (verbose > 0 && epoch % verbose == 0) {
      std::cout << std::setprecision(6)
                << "[RAR] Epoch " << epoch
                << " | total_loss=" << total_loss
                << " pde=" << loss_pde
                << " bc=" << loss_bc
                << " ic=" << loss_ic
                << (has_observations_ ? " data=" + std::to_string(loss_data) : "")
                << std::endl;
    }
  }
}

Real PINNSolver::predict(Real x, Real y, Real t) {
  return nn_eval(x, y, t);
}

Tensor PINNSolver::predict_grid(const Tensor& points) {
  if (points.ndim() != 2 || points.shape(1) != 3) {
    throw std::invalid_argument("predict_grid: points must be [n, 3]");
  }
  Index n = points.shape(0);
  Tensor result({n});
  for (Index i = 0; i < n; ++i) {
    result.at(i) = nn_eval(points.at(i, 0), points.at(i, 1), points.at(i, 2));
  }
  return result;
}

} // namespace haql
