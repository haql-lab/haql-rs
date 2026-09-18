#include "haql/pinn/pinn3d.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <tuple>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace haql {

// ── TwoPhaseMLP3D ─────────────────────────────────────────────────────────

TwoPhaseMLP3D::TwoPhaseMLP3D(
    const std::vector<Index>& shared_sizes,
    const std::vector<Index>& p_branch_sizes,
    const std::vector<Index>& s_branch_sizes)
  : shared_sizes_(shared_sizes),
    p_sizes_(p_branch_sizes),
    s_sizes_(s_branch_sizes)
{
  if (shared_sizes.size() < 2)
    throw std::invalid_argument("TwoPhaseMLP3D: shared_sizes needs >= 2");
  if (p_branch_sizes.size() < 2)
    throw std::invalid_argument("TwoPhaseMLP3D: p_branch_sizes needs >= 2");
  if (s_branch_sizes.size() < 2)
    throw std::invalid_argument("TwoPhaseMLP3D: s_branch_sizes needs >= 2");
  if (shared_sizes.back() != p_branch_sizes.front())
    throw std::invalid_argument("shared_sizes.back() != p_branch_sizes.front()");
  if (shared_sizes.back() != s_branch_sizes.front())
    throw std::invalid_argument("shared_sizes.back() != s_branch_sizes.front()");

  for (Index i = 0; i + 1 < static_cast<Index>(shared_sizes.size()); ++i)
    shared_layers_.push_back(
      std::make_unique<Dense>(shared_sizes[i], shared_sizes[i+1]));
  for (Index i = 0; i + 1 < static_cast<Index>(p_branch_sizes.size()); ++i)
    p_branch_.push_back(
      std::make_unique<Dense>(p_branch_sizes[i], p_branch_sizes[i+1]));
  for (Index i = 0; i + 1 < static_cast<Index>(s_branch_sizes.size()); ++i)
    s_branch_.push_back(
      std::make_unique<Dense>(s_branch_sizes[i], s_branch_sizes[i+1]));
}

std::pair<Real, Real> TwoPhaseMLP3D::forward_raw(Real x, Real y, Real z, Real t) {
  std::vector<Real> current = {x, y, z, t};
  for (Index i = 0; i < static_cast<Index>(shared_layers_.size()); ++i) {
    current = shared_layers_[i]->forward_raw(current);
    if (i + 1 < static_cast<Index>(shared_layers_.size()))
      for (auto& v : current) v = std::tanh(v);
  }
  std::vector<Real> p_current = current;
  for (Index i = 0; i < static_cast<Index>(p_branch_.size()); ++i) {
    p_current = p_branch_[i]->forward_raw(p_current);
    if (i + 1 < static_cast<Index>(p_branch_.size()))
      for (auto& v : p_current) v = std::tanh(v);
  }
  std::vector<Real> s_current = current;
  for (Index i = 0; i < static_cast<Index>(s_branch_.size()); ++i) {
    s_current = s_branch_[i]->forward_raw(s_current);
    if (i + 1 < static_cast<Index>(s_branch_.size()))
      for (auto& v : s_current) v = std::tanh(v);
  }
  Real p_out = p_current.empty() ? 0.0 : p_current[0];
  Real s_out = s_current.empty() ? 0.0 : s_current[0];
  return {p_out, s_out};
}

void TwoPhaseMLP3D::backward_raw(Real dL_dp, Real dL_dSg) {
  std::vector<Real> s_grad = {dL_dSg};
  for (Index i = static_cast<Index>(s_branch_.size()); i > 0; --i) {
    Index idx = i - 1;
    if (idx + 1 < static_cast<Index>(s_branch_.size())) {
      auto& preact = s_branch_[idx]->get_raw_preact();
      for (Index j = 0; j < static_cast<Index>(s_grad.size()) && j < static_cast<Index>(preact.size()); ++j) {
        Real t = std::tanh(preact[j]);
        s_grad[j] *= (1.0 - t * t);
      }
    }
    s_grad = s_branch_[idx]->backward_raw(s_grad);
  }

  std::vector<Real> p_grad = {dL_dp};
  for (Index i = static_cast<Index>(p_branch_.size()); i > 0; --i) {
    Index idx = i - 1;
    if (idx + 1 < static_cast<Index>(p_branch_.size())) {
      auto& preact = p_branch_[idx]->get_raw_preact();
      for (Index j = 0; j < static_cast<Index>(p_grad.size()) && j < static_cast<Index>(preact.size()); ++j) {
        Real t = std::tanh(preact[j]);
        p_grad[j] *= (1.0 - t * t);
      }
    }
    p_grad = p_branch_[idx]->backward_raw(p_grad);
  }

  if (s_grad.size() == p_grad.size())
    for (Index i = 0; i < static_cast<Index>(s_grad.size()); ++i)
      s_grad[i] += p_grad[i];

  for (Index i = static_cast<Index>(shared_layers_.size()); i > 0; --i) {
    Index idx = i - 1;
    if (idx + 1 < static_cast<Index>(shared_layers_.size())) {
      auto& preact = shared_layers_[idx]->get_raw_preact();
      for (Index j = 0; j < static_cast<Index>(s_grad.size()) && j < static_cast<Index>(preact.size()); ++j) {
        Real t = std::tanh(preact[j]);
        s_grad[j] *= (1.0 - t * t);
      }
    }
    s_grad = shared_layers_[idx]->backward_raw(s_grad);
  }
}

std::vector<ValuePtr> TwoPhaseMLP3D::parameters() {
  std::vector<ValuePtr> all;
  for (auto& l : shared_layers_) { auto& p = l->parameters(); all.insert(all.end(), p.begin(), p.end()); }
  for (auto& l : p_branch_) { auto& p = l->parameters(); all.insert(all.end(), p.begin(), p.end()); }
  for (auto& l : s_branch_) { auto& p = l->parameters(); all.insert(all.end(), p.begin(), p.end()); }
  return all;
}

void TwoPhaseMLP3D::zero_grad() {
  for (auto& p : parameters()) p->set_grad(0.0);
}

// ── 3D Residual helpers ───────────────────────────────────────────────────

static Real eval_oil_residual_3d(
    Real p_cc, Real p_tp, Real p_xp, Real p_xm, Real p_yp, Real p_ym,
    Real p_zp, Real p_zm,
    Real s_cc, Real s_tp, Real s_xp, Real s_xm, Real s_yp, Real s_ym,
    Real s_zp, Real s_zm,
    Real x, Real y, Real z,
    const TwoPhaseReservoir3D& res, Real eps)
{
  Real phi_z = res.phi(x, y, z);
  Real so_cc = 1.0 - s_cc;
  Real so_tp = 1.0 - s_tp;
  Real acc_cc = phi_z * so_cc / res.Bo(p_cc);
  Real acc_tp = phi_z * so_tp / res.Bo(p_tp);
  Real acc = (acc_tp - acc_cc) / eps;

  auto T_xy = [&](Real xp, Real yp, Real zp, Real pp, Real sp) {
    return res.flux_scale_xy() * res.nd_permeability(xp, yp, zp)
         * res.kro(sp) / (res.muo(pp) * res.Bo(pp));
  };
  auto T_z = [&](Real xp, Real yp, Real zp, Real pp, Real sp) {
    return res.flux_scale_z() * res.nd_permeability(xp, yp, zp)
         * res.kro(sp) / (res.muo(pp) * res.Bo(pp));
  };

  Real T_cc_xy = T_xy(x, y, z, p_cc, s_cc);
  Real T_xp_v = T_xy(x+eps, y, z, p_xp, s_xp);
  Real T_xm_v = T_xy(x-eps, y, z, p_xm, s_xm);
  Real T_yp_v = T_xy(x, y+eps, z, p_yp, s_yp);
  Real T_ym_v = T_xy(x, y-eps, z, p_ym, s_ym);

  Real T_cc_z = T_z(x, y, z, p_cc, s_cc);
  Real T_zp_v = T_z(x, y, z+eps, p_zp, s_zp);
  Real T_zm_v = T_z(x, y, z-eps, p_zm, s_zm);

  Real Tx_plus = 0.5 * (T_cc_xy + T_xp_v);
  Real Tx_minus= 0.5 * (T_cc_xy + T_xm_v);
  Real Ty_plus = 0.5 * (T_cc_xy + T_yp_v);
  Real Ty_minus= 0.5 * (T_cc_xy + T_ym_v);
  Real Tz_plus = 0.5 * (T_cc_z  + T_zp_v);
  Real Tz_minus= 0.5 * (T_cc_z  + T_zm_v);

  Real inv_dx2 = 1.0 / (eps * eps);
  Real div = (Tx_plus*(p_xp-p_cc) - Tx_minus*(p_cc-p_xm)) * inv_dx2
           + (Ty_plus*(p_yp-p_cc) - Ty_minus*(p_cc-p_ym)) * inv_dx2
           + (Tz_plus*(p_zp-p_cc) - Tz_minus*(p_cc-p_zm)) * inv_dx2;

  return acc - div + res.well_source(x, y, z, false);
}

static Real eval_gas_residual_3d(
    Real p_cc, Real p_tp, Real p_xp, Real p_xm, Real p_yp, Real p_ym,
    Real p_zp, Real p_zm,
    Real s_cc, Real s_tp, Real s_xp, Real s_xm, Real s_yp, Real s_ym,
    Real s_zp, Real s_zm,
    Real x, Real y, Real z,
    const TwoPhaseReservoir3D& res, Real eps)
{
  Real phi_z = res.phi(x, y, z);
  Real so_cc = 1.0 - s_cc;
  Real so_tp = 1.0 - s_tp;
  Real acc_cc = phi_z * (s_cc / res.Bg(p_cc) + res.Rs(p_cc) * so_cc / res.Bo(p_cc));
  Real acc_tp = phi_z * (s_tp / res.Bg(p_tp) + res.Rs(p_tp) * so_tp / res.Bo(p_tp));
  Real acc = (acc_tp - acc_cc) / eps;

  auto T_xy = [&](Real xp, Real yp, Real zp, Real pp, Real sp) {
    Real k_v = res.nd_permeability(xp, yp, zp);
    return res.flux_scale_xy() * (
        k_v * res.krg(sp) / (res.mug(pp) * res.Bg(pp))
      + res.Rs(pp) * k_v * res.kro(sp) / (res.muo(pp) * res.Bo(pp)));
  };
  auto T_z = [&](Real xp, Real yp, Real zp, Real pp, Real sp) {
    Real k_v = res.nd_permeability(xp, yp, zp);
    return res.flux_scale_z() * (
        k_v * res.krg(sp) / (res.mug(pp) * res.Bg(pp))
      + res.Rs(pp) * k_v * res.kro(sp) / (res.muo(pp) * res.Bo(pp)));
  };

  Real T_cc_xy = T_xy(x, y, z, p_cc, s_cc);
  Real T_xp_v = T_xy(x+eps, y, z, p_xp, s_xp);
  Real T_xm_v = T_xy(x-eps, y, z, p_xm, s_xm);
  Real T_yp_v = T_xy(x, y+eps, z, p_yp, s_yp);
  Real T_ym_v = T_xy(x, y-eps, z, p_ym, s_ym);

  Real T_cc_z = T_z(x, y, z, p_cc, s_cc);
  Real T_zp_v = T_z(x, y, z+eps, p_zp, s_zp);
  Real T_zm_v = T_z(x, y, z-eps, p_zm, s_zm);

  Real Tx_plus = 0.5 * (T_cc_xy + T_xp_v);
  Real Tx_minus= 0.5 * (T_cc_xy + T_xm_v);
  Real Ty_plus = 0.5 * (T_cc_xy + T_yp_v);
  Real Ty_minus= 0.5 * (T_cc_xy + T_ym_v);
  Real Tz_plus = 0.5 * (T_cc_z  + T_zp_v);
  Real Tz_minus= 0.5 * (T_cc_z  + T_zm_v);

  Real inv_dx2 = 1.0 / (eps * eps);
  Real div = (Tx_plus*(p_xp-p_cc) - Tx_minus*(p_cc-p_xm)) * inv_dx2
           + (Ty_plus*(p_yp-p_cc) - Ty_minus*(p_cc-p_ym)) * inv_dx2
           + (Tz_plus*(p_zp-p_cc) - Tz_minus*(p_cc-p_zm)) * inv_dx2;

  return acc - div + res.well_source(x, y, z, true);
}

// ── TwoPhasePINNSolver3D ──────────────────────────────────────────────────

TwoPhasePINNSolver3D::TwoPhasePINNSolver3D(
    const std::vector<Index>& shared_sizes,
    const std::vector<Index>& p_branch_sizes,
    const std::vector<Index>& s_branch_sizes,
    const TwoPhaseReservoir3D& reservoir,
    Real lr)
  : model_(std::make_unique<TwoPhaseMLP3D>(
        shared_sizes, p_branch_sizes, s_branch_sizes)),
    reservoir_(reservoir),
    optimizer_(std::make_unique<Adam>(model_->parameters(), lr)),
    base_lr_(lr) {}

// ── 3D Well-region weighting ──────────────────────────────────────────────

Real TwoPhasePINNSolver3D::well_weight_3d(
    Real x, Real y, Real z,
    const std::vector<std::tuple<Real,Real,Real>>& wells) const
{
  if (well_weight_mag_ <= 0.0) return 1.0;
  Real w = 1.0;
  Real inv_2s2 = 1.0 / (2.0 * well_weight_sigma_ * well_weight_sigma_);
  for (const auto& wl : wells) {
    Real dx = x - std::get<0>(wl);
    Real dy = y - std::get<1>(wl);
    Real dz = z - std::get<2>(wl);
    Real r2 = dx*dx + dy*dy + dz*dz;
    w += well_weight_mag_ * std::exp(-r2 * inv_2s2);
  }
  return w;
}

// ── 3D IDW hard-output constraints ────────────────────────────────────────

std::pair<Real, Real> TwoPhasePINNSolver3D::constrain_p_3d(
    Real x, Real y, Real z, Real p_raw) const
{
  Real p_i = reservoir_.p_i();
  Real x_inj = reservoir_.injector_well().x;
  Real y_inj = reservoir_.injector_well().y;
  Real z_inj = reservoir_.injector_well().z;
  Real x_prod = reservoir_.producer_well().x;
  Real y_prod = reservoir_.producer_well().y;
  Real z_prod = reservoir_.producer_well().z;

  Real d_inj = std::sqrt((x - x_inj)*(x - x_inj)
                        + (y - y_inj)*(y - y_inj)
                        + (z - z_inj)*(z - z_inj));
  Real d_prod = std::sqrt((x - x_prod)*(x - x_prod)
                          + (y - y_prod)*(y - y_prod)
                          + (z - z_prod)*(z - z_prod));

  Real eps_d = 1e-12;
  Real d_sum = d_inj + d_prod + eps_d;
  Real w_inj = d_prod / d_sum;
  Real w_prod = d_inj / d_sum;

  Real p_inj_nd = p_inj_target_ / p_i;
  Real p_prod_nd = p_prod_target_ / p_i;

  Real d_prod_val = d_inj * d_prod;
  Real t_val = std::tanh(p_raw);
  Real p_c = w_inj * p_inj_nd + w_prod * p_prod_nd + d_prod_val * t_val;
  return {p_c, d_prod_val * (1.0 - t_val * t_val)};
}

std::pair<Real, Real> TwoPhasePINNSolver3D::constrain_s_3d(
    Real x, Real y, Real z, Real sg_raw) const
{
  Real x_inj = reservoir_.injector_well().x;
  Real y_inj = reservoir_.injector_well().y;
  Real z_inj = reservoir_.injector_well().z;
  Real x_prod = reservoir_.producer_well().x;
  Real y_prod = reservoir_.producer_well().y;
  Real z_prod = reservoir_.producer_well().z;

  Real d_inj = std::sqrt((x - x_inj)*(x - x_inj)
                        + (y - y_inj)*(y - y_inj)
                        + (z - z_inj)*(z - z_inj));
  Real d_prod = std::sqrt((x - x_prod)*(x - x_prod)
                          + (y - y_prod)*(y - y_prod)
                          + (z - z_prod)*(z - z_prod));

  Real eps_d = 1e-12;
  Real d_sum = d_inj + d_prod + eps_d;
  Real w_inj = d_prod / d_sum;
  Real w_prod = d_inj / d_sum;

  Real d_prod_val = d_inj * d_prod;
  Real t_val = std::tanh(sg_raw);
  Real s_c = w_inj * sg_inj_target_ + w_prod * sg_prod_target_ + d_prod_val * t_val;
  return {s_c, d_prod_val * (1.0 - t_val * t_val)};
}

// ── Training ──────────────────────────────────────────────────────────────

void TwoPhasePINNSolver3D::train(
    Index n_interior, Index n_boundary, Index n_initial,
    Index n_epochs,
    Real lambda_o, Real lambda_g,
    Real lambda_bc, Real lambda_icp, Real lambda_ics,
    Real lambda_well,
    Index verbose,
    Index rar_interval,
    Real grad_clip)
{
  Real t_min = 0.0;
  Real t_max = t_max_ > 0.0 ? t_max_ : 1000.0;
  Real eps = 1e-4;
  Real perturb_delta = 1e-6;

  // Adaptive loss balancing
  Real ema_o = 1.0, ema_g = 1.0, ema_bc = 1.0;
  Real ema_ic = 1.0, ema_well = 1.0, ema_bounds = 1.0, ema_mass = 1.0;
  Real ema_decay = 0.9;
  Real target_loss = 1.0;

  // Well locations for clustering and weighting
  std::vector<std::tuple<Real,Real,Real>> well_xyz;
  well_xyz.emplace_back(reservoir_.producer_well().x,
                        reservoir_.producer_well().y,
                        reservoir_.producer_well().z);
  well_xyz.emplace_back(reservoir_.injector_well().x,
                        reservoir_.injector_well().y,
                        reservoir_.injector_well().z);

  for (Index epoch = 0; epoch < n_epochs; ++epoch) {
    // Sigma curriculum
    if (sigma_start_xy_ > 0.0) {
      Real frac = static_cast<Real>(epoch) / static_cast<Real>(n_epochs);
      Real cur_xy = sigma_start_xy_ + (sigma_end_xy_ - sigma_start_xy_) * frac;
      Real cur_z  = sigma_start_z_  + (sigma_end_z_  - sigma_start_z_)  * frac;
      reservoir_.set_sigma_xy(cur_xy);
      reservoir_.set_sigma_z(cur_z);
    }

    // Adaptive weights with floor + cap (same as 2D: ema floor 1e-4, cap 100×)
    constexpr Real ema_floor = 1e-4;
    auto capped = [](Real w, Real lambda_init, Real cap_mult=100.0){ return std::min(w, cap_mult * lambda_init); };
    Real w_o     = capped(lambda_o * (target_loss / std::max(ema_o, ema_floor)), lambda_o);
    Real w_g     = capped(lambda_g * (target_loss / std::max(ema_g, ema_floor)), lambda_g);
    Real w_bc    = capped(lambda_bc * (target_loss / std::max(ema_bc, ema_floor)), lambda_bc);
    Real w_ic    = capped(0.5 * (lambda_icp + lambda_ics) * (target_loss / std::max(ema_ic, ema_floor)), 0.5*(lambda_icp+lambda_ics));
    Real w_well  = capped(lambda_well * (target_loss / std::max(ema_well, ema_floor)), lambda_well);
    Real w_bounds = capped(lambda_icp * (target_loss / std::max(ema_bounds, ema_floor)), lambda_icp);

    // 4D collocation: (x, y, z, t) — interior points include well-PDE + RAR
    Index n_rar = static_cast<Index>(rar_points_.size());
    Index n_sample = n_interior + n_well_pde_ * 2;
    Index n_total_interior = n_sample + n_rar;

    // Sample 4D collocation points using 2D areal + stratified z
    auto colloc_2d = (cluster_ratio_ > 0.0)
      ? sampler_.sample_with_well_refinement(
          n_total_interior, n_boundary, n_initial,
          0.0, 1.0, 0.0, 1.0, t_min, t_max,
          {{reservoir_.injector_well().x, reservoir_.injector_well().y},
           {reservoir_.producer_well().x, reservoir_.producer_well().y}},
          cluster_ratio_, cluster_sigma_xy_)
      : sampler_.sample_2d(
          n_total_interior, n_boundary, n_initial,
          0.0, 1.0, 0.0, 1.0, t_min, t_max);

    // Assign z-coordinates: stratified per layer
    Tensor interior_4d({n_total_interior, 4});
    for (Index i = 0; i < n_total_interior; ++i) {
      interior_4d.at(i, 0) = colloc_2d.interior.at(i, 0);
      interior_4d.at(i, 1) = colloc_2d.interior.at(i, 1);
      interior_4d.at(i, 2) = colloc_2d.interior.at(i, 2);
      // Stratified z: assign z by layer based on point index
      Index n_layers = reservoir_.num_layers();
      Real z_offset = static_cast<Real>(i % n_layers) / static_cast<Real>(n_layers);
      interior_4d.at(i, 3) = z_offset;
    }

    // Inject well-PDE points (hardcode well locations through time)
    for (Index w = 0; w < n_well_pde_; ++w) {
      Real tw = t_min + (static_cast<Real>(w) + 0.5)
               / static_cast<Real>(n_well_pde_) * (t_max - t_min);
      // Producer well-PDE
      interior_4d.at(w, 0) = reservoir_.producer_well().x;
      interior_4d.at(w, 1) = reservoir_.producer_well().y;
      interior_4d.at(w, 2) = reservoir_.producer_well().z;
      interior_4d.at(w, 3) = tw;
      // Injector well-PDE
      interior_4d.at(n_well_pde_ + w, 0) = reservoir_.injector_well().x;
      interior_4d.at(n_well_pde_ + w, 1) = reservoir_.injector_well().y;
      interior_4d.at(n_well_pde_ + w, 2) = reservoir_.injector_well().z;
      interior_4d.at(n_well_pde_ + w, 3) = tw;
    }

    // Overwrite last n_rar indices with RAR persistent points
    for (Index i = 0; i < n_rar; ++i) {
      Index idx = n_total_interior - n_rar + i;
      interior_4d.at(idx, 0) = rar_points_[i].x;
      interior_4d.at(idx, 1) = rar_points_[i].y;
      interior_4d.at(idx, 2) = rar_points_[i].z;
      interior_4d.at(idx, 3) = rar_points_[i].t;
    }

    // Boundary points: assign z uniformly
    Index n_boundary_total = colloc_2d.boundary.shape(0);
    Tensor boundary_4d({n_boundary_total, 4});
    for (Index i = 0; i < n_boundary_total; ++i) {
      boundary_4d.at(i, 0) = colloc_2d.boundary.at(i, 0);
      boundary_4d.at(i, 1) = colloc_2d.boundary.at(i, 1);
      boundary_4d.at(i, 2) = static_cast<Real>(i) / static_cast<Real>(n_boundary_total + 1);
      boundary_4d.at(i, 3) = colloc_2d.boundary.at(i, 2);
    }

    // Initial points
    Index n_initial_total = colloc_2d.initial.shape(0);
    Tensor initial_4d({n_initial_total, 4});
    for (Index i = 0; i < n_initial_total; ++i) {
      initial_4d.at(i, 0) = colloc_2d.initial.at(i, 0);
      initial_4d.at(i, 1) = colloc_2d.initial.at(i, 1);
      initial_4d.at(i, 2) = static_cast<Real>(i) / static_cast<Real>(n_initial_total + 1);
      initial_4d.at(i, 3) = t_min;
    }

    Real loss_o = 0.0, loss_g = 0.0;
    Real loss_well = 0.0;
    Real total_weight_sum = 0.0;

    struct EvalPt4 { Real x, y, z, t; Real grad_p, grad_s; };
    std::vector<EvalPt4> evals;

    auto add_grad = [&](Real x, Real y, Real z, Real t, Real gp, Real gs) {
      if (std::abs(gp) > 1e-15 || std::abs(gs) > 1e-15)
        evals.push_back({x, y, z, t, gp, gs});
    };

    auto nn_fn = [this](Real xp, Real yp, Real zp, Real tp) {
      return model_->forward_raw(xp, yp, zp, tp);
    };

    // ── Physics-derived well prior (3D): re-anchor the IDW constraints ──
    // Port of the 2D fix (pinn2p.cpp). The IDW anchors must come from the
    // reservoir's own well model (geometry/PVT/relperm + rates) — NOT from
    // the NN's wellblock values or from memorized FDM target constants. The
    // producer sits at the far-field reference minus the Darcy drawdown (fluid
    // properties fixed at p_i so the anchor cannot ratchet), the injector at
    // far-field plus its gas build-up; Sg anchors are the connate gas (producer)
    // and the invert-krg saturation that transmits the injected rate at a fixed
    // 0.1·p_i pressurization drawdown (injector). All anchor inputs are held
    // fixed within an epoch, so constrain_p_3d/constrain_s_3d stay a pure
    // projection and can never leak FDM reference values into training.
    if (use_idw_constraint_ && use_physics_well_prior_) {
      const Real t_mid = 0.5 * (t_min + t_max);
      const auto& pm = reservoir_.peaceman();
      const Real p_i = reservoir_.p_i();
      const Real p_far = p_i;

      auto [pp, sp] = nn_fn(reservoir_.producer_well().x,
                            reservoir_.producer_well().y,
                            reservoir_.producer_well().z, t_mid);
      auto [pi, si] = nn_fn(reservoir_.injector_well().x,
                            reservoir_.injector_well().y,
                            reservoir_.injector_well().z, t_mid);

      Real p_prod_dim = p_far;
      if (reservoir_.producer_well().control == WellControl3D::RATE) {
        Real q_RB = reservoir_.producer_well().rate * reservoir_.Bo(1.0);
        Real kro_a = reservoir_.kro(reservoir_.S_gc());
        if (kro_a < 0.5) kro_a = 0.5;
        Real WI_o = pm.WI_base * (kro_a / reservoir_.muo(1.0));
        if (WI_o > 1e-12) p_prod_dim = p_far - q_RB / WI_o;
      }

      Real p_inj_dim = p_far;
      if (reservoir_.injector_well().rate > 0.0) {
        Real q_g_RB = reservoir_.injector_well().rate * 1000.0
                    * reservoir_.Bg(pi);
        Real WI_g = pm.WI_base * (reservoir_.krg(si)
                    / (reservoir_.mug(pi) * reservoir_.Bg(pi)));
        if (WI_g > 1e-12) p_inj_dim = p_far + q_g_RB / WI_g;
      }

      const Real p_lo = 0.1 * p_i, p_hi = 3.0 * p_i;
      p_prod_dim = std::max(p_lo, std::min(p_hi, p_prod_dim));
      p_inj_dim  = std::max(p_lo, std::min(p_hi, p_inj_dim));

      const Real sgc = reservoir_.S_gc();
      const Real sor = reservoir_.S_or();
      const Real sg_max_mob = 1.0 - sor - sgc;

      sg_prod_target_ = sgc;

      Real sg_inj = sgc;
      if (reservoir_.injector_well().rate > 0.0) {
        const Real q_g_RB = reservoir_.injector_well().rate * 1000.0
                          * reservoir_.Bg(pi);
        const Real mu_g = reservoir_.mug(pi);
        const Real B_g  = reservoir_.Bg(pi);
        const Real WI_b = pm.WI_base;
        const Real dp_ref = 0.1 * p_i;
        if (WI_b > 1e-12 && dp_ref > 1e-9 && q_g_RB > 0.0) {
          const Real krg_need =
              std::min(q_g_RB * mu_g * B_g / (WI_b * dp_ref),
                       reservoir_.krg(1.0) * 0.999);
          if (krg_need > 1e-12) {
            Real lo = 0.0, hi = 1.0;
            for (int it = 0; it < 48; ++it) {
              const Real mid = 0.5 * (lo + hi);
              if (reservoir_.krg(mid) < krg_need) lo = mid;
              else                                hi = mid;
            }
            sg_inj = 0.5 * (lo + hi);
          }
        }
      }
      sg_inj_target_ = std::max(sgc, std::min(sgc + sg_max_mob, sg_inj));

      p_prod_target_ = p_prod_dim;
      p_inj_target_  = p_inj_dim;

      reservoir_.update_well_state(pp, sp, pi, si);
    }

    // ── Update well-block state for Peaceman coupling ──
    if (!use_idw_constraint_) {
      Real t_mid = 0.5 * (t_min + t_max);
      auto [pp, sp] = nn_fn(reservoir_.producer_well().x,
                            reservoir_.producer_well().y,
                            reservoir_.producer_well().z, t_mid);
      auto [pi, si] = nn_fn(reservoir_.injector_well().x,
                             reservoir_.injector_well().y,
                             reservoir_.injector_well().z, t_mid);
      reservoir_.update_well_state(pp, sp, pi, si);

      if (lambda_well > 0.0) {
        Real p_i = reservoir_.p_i();
        const auto& pm = reservoir_.peaceman();

        Real p_prod_dim = pp * p_i;
        Real kro_val = reservoir_.kro(sp);
        Real muo_val = reservoir_.muo(pp);
        Real Bo_val  = reservoir_.Bo(pp);
        Real q_RB_prod = reservoir_.producer_well().rate * Bo_val;
        Real r_op = 0.0, r_gi = 0.0;
        Real WI_o = 0.0, dp_inj = 0.0;

        if (reservoir_.producer_well().control == WellControl3D::RATE) {
          WI_o = pm.WI_base * kro_val / muo_val;
          Real dp = p_prod_dim - reservoir_.producer_well().p_wf;
          r_op = (dp > 0.0) ? (q_RB_prod - WI_o * dp) : q_RB_prod;
        }

        Real p_inj_dim = pi * p_i;
        Real krg_val = reservoir_.krg(si);
        Real mug_val = reservoir_.mug(pi);
        Real Bg_val  = reservoir_.Bg(pi);
        Real q_g_RB  = reservoir_.injector_well().rate * 1000.0 * Bg_val;

        if (reservoir_.injector_well().rate > 0.0) {
          Real WI_g = pm.WI_base * krg_val / (mug_val * Bg_val);
          dp_inj = p_inj_dim - reservoir_.injector_well().p_wf;
          r_gi = (q_g_RB > 0.0 && dp_inj > 0.0) ? (q_g_RB - WI_g * dp_inj) : 0.0;
        }

        Real norm_o = (q_RB_prod > 1e-10) ? 1.0 / q_RB_prod : 1.0;
        Real norm_g = (q_g_RB > 1e-10) ? 1.0 / q_g_RB : 1.0;
        r_op *= norm_o; r_gi *= norm_g;
        loss_well = r_op * r_op + r_gi * r_gi;

        Real pd = 1e-6;
        auto [pp2, sp2] = nn_fn(reservoir_.producer_well().x,
                                 reservoir_.producer_well().y,
                                 reservoir_.producer_well().z, t_mid);
        auto [pi2, si2] = nn_fn(reservoir_.injector_well().x,
                                 reservoir_.injector_well().y,
                                 reservoir_.injector_well().z, t_mid);
        // d(loss)/dpp
        Real Bo_p = reservoir_.Bo(pp2 + pd);
        Real q_rb_p = reservoir_.producer_well().rate * Bo_p;
        Real r_op_pp = (reservoir_.producer_well().control == WellControl3D::RATE)
          ? ((p_prod_dim + pd * p_i - reservoir_.producer_well().p_wf > 0.0)
             ? (q_rb_p * norm_o - WI_o * norm_o * (p_prod_dim + pd * p_i - reservoir_.producer_well().p_wf))
             : q_rb_p * norm_o) : 0.0;
        Real d_loss_dp_prod = ((r_op_pp * r_op_pp + r_gi * r_gi) - loss_well) / pd;
        // d(loss)/dsp
        Real kro_p = reservoir_.kro(sp2 + pd);
        Real WI_o_p = pm.WI_base * kro_p / muo_val;
        Real r_op_sp = (reservoir_.producer_well().control == WellControl3D::RATE)
          ? q_RB_prod * norm_o - WI_o_p * norm_o * (p_prod_dim - reservoir_.producer_well().p_wf)
          : 0.0;
        Real d_loss_ds_prod = ((r_op_sp * r_op_sp + r_gi * r_gi) - loss_well) / pd;
        // d(loss)/dpi
        Real Bg_p = reservoir_.Bg(pi2 + pd);
        Real q_g_p = reservoir_.injector_well().rate * 1000.0 * Bg_p;
        Real mug_p = reservoir_.mug(pi2 + pd);
        Real WI_g_p = pm.WI_base * krg_val / (mug_p * Bg_p);
        Real dp_inj_p = (pi2 + pd) * p_i - reservoir_.injector_well().p_wf;
        Real r_gi_pi = (q_g_p > 0.0 && dp_inj_p > 0.0) ? (q_g_p * norm_g - WI_g_p * norm_g * dp_inj_p) : 0.0;
        Real d_loss_dp_inj = ((r_op * r_op + r_gi_pi * r_gi_pi) - loss_well) / pd;
        // d(loss)/dsi
        Real krg_s = reservoir_.krg(si2 + pd);
        Real WI_g_s = pm.WI_base * krg_s / (mug_val * Bg_val);
        Real r_gi_si = (q_g_RB > 0.0) ? (q_g_RB * norm_g - WI_g_s * norm_g * dp_inj) : 0.0;
        Real d_loss_ds_inj = ((r_op * r_op + r_gi_si * r_gi_si) - loss_well) / pd;

        add_grad(reservoir_.producer_well().x, reservoir_.producer_well().y,
                 reservoir_.producer_well().z, t_mid,
                 w_well * d_loss_dp_prod, w_well * d_loss_ds_prod);
        add_grad(reservoir_.injector_well().x, reservoir_.injector_well().y,
                 reservoir_.injector_well().z, t_mid,
                 w_well * d_loss_dp_inj, w_well * d_loss_ds_inj);
      }
    }

    // ── PDE residual loss ───────────────────────────────────────────────
    for (Index i = 0; i < n_total_interior; ++i) {
      Real x = interior_4d.at(i, 0);
      Real y = interior_4d.at(i, 1);
      Real z = interior_4d.at(i, 2);
      Real t = interior_4d.at(i, 3);

      auto cc  = nn_fn(x, y, z, t);
      auto tp  = nn_fn(x, y, z, t + eps);
      auto xp  = nn_fn(x + eps, y, z, t);
      auto xm  = nn_fn(x - eps, y, z, t);
      auto yp  = nn_fn(x, y + eps, z, t);
      auto ym  = nn_fn(x, y - eps, z, t);
      auto zp  = nn_fn(x, y, z + eps, t);
      auto zm  = nn_fn(x, y, z - eps, t);

      struct Pt { Real x, y, z, t; } stencil[8] = {
        {x, y, z, t}, {x, y, z, t+eps},
        {x+eps, y, z, t}, {x-eps, y, z, t},
        {x, y+eps, z, t}, {x, y-eps, z, t},
        {x, y, z+eps, t}, {x, y, z-eps, t}
      };
      Real pv_raw[8] = {cc.first, tp.first, xp.first, xm.first,
                        yp.first, ym.first, zp.first, zm.first};
      Real sv_raw[8] = {cc.second, tp.second, xp.second, xm.second,
                        yp.second, ym.second, zp.second, zm.second};

      Real pv[8], sv[8], dcdp[8], dcds[8];
      if (use_idw_constraint_) {
        for (int si = 0; si < 8; ++si) {
          auto [pc, dp] = constrain_p_3d(stencil[si].x, stencil[si].y,
                                         stencil[si].z, pv_raw[si]);
          auto [sc, ds] = constrain_s_3d(stencil[si].x, stencil[si].y,
                                         stencil[si].z, sv_raw[si]);
          pv[si] = pc; sv[si] = sc; dcdp[si] = dp; dcds[si] = ds;
        }
      } else {
        for (int si = 0; si < 8; ++si) {
          pv[si] = pv_raw[si]; sv[si] = sv_raw[si];
          dcdp[si] = 1.0; dcds[si] = 1.0;
        }
      }

      Real r_o = eval_oil_residual_3d(
        pv[0], pv[1], pv[2], pv[3], pv[4], pv[5], pv[6], pv[7],
        sv[0], sv[1], sv[2], sv[3], sv[4], sv[5], sv[6], sv[7],
        x, y, z, reservoir_, eps);
      Real r_g = eval_gas_residual_3d(
        pv[0], pv[1], pv[2], pv[3], pv[4], pv[5], pv[6], pv[7],
        sv[0], sv[1], sv[2], sv[3], sv[4], sv[5], sv[6], sv[7],
        x, y, z, reservoir_, eps);

      Real w = well_weight_3d(x, y, z, well_xyz);
      total_weight_sum += w;
      loss_o += w * r_o * r_o;
      loss_g += w * r_g * r_g;

      // Finite-difference gradients through residual
      for (int si = 0; si < 8; ++si) {
        Real pv_p[8]; std::copy(pv, pv+8, pv_p); pv_p[si] += perturb_delta;
        Real r_o_p = eval_oil_residual_3d(
          pv_p[0], pv_p[1], pv_p[2], pv_p[3], pv_p[4], pv_p[5], pv_p[6], pv_p[7],
          sv[0], sv[1], sv[2], sv[3], sv[4], sv[5], sv[6], sv[7],
          x, y, z, reservoir_, eps);
        Real r_g_p = eval_gas_residual_3d(
          pv_p[0], pv_p[1], pv_p[2], pv_p[3], pv_p[4], pv_p[5], pv_p[6], pv_p[7],
          sv[0], sv[1], sv[2], sv[3], sv[4], sv[5], sv[6], sv[7],
          x, y, z, reservoir_, eps);
        Real dr_o_dp = (r_o_p - r_o) / perturb_delta;
        Real dr_g_dp = (r_g_p - r_g) / perturb_delta;

        Real sv_p[8]; std::copy(sv, sv+8, sv_p); sv_p[si] += perturb_delta;
        Real r_o_s = eval_oil_residual_3d(
          pv[0], pv[1], pv[2], pv[3], pv[4], pv[5], pv[6], pv[7],
          sv_p[0], sv_p[1], sv_p[2], sv_p[3], sv_p[4], sv_p[5], sv_p[6], sv_p[7],
          x, y, z, reservoir_, eps);
        Real r_g_s = eval_gas_residual_3d(
          pv[0], pv[1], pv[2], pv[3], pv[4], pv[5], pv[6], pv[7],
          sv_p[0], sv_p[1], sv_p[2], sv_p[3], sv_p[4], sv_p[5], sv_p[6], sv_p[7],
          x, y, z, reservoir_, eps);
        Real dr_o_ds = (r_o_s - r_o) / perturb_delta;
        Real dr_g_ds = (r_g_s - r_g) / perturb_delta;

        Real gp = 2.0 * w * (w_o * r_o * dr_o_dp + w_g * r_g * dr_g_dp);
        Real gs = 2.0 * w * (w_o * r_o * dr_o_ds + w_g * r_g * dr_g_ds);
        add_grad(stencil[si].x, stencil[si].y, stencil[si].z, stencil[si].t,
                 gp * dcdp[si], gs * dcds[si]);
      }
    }

    Real inv_nw = total_weight_sum > 0.0 ? 1.0 / total_weight_sum : 1.0;
    loss_o *= inv_nw;
    loss_g *= inv_nw;
    for (auto& ep : evals) {
      ep.grad_p *= inv_nw;
      ep.grad_s *= inv_nw;
    }

    // ── Boundary loss (6 faces) ────────────────────────────────────────
    Real loss_bc = 0.0;
    Real inv_nb = n_boundary_total > 0
      ? 1.0 / static_cast<Real>(n_boundary_total) : 0.0;

    for (Index i = 0; i < n_boundary_total; ++i) {
      Real x = boundary_4d.at(i, 0);
      Real y = boundary_4d.at(i, 1);
      Real z = boundary_4d.at(i, 2);
      Real t = boundary_4d.at(i, 3);

      auto nn_p = [this](Real xp, Real yp, Real zp, Real tp) {
        Real raw = model_->forward_raw(xp, yp, zp, tp).first;
        if (use_idw_constraint_)
          return constrain_p_3d(xp, yp, zp, raw).first;
        return raw;
      };
      Real bc_val = reservoir_.compute_bc_residual_3d(x, y, z, t, nn_p);
      loss_bc += bc_val * bc_val;

      Real dL2 = (2.0 * inv_nb) * bc_val;
      Real cd = 1.0;
      if (use_idw_constraint_)
        cd = constrain_p_3d(x, y, z, model_->forward_raw(x, y, z, t).first).second;
      add_grad(x, y, z, t, w_bc * dL2 * cd, 0.0);
    }

    // ── Initial condition loss ─────────────────────────────────────────
    Real loss_ic = 0.0;
    Real inv_ni = n_initial_total > 0
      ? 1.0 / static_cast<Real>(n_initial_total) : 0.0;

    for (Index i = 0; i < n_initial_total; ++i) {
      Real x = initial_4d.at(i, 0);
      Real y = initial_4d.at(i, 1);
      Real z = initial_4d.at(i, 2);

      Real p_ic, s_ic, dcdp_ic, dcds_ic;
      if (use_idw_constraint_) {
        auto raw = model_->forward_raw(x, y, z, 0.0);
        auto [pc, dp] = constrain_p_3d(x, y, z, raw.first);
        auto [sc, ds] = constrain_s_3d(x, y, z, raw.second);
        p_ic = pc; s_ic = sc; dcdp_ic = dp; dcds_ic = ds;
      } else {
        auto raw = model_->forward_raw(x, y, z, 0.0);
        p_ic = raw.first; s_ic = raw.second;
        dcdp_ic = 1.0; dcds_ic = 1.0;
      }
      Real r_icp = p_ic - 1.0;
      Real r_ics = s_ic - 0.0;
      loss_ic += r_icp * r_icp + r_ics * r_ics;

      Real dLp = (2.0 * inv_ni) * r_icp * dcdp_ic;
      Real dLs = (2.0 * inv_ni) * r_ics * dcds_ic;
      add_grad(x, y, z, 0.0, w_ic * dLp, w_ic * dLs);
    }

    // ── Saturation/pressure bounds ─────────────────────────────────────
    Real loss_bounds = 0.0;
    {
      Real pw_min = 0.75;
      Real Sg_max = 0.80;
      Index n_bnd_pts = 10;
      Real inv_nbnd = 1.0 / static_cast<Real>(n_bnd_pts);

      for (Index i = 0; i < n_bnd_pts; ++i) {
        Real tw = t_min + (static_cast<Real>(i) + 0.5)
                 / static_cast<Real>(n_bnd_pts) * (t_max - t_min);

        for (const auto& w : well_xyz) {
          Real wx = std::get<0>(w), wy = std::get<1>(w), wz = std::get<2>(w);
          auto raw = nn_fn(wx, wy, wz, tw);
          Real pp = raw.first, sp = raw.second;
          Real dcdp = 1.0, dcds = 1.0;
          if (use_idw_constraint_) {
            auto [pc, dp] = constrain_p_3d(wx, wy, wz, raw.first);
            auto [sc, ds] = constrain_s_3d(wx, wy, wz, raw.second);
            pp = pc; sp = sc; dcdp = dp; dcds = ds;
          }

          if (pp < pw_min) {
            Real r = pp - pw_min;
            loss_bounds += r * r;
            add_grad(wx, wy, wz, tw, w_bounds * 2.0 * r * inv_nbnd * dcdp, 0.0);
          }
          if (sp < 0.0) {
            loss_bounds += sp * sp;
            add_grad(wx, wy, wz, tw, 0.0, w_bounds * 2.0 * sp * inv_nbnd * dcds);
          }
          if (sp > Sg_max) {
            Real r = sp - Sg_max;
            loss_bounds += r * r;
            add_grad(wx, wy, wz, tw, 0.0, w_bounds * 2.0 * r * inv_nbnd * dcds);
          }
        }
      }
    }

    // ── Global mass conservation constraint ──────────────────────────
    Real loss_mass = 0.0;
    if (lambda_mass_conservation_ > 0.0 && n_total_interior > 0) {
      struct PtData4 { Real x, y, z, t, p, sg, dcdp, dcds, Bo, Bg, Rs; };
      std::vector<PtData4> pt_data;
      pt_data.reserve(static_cast<std::size_t>(n_total_interior));
      Real mass_o_sum = 0.0, mass_g_sum = 0.0, t_sum = 0.0, phi_sum = 0.0;

      for (Index i = 0; i < n_total_interior; ++i) {
        Real x = interior_4d.at(i, 0);
        Real y = interior_4d.at(i, 1);
        Real z = interior_4d.at(i, 2);
        Real t = interior_4d.at(i, 3);

        auto raw = nn_fn(x, y, z, t);
        Real p_raw = raw.first, s_raw = raw.second;
        Real dcdp = 1.0, dcds = 1.0;
        if (use_idw_constraint_) {
          auto [pc, dp] = constrain_p_3d(x, y, z, p_raw);
          auto [sc, ds] = constrain_s_3d(x, y, z, s_raw);
          p_raw = pc; s_raw = sc; dcdp = dp; dcds = ds;
        }
        Real phi_z = reservoir_.phi(x, y, z);
        Real Bo = reservoir_.Bo(p_raw);
        Real Bg = reservoir_.Bg(p_raw);
        Real Rs = reservoir_.Rs(p_raw);
        Real inv_Bo = 1.0 / Bo;
        Real so = 1.0 - s_raw;
        mass_o_sum += phi_z * so * inv_Bo;
        mass_g_sum += phi_z * (s_raw / Bg + Rs * so * inv_Bo);
        t_sum += t;
        phi_sum += phi_z;
        pt_data.push_back({x, y, z, t, p_raw, s_raw, dcdp, dcds, Bo, Bg, Rs});
      }

      Real inv_N = 1.0 / static_cast<Real>(n_total_interior);
      Real mass_o_avg = mass_o_sum * inv_N;
      Real mass_g_avg = mass_g_sum * inv_N;
      Real t_avg = t_sum * inv_N;
      Real phi_avg = phi_sum * inv_N;

      Real mass_o_init = phi_avg / reservoir_.Bo(1.0);
      Real mass_g_init = phi_avg * reservoir_.Rs(1.0) / reservoir_.Bo(1.0);

      Real px = reservoir_.producer_well().x;
      Real py = reservoir_.producer_well().y;
      Real pz = reservoir_.producer_well().z;
      Real ix = reservoir_.injector_well().x;
      Real iy = reservoir_.injector_well().y;
      Real iz = reservoir_.injector_well().z;
      auto [pp_mid, sp_mid] = nn_fn(px, py, pz, 0.5 * t_avg);
      auto [pi_mid, si_mid] = nn_fn(ix, iy, iz, 0.5 * t_avg);
      if (use_idw_constraint_) {
        pp_mid = constrain_p_3d(px, py, pz, pp_mid).first;
        pi_mid = constrain_p_3d(ix, iy, iz, pi_mid).first;
      }
      Real vol = reservoir_.L() * reservoir_.L() * reservoir_.H_total();
      Real prod_rate = reservoir_.producer_well().rate;
      Real inj_rate  = reservoir_.injector_well().rate;
      Real cum_oil = prod_rate * reservoir_.Bo(pp_mid) / vol * t_avg;
      Real cum_gas = inj_rate * 1000.0 * reservoir_.Bg(pi_mid) / vol * t_avg;

      Real r_o = (mass_o_avg - mass_o_init + cum_oil) / mass_o_init;
      Real r_g = (mass_g_avg - mass_g_init - cum_gas) / mass_g_init;
      loss_mass = r_o * r_o + r_g * r_g;

      Real dL_o_dr = 2.0 * r_o / mass_o_init;
      Real dL_g_dr = 2.0 * r_g / mass_g_init;
      Real delta = 1e-6;

      for (const auto& pt : pt_data) {
        Real Bo_p = reservoir_.Bo(pt.p + delta);
        Real Bg_p = reservoir_.Bg(pt.p + delta);
        Real Rs_p = reservoir_.Rs(pt.p + delta);
        Real dBo_dp = (Bo_p - pt.Bo) / delta;
        Real dBg_dp = (Bg_p - pt.Bg) / delta;
        Real dRs_dp = (Rs_p - pt.Rs) / delta;
        Real inv_Bo = 1.0 / pt.Bo;
        Real so = 1.0 - pt.sg;
        Real phi_z = reservoir_.phi(pt.x, pt.y, pt.z);

        Real dm_o_dp = -phi_z * so * dBo_dp * inv_Bo * inv_Bo;
        Real dm_o_ds = -phi_z * inv_Bo;
        Real dm_g_dp = phi_z * (-pt.sg * dBg_dp / (pt.Bg * pt.Bg) + dRs_dp * so * inv_Bo - pt.Rs * so * dBo_dp * inv_Bo * inv_Bo);
        Real dm_g_ds = phi_z * (1.0 / pt.Bg - pt.Rs * inv_Bo);

        Real gp = inv_N * (dL_o_dr * dm_o_dp + dL_g_dr * dm_g_dp);
        Real gs = inv_N * (dL_o_dr * dm_o_ds + dL_g_dr * dm_g_ds);
        add_grad(pt.x, pt.y, pt.z, pt.t,
                 lambda_mass_conservation_ * gp * pt.dcdp,
                 lambda_mass_conservation_ * gs * pt.dcds);
      }
    }

    // ── Total loss ─────────────────────────────────────────────────────
    Real total_loss = w_o * loss_o + w_g * loss_g
                    + w_bc * loss_bc
                    + w_ic * loss_ic
                    + w_bounds * loss_bounds
                    + w_well * loss_well
                    + lambda_mass_conservation_ * loss_mass;

    // Update running EMAs
    ema_o     = ema_decay * ema_o     + (1.0 - ema_decay) * loss_o;
    ema_g     = ema_decay * ema_g     + (1.0 - ema_decay) * loss_g;
    ema_bc    = ema_decay * ema_bc    + (1.0 - ema_decay) * loss_bc;
    ema_ic    = ema_decay * ema_ic    + (1.0 - ema_decay) * loss_ic;
    ema_well  = ema_decay * ema_well  + (1.0 - ema_decay) * loss_well;
    ema_bounds = ema_decay * ema_bounds + (1.0 - ema_decay) * loss_bounds;
    ema_mass  = ema_decay * ema_mass  + (1.0 - ema_decay) * loss_mass;

    if (epoch_cb_)
      epoch_cb_(static_cast<int>(epoch), loss_o, loss_g, loss_bc, loss_ic, loss_bounds, total_loss);

    // ── RAR: add high-residual 4D points ───────────────────────────────
    if (rar_interval > 0 && epoch % rar_interval == 0 && epoch < n_epochs - 1) {
      Index n_candidates = std::max<Index>(n_interior / 10, 50);
      Index n_add = std::max<Index>(n_candidates / 10, 5);

      // Cap total RAR points
      Index n_current_rar = static_cast<Index>(rar_points_.size());
      if (n_current_rar + n_add > max_rar_points_)
        n_add = std::max<Index>(max_rar_points_ - n_current_rar, 0);
      if (n_add == 0) {}

      if (n_add > 0) {
        auto pool_2d = (cluster_ratio_ > 0.0)
          ? sampler_.sample_with_well_refinement(
              n_candidates, 0, 0, 0.0, 1.0, 0.0, 1.0, t_min, t_max,
              {{reservoir_.injector_well().x, reservoir_.injector_well().y},
               {reservoir_.producer_well().x, reservoir_.producer_well().y}},
              cluster_ratio_, cluster_sigma_xy_)
          : sampler_.sample_2d(
              n_candidates, 0, 0, 0.0, 1.0, 0.0, 1.0, t_min, t_max);

        struct Cand4 { Real x, y, z, t; Real r; };
        std::vector<Cand4> cands;
        cands.reserve(static_cast<std::size_t>(n_candidates));

        for (Index ci = 0; ci < n_candidates; ++ci) {
          Real xc = pool_2d.interior.at(ci, 0);
          Real yc = pool_2d.interior.at(ci, 1);
          Real tc = pool_2d.interior.at(ci, 2);
          Real zc = static_cast<Real>(ci % reservoir_.num_layers())
                  / static_cast<Real>(reservoir_.num_layers());

          auto cc  = nn_fn(xc, yc, zc, tc);
          auto tp  = nn_fn(xc, yc, zc, tc + eps);
          auto xp  = nn_fn(xc + eps, yc, zc, tc);
          auto xm  = nn_fn(xc - eps, yc, zc, tc);
          auto yp  = nn_fn(xc, yc + eps, zc, tc);
          auto ym  = nn_fn(xc, yc - eps, zc, tc);
          auto zp  = nn_fn(xc, yc, zc + eps, tc);
          auto zm  = nn_fn(xc, yc, zc - eps, tc);

          Real pv[8] = {cc.first, tp.first, xp.first, xm.first,
                        yp.first, ym.first, zp.first, zm.first};
          Real sv[8] = {cc.second, tp.second, xp.second, xm.second,
                        yp.second, ym.second, zp.second, zm.second};
          if (use_idw_constraint_) {
            for (int si = 0; si < 8; ++si) {
              pv[si] = constrain_p_3d(xc, yc, zc, pv[si]).first;
              sv[si] = constrain_s_3d(xc, yc, zc, sv[si]).first;
            }
          }

          Real r_o = eval_oil_residual_3d(
            pv[0], pv[1], pv[2], pv[3], pv[4], pv[5], pv[6], pv[7],
            sv[0], sv[1], sv[2], sv[3], sv[4], sv[5], sv[6], sv[7],
            xc, yc, zc, reservoir_, eps);
          Real r_g = eval_gas_residual_3d(
            pv[0], pv[1], pv[2], pv[3], pv[4], pv[5], pv[6], pv[7],
            sv[0], sv[1], sv[2], sv[3], sv[4], sv[5], sv[6], sv[7],
            xc, yc, zc, reservoir_, eps);
          cands.push_back({xc, yc, zc, tc, std::abs(r_o) + std::abs(r_g)});
        }

        std::sort(cands.begin(), cands.end(),
                  [](const Cand4& a, const Cand4& b) { return a.r > b.r; });
        for (Index ci = 0; ci < n_add && ci < static_cast<Index>(cands.size()); ++ci)
          rar_points_.push_back({cands[ci].x, cands[ci].y, cands[ci].z, cands[ci].t});
      }
    }

    // ── Cosine LR schedule ─────────────────────────────────────────────
    if (cosine_decay_) {
      Real frac = static_cast<Real>(epoch) / static_cast<Real>(n_epochs);
      Real lr = cosine_lr_min_ratio_ * base_lr_
              + 0.5 * (1.0 - cosine_lr_min_ratio_) * base_lr_
                * (1.0 + std::cos(M_PI * frac));
      optimizer_->set_lr(lr);
    }

    // ── Backward pass ──────────────────────────────────────────────────
    model_->zero_grad();
    for (auto& ep : evals) {
      model_->forward_raw(ep.x, ep.y, ep.z, ep.t);
      model_->backward_raw(ep.grad_p, ep.grad_s);
    }

    // Gradient clipping
    if (grad_clip > 0.0) {
      Real norm = 0.0;
      for (auto& p : model_->parameters())
        norm += p->grad() * p->grad();
      norm = std::sqrt(norm + 1e-30);
      if (norm > grad_clip) {
        Real scale = grad_clip / norm;
        for (auto& p : model_->parameters())
          p->set_grad(p->grad() * scale);
      }
    }

    optimizer_->step();

    if (verbose > 0 && epoch % verbose == 0) {
      std::cout << std::setprecision(6)
                << "[3D] Epoch " << epoch
                << " | total=" << total_loss
                << " oil=" << loss_o << " gas=" << loss_g
                << " bc=" << loss_bc << " ic=" << loss_ic
                << " well=" << loss_well
                << " bnd=" << loss_bounds
                << " mass=" << loss_mass
                << " (wo=" << w_o << " wic=" << w_ic
                << " wwell=" << w_well << ")"
                << " rar=" << n_rar
                << std::endl;
    }
  }
}

std::pair<Real, Real> TwoPhasePINNSolver3D::predict(Real x, Real y, Real z, Real t) {
  auto [p_raw, s_raw] = model_->forward_raw(x, y, z, t);
  if (use_idw_constraint_) {
    return {constrain_p_3d(x, y, z, p_raw).first,
            constrain_s_3d(x, y, z, s_raw).first};
  }
  return {p_raw, s_raw};
}

} // namespace haql