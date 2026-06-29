#include "haql/pinn/pinn2p.h"
#include <cmath>
#include <iomanip>
#include <iostream>

namespace haql {

// ── TwoPhaseMLP ──────────────────────────────────────────────────────────

TwoPhaseMLP::TwoPhaseMLP(
    const std::vector<Index>& shared_sizes,
    const std::vector<Index>& p_branch_sizes,
    const std::vector<Index>& s_branch_sizes)
  : shared_sizes_(shared_sizes),
    p_sizes_(p_branch_sizes),
    s_sizes_(s_branch_sizes)
{
  if (shared_sizes.size() < 2)
    throw std::invalid_argument("TwoPhaseMLP: shared_sizes needs >= 2");
  if (p_branch_sizes.size() < 2)
    throw std::invalid_argument("TwoPhaseMLP: p_branch_sizes needs >= 2");
  if (s_branch_sizes.size() < 2)
    throw std::invalid_argument("TwoPhaseMLP: s_branch_sizes needs >= 2");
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

std::pair<Real, Real> TwoPhaseMLP::forward_raw(Real x, Real y, Real t) {
  std::vector<Real> current = {x, y, t};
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

void TwoPhaseMLP::backward_raw(Real dL_dp, Real dL_dSg) {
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

std::vector<ValuePtr> TwoPhaseMLP::parameters() {
  std::vector<ValuePtr> all;
  for (auto& l : shared_layers_) { auto& p = l->parameters(); all.insert(all.end(), p.begin(), p.end()); }
  for (auto& l : p_branch_) { auto& p = l->parameters(); all.insert(all.end(), p.begin(), p.end()); }
  for (auto& l : s_branch_) { auto& p = l->parameters(); all.insert(all.end(), p.begin(), p.end()); }
  return all;
}

void TwoPhaseMLP::zero_grad() {
  for (auto& p : parameters()) p->set_grad(0.0);
}

// ── Residual helpers (same API as before) ───────────────────────────────

static Real eval_oil_residual(
    Real p_cc, Real p_tp, Real p_xp, Real p_xm, Real p_yp, Real p_ym,
    Real s_cc, Real s_tp, Real s_xp, Real s_xm, Real s_yp, Real s_ym,
    Real x, Real y,
    const TwoPhaseReservoir& res, Real eps)
{
  Real so_cc = 1.0 - s_cc;
  Real so_tp = 1.0 - s_tp;
  Real acc_cc = res.phi() * so_cc / res.Bo(p_cc);
  Real acc_tp = res.phi() * so_tp / res.Bo(p_tp);
  Real acc = (acc_tp - acc_cc) / eps;

  auto T = [&](Real xp, Real yp, Real pp, Real sp) {
    return res.flux_scale() * res.nd_permeability(xp, yp)
         * res.kro(sp) / (res.muo(pp) * res.Bo(pp));
  };
  Real T_cc = T(x, y, p_cc, s_cc);
  Real T_xp = T(x+eps, y, p_xp, s_xp);
  Real T_xm = T(x-eps, y, p_xm, s_xm);
  Real T_yp = T(x, y+eps, p_yp, s_yp);
  Real T_ym = T(x, y-eps, p_ym, s_ym);

  Real Tx_plus = 0.5 * (T_cc + T_xp);
  Real Tx_minus= 0.5 * (T_cc + T_xm);
  Real Ty_plus = 0.5 * (T_cc + T_yp);
  Real Ty_minus= 0.5 * (T_cc + T_ym);

  Real inv_dx2 = 1.0 / (eps * eps);
  Real div = (Tx_plus*(p_xp-p_cc) - Tx_minus*(p_cc-p_xm)) * inv_dx2
           + (Ty_plus*(p_yp-p_cc) - Ty_minus*(p_cc-p_ym)) * inv_dx2;

  return acc - div + res.well_source(x, y, false);
}

static Real eval_gas_residual(
    Real p_cc, Real p_tp, Real p_xp, Real p_xm, Real p_yp, Real p_ym,
    Real s_cc, Real s_tp, Real s_xp, Real s_xm, Real s_yp, Real s_ym,
    Real x, Real y,
    const TwoPhaseReservoir& res, Real eps)
{
  Real so_cc = 1.0 - s_cc;
  Real so_tp = 1.0 - s_tp;
  Real acc_cc = res.phi() * (s_cc / res.Bg(p_cc) + res.Rs(p_cc) * so_cc / res.Bo(p_cc));
  Real acc_tp = res.phi() * (s_tp / res.Bg(p_tp) + res.Rs(p_tp) * so_tp / res.Bo(p_tp));
  Real acc = (acc_tp - acc_cc) / eps;

  auto T = [&](Real xp, Real yp, Real pp, Real sp) {
    Real k_v = res.nd_permeability(xp, yp);
    return res.flux_scale() * (
        k_v * res.krg(sp) / (res.mug(pp) * res.Bg(pp))
      + res.Rs(pp) * k_v * res.kro(sp) / (res.muo(pp) * res.Bo(pp)));
  };
  Real T_cc = T(x, y, p_cc, s_cc);
  Real T_xp = T(x+eps, y, p_xp, s_xp);
  Real T_xm = T(x-eps, y, p_xm, s_xm);
  Real T_yp = T(x, y+eps, p_yp, s_yp);
  Real T_ym = T(x, y-eps, p_ym, s_ym);

  Real Tx_plus = 0.5 * (T_cc + T_xp);
  Real Tx_minus= 0.5 * (T_cc + T_xm);
  Real Ty_plus = 0.5 * (T_cc + T_yp);
  Real Ty_minus= 0.5 * (T_cc + T_ym);

  Real inv_dx2 = 1.0 / (eps * eps);
  Real div = (Tx_plus*(p_xp-p_cc) - Tx_minus*(p_cc-p_xm)) * inv_dx2
           + (Ty_plus*(p_yp-p_cc) - Ty_minus*(p_cc-p_ym)) * inv_dx2;

  return acc - div + res.well_source(x, y, true);
}

// ── Hard pressure constraint via IDW + residual mask ─────────────────────
// p(x,y,t) = (d_p·p_inj + d_i·p_prod) / (d_i + d_p) + d_i·d_p·tanh(p_raw)
std::pair<Real, Real> TwoPhasePINNSolver::apply_pressure_constraint(
    Real x, Real y, Real p_raw) const {
  Real dx_i = x - reservoir_.injector_well().x;
  Real dy_i = y - reservoir_.injector_well().y;
  Real d_i = std::sqrt(dx_i*dx_i + dy_i*dy_i);
  Real dx_p = x - reservoir_.producer_well().x;
  Real dy_p = y - reservoir_.producer_well().y;
  Real d_p = std::sqrt(dx_p*dx_p + dy_p*dy_p);
  Real p_i_val = reservoir_.p_i();
  Real p_inj_nd = well_p_inj_target_ / p_i_val;
  Real p_prod_nd = well_p_prod_target_ / p_i_val;

  Real denom = d_i + d_p;
  Real p_bkg = (denom > 1e-15)
    ? (d_p * p_inj_nd + d_i * p_prod_nd) / denom
    : 0.5 * (p_inj_nd + p_prod_nd);
  Real d_product = d_i * d_p;

  Real max_correction_nd = 500.0 / p_i_val;
  Real th = std::tanh(p_raw);
  Real constrained = p_bkg + d_product * max_correction_nd * th;
  Real d_constrained_dpraw = d_product * max_correction_nd * (1.0 - th * th);
  return {constrained, d_constrained_dpraw};
}

// ── Hard saturation constraint via IDW + residual mask ──────────────────
std::pair<Real, Real> TwoPhasePINNSolver::apply_saturation_constraint(
    Real x, Real y, Real s_raw) const {
  Real dx_i = x - reservoir_.injector_well().x;
  Real dy_i = y - reservoir_.injector_well().y;
  Real d_i = std::sqrt(dx_i*dx_i + dy_i*dy_i);
  Real dx_p = x - reservoir_.producer_well().x;
  Real dy_p = y - reservoir_.producer_well().y;
  Real d_p = std::sqrt(dx_p*dx_p + dy_p*dy_p);

  Real denom = d_i + d_p;
  Real sg_bkg = (denom > 1e-15)
    ? (d_p * sg_inj_target_ + d_i * sg_prod_target_) / denom
    : 0.5 * (sg_inj_target_ + sg_prod_target_);
  Real d_product = d_i * d_p;

  Real max_correction = 0.2;
  Real th = std::tanh(s_raw);
  Real constrained = sg_bkg + d_product * max_correction * th;
  Real d_constrained_dsraw = d_product * max_correction * (1.0 - th * th);
  return {constrained, d_constrained_dsraw};
}

// ── TwoPhasePINNSolver ──────────────────────────────────────────────────

TwoPhasePINNSolver::TwoPhasePINNSolver(
    const std::vector<Index>& shared_sizes,
    const std::vector<Index>& p_branch_sizes,
    const std::vector<Index>& s_branch_sizes,
    const TwoPhaseReservoir& reservoir,
    Real lr)
  : model_(std::make_unique<TwoPhaseMLP>(
        shared_sizes, p_branch_sizes, s_branch_sizes)),
    reservoir_(reservoir),
    optimizer_(std::make_unique<Adam>(model_->parameters(), lr)) {}

void TwoPhasePINNSolver::train(
    Index n_interior, Index n_boundary, Index n_initial,
    Index n_epochs,
    Real lambda_o, Real lambda_g,
    Real lambda_bc, Real lambda_icp, Real lambda_ics,
    Index verbose)
{
  Real t_min = 0.0;
  Real t_max = t_max_ > 0.0 ? t_max_ : 1000.0;
  Real eps = 1e-4;
  Real perturb_delta = 1e-6;

  // Build well list for adaptive collocation
  std::vector<std::pair<Real,Real>> well_xy;
  well_xy.emplace_back(reservoir_.producer_well().x,
                       reservoir_.producer_well().y);
  well_xy.emplace_back(reservoir_.injector_well().x,
                       reservoir_.injector_well().y);

    for (Index epoch = 0; epoch < n_epochs; ++epoch) {
      // ── Curriculum sigma ──────────────────────────────────────────────
      if (sigma_start_ > 0.0 && sigma_end_ >= 0.0) {
        Real frac = static_cast<Real>(epoch) / static_cast<Real>(n_epochs);
        Real cur_sigma = sigma_start_ + (sigma_end_ - sigma_start_) * frac;
        reservoir_.set_sigma(cur_sigma);
      }

      // ── Adaptive collocation ──────────────────────────────────────────
      Index n_total_interior = n_interior + n_well_pde_ * 2;
      auto colloc = (cluster_ratio_ > 0.0 && !well_xy.empty())
        ? sampler_.sample_with_well_refinement(
            n_total_interior, n_boundary, n_initial,
            0.0, 1.0, 0.0, 1.0, t_min, t_max,
            well_xy, cluster_ratio_, cluster_sigma_)
        : sampler_.sample_2d(
            n_total_interior, n_boundary, n_initial,
            0.0, 1.0, 0.0, 1.0, t_min, t_max);

      // ── Well PDE collocation: overwrite points at exactly well locations ──
      for (Index w = 0; w < n_well_pde_; ++w) {
        Real tw = t_min + (static_cast<Real>(w) + 0.5)
                 / static_cast<Real>(n_well_pde_) * (t_max - t_min);
        colloc.interior.at(w, 0) = reservoir_.producer_well().x;
        colloc.interior.at(w, 1) = reservoir_.producer_well().y;
        colloc.interior.at(w, 2) = tw;
        colloc.interior.at(n_well_pde_ + w, 0) = reservoir_.injector_well().x;
        colloc.interior.at(n_well_pde_ + w, 1) = reservoir_.injector_well().y;
        colloc.interior.at(n_well_pde_ + w, 2) = tw;
      }

      Real loss_o = 0.0, loss_g = 0.0;
      Real inv_n = 1.0 / static_cast<Real>(n_total_interior);

    struct EvalPt { Real x, y, t; Real grad_p, grad_s; };
    std::vector<EvalPt> evals;

    auto add_grad = [&](Real x, Real y, Real t, Real gp, Real gs) {
      if (std::abs(gp) > 1e-15 || std::abs(gs) > 1e-15)
        evals.push_back({x, y, t, gp, gs});
    };

    auto nn_fn = [this](Real xp, Real yp, Real tp) {
      return model_->forward_raw(xp, yp, tp);
    };

    // Update well-block state at mid-time for Peaceman coupling
    {
      Real t_mid = 0.5 * (t_min + t_max);
      auto [pp_raw, sp] = nn_fn(reservoir_.producer_well().x,
                                reservoir_.producer_well().y, t_mid);
      auto [pi_raw, si] = nn_fn(reservoir_.injector_well().x,
                                 reservoir_.injector_well().y, t_mid);
      (void)si;
      Real pp = has_well_targets_ ? apply_pressure_constraint(
          reservoir_.producer_well().x, reservoir_.producer_well().y, pp_raw).first : pp_raw;
      Real pi = has_well_targets_ ? apply_pressure_constraint(
          reservoir_.injector_well().x, reservoir_.injector_well().y, pi_raw).first : pi_raw;
      if (has_well_targets_)
        sp = apply_saturation_constraint(
            reservoir_.producer_well().x, reservoir_.producer_well().y, sp).first;
      reservoir_.update_well_state(pp, sp, pi);
    }

    // ── PDE residual loss ───────────────────────────────────────────────
    for (Index i = 0; i < n_total_interior; ++i) {
      Real x = colloc.interior.at(i, 0);
      Real y = colloc.interior.at(i, 1);
      Real t = colloc.interior.at(i, 2);

      auto cc  = nn_fn(x, y, t);
      auto tp  = nn_fn(x, y, t + eps);
      auto xp  = nn_fn(x + eps, y, t);
      auto xm  = nn_fn(x - eps, y, t);
      auto yp  = nn_fn(x, y + eps, t);
      auto ym  = nn_fn(x, y - eps, t);

      struct Pt { Real x, y, t; } stencil[6] = {
        {x, y, t}, {x, y, t+eps},
        {x+eps, y, t}, {x-eps, y, t},
        {x, y+eps, t}, {x, y-eps, t}
      };
      Real pv[6] = {cc.first, tp.first, xp.first, xm.first, yp.first, ym.first};
      Real sv[6] = {cc.second, tp.second, xp.second, xm.second, yp.second, ym.second};
      Real dp_dpraw[6] = {1,1,1,1,1,1};
      Real ds_dsraw[6] = {1,1,1,1,1,1};
      if (has_well_targets_) {
        for (int si2 = 0; si2 < 6; ++si2) {
          auto [pc, dcdpr] = apply_pressure_constraint(
              stencil[si2].x, stencil[si2].y, pv[si2]);
          pv[si2] = pc;
          dp_dpraw[si2] = dcdpr;
          auto [sc, dcdsr] = apply_saturation_constraint(
              stencil[si2].x, stencil[si2].y, sv[si2]);
          sv[si2] = sc;
          ds_dsraw[si2] = dcdsr;
        }
      }

      Real r_o = eval_oil_residual(pv[0], pv[1], pv[2], pv[3], pv[4], pv[5],
                                    sv[0], sv[1], sv[2], sv[3], sv[4], sv[5],
                                    x, y, reservoir_, eps);
      Real r_g = eval_gas_residual(pv[0], pv[1], pv[2], pv[3], pv[4], pv[5],
                                    sv[0], sv[1], sv[2], sv[3], sv[4], sv[5],
                                    x, y, reservoir_, eps);
      loss_o += r_o * r_o;
      loss_g += r_g * r_g;

      for (int si = 0; si < 6; ++si) {
        Real pv_p[6]; std::copy(pv, pv+6, pv_p); pv_p[si] += perturb_delta;
        Real r_o_p = eval_oil_residual(pv_p[0], pv_p[1], pv_p[2], pv_p[3], pv_p[4], pv_p[5],
                                        sv[0], sv[1], sv[2], sv[3], sv[4], sv[5],
                                        x, y, reservoir_, eps);
        Real r_g_p = eval_gas_residual(pv_p[0], pv_p[1], pv_p[2], pv_p[3], pv_p[4], pv_p[5],
                                        sv[0], sv[1], sv[2], sv[3], sv[4], sv[5],
                                        x, y, reservoir_, eps);
        Real dr_o_dp = (r_o_p - r_o) / perturb_delta;
        Real dr_g_dp = (r_g_p - r_g) / perturb_delta;

        Real sv_p[6]; std::copy(sv, sv+6, sv_p); sv_p[si] += perturb_delta;
        Real r_o_s = eval_oil_residual(pv[0], pv[1], pv[2], pv[3], pv[4], pv[5],
                                        sv_p[0], sv_p[1], sv_p[2], sv_p[3], sv_p[4], sv_p[5],
                                        x, y, reservoir_, eps);
        Real r_g_s = eval_gas_residual(pv[0], pv[1], pv[2], pv[3], pv[4], pv[5],
                                        sv_p[0], sv_p[1], sv_p[2], sv_p[3], sv_p[4], sv_p[5],
                                        x, y, reservoir_, eps);
        Real dr_o_ds = (r_o_s - r_o) / perturb_delta;
        Real dr_g_ds = (r_g_s - r_g) / perturb_delta;

        Real gp = 2.0 * inv_n * (lambda_o * r_o * dr_o_dp + lambda_g * r_g * dr_g_dp);
        Real gs = 2.0 * inv_n * (lambda_o * r_o * dr_o_ds + lambda_g * r_g * dr_g_ds);
        gp *= dp_dpraw[si];
        gs *= ds_dsraw[si];
        add_grad(stencil[si].x, stencil[si].y, stencil[si].t, gp, gs);
      }
    }

    // ── Boundary loss ───────────────────────────────────────────────────
    Real loss_bc = 0.0;
    Real inv_nb = colloc.boundary.shape(0) > 0
      ? 1.0 / static_cast<Real>(colloc.boundary.shape(0)) : 0.0;

    for (Index i = 0; i < colloc.boundary.shape(0); ++i) {
      Real x = colloc.boundary.at(i, 0);
      Real y = colloc.boundary.at(i, 1);
      Real t = colloc.boundary.at(i, 2);

      auto nn_p = [this](Real xp, Real yp, Real tp) {
        auto [p_raw, _] = model_->forward_raw(xp, yp, tp);
        if (has_well_targets_)
          return apply_pressure_constraint(xp, yp, p_raw).first;
        return p_raw;
      };
      Real bc_val = reservoir_.compute_bc_residual(x, y, t, nn_p);
      loss_bc += bc_val * bc_val;

      Real p_raw_bc = model_->forward_raw(x, y, t).first;
      Real dp_dpraw_bc = has_well_targets_
        ? apply_pressure_constraint(x, y, p_raw_bc).second : 1.0;
      Real dL = (2.0 * inv_nb) * bc_val * dp_dpraw_bc;
      add_grad(x, y, t, dL, 0.0);
    }

    // ── Initial condition loss ───────────────────────────────────────────
    Real loss_ic = 0.0;
    Real inv_ni = n_initial > 0
      ? 1.0 / static_cast<Real>(n_initial) : 0.0;

    for (Index i = 0; i < n_initial; ++i) {
      Real x = colloc.initial.at(i, 0);
      Real y = colloc.initial.at(i, 1);

      auto [p_ic_raw, s_ic_raw] = model_->forward_raw(x, y, 0.0);
      Real p_ic = p_ic_raw;
      Real s_ic = s_ic_raw;
      Real dp_dpraw_ic = 1.0;
      Real ds_dsraw_ic = 1.0;
      if (has_well_targets_) {
        auto [pc, dcd] = apply_pressure_constraint(x, y, p_ic_raw);
        p_ic = pc;
        dp_dpraw_ic = dcd;
        auto [sc, dcd2] = apply_saturation_constraint(x, y, s_ic_raw);
        s_ic = sc;
        ds_dsraw_ic = dcd2;
      }
      Real r_icp = p_ic - 1.0;
      Real r_ics = s_ic - 0.0;
      loss_ic += r_icp * r_icp + r_ics * r_ics;

      Real dLp = (2.0 * inv_ni) * r_icp * dp_dpraw_ic;
      Real dLs = (2.0 * inv_ni) * r_ics * ds_dsraw_ic;
      add_grad(x, y, 0.0, dLp, dLs);
    }

    // ── Saturation bounds (soft constraint) ─────────────────────────────
    Real loss_bounds = 0.0;
    {
      Real pw_min = 0.01;
      Real Sg_max = 0.80;
      Index n_bnd_pts = 10;
      Real inv_nbnd = 1.0 / static_cast<Real>(n_bnd_pts);

      for (Index i = 0; i < n_bnd_pts; ++i) {
        Real tw = t_min + (static_cast<Real>(i) + 0.5)
                 / static_cast<Real>(n_bnd_pts) * (t_max - t_min);

        for (const auto& w : well_xy) {
          auto [pp_raw, sp_raw] = nn_fn(w.first, w.second, tw);
          Real pp = pp_raw;
          Real sp = sp_raw;
          Real ds_dsraw_bnd = 1.0;
          if (has_well_targets_) {
            pp = apply_pressure_constraint(w.first, w.second, pp_raw).first;
            auto [sc, dcd] = apply_saturation_constraint(w.first, w.second, sp_raw);
            sp = sc;
            ds_dsraw_bnd = dcd;
          }

          if (pp < pw_min) {
            Real r = pp - pw_min;
            loss_bounds += r * r;
            add_grad(w.first, w.second, tw, 2.0 * r * inv_nbnd, 0.0);
          }
          if (sp < 0.0) {
            loss_bounds += sp * sp;
            add_grad(w.first, w.second, tw, 0.0, 2.0 * sp * inv_nbnd * ds_dsraw_bnd);
          }
          if (sp > Sg_max) {
            Real r = sp - Sg_max;
            loss_bounds += r * r;
            add_grad(w.first, w.second, tw, 0.0, 2.0 * r * inv_nbnd * ds_dsraw_bnd);
          }
        }
      }
    }

    Real total_loss = lambda_o * loss_o + lambda_g * loss_g
                    + lambda_bc * loss_bc
                    + lambda_icp * loss_ic + lambda_ics * loss_ic
                    + lambda_icp * loss_bounds;

    if (epoch_cb_)
      epoch_cb_(static_cast<int>(epoch), loss_o, loss_g, loss_bc, loss_ic, loss_bounds, total_loss);

    model_->zero_grad();
    for (auto& ep : evals) {
      model_->forward_raw(ep.x, ep.y, ep.t);
      model_->backward_raw(ep.grad_p, ep.grad_s);
    }
    optimizer_->step();

    if (verbose > 0 && epoch % verbose == 0) {
      std::cout << std::setprecision(6)
                << "Epoch " << epoch
                << " | total=" << total_loss
                << " oil=" << loss_o << " gas=" << loss_g
                << " bc=" << loss_bc << " ic=" << loss_ic
                << " bnd=" << loss_bounds
                << std::endl;
    }
  }
}

std::pair<Real, Real> TwoPhasePINNSolver::predict(Real x, Real y, Real t) {
  auto [p_raw, s_raw] = model_->forward_raw(x, y, t);
  if (has_well_targets_) {
    p_raw = apply_pressure_constraint(x, y, p_raw).first;
    s_raw = apply_saturation_constraint(x, y, s_raw).first;
  }
  return {p_raw, s_raw};
}

} // namespace haql