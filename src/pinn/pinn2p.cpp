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

// ── Residual helpers ─────────────────────────────────────────────────────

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

// ── Well-region weighting ────────────────────────────────────────────────

Real TwoPhasePINNSolver::well_weight(
    Real x, Real y,
    const std::vector<std::pair<Real,Real>>& wells) const
{
  if (well_weight_mag_ <= 0.0) return 1.0;
  Real w = 1.0;
  Real inv_2s2 = 1.0 / (2.0 * well_weight_sigma_ * well_weight_sigma_);
  for (const auto& wl : wells) {
    Real dx = x - wl.first;
    Real dy = y - wl.second;
    Real r2 = dx*dx + dy*dy;
    w += well_weight_mag_ * std::exp(-r2 * inv_2s2);
  }
  return w;
}

// ── Peaceman well-equation residuals ─────────────────────────────────────
//
// For a rate-controlled oil producer:
//   r_o  = q_o * Bo(p) - WI_base * kro(Sg)/(muo(p)) * (p*p_i - pwf)
// The rate q_o [STB/day] converted to RB/day via Bo, compared against
// Peaceman's prediction for the same pressure drop.
//
// For a rate-controlled gas injector:
//   r_g  = q_g*1000*Bg(p) - WI_base * krg(Sg)/(mug(p)) * (p_well - p*p_i)
//
// These residuals are zero when the Peaceman well model is consistent with
// the NN's prediction at the well location.

void TwoPhasePINNSolver::compute_peaceman_residuals(
    Real p_prod, Real Sg_prod,
    Real p_inj, Real Sg_inj,
    Real& r_oil_prod, Real& r_gas_prod,
    Real& r_oil_inj, Real& r_gas_inj) const
{
  Real p_i = reservoir_.p_i();
  const auto& pm = reservoir_.peaceman();

  // ── Producer (oil) ──────────────────────────────────────────────────
  Real p_dim = p_prod * p_i;
  Real kro_val = reservoir_.kro(Sg_prod);
  Real muo_val = reservoir_.muo(p_prod);
  Real Bo_val  = reservoir_.Bo(p_prod);
  Real q_RB_prod = reservoir_.producer_well().rate * Bo_val;

  if (reservoir_.producer_well().control == WellControl::RATE) {
    // Peaceman eq: q_RB = WI_base * kro/(muo) * (p_dim - pwf)
    Real WI_o = pm.WI_base * kro_val / muo_val;
    Real dp = p_dim - reservoir_.producer_well().p_wf;
    r_oil_prod = (dp > 0.0) ? (q_RB_prod - WI_o * dp) : q_RB_prod;
  } else {
    r_oil_prod = 0.0;
  }
  r_gas_prod = 0.0;

  // ── Injector (gas) ─────────────────────────────────────────────────
  Real p_inj_dim = p_inj * p_i;
  Real krg_val = reservoir_.krg(Sg_inj);
  Real mug_val = reservoir_.mug(p_inj);
  Real Bg_val  = reservoir_.Bg(p_inj);
  Real q_g_RB  = reservoir_.injector_well().rate * 1000.0 * Bg_val;

  if (reservoir_.injector_well().rate > 0.0) {
    // Gas injector: gas goes INTO reservoir → p_well > p_block
    // q_g_RB = WI_base * krg/(mug*Bg) * (p_well - p_inj_dim)
    // For rate-controlled injector, we don't know p_well. Instead ensure
    // the injection rate matches Peaceman for SOME positive p_well - p_block.
    // This is automatically satisfied if source term is correctly applied
    // in the PDE. The residual is set to zero for rate control since the
    // source term alone determines the well-block pressure.
    Real WI_g = pm.WI_base * krg_val / (mug_val * Bg_val);
    Real p_g_RB_pred = WI_g * (p_inj_dim - reservoir_.injector_well().p_wf);
    r_oil_inj = 0.0;
    r_gas_inj = (q_g_RB > 0.0) ? (q_g_RB - p_g_RB_pred) : 0.0;
  } else {
    r_oil_inj = 0.0;
    r_gas_inj = 0.0;
  }
}

// ── Training ────────────────────────────────────────────────────────────

void TwoPhasePINNSolver::train(
    Index n_interior, Index n_boundary, Index n_initial,
    Index n_epochs,
    Real lambda_o, Real lambda_g,
    Real lambda_bc, Real lambda_icp, Real lambda_ics,
    Real lambda_well,
    Index verbose)
{
  Real t_min = 0.0;
  Real t_max = t_max_ > 0.0 ? t_max_ : 1000.0;
  Real eps = 1e-4;
  Real perturb_delta = 1e-6;

  // ── Adaptive loss balancing ───────────────────────────────────────
  // Running EMA of each loss component. Each is initialized to 1.0 so
  // the first epoch uses the user-provided lambdas as-is. After each
  // epoch, the effective lambda is scaled so every component contributes
  // ~target_loss to the total.
  Real ema_o = 1.0, ema_g = 1.0, ema_bc = 1.0;
  Real ema_ic = 1.0, ema_well = 1.0, ema_bounds = 1.0;
  Real ema_decay = 0.9;
  Real target_loss = 1.0;

  std::vector<std::pair<Real,Real>> well_xy;
  well_xy.emplace_back(reservoir_.producer_well().x,
                       reservoir_.producer_well().y);
  well_xy.emplace_back(reservoir_.injector_well().x,
                       reservoir_.injector_well().y);

  for (Index epoch = 0; epoch < n_epochs; ++epoch) {
    if (sigma_start_ > 0.0 && sigma_end_ >= 0.0) {
      Real frac = static_cast<Real>(epoch) / static_cast<Real>(n_epochs);
      Real cur_sigma = sigma_start_ + (sigma_end_ - sigma_start_) * frac;
      reservoir_.set_sigma(cur_sigma);
    }

    // ── Adaptive weights (user lambda * inverse EMA) ─────────────────
    Real w_o     = lambda_o * (target_loss / ema_o);
    Real w_g     = lambda_g * (target_loss / ema_g);
    Real w_bc    = lambda_bc * (target_loss / ema_bc);
    Real w_ic    = 0.5 * (lambda_icp + lambda_ics) * (target_loss / ema_ic);
    Real w_well  = lambda_well * (target_loss / ema_well);
    Real w_bounds = lambda_icp * (target_loss / ema_bounds);

    Index n_total_interior = n_interior + n_well_pde_ * 2;
    auto colloc = (cluster_ratio_ > 0.0 && !well_xy.empty())
      ? sampler_.sample_with_well_refinement(
          n_total_interior, n_boundary, n_initial,
          0.0, 1.0, 0.0, 1.0, t_min, t_max,
          well_xy, cluster_ratio_, cluster_sigma_)
      : sampler_.sample_2d(
          n_total_interior, n_boundary, n_initial,
          0.0, 1.0, 0.0, 1.0, t_min, t_max);

    // ── Well PDE collocation: overwrite points at well locations ──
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
    Real loss_well = 0.0;
    Real total_weight_sum = 0.0;

    struct EvalPt { Real x, y, t; Real grad_p, grad_s; };
    std::vector<EvalPt> evals;

    auto add_grad = [&](Real x, Real y, Real t, Real gp, Real gs) {
      if (std::abs(gp) > 1e-15 || std::abs(gs) > 1e-15)
        evals.push_back({x, y, t, gp, gs});
    };

    auto nn_fn = [this](Real xp, Real yp, Real tp) {
      return model_->forward_raw(xp, yp, tp);
    };

    // ── Update well-block state at mid-time for Peaceman coupling ──
    if (!use_idw_constraint_) {
      Real t_mid = 0.5 * (t_min + t_max);
      auto [pp, sp] = nn_fn(reservoir_.producer_well().x,
                            reservoir_.producer_well().y, t_mid);
      auto [pi, si] = nn_fn(reservoir_.injector_well().x,
                             reservoir_.injector_well().y, t_mid);
      reservoir_.update_well_state(pp, sp, pi);

      // ── Peaceman well-equation loss (skipped when IDW active) ──
      if (lambda_well > 0.0) {
        Real r_op, r_gp, r_oi, r_gi;
        compute_peaceman_residuals(pp, sp, pi, si, r_op, r_gp, r_oi, r_gi);
        Real q_o_ref = reservoir_.producer_well().rate * reservoir_.Bo(pp);
        Real q_g_ref = reservoir_.injector_well().rate * 1000.0 * reservoir_.Bg(pi);
        Real norm_o = (q_o_ref > 1e-10) ? 1.0 / q_o_ref : 1.0;
        Real norm_g = (q_g_ref > 1e-10) ? 1.0 / q_g_ref : 1.0;
        r_op *= norm_o;
        r_oi *= norm_o;
        r_gp *= norm_g;
        r_gi *= norm_g;

        loss_well = r_op * r_op + r_gp * r_gp + r_oi * r_oi + r_gi * r_gi;

        Real pd = 1e-6;
        auto [pp2, _] = nn_fn(reservoir_.producer_well().x,
                               reservoir_.producer_well().y, t_mid);
        auto [pi2, _i] = nn_fn(reservoir_.injector_well().x,
                                reservoir_.injector_well().y, t_mid);

        Real r_op2, r_gp2, r_oi2, r_gi2;
        compute_peaceman_residuals(pp2 + pd, sp, pi2, si, r_op2, r_gp2, r_oi2, r_gi2);
        r_op2 *= norm_o; r_gp2 *= norm_g; r_oi2 *= norm_o; r_gi2 *= norm_g;
        Real dr_well_dp_prod = ((r_op2*r_op2+r_gp2*r_gp2+r_oi2*r_oi2+r_gi2*r_gi2) - loss_well) / pd;

        compute_peaceman_residuals(pp2, sp + pd, pi2, si, r_op2, r_gp2, r_oi2, r_gi2);
        r_op2 *= norm_o; r_gp2 *= norm_g; r_oi2 *= norm_o; r_gi2 *= norm_g;
        Real dr_well_ds_prod = ((r_op2*r_op2+r_gp2*r_gp2+r_oi2*r_oi2+r_gi2*r_gi2) - loss_well) / pd;

        compute_peaceman_residuals(pp2, sp, pi2 + pd, si, r_op2, r_gp2, r_oi2, r_gi2);
        r_op2 *= norm_o; r_gp2 *= norm_g; r_oi2 *= norm_o; r_gi2 *= norm_g;
        Real dr_well_dp_inj = ((r_op2*r_op2+r_gp2*r_gp2+r_oi2*r_oi2+r_gi2*r_gi2) - loss_well) / pd;

        compute_peaceman_residuals(pp2, sp, pi2, si + pd, r_op2, r_gp2, r_oi2, r_gi2);
        r_op2 *= norm_o; r_gp2 *= norm_g; r_oi2 *= norm_o; r_gi2 *= norm_g;
        Real dr_well_ds_inj = ((r_op2*r_op2+r_gp2*r_gp2+r_oi2*r_oi2+r_gi2*r_gi2) - loss_well) / pd;

        add_grad(reservoir_.producer_well().x, reservoir_.producer_well().y, t_mid,
                 w_well * dr_well_dp_prod, w_well * dr_well_ds_prod);
        add_grad(reservoir_.injector_well().x, reservoir_.injector_well().y, t_mid,
                 w_well * dr_well_dp_inj, w_well * dr_well_ds_inj);
      }
    }

    // ── PDE residual loss ───────────────────────────────────────────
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
      Real pv_raw[6] = {cc.first, tp.first, xp.first, xm.first, yp.first, ym.first};
      Real sv_raw[6] = {cc.second, tp.second, xp.second, xm.second, yp.second, ym.second};

      Real pv[6], sv[6], dcdp[6], dcds[6];
      if (use_idw_constraint_) {
        for (int si = 0; si < 6; ++si) {
          auto [pc, dp] = constrain_p(stencil[si].x, stencil[si].y, pv_raw[si]);
          auto [sc, ds] = constrain_s(stencil[si].x, stencil[si].y, sv_raw[si]);
          pv[si] = pc; sv[si] = sc; dcdp[si] = dp; dcds[si] = ds;
        }
      } else {
        for (int si = 0; si < 6; ++si) {
          pv[si] = pv_raw[si]; sv[si] = sv_raw[si];
          dcdp[si] = 1.0; dcds[si] = 1.0;
        }
      }

      Real r_o = eval_oil_residual(pv[0], pv[1], pv[2], pv[3], pv[4], pv[5],
                                    sv[0], sv[1], sv[2], sv[3], sv[4], sv[5],
                                    x, y, reservoir_, eps);
      Real r_g = eval_gas_residual(pv[0], pv[1], pv[2], pv[3], pv[4], pv[5],
                                    sv[0], sv[1], sv[2], sv[3], sv[4], sv[5],
                                    x, y, reservoir_, eps);

      Real w = well_weight(x, y, well_xy);
      total_weight_sum += w;
      loss_o += w * r_o * r_o;
      loss_g += w * r_g * r_g;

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

        Real gp = 2.0 * w * (w_o * r_o * dr_o_dp + w_g * r_g * dr_g_dp);
        Real gs = 2.0 * w * (w_o * r_o * dr_o_ds + w_g * r_g * dr_g_ds);
        add_grad(stencil[si].x, stencil[si].y, stencil[si].t,
                 gp * dcdp[si], gs * dcds[si]);
      }
    }

    // Normalise PDE loss and gradients by total weight
    Real inv_nw = total_weight_sum > 0.0 ? 1.0 / total_weight_sum : 1.0;
    loss_o *= inv_nw;
    loss_g *= inv_nw;
    for (auto& ep : evals) {
      ep.grad_p *= inv_nw;
      ep.grad_s *= inv_nw;
    }

    // ── Boundary loss ───────────────────────────────────────────────
    Real loss_bc = 0.0;
    Real inv_nb = colloc.boundary.shape(0) > 0
      ? 1.0 / static_cast<Real>(colloc.boundary.shape(0)) : 0.0;

    for (Index i = 0; i < colloc.boundary.shape(0); ++i) {
      Real x = colloc.boundary.at(i, 0);
      Real y = colloc.boundary.at(i, 1);
      Real t = colloc.boundary.at(i, 2);

      auto nn_p = [this](Real xp, Real yp, Real tp) {
        Real raw = model_->forward_raw(xp, yp, tp).first;
        if (use_idw_constraint_)
          return constrain_p(xp, yp, raw).first;
        return raw;
      };
      Real bc_val = reservoir_.compute_bc_residual(x, y, t, nn_p);
      loss_bc += bc_val * bc_val;

      Real dL2 = (2.0 * inv_nb) * bc_val;
      Real cd = 1.0;
      if (use_idw_constraint_)
        cd = constrain_p(x, y, model_->forward_raw(x, y, t).first).second;
      add_grad(x, y, t, w_bc * dL2 * cd, 0.0);
    }

    // ── Initial condition loss ───────────────────────────────────────
    Real loss_ic = 0.0;
    Real inv_ni = n_initial > 0
      ? 1.0 / static_cast<Real>(n_initial) : 0.0;

    for (Index i = 0; i < n_initial; ++i) {
      Real x = colloc.initial.at(i, 0);
      Real y = colloc.initial.at(i, 1);

      Real p_ic, s_ic, dcdp_ic, dcds_ic;
      if (use_idw_constraint_) {
        auto raw = model_->forward_raw(x, y, 0.0);
        auto [pc, dp] = constrain_p(x, y, raw.first);
        auto [sc, ds] = constrain_s(x, y, raw.second);
        p_ic = pc; s_ic = sc; dcdp_ic = dp; dcds_ic = ds;
      } else {
        auto raw = model_->forward_raw(x, y, 0.0);
        p_ic = raw.first; s_ic = raw.second;
        dcdp_ic = 1.0; dcds_ic = 1.0;
      }
      Real r_icp = p_ic - 1.0;
      Real r_ics = s_ic - 0.0;
      loss_ic += r_icp * r_icp + r_ics * r_ics;

      Real dLp = (2.0 * inv_ni) * r_icp * dcdp_ic;
      Real dLs = (2.0 * inv_ni) * r_ics * dcds_ic;
      add_grad(x, y, 0.0, w_ic * dLp, w_ic * dLs);
    }

    // ── Saturation/pressure bounds (soft constraint) ─────────────────
    Real loss_bounds = 0.0;
    {
      // Keep pressure above 3600 psi (~0.75 dimensionless) to stay in PVT range
      Real pw_min = 0.75;
      Real Sg_max = 0.80;
      Index n_bnd_pts = 10;
      Real inv_nbnd = 1.0 / static_cast<Real>(n_bnd_pts);

      for (Index i = 0; i < n_bnd_pts; ++i) {
        Real tw = t_min + (static_cast<Real>(i) + 0.5)
                 / static_cast<Real>(n_bnd_pts) * (t_max - t_min);

        for (const auto& w : well_xy) {
          auto raw = nn_fn(w.first, w.second, tw);
          Real pp = raw.first, sp = raw.second;
          Real dcdp = 1.0, dcds = 1.0;
          if (use_idw_constraint_) {
            auto [pc, dp] = constrain_p(w.first, w.second, raw.first);
            auto [sc, ds] = constrain_s(w.first, w.second, raw.second);
            pp = pc; sp = sc; dcdp = dp; dcds = ds;
          }

          if (pp < pw_min) {
            Real r = pp - pw_min;
            loss_bounds += r * r;
            add_grad(w.first, w.second, tw, w_bounds * 2.0 * r * inv_nbnd * dcdp, 0.0);
          }
          if (sp < 0.0) {
            loss_bounds += sp * sp;
            add_grad(w.first, w.second, tw, 0.0, w_bounds * 2.0 * sp * inv_nbnd * dcds);
          }
          if (sp > Sg_max) {
            Real r = sp - Sg_max;
            loss_bounds += r * r;
            add_grad(w.first, w.second, tw, 0.0, w_bounds * 2.0 * r * inv_nbnd * dcds);
          }
        }
      }
    }

    // ── Global mass conservation constraint ─────────────────────────
    //
    // Integral balance: ∫ φSo/Bo dA ≈ φ/Bo(p₀) - q_o_RB/(h·L²)·t   (oil)
    //                   ∫ φ(Sg/Bg+Rs·So/Bo) dA ≈ φ·Rs(p₀)/Bo(p₀) + q_g_RB/(h·L²)·t
    // Gradients computed analytically (no extra NN forward passes).
    Real loss_mass = 0.0;
    if (lambda_mass_conservation_ > 0.0 && n_total_interior > 0) {
      // First pass: compute averages and cache point data
      struct PtData { Real x, y, t, p, sg, dcdp, dcds, Bo, Bg, Rs; };
      std::vector<PtData> pt_data;
      pt_data.reserve(static_cast<std::size_t>(n_total_interior));
      Real mass_o_sum = 0.0, mass_g_sum = 0.0, t_sum = 0.0;

      for (Index i = 0; i < n_total_interior; ++i) {
        Real x = colloc.interior.at(i, 0);
        Real y = colloc.interior.at(i, 1);
        Real t = colloc.interior.at(i, 2);
        auto raw = nn_fn(x, y, t);
        Real p_raw = raw.first, s_raw = raw.second;
        Real dcdp = 1.0, dcds = 1.0;
        if (use_idw_constraint_) {
          auto [pc, dp] = constrain_p(x, y, p_raw);
          auto [sc, ds] = constrain_s(x, y, s_raw);
          p_raw = pc; s_raw = sc; dcdp = dp; dcds = ds;
        }
        Real Bo = reservoir_.Bo(p_raw);
        Real Bg = reservoir_.Bg(p_raw);
        Real Rs = reservoir_.Rs(p_raw);
        Real inv_Bo = 1.0 / Bo;
        Real so = 1.0 - s_raw;
        mass_o_sum += reservoir_.phi() * so * inv_Bo;
        mass_g_sum += reservoir_.phi() * (s_raw / Bg + Rs * so * inv_Bo);
        t_sum += t;
        pt_data.push_back({x, y, t, p_raw, s_raw, dcdp, dcds, Bo, Bg, Rs});
      }

      Real inv_N = 1.0 / static_cast<Real>(n_total_interior);
      Real mass_o_avg = mass_o_sum * inv_N;
      Real mass_g_avg = mass_g_sum * inv_N;
      Real t_avg = t_sum * inv_N;

      Real mass_o_init = reservoir_.phi() / reservoir_.Bo(1.0);
      Real mass_g_init = reservoir_.phi() * reservoir_.Rs(1.0) / reservoir_.Bo(1.0);

      // Well rates for cumulative production
      Real px = reservoir_.producer_well().x;
      Real py = reservoir_.producer_well().y;
      Real ix = reservoir_.injector_well().x;
      Real iy = reservoir_.injector_well().y;
      auto [pp_mid, sp_mid] = nn_fn(px, py, 0.5 * t_avg);
      auto [pi_mid, si_mid] = nn_fn(ix, iy, 0.5 * t_avg);
      if (use_idw_constraint_) {
        pp_mid = constrain_p(px, py, pp_mid).first;
        pi_mid = constrain_p(ix, iy, pi_mid).first;
      }
      Real hL2 = reservoir_.h() * reservoir_.L() * reservoir_.L();
      Real prod_rate = reservoir_.producer_well().rate;
      Real inj_rate  = reservoir_.injector_well().rate;
      Real cum_oil = prod_rate * reservoir_.Bo(pp_mid) / hL2 * t_avg;
      Real cum_gas = inj_rate * 1000.0 * reservoir_.Bg(pi_mid) / hL2 * t_avg;

      Real r_o = (mass_o_avg - mass_o_init + cum_oil) / mass_o_init;
      Real r_g = (mass_g_avg - mass_g_init - cum_gas) / mass_g_init;
      loss_mass = r_o * r_o + r_g * r_g;

      Real dL_o_dr = 2.0 * r_o / mass_o_init;
      Real dL_g_dr = 2.0 * r_g / mass_g_init;

      // Analytical per-point gradients (finite diff for PVT derivatives)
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

        Real dm_o_dp = -reservoir_.phi() * so * dBo_dp * inv_Bo * inv_Bo;
        Real dm_o_ds = -reservoir_.phi() * inv_Bo;
        Real dm_g_dp = reservoir_.phi() * (
            -pt.sg * dBg_dp / (pt.Bg * pt.Bg)
            + dRs_dp * so * inv_Bo
            - pt.Rs * so * dBo_dp * inv_Bo * inv_Bo);
        Real dm_g_ds = reservoir_.phi() * (1.0 / pt.Bg - pt.Rs * inv_Bo);

        Real gp = inv_N * (dL_o_dr * dm_o_dp + dL_g_dr * dm_g_dp);
        Real gs = inv_N * (dL_o_dr * dm_o_ds + dL_g_dr * dm_g_ds);
        add_grad(pt.x, pt.y, pt.t,
                 lambda_mass_conservation_ * gp * pt.dcdp,
                 lambda_mass_conservation_ * gs * pt.dcds);
      }
    }

    // ── Total loss ──────────────────────────────────────────────────
    Real total_loss = w_o * loss_o + w_g * loss_g
                    + w_bc * loss_bc
                    + w_ic * loss_ic
                    + w_bounds * loss_bounds
                    + w_well * loss_well
                    + lambda_mass_conservation_ * loss_mass;

    // ── Update running EMAs for adaptive weighting ───────────────────
    ema_o     = ema_decay * ema_o     + (1.0 - ema_decay) * loss_o;
    ema_g     = ema_decay * ema_g     + (1.0 - ema_decay) * loss_g;
    ema_bc    = ema_decay * ema_bc    + (1.0 - ema_decay) * loss_bc;
    ema_ic    = ema_decay * ema_ic    + (1.0 - ema_decay) * loss_ic;
    ema_well  = ema_decay * ema_well  + (1.0 - ema_decay) * loss_well;
    ema_bounds = ema_decay * ema_bounds + (1.0 - ema_decay) * loss_bounds;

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
                << " well=" << loss_well
                << " bnd=" << loss_bounds
                << " (wo=" << w_o << " wic=" << w_ic
                << " wwell=" << w_well << ")"
                << std::endl;
    }
  }
}

// ── IDW hard-output constraints ──────────────────────────────────────────

std::pair<Real, Real> TwoPhasePINNSolver::constrain_p(
    Real x, Real y, Real p_raw) const
{
  Real p_i = reservoir_.p_i();
  Real x_inj = reservoir_.injector_well().x;
  Real y_inj = reservoir_.injector_well().y;
  Real x_prod = reservoir_.producer_well().x;
  Real y_prod = reservoir_.producer_well().y;

  Real d_inj = std::sqrt((x - x_inj)*(x - x_inj) + (y - y_inj)*(y - y_inj));
  Real d_prod = std::sqrt((x - x_prod)*(x - x_prod) + (y - y_prod)*(y - y_prod));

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

std::pair<Real, Real> TwoPhasePINNSolver::constrain_s(
    Real x, Real y, Real sg_raw) const
{
  Real x_inj = reservoir_.injector_well().x;
  Real y_inj = reservoir_.injector_well().y;
  Real x_prod = reservoir_.producer_well().x;
  Real y_prod = reservoir_.producer_well().y;

  Real d_inj = std::sqrt((x - x_inj)*(x - x_inj) + (y - y_inj)*(y - y_inj));
  Real d_prod = std::sqrt((x - x_prod)*(x - x_prod) + (y - y_prod)*(y - y_prod));

  Real eps_d = 1e-12;
  Real d_sum = d_inj + d_prod + eps_d;
  Real w_inj = d_prod / d_sum;
  Real w_prod = d_inj / d_sum;

  Real d_prod_val = d_inj * d_prod;
  Real t_val = std::tanh(sg_raw);
  Real s_c = w_inj * sg_inj_target_ + w_prod * sg_prod_target_ + d_prod_val * t_val;
  return {s_c, d_prod_val * (1.0 - t_val * t_val)};
}

std::pair<Real, Real> TwoPhasePINNSolver::predict(Real x, Real y, Real t) {
  auto [p_raw, s_raw] = model_->forward_raw(x, y, t);
  if (use_idw_constraint_) {
    return {constrain_p(x, y, p_raw).first,
            constrain_s(x, y, s_raw).first};
  }
  return {p_raw, s_raw};
}

} // namespace haql
