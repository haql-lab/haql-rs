#include "haql/pinn/pinn2p.h"
#include "haql/io/history_data.h"
#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_map>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#include <iomanip>
#include <iostream>
#ifdef _OPENMP
#include <omp.h>
#endif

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
  Real s_raw = s_current.empty() ? 0.0 : s_current[0];
  last_s_raw_ = s_raw;
  Real s_out = 1.0 / (1.0 + std::exp(-s_raw)); // hard [0,1] via sigmoid
  return {p_out, s_out};
}

void TwoPhaseMLP::backward_raw(Real dL_dp, Real dL_dSg) {
  std::vector<Real> s_grad = {dL_dSg};
  // Hard sigmoid derivative for Sg output head [0,1]
  {
    Real sig = 1.0 / (1.0 + std::exp(-last_s_raw_));
    s_grad[0] *= sig * (1.0 - sig);
  }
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
  for (auto& l : shared_layers_) l->zero_grad_raw();
  for (auto& l : p_branch_) l->zero_grad_raw();
  for (auto& l : s_branch_) l->zero_grad_raw();
}

std::unique_ptr<TwoPhaseMLP> TwoPhaseMLP::clone() const {
  auto c = std::make_unique<TwoPhaseMLP>(shared_sizes_, p_sizes_, s_sizes_);
  c->sync_raw_from(*this);
  return c;
}

void TwoPhaseMLP::sync_raw_from(const TwoPhaseMLP& master) {
  for (Index i = 0; i < static_cast<Index>(shared_layers_.size()); ++i)
    shared_layers_[i]->copy_raw_weights_from(*master.shared_layers_[i]);
  for (Index i = 0; i < static_cast<Index>(p_branch_.size()); ++i)
    p_branch_[i]->copy_raw_weights_from(*master.p_branch_[i]);
  for (Index i = 0; i < static_cast<Index>(s_branch_.size()); ++i)
    s_branch_[i]->copy_raw_weights_from(*master.s_branch_[i]);
}

void TwoPhaseMLP::accumulate_grads_from(const TwoPhaseMLP& worker) {
  for (Index i = 0; i < static_cast<Index>(shared_layers_.size()); ++i)
    shared_layers_[i]->accumulate_raw_grads_from(*worker.shared_layers_[i]);
  for (Index i = 0; i < static_cast<Index>(p_branch_.size()); ++i)
    p_branch_[i]->accumulate_raw_grads_from(*worker.p_branch_[i]);
  for (Index i = 0; i < static_cast<Index>(s_branch_.size()); ++i)
    s_branch_[i]->accumulate_raw_grads_from(*worker.s_branch_[i]);
}

void TwoPhaseMLP::sync_weights() {
  for (auto& l : shared_layers_) l->sync_weights();
  for (auto& l : p_branch_) l->sync_weights();
  for (auto& l : s_branch_) l->sync_weights();
}

void TwoPhaseMLP::flush_grads() {
  for (auto& l : shared_layers_) l->flush_grads();
  for (auto& l : p_branch_) l->flush_grads();
  for (auto& l : s_branch_) l->flush_grads();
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
    optimizer_(std::make_unique<Adam>(model_->parameters(), lr)),
    base_lr_(lr) {}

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
    // FIX: removed dp>0 guard that short-circuited to constant q when p<pwf,
    // giving floor loss=1 (well=2) and zero gradient. Now always compute
    // WI*dp so well term varies with p and provides gradient even when dp<0.
    Real WI_o = pm.WI_base * kro_val / muo_val;
    Real dp = p_dim - reservoir_.producer_well().p_wf;
    r_oil_prod = q_RB_prod - WI_o * dp;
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
    Index verbose,
    Index rar_interval,
    Real grad_clip)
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
  Real ema_ic = 1.0, ema_well = 1.0, ema_bounds = 1.0, ema_data = 1.0;
  Real ema_decay = 0.9;
  Real target_loss = 1.0;

  std::vector<std::pair<Real,Real>> well_xy;
  well_xy.emplace_back(reservoir_.producer_well().x,
                       reservoir_.producer_well().y);
  well_xy.emplace_back(reservoir_.injector_well().x,
                       reservoir_.injector_well().y);

  // ── Shut-in reference scales (per-well, per-field) ────────────────
  // A shut-in observation has obs_v == 0 exactly (blank = no observation,
  // preserved by the CSV parser). The old floor (10 for rates, 100 for BHP)
  // made a large misprediction at a shut-in dominate loss_data, e.g.
  // (68000/10)^2 ≈ 4.7e7 vs ~0.01 for normal 10%-error terms.
  // Fix: for a zero-rate row, normalize by that well's own typical
  // magnitude = max |non-zero observed| for the same well_id and same
  // field across the whole history-data file, clamped to never go below
  // the existing floor. Non-zero observations are untouched (bit-identical
  // path below). Rationale vs alternatives:
  //   - Bigger fixed floor (e.g. 1000) just moves the problem and
  //     under-weights genuinely small wells; per-well max scales with
  //     something meaningful instead of a global constant.
  //   - Max (not mean/median/percentile): deterministic, O(N), no sorting
  //     or arbitrary percentile choice; for small per-well histories
  //     (tens of rows) percentile ≈ max anyway. Max is the most
  //     conservative choice (largest scale → strongest dominance guard),
  //     so a shut-in error comparable to normal production yields O(1).
  //   - Fallback: if a well has no non-zero history for that field at all
  //     (all-zero or all-blank for the field), there is no reference to
  //     use and the scale would be 0 — fall back to the existing fixed
  //     floor (10 / 100) only in that degenerate case.
  std::unordered_map<std::string, Real> ref_oil_by_well;
  std::unordered_map<std::string, Real> ref_gas_by_well;
  std::unordered_map<std::string, Real> ref_bhp_by_well;
  for (const auto& ob : history_data_) {
    if (ob.rate_oil && *ob.rate_oil != 0.0) {
      Real a = std::abs(*ob.rate_oil);
      auto it = ref_oil_by_well.find(ob.well_id);
      if (it == ref_oil_by_well.end() || a > it->second)
        ref_oil_by_well[ob.well_id] = a;
    }
    if (ob.rate_gas && *ob.rate_gas != 0.0) {
      Real a = std::abs(*ob.rate_gas);
      auto it = ref_gas_by_well.find(ob.well_id);
      if (it == ref_gas_by_well.end() || a > it->second)
        ref_gas_by_well[ob.well_id] = a;
    }
    if (ob.bhp_psi && *ob.bhp_psi != 0.0) {
      Real a = std::abs(*ob.bhp_psi);
      auto it = ref_bhp_by_well.find(ob.well_id);
      if (it == ref_bhp_by_well.end() || a > it->second)
        ref_bhp_by_well[ob.well_id] = a;
    }
  }

  // ── Reference-pressure anchor points ──────────────────────────────
  // Break the pure-Neumann null space by penalising deviation from
  // initial pressure at far-field points at t > 0.
  Real t_anchor = 0.5 * t_max;
  Index n_anchor = 20;
  std::vector<std::pair<Real,Real>> anchor_xy;
  {
    // Place anchor points uniformly, excluding a radius around each well
    std::mt19937 rng(42);
    std::uniform_real_distribution<Real> dist(0.0, 1.0);
    Real well_excl = 0.15;
    while (static_cast<Index>(anchor_xy.size()) < n_anchor) {
      Real x = dist(rng), y = dist(rng);
      bool too_close = false;
      for (auto& w : well_xy) {
        Real dx = x - w.first, dy = y - w.second;
        if (dx*dx + dy*dy < well_excl * well_excl) { too_close = true; break; }
      }
      if (!too_close) anchor_xy.emplace_back(x, y);
    }
  }

  // ── Thread-worker pool ─────────────────────────────────────────────
  // Each worker owns an independent weight mirror + gradient buffers so
  // forward/backward passes never share mutable state. With 1 worker
  // (or no OpenMP) the code path is identical to the serial version.
  Index nthreads = 1;
#ifdef _OPENMP
  if (nthreads_env_ > 0)
    nthreads = std::min<Index>(nthreads_env_,
                               static_cast<Index>(omp_get_max_threads()));
  else
    nthreads = std::min<Index>(8, static_cast<Index>(omp_get_max_threads()));
#endif
  std::vector<std::unique_ptr<TwoPhaseMLP>> workers;
  workers.reserve(static_cast<std::size_t>(nthreads));
  for (Index i = 0; i < nthreads; ++i) workers.push_back(model_->clone());

  // Best-checkpoint tracking (avoid reporting noisy final epoch, esp. spike)
  // Weighted total is EMA-adaptive and noisy; track also fixed-physical metric
  Real best_total = std::numeric_limits<Real>::infinity(); // weighted (legacy)
  Real best_physical = std::numeric_limits<Real>::infinity(); // fixed: oil+gas+2*bc (physical)
  int best_epoch = -1;
  int best_physical_epoch = -1;
  std::unique_ptr<TwoPhaseMLP> best_model;
  std::unique_ptr<TwoPhaseMLP> best_physical_model;
  Real last_total = 0;

  struct EvalPt { Real x, y, t; Real grad_p, grad_s; };

  for (Index epoch = 0; epoch < n_epochs; ++epoch) {
    if (sigma_start_ > 0.0 && sigma_end_ >= 0.0) {
      Real frac = static_cast<Real>(epoch) / static_cast<Real>(n_epochs);
      Real cur_sigma = sigma_start_ + (sigma_end_ - sigma_start_) * frac;
      reservoir_.set_sigma(cur_sigma);
    }

    // ── Adaptive weights (user lambda * inverse EMA) with floor + cap ──
    // (a) floor ema at 1e-4 so 1/ema ≤ 1e4 → prevents w blowup when loss→0 (oil 1e-8 → ema 1e-8 → w 1e8 without floor)
    //     1e-4 is 10× below smallest meaningful non-zero loss (gas/mass ~1e-3) so gas/mass untouched, oil capped at 1e4 not 1e8
    // (b) hard cap at 100× initial (w_init=lambda) as safety net: w_o≤100, w_g≤100, w_bc≤200, w_ic≤500, w_bounds≤500, w_well≤50
    constexpr Real ema_floor = 1e-4;
    auto capped = [](Real w, Real lambda_init, Real cap_mult=100.0){ return std::min(w, cap_mult * lambda_init); };
    Real w_o     = capped(lambda_o * (target_loss / std::max(ema_o, ema_floor)), lambda_o);
    Real w_g     = capped(lambda_g * (target_loss / std::max(ema_g, ema_floor)), lambda_g);
    Real w_bc    = capped(lambda_bc * (target_loss / std::max(ema_bc, ema_floor)), lambda_bc);
    Real w_ic    = capped(0.5 * (lambda_icp + lambda_ics) * (target_loss / std::max(ema_ic, ema_floor)), 0.5*(lambda_icp+lambda_ics));
    Real w_well  = capped(lambda_well * (target_loss / std::max(ema_well, ema_floor)), lambda_well);
    Real w_bounds = capped(lambda_icp * (target_loss / std::max(ema_bounds, ema_floor)), lambda_icp);
    Real w_data  = history_data_.empty() ? 0.0 : capped(lambda_data_ * (target_loss / std::max(ema_data, ema_floor)), lambda_data_);

Index n_rar = static_cast<Index>(rar_points_.size());
    Index n_well_pde_total = n_well_pde_ * 2;
    // clamp well PDE points to interior budget (fast fix for -n 100 crash)
    if (n_well_pde_total > n_interior) {
      n_well_pde_total = (n_interior >= 2) ? (n_interior / 2) * 2 : 0;
    }
    Index n_sample = n_interior - n_well_pde_total;
    if (n_sample < 1) n_sample = 1;
    Index n_total_interior = n_sample + n_rar + n_well_pde_total;
    CollocationSampler::CollocationSet colloc;
    bool use_adaptive = (cluster_ratio_ > 0.0 && !well_xy.empty());
    if (use_adaptive) {
      colloc = sampler_.sample_with_well_refinement(
        n_total_interior, n_boundary, n_initial,
        0.0, 1.0, 0.0, 1.0, t_min, t_max,
        well_xy, cluster_ratio_, cluster_sigma_,
        well_cluster_frac_, well_cluster_radius_);
    } else {
      colloc.interior = sampler_.sample_rar(
        n_total_interior, [&](Real x, Real y, Real t) -> Real {
          // Quick residual proxy: distance to well + saturation magnitude
          // suppress unused-parameter warning; t is in the signature but we use spatial proximity
          (void)t;
          Real dx_prod = x - reservoir_.producer_well().x;
          Real dy_prod = y - reservoir_.producer_well().y;
          Real dx_inj = x - reservoir_.injector_well().x;
          Real dy_inj = y - reservoir_.injector_well().y;
          Real dist_prod = std::sqrt(dx_prod*dx_prod + dy_prod*dy_prod);
          Real dist_inj = std::sqrt(dx_inj*dx_inj + dy_inj*dy_inj);
          Real well_penalty = 1.0/(dist_prod + dist_inj + 1e-6);
          // Also penalize high-saturation regions (near producer)
          Real sg_proxy = 0.5; // baseline
          return well_penalty * (1.0 + sg_proxy);
        },
        0.0, 1.0, 0.0, 1.0, t_min, t_max,
        5, 0.7);
      // sample_2d args are (n_interior, n_boundary, n_initial): request
      // exactly the set we need from each call. (Previously n_initial was
      // passed as n_interior with n_initial=0, leaving colloc.initial EMPTY
      // and crashing in the IC block with out_of_range whenever adaptive
      // collocation was off; boundary count also used n_initial.)
      colloc.boundary = sampler_.sample_2d(
        0, n_boundary, 0,
        0.0, 1.0, 0.0, 1.0, t_min, t_max).boundary;
      colloc.initial = sampler_.sample_2d(
        0, 0, n_initial,
        0.0, 1.0, 0.0, 1.0, t_min, t_max).initial;
    }

    // ── Inject well-PDE and RAR persistent points ───────────────────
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
    // ── Overwrite the last n_rar indices with RAR persistent points ──
    // Well PDE points occupy indices [0, n_well_pde_total), sample points
    // follow at [n_well_pde_total, n_well_pde_total + n_sample), and RAR
    // points fill the remainder starting at n_well_pde_total + n_sample = n_total_interior - n_rar.
    for (Index i = 0; i < n_rar; ++i) {
      Index idx = n_total_interior - n_rar + i;
      colloc.interior.at(idx, 0) = rar_points_[i].x;
      colloc.interior.at(idx, 1) = rar_points_[i].y;
      colloc.interior.at(idx, 2) = rar_points_[i].t;
    }

    Real loss_o = 0.0, loss_g = 0.0;
    Real loss_well = 0.0;
    Real loss_data = 0.0;
    Real total_weight_sum = 0.0;

    std::vector<EvalPt> evals;

    auto add_grad = [&](Real x, Real y, Real t, Real gp, Real gs) {
      if (std::abs(gp) > 1e-15 || std::abs(gs) > 1e-15)
        evals.push_back({x, y, t, gp, gs});
    };
    // Per-term gradient norm accumulators (for first 5 epochs diagnostics)
    Real gnorm_o = 0, gnorm_g = 0, gnorm_bc = 0, gnorm_ic = 0, gnorm_bounds = 0, gnorm_well = 0, gnorm_mass = 0, gnorm_anchor = 0, gnorm_data = 0;

    auto nn_fn = [this](Real xp, Real yp, Real tp) {
      return model_->forward_raw(xp, yp, tp);
    };

    // ── Update well-block state at mid-time for Peaceman coupling ──
    if (!use_idw_constraint_) {
      Real t_mid = 0.5 * (t_min + t_max);
      auto [pp_raw, sp_raw] = nn_fn(reservoir_.producer_well().x,
                            reservoir_.producer_well().y, t_mid);
      auto [pi_raw, si_raw] = nn_fn(reservoir_.injector_well().x,
                             reservoir_.injector_well().y, t_mid);
      Real dp1, ds1, dp2, ds2;
      auto [pp, sp] = hard_ic_adjust(pp_raw, sp_raw, t_mid, dp1, ds1);
      auto [pi, si] = hard_ic_adjust(pi_raw, si_raw, t_mid, dp2, ds2);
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
        auto [pp2_raw, sp2_raw] = nn_fn(reservoir_.producer_well().x,
                               reservoir_.producer_well().y, t_mid);
        auto [pi2_raw, si2_raw] = nn_fn(reservoir_.injector_well().x,
                                reservoir_.injector_well().y, t_mid);
        Real dph1, dsh1, dph2, dsh2;
        auto [pp2, sp2] = hard_ic_adjust(pp2_raw, sp2_raw, t_mid, dph1, dsh1);
        auto [pi2, si2] = hard_ic_adjust(pi2_raw, si2_raw, t_mid, dph2, dsh2);
        Real r_op2, r_gp2, r_oi2, r_gi2;
        {
          Real d1, d2; auto [pp_p, sp_p] = hard_ic_adjust(pp2_raw + pd, sp2_raw, t_mid, d1, d2);
          compute_peaceman_residuals(pp_p, sp_p, pi2, si2, r_op2, r_gp2, r_oi2, r_gi2);
        }
        r_op2 *= norm_o; r_gp2 *= norm_g; r_oi2 *= norm_o; r_gi2 *= norm_g;
        Real dr_well_dp_prod = ((r_op2*r_op2+r_gp2*r_gp2+r_oi2*r_oi2+r_gi2*r_gi2) - loss_well) / pd;

        {
          Real d1, d2; auto [pp_p, sp_p] = hard_ic_adjust(pp2_raw, sp2_raw + pd, t_mid, d1, d2);
          compute_peaceman_residuals(pp_p, sp_p, pi2, si2, r_op2, r_gp2, r_oi2, r_gi2);
        }
        r_op2 *= norm_o; r_gp2 *= norm_g; r_oi2 *= norm_o; r_gi2 *= norm_g;
        Real dr_well_ds_prod = ((r_op2*r_op2+r_gp2*r_gp2+r_oi2*r_oi2+r_gi2*r_gi2) - loss_well) / pd;

        {
          Real d1, d2; auto [pi_p, si_p] = hard_ic_adjust(pi2_raw + pd, si2_raw, t_mid, d1, d2);
          compute_peaceman_residuals(pp2, sp2, pi_p, si_p, r_op2, r_gp2, r_oi2, r_gi2);
        }
        r_op2 *= norm_o; r_gp2 *= norm_g; r_oi2 *= norm_o; r_gi2 *= norm_g;
        Real dr_well_dp_inj = ((r_op2*r_op2+r_gp2*r_gp2+r_oi2*r_oi2+r_gi2*r_gi2) - loss_well) / pd;

        {
          Real d1, d2; auto [pi_p, si_p] = hard_ic_adjust(pi2_raw, si2_raw + pd, t_mid, d1, d2);
          compute_peaceman_residuals(pp2, sp2, pi_p, si_p, r_op2, r_gp2, r_oi2, r_gi2);
        }
        r_op2 *= norm_o; r_gp2 *= norm_g; r_oi2 *= norm_o; r_gi2 *= norm_g;
        Real dr_well_ds_inj = ((r_op2*r_op2+r_gp2*r_gp2+r_oi2*r_oi2+r_gi2*r_gi2) - loss_well) / pd;

        {
          Real gp = w_well * dr_well_dp_prod, gs = w_well * dr_well_ds_prod;
          add_grad(reservoir_.producer_well().x, reservoir_.producer_well().y, t_mid, gp, gs);
          gnorm_well += gp*gp + gs*gs;
        }
        {
          Real gp = w_well * dr_well_dp_inj, gs = w_well * dr_well_ds_inj;
          add_grad(reservoir_.injector_well().x, reservoir_.injector_well().y, t_mid, gp, gs);
          gnorm_well += gp*gp + gs*gs;
        }
      }
    }

    // ── Physics-derived well prior (IDW + physics prior) ─────────────
    // Re-anchor the IDW hard constraints each epoch to the reservoir's own
    // well model instead of memorized finite-difference targets. The wellblock
    // pressure sits around the far-field reference (fixed = reservoir initial
    // pressure: in a closed SPE-1 quadrant the far field is unchanged to
    // first order at 100 days — FDM corroborates injector ≈ p_i + O(1 psi))
    // offset by the Darcy drawdown Δp = q_RB / WI computed from the NN's
    // current wellblock state and the reservoir PVT/relperm. The reference is
    // intentionally fixed (never read back from the NN field) so the anchors
    // are a stable, benchmark-independent boundary condition: reading p_far
    // from the evolving NN creates a ratchet that inflates the whole field.
    // Anchors are constant within an epoch (no added gradients) and are
    // consumed by constrain_p/constrain_s later in the same epoch, so the
    // constraint is a pure projection of the reservoir well model and can
    // never leak the FDM reference into training.
    if (use_idw_constraint_ && use_physics_well_prior_) {
      const Real t_mid = 0.5 * (t_min + t_max);
      const auto& pm = reservoir_.peaceman();
      const Real p_i = reservoir_.p_i();
      const Real p_far = p_i;

      // NN wellblock states (raw → hard-IC adjusted, same as predict()).
      Real dp1, ds1, dp2, ds2;
      auto [pp_raw, sp_raw] = nn_fn(reservoir_.producer_well().x,
                                    reservoir_.producer_well().y, t_mid);
      auto [pp, sp] = hard_ic_adjust(pp_raw, sp_raw, t_mid, dp1, ds1);
      auto [pi_raw, si_raw] = nn_fn(reservoir_.injector_well().x,
                                    reservoir_.injector_well().y, t_mid);
      auto [pi, si] = hard_ic_adjust(pi_raw, si_raw, t_mid, dp2, ds2);

      // Producer (rate control): upward-depletion drawdown p = p_far - q/WI.
      // Fluid properties are taken at the FIXED reference pressure p_i, not
      // read back from the evolving NN wellblock: looking up Bo/muo at the
      // NN's own block pressure creates a ratchet — once the IDW pulls the
      // block down, the deeper pressure raises muo/Bo and the recomputed
      // anchor demands an even deeper drawdown next epoch (observed 3876→3566
      // drift after the Sg-anchor fix). p_i is the initial reservoir pressure,
      // a benchmark-independent boundary condition just like p_far = p_i.
      Real p_prod_dim = p_far;
      if (reservoir_.producer_well().control == WellControl::RATE) {
        Real q_RB = reservoir_.producer_well().rate * reservoir_.Bo(1.0);
        // Wellblock gas sits at the connate anchor (rock property): oil
        // mobility is the endpoint value kro(Sgc) = k_ro_max. Floor retained
        // as a guard against a spurious early-train wellblock Sg.
        Real kro_a = reservoir_.kro(reservoir_.S_gc());
        if (kro_a < 0.5) kro_a = 0.5;
        Real WI_o = pm.WI_base * (kro_a / reservoir_.muo(1.0));
        if (WI_o > 1e-12) p_prod_dim = p_far - q_RB / WI_o;
      }

      // Injector (gas rate): in the SPE-1 constant-Rs regime the injected gas
      // enters the DISSOLVED-gas path, not a free-gas bank. krg(Sg<Sgc)=0
      // would demand a divide-by-zero Peaceman drawdown to push the rate, so
      // the wellblock stays at p_far (the FDM corroborates p_inj ≈ p_i+1 psi).
      // The mass that pressurizes comes through the oil-phase solution path
      // (Rs·kro term in the gas flux), not a free-gas Peaceman term.
      Real p_inj_dim = p_far;

      // Physical clamps so a pathological early wellblock cannot feed the IDW.
      const Real p_lo = 0.1 * p_i, p_hi = 3.0 * p_i;
      p_prod_dim = std::max(p_lo, std::min(p_hi, p_prod_dim));
      p_inj_dim  = std::max(p_lo, std::min(p_hi, p_inj_dim));

      // Sg well anchors are independent physical references — NOT the NN's
      // own wellblock values. Pinning Sg to its own prediction ("identity
      // pinning") gives constrain_s zero authority: the wellblock Sg then
      // drifts to a self-consistent but nonphysical ~0.8 and the wide IDW
      // footprint paints that value over the surrounding field. Both anchors
      // below derive from the reservoir's own PVT/geometry/rates (black-oil
      // solution-gas mechanics) and are independent of the NN wellblock Sg.
      (void)si;
      const Real sgc = reservoir_.S_gc();
      const Real sor = reservoir_.S_or();
      const Real sg_max_mob = 1.0 - sor - sgc;

      // Injector anchor — black-oil solution-gas: Sg = 0 (dissolved).
      // The SPE-1 PVT carries constant Rs = 564 scf/stb, so the oil never
      // exsolves on this table and gas transport is dominated by the
      // Rs·kro/(μo·Bo) DISSOLVED term in the gas flux, not a free-gas bank.
      // Quantitatively the injected stream over the run is
      //   10 MMscf/d × 100 d = 1.00e6 Mscf,
      // less than the dissolved gas the produced-oil stream alone removes:
      //   20 kstb/d × 100 d × 564 scf/stb = 1.13e6 Mscf.
      // So the oil phase can absorb the entire injection with no free gas
      // accumulating at the (non-depleting, p≈p_i) injector — the FDM
      // corroborates wellblock Sg = 0.0. The previous invert-krg(Sg) anchor
      // forced free gas purely because krg≡0 below Sgc, ignoring that the
      // dissolved path carries the rate in the oil phase.
      if (reservoir_.injector_well().rate > 0.0) {
        const Real inj_scf =
            reservoir_.injector_well().rate * 1000.0 * t_max_;
        const Real carry_scf =
            reservoir_.producer_well().rate
            * reservoir_.Rs(p_far) * t_max_;
        sg_inj_target_ = (inj_scf <= carry_scf) ? 0.0 : sgc;
      } else {
        sg_inj_target_ = sgc;
      }
      sg_inj_target_ = std::max(0.0, std::min(sg_max_mob, sg_inj_target_));

      // Producer anchor — oil-depletion gas blank.
      // Producing q_o STB/d for t_max days opens q_o·t_max·Bo reservoir
      // barrels of pore space that free gas fills (the producer is an
      // oil-only well: gas has no outlet). The only non-arbitrary average is
      // the void over the whole field PV (φ·L²·h):
      //   Sg_dep = q_o·t_max·Bo·5.6146 ft³/RB / (φ·L²·h)
      // SPE-1 defaults give ~0.6%, which floors at connate Sgc. The real FDM
      // wellblock value (8.6%) is a transport-CONCENTRATED gas bank sitting
      // in ~2% of the field near the producer corner — no local closed-form
      // anchor can encode that concentration without solving the
      // displacement. This anchor is the honest field-average; the residual
      // (FDM 0.086 vs anchor Sgc) is a documented property of the
      // wellblock-vs-bank measurement, not an anchor-tuning target.
      {
        constexpr Real RB_TO_FT3 = 5.6146;
        const Real bo_prod = reservoir_.Bo(p_prod_dim);
        const Real pore_vol = reservoir_.phi() * reservoir_.L()
                            * reservoir_.L() * reservoir_.h();
        Real sg_dep = 0.0;
        if (pore_vol > 1e-12) {
          sg_dep = reservoir_.producer_well().rate * t_max_
                 * bo_prod * RB_TO_FT3 / pore_vol;
        }
        sg_prod_target_ =
            std::max(sgc, std::min(sgc + sg_max_mob, sg_dep));
      }

      p_prod_target_ = p_prod_dim;
      p_inj_target_  = p_inj_dim;

      // Keep the stored wellblock state fresh for the PDE well source
      // (Bo/Bg/kro/krg lookups in eval_oil/gas_residual).
      reservoir_.update_well_state(pp, sp, pi);
    }

    // ── PDE residual loss ───────────────────────────────────────────
    // Range processor so the loop can run chunked across thread-workers.
    // Each worker uses its own weight mirror; results merge afterwards.
    auto pde_range = [&](Index i0, Index i1, TwoPhaseMLP& net,
                         Real& lo, Real& lg, Real& wsum,
                         Real& gnorm_o_ref, Real& gnorm_g_ref,
                         std::vector<EvalPt>& ev) {
      auto nnf = [&](Real a, Real b, Real c) {
        return net.forward_raw(a, b, c);
      };
      auto push_grad = [&](Real gx, Real gy, Real gt, Real gp, Real gs) {
        if (std::abs(gp) > 1e-15 || std::abs(gs) > 1e-15)
          ev.push_back({gx, gy, gt, gp, gs});
      };
      for (Index i = i0; i < i1; ++i) {
        Real x = colloc.interior.at(i, 0);
        Real y = colloc.interior.at(i, 1);
        Real t = colloc.interior.at(i, 2);

        auto cc  = nnf(x, y, t);
        auto tp  = nnf(x, y, t + eps);
        auto xp  = nnf(x + eps, y, t);
        auto xm  = nnf(x - eps, y, t);
        auto yp  = nnf(x, y + eps, t);
        auto ym  = nnf(x, y - eps, t);

        struct Pt { Real x, y, t; } stencil[6] = {
          {x, y, t}, {x, y, t+eps},
          {x+eps, y, t}, {x-eps, y, t},
          {x, y+eps, t}, {x, y-eps, t}
        };
        Real pv_raw[6] = {cc.first, tp.first, xp.first, xm.first, yp.first, ym.first};
        Real sv_raw[6] = {cc.second, tp.second, xp.second, xm.second, yp.second, ym.second};

        Real pv[6], sv[6], dcdp[6], dcds[6];
        // Hard IC first, then IDW
        Real pv_h[6], sv_h[6], dhp[6], dhs[6];
        for (int si = 0; si < 6; ++si) {
          auto [ph, sh] = hard_ic_adjust(pv_raw[si], sv_raw[si], stencil[si].t, dhp[si], dhs[si]);
          pv_h[si] = ph; sv_h[si] = sh;
        }
        if (use_idw_constraint_) {
          for (int si = 0; si < 6; ++si) {
            auto [pc, dp] = constrain_p(stencil[si].x, stencil[si].y, pv_h[si]);
            auto [sc, ds] = constrain_s(stencil[si].x, stencil[si].y, sv_h[si]);
            pv[si] = pc; sv[si] = sc; dcdp[si] = dp*dhp[si]; dcds[si] = ds*dhs[si];
          }
        } else {
          for (int si = 0; si < 6; ++si) {
            pv[si] = pv_h[si]; sv[si] = sv_h[si];
            dcdp[si] = dhp[si]; dcds[si] = dhs[si];
          }
        }

        Real r_o = eval_oil_residual(pv[0], pv[1], pv[2], pv[3], pv[4], pv[5],
                                      sv[0], sv[1], sv[2], sv[3], sv[4], sv[5],
                                      x, y, reservoir_, eps);
        Real r_g = eval_gas_residual(pv[0], pv[1], pv[2], pv[3], pv[4], pv[5],
                                      sv[0], sv[1], sv[2], sv[3], sv[4], sv[5],
                                      x, y, reservoir_, eps);

        Real w = well_weight(x, y, well_xy);
        wsum += w;
        lo += w * r_o * r_o;
        lg += w * r_g * r_g;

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

          Real gp_o = 2.0 * w * w_o * r_o * dr_o_dp;
          Real gp_g = 2.0 * w * w_g * r_g * dr_g_dp;
          Real gs_o = 2.0 * w * w_o * r_o * dr_o_ds;
          Real gs_g = 2.0 * w * w_g * r_g * dr_g_ds;
          Real gp = gp_o + gp_g;
          Real gs = gs_o + gs_g;
          gnorm_o_ref += gp_o*gp_o + gs_o*gs_o;
          gnorm_g_ref += gp_g*gp_g + gs_g*gs_g;
          push_grad(stencil[si].x, stencil[si].y, stencil[si].t,
                    gp * dcdp[si], gs * dcds[si]);
        }
      }
    };

    {
      std::vector<std::vector<EvalPt>> tev(static_cast<std::size_t>(nthreads));
      std::vector<Real> tlo(static_cast<std::size_t>(nthreads), 0.0);
      std::vector<Real> tlg(static_cast<std::size_t>(nthreads), 0.0);
      std::vector<Real> tws(static_cast<std::size_t>(nthreads), 0.0);
      std::vector<Real> tgnorm_o(static_cast<std::size_t>(nthreads), 0.0);
      std::vector<Real> tgnorm_g(static_cast<std::size_t>(nthreads), 0.0);
      Index per = (n_total_interior + nthreads - 1) / nthreads;
#ifdef _OPENMP
#pragma omp parallel num_threads(static_cast<int>(nthreads))
#endif
      {
        Index tid = 0;
#ifdef _OPENMP
        tid = static_cast<Index>(omp_get_thread_num());
#endif
        Index i0 = tid * per;
        Index i1 = std::min(n_total_interior, i0 + per);
        if (i0 < i1)
          pde_range(i0, i1, *workers[static_cast<std::size_t>(tid)],
                    tlo[static_cast<std::size_t>(tid)],
                    tlg[static_cast<std::size_t>(tid)],
                    tws[static_cast<std::size_t>(tid)],
                    tgnorm_o[static_cast<std::size_t>(tid)],
                    tgnorm_g[static_cast<std::size_t>(tid)],
                    tev[static_cast<std::size_t>(tid)]);
      }
      for (Index t = 0; t < nthreads; ++t) {
        loss_o += tlo[static_cast<std::size_t>(t)];
        loss_g += tlg[static_cast<std::size_t>(t)];
        total_weight_sum += tws[static_cast<std::size_t>(t)];
        gnorm_o += tgnorm_o[static_cast<std::size_t>(t)];
        gnorm_g += tgnorm_g[static_cast<std::size_t>(t)];
        evals.insert(evals.end(), tev[static_cast<std::size_t>(t)].begin(),
                     tev[static_cast<std::size_t>(t)].end());
      }
    }

    // Normalise PDE loss and gradients by total weight
    Real inv_nw = total_weight_sum > 0.0 ? 1.0 / total_weight_sum : 1.0;
    loss_o *= inv_nw;
    loss_g *= inv_nw;
    gnorm_o *= inv_nw * inv_nw;
    gnorm_g *= inv_nw * inv_nw;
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
        Real dp, ds; auto [ph, sh] = hard_ic_adjust(raw, 0, tp, dp, ds);
        if (use_idw_constraint_)
          return constrain_p(xp, yp, ph).first;
        return ph;
      };
      Real bc_val = reservoir_.compute_bc_residual(x, y, t, nn_p);
      loss_bc += bc_val * bc_val;

      Real dL2 = (2.0 * inv_nb) * bc_val;
      Real cd = 1.0;
      {
        Real raw = model_->forward_raw(x, y, t).first;
        Real dp, ds; auto [ph, sh] = hard_ic_adjust(raw, 0, t, dp, ds);
        cd = dp;
        if (use_idw_constraint_)
          cd *= constrain_p(x, y, ph).second;
      }
      {
        Real gp = w_bc * dL2 * cd;
        add_grad(x, y, t, gp, 0.0);
        gnorm_bc += gp * gp;
      }
    }

    // ── Initial condition loss ───────────────────────────────────────
    Real loss_ic = 0.0;
    if (!use_hard_ic_) {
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
          Real dp, ds; auto [ph, sh] = hard_ic_adjust(raw.first, raw.second, 0.0, dp, ds);
          p_ic = ph; s_ic = sh; dcdp_ic = dp; dcds_ic = ds;
        }
        Real r_icp = p_ic - 1.0;
        Real r_ics = s_ic - 0.0;
        loss_ic += r_icp * r_icp + r_ics * r_ics;

        Real dLp = (2.0 * inv_ni) * r_icp * dcdp_ic;
        Real dLs = (2.0 * inv_ni) * r_ics * dcds_ic;
        {
          Real gp = w_ic * dLp, gs = w_ic * dLs;
          add_grad(x, y, 0.0, gp, gs);
          gnorm_ic += gp*gp + gs*gs;
        }
      }
    }

    // ── Reference-pressure anchor (break Neumann null space) ─────────
    // Penalise |p(x,y,t_anchor) - p_init| at far-field points to
    // anchor the absolute pressure level that pure Neumann + PDE
    // residual cannot determine. When lambda_sg_far_anchor_ > 0, also
    // penalise |Sg| there: gas injected into a closed quadrant banks at
    // the producer drainage region and has not reached the far field at
    // t_anchor, so expecting Sg→0 mid-field is the physical prior.
    Real loss_anchor = 0.0;
    Real lambda_anchor = 2.0;
    {
      Real inv_na = 1.0 / static_cast<Real>(n_anchor);
      for (Index i = 0; i < n_anchor; ++i) {
        Real x = anchor_xy[i].first;
        Real y = anchor_xy[i].second;
        Real p_raw;
        Real cd = 1.0;
        Real s_raw = 0.0;
        Real cs = 1.0;
        if (use_idw_constraint_) {
          auto raw = model_->forward_raw(x, y, t_anchor);
          Real dp, ds; auto [ph, sh] = hard_ic_adjust(raw.first, raw.second, t_anchor, dp, ds);
          p_raw = constrain_p(x, y, ph).first;
          cd = dp * constrain_p(x, y, ph).second;
          s_raw = constrain_s(x, y, sh).first;
          cs = ds * constrain_s(x, y, sh).second;
        } else {
          auto raw = model_->forward_raw(x, y, t_anchor);
          Real dp, ds; auto [ph, sh] = hard_ic_adjust(raw.first, raw.second, t_anchor, dp, ds);
          p_raw = ph;
          cd = dp;
          s_raw = sh;
          cs = ds;
        }
        Real r_anchor = p_raw - 1.0;  // p_init = 1.0 (dimensionless)
        loss_anchor += r_anchor * r_anchor;
        Real dL = 2.0 * r_anchor * inv_na;
        {
          Real gp = lambda_anchor * dL * cd;
          add_grad(x, y, t_anchor, gp, 0.0);
          gnorm_anchor += gp*gp;
        }
        if (lambda_sg_far_anchor_ > 0.0 && s_raw > 0.0) {
          Real r_sg = s_raw;
          loss_anchor += r_sg * r_sg;
          Real gs = lambda_sg_far_anchor_ * 2.0 * r_sg * inv_na * cs;
          add_grad(x, y, t_anchor, 0.0, gs);
          gnorm_anchor += gs*gs;
        }
      }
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
          Real dp_h, ds_h; auto [ph, sh] = hard_ic_adjust(raw.first, raw.second, tw, dp_h, ds_h);
          Real pp = ph, sp = sh;
          Real dcdp = dp_h, dcds = ds_h;
          if (use_idw_constraint_) {
            auto [pc, dp] = constrain_p(w.first, w.second, ph);
            auto [sc, ds] = constrain_s(w.first, w.second, sh);
            pp = pc; sp = sc; dcdp = dp*dp_h; dcds = ds*ds_h;
          }

          if (pp < pw_min) {
            Real r = pp - pw_min;
            loss_bounds += r * r;
            Real gp = w_bounds * 2.0 * r * inv_nbnd * dcdp;
            add_grad(w.first, w.second, tw, gp, 0.0);
            gnorm_bounds += gp*gp;
          }
          if (sp < 0.0) {
            loss_bounds += sp * sp;
            Real gs = w_bounds * 2.0 * sp * inv_nbnd * dcds;
            add_grad(w.first, w.second, tw, 0.0, gs);
            gnorm_bounds += gs*gs;
          }
          if (sp > Sg_max) {
            Real r = sp - Sg_max;
            loss_bounds += r * r;
            Real gs = w_bounds * 2.0 * r * inv_nbnd * dcds;
            add_grad(w.first, w.second, tw, 0.0, gs);
            gnorm_bounds += gs*gs;
          }
        }
      }
    }
    Real loss_sg_global = 0.0;
    Real w_sg_global = 5.0; // fixed, not EMA
    // ── Global Sg bounds [0,1] (soft, fixed weight, all interior incl. Center) ──
    // Previous bounds only checked 2 well blocks ×10 times → Center (-0.14) was invisible → 0.00e+00.
    // Now check every interior collocation point + explicit Center, fixed w to avoid 1/EMA deprioritization.
    {
      Real inv_n = 1.0 / static_cast<Real>(n_total_interior);
      for (Index i = 0; i < n_total_interior; ++i) {
        Real x = colloc.interior.at(i, 0);
        Real y = colloc.interior.at(i, 1);
        Real t = colloc.interior.at(i, 2);
        auto raw = model_->forward_raw(x, y, t);
        Real dp_h, ds_h; auto [ph, sh] = hard_ic_adjust(raw.first, raw.second, t, dp_h, ds_h);
        Real sp = sh; Real dcds = ds_h;
        if (use_idw_constraint_) {
          auto [sc, ds] = constrain_s(x, y, sh);
          sp = sc; dcds = ds * ds_h;
        }
        if (sp < 0.0) {
          Real r = sp;
          loss_sg_global += r * r * inv_n;
          Real gs = w_sg_global * 2.0 * r * inv_n * dcds;
          add_grad(x, y, t, 0.0, gs);
          gnorm_bounds += gs*gs;
        } else if (sp > 1.0) {
          Real r = sp - 1.0;
          loss_sg_global += r * r * inv_n;
          Real gs = w_sg_global * 2.0 * r * inv_n * dcds;
          add_grad(x, y, t, 0.0, gs);
          gnorm_bounds += gs*gs;
        }
      }
      // Explicit Center (0.5,0.5) at t_anchor — guarantees no-target node is monitored even if not sampled
      {
        Real x = 0.5, y = 0.5, t = t_anchor;
        auto raw = model_->forward_raw(x, y, t);
        Real dp_h, ds_h; auto [ph, sh] = hard_ic_adjust(raw.first, raw.second, t, dp_h, ds_h);
        Real sp = sh; Real dcds = ds_h;
        if (use_idw_constraint_) {
          auto [sc, ds] = constrain_s(x, y, sh);
          sp = sc; dcds = ds * ds_h;
        }
        if (sp < 0.0) {
          Real r = sp;
          loss_sg_global += r * r;
          Real gs = w_sg_global * 2.0 * r * dcds;
          add_grad(x, y, t, 0.0, gs);
          gnorm_bounds += gs*gs;
        } else if (sp > 1.0) {
          Real r = sp - 1.0;
          loss_sg_global += r * r;
          Real gs = w_sg_global * 2.0 * r * dcds;
          add_grad(x, y, t, 0.0, gs);
          gnorm_bounds += gs*gs;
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
      // First pass: compute averages and cache point data (parallel).
      struct PtData { Real x, y, t, p, sg, dcdp, dcds, Bo, Bg, Rs; };
      std::vector<std::vector<PtData>> tpt(static_cast<std::size_t>(nthreads));
      std::vector<Real> tmo(static_cast<std::size_t>(nthreads), 0.0);
      std::vector<Real> tmg(static_cast<std::size_t>(nthreads), 0.0);
      std::vector<Real> tts(static_cast<std::size_t>(nthreads), 0.0);
      Index mper = (n_total_interior + nthreads - 1) / nthreads;
#ifdef _OPENMP
#pragma omp parallel num_threads(static_cast<int>(nthreads))
#endif
      {
        Index tid = 0;
#ifdef _OPENMP
        tid = static_cast<Index>(omp_get_thread_num());
#endif
        auto& net = *workers[static_cast<std::size_t>(tid)];
        auto& pd = tpt[static_cast<std::size_t>(tid)];
        Real& mo = tmo[static_cast<std::size_t>(tid)];
        Real& mg = tmg[static_cast<std::size_t>(tid)];
        Real& ts = tts[static_cast<std::size_t>(tid)];
        Index i0 = tid * mper;
        Index i1 = std::min(n_total_interior, i0 + mper);
        for (Index i = i0; i < i1; ++i) {
          Real x = colloc.interior.at(i, 0);
          Real y = colloc.interior.at(i, 1);
          Real t = colloc.interior.at(i, 2);
          auto raw = net.forward_raw(x, y, t);
          Real p_raw = raw.first, s_raw = raw.second;
          Real dp_h, ds_h; auto [ph, sh] = hard_ic_adjust(p_raw, s_raw, t, dp_h, ds_h);
          p_raw = ph; s_raw = sh;
          Real dcdp = dp_h, dcds = ds_h;
          if (use_idw_constraint_) {
            auto [pc, dp] = constrain_p(x, y, p_raw);
            auto [sc, ds] = constrain_s(x, y, s_raw);
            p_raw = pc; s_raw = sc; dcdp *= dp; dcds *= ds;
          }
          Real Bo = reservoir_.Bo(p_raw);
          Real Bg = reservoir_.Bg(p_raw);
          Real Rs = reservoir_.Rs(p_raw);
          Real inv_Bo = 1.0 / Bo;
          Real so = 1.0 - s_raw;
          mo += reservoir_.phi() * so * inv_Bo;
          mg += reservoir_.phi() * (s_raw / Bg + Rs * so * inv_Bo);
          ts += t;
          pd.push_back({x, y, t, p_raw, s_raw, dcdp, dcds, Bo, Bg, Rs});
        }
      }
      std::vector<PtData> pt_data;
      {
        std::size_t total = 0;
        for (auto& v : tpt) total += v.size();
        pt_data.reserve(total);
        for (auto& v : tpt)
          pt_data.insert(pt_data.end(),
                         std::make_move_iterator(v.begin()),
                         std::make_move_iterator(v.end()));
      }
      Real mass_o_sum = 0.0, mass_g_sum = 0.0, t_sum = 0.0;
      for (Index t = 0; t < nthreads; ++t) {
        mass_o_sum += tmo[static_cast<std::size_t>(t)];
        mass_g_sum += tmg[static_cast<std::size_t>(t)];
        t_sum += tts[static_cast<std::size_t>(t)];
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
      auto [pp_raw, sp_raw] = nn_fn(px, py, 0.5 * t_avg);
      auto [pi_raw, si_raw] = nn_fn(ix, iy, 0.5 * t_avg);
      Real d1, ds1, d2, ds2;
      auto [pp_mid, sp_mid2] = hard_ic_adjust(pp_raw, sp_raw, 0.5*t_avg, d1, ds1);
      auto [pi_mid, si_mid2] = hard_ic_adjust(pi_raw, si_raw, 0.5*t_avg, d2, ds2);
      (void)sp_mid2; (void)si_mid2;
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
        {
          Real gpm = lambda_mass_conservation_ * gp * pt.dcdp;
          Real gsm = lambda_mass_conservation_ * gs * pt.dcds;
          add_grad(pt.x, pt.y, pt.t, gpm, gsm);
          gnorm_mass += gpm*gpm + gsm*gsm;
        }
      }
    }

    // ── Data-fitting loss (supervised) ───────────────────────────────
    // For each observation, evaluate NN at (x,y,t) and compare predicted
    // bhp (p* p_i), oil rate and gas rate (via Peaceman) to observed values.
    // Normalized per-field to avoid scale dominance.
    if (!history_data_.empty()) {
      // Helper to compute predicted values for a given p_nd, Sg
      auto pred_for_data = [&](Real p_nd, Real Sg, Real x, Real y) -> std::tuple<Real,Real,Real> {
        Real p_dim = p_nd * reservoir_.p_i();
        Real kro = reservoir_.kro(Sg);
        Real krg = reservoir_.krg(Sg);
        Real muo = reservoir_.muo(p_nd);
        Real mug = reservoir_.mug(p_nd);
        Real Bo = reservoir_.Bo(p_nd);
        Real Bg = reservoir_.Bg(p_nd);
        Real Rs = reservoir_.Rs(p_nd);
        Real pwf_prod = reservoir_.producer_well().p_wf;
        // WI for oil and gas at this location (using base WI, could use local k)
        Real WI_o = reservoir_.peaceman().oil_WI(kro, muo, Bo);
        Real WI_g = reservoir_.peaceman().gas_WI(krg, mug, Bg);
        Real dp = p_dim - pwf_prod;
        if (dp < 0) dp = 0; // no negative oil rate
        Real q_o_pred = WI_o * dp; // STB/day (oil_WI already includes 1/Bo)
        // Gas: free gas + dissolved gas
        Real q_g_free = WI_g * dp / 1000.0; // Mscf/day
        Real q_g_pred = q_g_free + Rs * q_o_pred / 1000.0; // total gas Mscf/day
        Real bhp_pred = p_dim;
        (void)x; (void)y;
        return {q_o_pred, q_g_pred, bhp_pred};
      };

      for (const auto& obs : history_data_) {
        // Evaluate NN at obs (x,y,t) — use pre-IDW values so that data
        // at wells still provides gradient even when IDW hard-pins wells.
        // Physics losses respect IDW, but supervised data must bypass it;
        // otherwise d_constrain/d_raw = 0 at wells and loss_data never learns.
        auto raw = model_->forward_raw(obs.x, obs.y, obs.t);
        Real p_raw = raw.first, s_raw = raw.second;
        Real dp_h, ds_h;
        auto [p_h, s_h] = hard_ic_adjust(p_raw, s_raw, obs.t, dp_h, ds_h);
        Real p_nd = p_h, Sg = s_h;
        Real dcdp = dp_h, dcds = ds_h;

        // Compute normalized squared errors for each present field
        Real obs_loss = 0.0;
        Real dL_dp = 0.0, dL_ds = 0.0;
        // Use finite difference for gradients (perturb p_nd and Sg)
        // First compute base loss for this observation
        auto compute_obs_loss = [&](Real pp, Real ss) -> Real {
          auto [qo, qg, bhp] = pred_for_data(pp, ss, obs.x, obs.y);
          Real l = 0.0;
          if (obs.rate_oil) {
            Real obs_v = *obs.rate_oil;
            Real scale;
            if (obs_v != 0.0) {
              // Flowing observation: verified path, do not touch.
              scale = std::max(std::abs(obs_v), 1.0);
              // also clamp small values to avoid huge relative error for near-zero rates
              if (scale < 10.0) scale = 10.0;
            } else {
              // Shut-in (observed 0): reference-scale guard — normalize by
              // this well's own max non-zero oil rate, never below the 10.0
              // floor; fallback to 10.0 when the well has no non-zero oil
              // history at all (avoids a scale of exactly 0).
              scale = 10.0;
              auto it = ref_oil_by_well.find(obs.well_id);
              if (it != ref_oil_by_well.end() && it->second > 0.0) {
                scale = it->second;
                if (scale < 10.0) scale = 10.0;
              }
            }
            Real e = (qo - obs_v) / scale;
            l += e*e;
          }
          if (obs.rate_gas) {
            Real obs_v = *obs.rate_gas;
            Real scale;
            if (obs_v != 0.0) {
              // Flowing observation: verified path, do not touch.
              scale = std::max(std::abs(obs_v), 1.0);
              if (scale < 10.0) scale = 10.0;
            } else {
              // Shut-in (observed 0): same guard on the gas field.
              scale = 10.0;
              auto it = ref_gas_by_well.find(obs.well_id);
              if (it != ref_gas_by_well.end() && it->second > 0.0) {
                scale = it->second;
                if (scale < 10.0) scale = 10.0;
              }
            }
            Real e = (qg - obs_v) / scale;
            l += e*e;
          }
          if (obs.bhp_psi) {
            Real obs_v = *obs.bhp_psi;
            Real scale;
            if (obs_v != 0.0) {
              scale = std::max(std::abs(obs_v), 100.0);
            } else {
              // Degenerate 0-psi observation: same guard on BHP scale.
              scale = 100.0;
              auto it = ref_bhp_by_well.find(obs.well_id);
              if (it != ref_bhp_by_well.end() && it->second > 0.0) {
                scale = it->second;
                if (scale < 100.0) scale = 100.0;
              }
            }
            // alternative: use p_i as scale for bhp to match pressure normalization (p_i=4800)
            // Use observed scale but also consider p_i
            // Use max of observed and p_i/10 to avoid too small scale for low bhp
            Real e = (bhp - obs_v) / scale;
            l += e*e;
          }
          return l;
        };
        Real base = compute_obs_loss(p_nd, Sg);
        obs_loss = base;
        // Finite diff gradients
        Real pd = 1e-6;
        Real loss_p = compute_obs_loss(p_nd + pd, Sg);
        Real loss_s = compute_obs_loss(p_nd, Sg + pd);
        dL_dp = (loss_p - base) / pd;
        dL_ds = (loss_s - base) / pd;

        loss_data += obs_loss;
        // Scale gradients by w_data and chain rule through constraints
        Real gp = w_data * dL_dp * dcdp;
        Real gs = w_data * dL_ds * dcds;
        add_grad(obs.x, obs.y, obs.t, gp, gs);
        gnorm_data += gp*gp + gs*gs;
      }
    }

    // ── Total loss ──────────────────────────────────────────────────
    Real total_loss = w_o * loss_o + w_g * loss_g
                    + w_bc * loss_bc
                    + w_ic * loss_ic
                    + w_bounds * loss_bounds
                    + w_sg_global * loss_sg_global
                    + w_well * loss_well
                    + w_data * loss_data
                    + lambda_mass_conservation_ * loss_mass
                    + lambda_anchor * loss_anchor;

    // ── Update running EMAs for adaptive weighting ───────────────────
    ema_o     = ema_decay * ema_o     + (1.0 - ema_decay) * loss_o;
    ema_g     = ema_decay * ema_g     + (1.0 - ema_decay) * loss_g;
    ema_bc    = ema_decay * ema_bc    + (1.0 - ema_decay) * loss_bc;
    ema_ic    = ema_decay * ema_ic    + (1.0 - ema_decay) * loss_ic;
    ema_well  = ema_decay * ema_well  + (1.0 - ema_decay) * loss_well;
    ema_bounds = ema_decay * ema_bounds + (1.0 - ema_decay) * loss_bounds;
    if (!history_data_.empty()) ema_data = ema_decay * ema_data + (1.0 - ema_decay) * loss_data;

    last_total = total_loss;
    // Track best checkpoints: weighted (legacy) and fixed-physical (oil+gas+bc)
    // Fixed uses constant lambdas 1,1,2 so two equally accurate physical states
    // don't get reordered by EMA weight shifts. When history data is present,
    // the user's fixed lambda_data weights the data term too — otherwise the
    // restored checkpoint would ignore data fit entirely (no-op when no data).
    Real fixed_physical = loss_o + loss_g + 2.0 * loss_bc; // (a) fixed-weight
    if (!history_data_.empty()) fixed_physical += lambda_data_ * loss_data;
    Real raw_oil_gas = loss_o + loss_g; // (b) raw
    (void)raw_oil_gas;
    if (total_loss < best_total) {
      best_total = total_loss;
      best_epoch = static_cast<int>(epoch);
      best_model = model_->clone();
      best_model->sync_raw_from(*model_);
    }
    if (fixed_physical < best_physical) {
      best_physical = fixed_physical;
      best_physical_epoch = static_cast<int>(epoch);
      best_physical_model = model_->clone();
      best_physical_model->sync_raw_from(*model_);
    }

    if (epoch_cb_)
      epoch_cb_(static_cast<int>(epoch), loss_o, loss_g, loss_bc, loss_ic, loss_bounds, loss_well, loss_mass, loss_anchor, loss_data, total_loss);
    // ── Log effective per-term adaptive weights (EMA) every epoch ───────
    // w_mass and w_anchor are fixed (not EMA), others are lambda * (1/ema)
    if (weight_cb_) weight_cb_(static_cast<int>(epoch), w_o, w_g, w_bc, w_ic, w_bounds, w_well, lambda_mass_conservation_, lambda_anchor, w_data);
    if (emit_ledger_) {
      std::cerr << "__HAQL_WEIGHTS__ {\"epoch\":" << epoch
                << ",\"w_o\":" << w_o << ",\"w_g\":" << w_g << ",\"w_bc\":" << w_bc
                << ",\"w_ic\":" << w_ic << ",\"w_bounds\":" << w_bounds << ",\"w_well\":" << w_well
                << ",\"w_data\":" << w_data
                << ",\"w_mass\":" << lambda_mass_conservation_ << ",\"w_anchor\":" << lambda_anchor
                << ",\"ema_o\":" << ema_o << ",\"ema_g\":" << ema_g << ",\"ema_bc\":" << ema_bc
                << ",\"ema_ic\":" << ema_ic << ",\"ema_data\":" << ema_data << ",\"ema_bounds\":" << ema_bounds
                << ",\"loss_o\":" << loss_o << ",\"loss_g\":" << loss_g
                << ",\"loss_bc\":" << loss_bc << ",\"loss_ic\":" << loss_ic << ",\"loss_data\":" << loss_data << ",\"total\":" << total_loss << "}\n";
      // ── Log per-term gradient norms for first 5 epochs (diagnose detached oil/gas) ─
      if (epoch < 5) {
        auto gnorm = [&](Real g2){ return std::sqrt(g2 + 1e-30); };
        std::cerr << "__HAQL_GRADNORM__ {\"epoch\":" << epoch
                  << ",\"gnorm_o\":" << gnorm(gnorm_o)
                  << ",\"gnorm_g\":" << gnorm(gnorm_g)
                  << ",\"gnorm_bc\":" << gnorm(gnorm_bc)
                  << ",\"gnorm_ic\":" << gnorm(gnorm_ic)
                  << ",\"gnorm_bounds\":" << gnorm(gnorm_bounds)
                  << ",\"gnorm_well\":" << gnorm(gnorm_well)
                  << ",\"gnorm_mass\":" << gnorm(gnorm_mass)
                  << ",\"gnorm_anchor\":" << gnorm(gnorm_anchor)
                  << ",\"gnorm_data\":" << gnorm(gnorm_data)
                  << ",\"gnorm_total\":" << gnorm(gnorm_o+gnorm_g+gnorm_bc+gnorm_ic+gnorm_bounds+gnorm_well+gnorm_mass+gnorm_anchor+gnorm_data)
                  << "}\n";
      }
    }

    // ── RAR: add high-residual points ────────────────────────────────
    if (rar_interval > 0 && epoch % rar_interval == 0 && epoch < n_epochs - 1) {
      Index n_candidates = std::max<Index>(n_interior / 10, 50);
      Index n_add = std::max<Index>(n_candidates / 10, 5);
      auto pool = (cluster_ratio_ > 0.0 && !well_xy.empty())
        ? sampler_.sample_with_well_refinement(
            n_candidates, 0, 0,
            0.0, 1.0, 0.0, 1.0, t_min, t_max,
            well_xy, cluster_ratio_, cluster_sigma_,
            well_cluster_frac_, well_cluster_radius_)
        : sampler_.sample_2d(
            n_candidates, 0, 0,
            0.0, 1.0, 0.0, 1.0, t_min, t_max);

      struct Cand { Real x, y, t; Real r; };
      std::vector<Cand> cands;
      cands.reserve(static_cast<std::size_t>(n_candidates));
      for (Index ci = 0; ci < n_candidates; ++ci) {
        Real xc = pool.interior.at(ci, 0);
        Real yc = pool.interior.at(ci, 1);
        Real tc = pool.interior.at(ci, 2);
        auto cc  = nn_fn(xc, yc, tc);
        auto tp  = nn_fn(xc, yc, tc + eps);
        auto xp  = nn_fn(xc + eps, yc, tc);
        auto xm  = nn_fn(xc - eps, yc, tc);
        auto yp  = nn_fn(xc, yc + eps, tc);
        auto ym  = nn_fn(xc, yc - eps, tc);
        Real pv[6] = {cc.first, tp.first, xp.first, xm.first, yp.first, ym.first};
        Real sv[6] = {cc.second, tp.second, xp.second, xm.second, yp.second, ym.second};
        if (use_idw_constraint_) {
          for (int si = 0; si < 6; ++si) {
            pv[si] = constrain_p(xc, yc, pv[si]).first;
            sv[si] = constrain_s(xc, yc, sv[si]).first;
          }
        }
        Real r_o = eval_oil_residual(pv[0], pv[1], pv[2], pv[3], pv[4], pv[5],
                                      sv[0], sv[1], sv[2], sv[3], sv[4], sv[5],
                                      xc, yc, reservoir_, eps);
        Real r_g = eval_gas_residual(pv[0], pv[1], pv[2], pv[3], pv[4], pv[5],
                                      sv[0], sv[1], sv[2], sv[3], sv[4], sv[5],
                                      xc, yc, reservoir_, eps);
        cands.push_back({xc, yc, tc, std::abs(r_o) + std::abs(r_g)});
      }
      std::sort(cands.begin(), cands.end(),
                [](const Cand& a, const Cand& b) { return a.r > b.r; });
      for (Index ci = 0; ci < n_add && ci < static_cast<Index>(cands.size()); ++ci)
        rar_points_.push_back({cands[ci].x, cands[ci].y, cands[ci].t});
    }

    // ── Cosine LR schedule ───────────────────────────────────────────
    if (cosine_decay_) {
      Real frac = static_cast<Real>(epoch) / static_cast<Real>(n_epochs);
      Real lr = cosine_lr_min_ratio_ * base_lr_
              + 0.5 * (1.0 - cosine_lr_min_ratio_) * base_lr_
                * (1.0 + std::cos(M_PI * frac));
      optimizer_->set_lr(lr);
    }

    // ── Backward pass ────────────────────────────────────────────────
    model_->zero_grad();
    if (nthreads == 1 || evals.size() < 64) {
      for (auto& ep : evals) {
        model_->forward_raw(ep.x, ep.y, ep.t);
        model_->backward_raw(ep.grad_p, ep.grad_s);
      }
    } else {
      // Chunk eval points across workers; each accumulates into its own
      // raw gradient buffers, reduced into the master afterwards.
      Index n_ev = static_cast<Index>(evals.size());
      Index eper = (n_ev + nthreads - 1) / nthreads;
#ifdef _OPENMP
#pragma omp parallel num_threads(static_cast<int>(nthreads))
#endif
      {
        Index tid = 0;
#ifdef _OPENMP
        tid = static_cast<Index>(omp_get_thread_num());
#endif
        auto& net = *workers[static_cast<std::size_t>(tid)];
        net.zero_grad();
        Index i0 = tid * eper;
        Index i1 = std::min(n_ev, i0 + eper);
        for (Index i = i0; i < i1; ++i) {
          const auto& ep = evals[static_cast<std::size_t>(i)];
          net.forward_raw(ep.x, ep.y, ep.t);
          net.backward_raw(ep.grad_p, ep.grad_s);
        }
      }
      for (auto& wk : workers) model_->accumulate_grads_from(*wk);
    }

    // Push contiguous raw gradients into the autograd Values for the
    // optimizer, then re-sync raw weight mirrors after the step.
    model_->flush_grads();

    // ── Gradient clipping ────────────────────────────────────────────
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
    model_->sync_weights();

    // Push updated weights into all thread-worker mirrors.
    if (nthreads > 1)
      for (auto& wk : workers) wk->sync_raw_from(*model_);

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
  // Restore best checkpoint for reporting — use fixed-physical (oil+gas+bc) not EMA-weighted total
  // Weighted total can reorder equally accurate physical states due to w_* shifts; fixed is stable.
  // We keep both for comparison logging, but report fixed-physical best.
  auto* chosen_model = best_physical_model ? best_physical_model.get() : best_model.get();
  int chosen_epoch = best_physical_model ? best_physical_epoch : best_epoch;
  Real chosen_total = best_physical_model ? best_physical : best_total;
  if (chosen_model && chosen_epoch >= 0) {
    model_->sync_raw_from(*chosen_model);
    model_->sync_weights();
    if (nthreads > 1)
      for (auto& wk : workers) wk->sync_raw_from(*model_);
    // NOTE: `verbose` is Index (unsigned), so any `>= 0` gate is dead.
    // This summary always prints (behavior preserved); per-epoch lines
    // above remain gated on `verbose > 0`.
    {
      std::cout << "[best] checkpoint epoch " << chosen_epoch << " fixed_physical=" << chosen_total
                << " (weighted best ep " << best_epoch << " total=" << best_total
                << " final ep " << (n_epochs-1) << " total=" << last_total << ")\n";
    }
  } else if (best_model && best_epoch >= 0) {
    model_->sync_raw_from(*best_model);
    model_->sync_weights();
    if (nthreads > 1)
      for (auto& wk : workers) wk->sync_raw_from(*model_);
    {
      std::cout << "[best] checkpoint epoch " << best_epoch << " total=" << best_total << " (final epoch " << (n_epochs-1) << " total=" << last_total << ")\n";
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
  // The well-target interpolation must be LOCALISED to the well drainage
  // footprint. Painting w_prod*sg_prod_target_ across the whole field pins
  // mid-field Sg to a scaled copy of the producer wellblock value (e.g.
  // ~2.5-3.5% at center / mid-diagonal when sg_prod=0.05), which the
  // reference solver does not have — injected gas banks at the producer
  // and the far field stays gas-free. Decay the target blend with distance
  // to the nearest well; far from wells Sg is then governed by the PDE
  // residual + far-field Sg anchor instead of the wellblock paint.
  const Real sg_footprint = 0.10; // domain units (1000 ft of 10000 ft)
  Real dsq = std::min(d_inj * d_inj, d_prod * d_prod);
  Real K_loc = std::exp(-0.5 * dsq / (sg_footprint * sg_footprint));
  Real s_c = K_loc * (w_inj * sg_inj_target_ + w_prod * sg_prod_target_)
           + d_prod_val * t_val;
  return {s_c, d_prod_val * (1.0 - t_val * t_val)};
}

std::pair<Real, Real> TwoPhasePINNSolver::hard_ic_adjust(Real p_raw, Real s_raw, Real t, Real& dp, Real& ds) const {
  if (!use_hard_ic_) { dp = 1.0; ds = 1.0; return {p_raw, s_raw}; }
  Real tn = t / (t_max_ > 0 ? t_max_ : 150.0);
  if (tn < 0) { tn = 0; } if (tn > 1) { tn = 1; }
  Real tp = std::tanh(p_raw);
  Real ts = std::tanh(s_raw);
  dp = tn * 0.2 * (1 - tp*tp);
  ds = tn * 0.05 * (1 - ts*ts);
  Real p = 1.0 + tn * 0.2 * tp;
  Real s = tn * 0.05 * (ts + 1.0); // map tanh [-1,1] -> [0,0.1] at tn=1
  if (s < 0) s = 0;
  if (s > 0.8) s = 0.8;
  return {p, s};
}

std::pair<Real, Real> TwoPhasePINNSolver::predict(Real x, Real y, Real t) {
  auto [p_raw, s_raw] = model_->forward_raw(x, y, t);
  Real dp, ds;
  auto [p_h, s_h] = hard_ic_adjust(p_raw, s_raw, t, dp, ds);
  if (use_idw_constraint_) {
    return {constrain_p(x, y, p_h).first,
            constrain_s(x, y, s_h).first};
  }
  return {p_h, s_h};
}

} // namespace haql
