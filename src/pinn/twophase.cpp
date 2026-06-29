#include "haql/pinn/twophase.h"
#include "haql/core/math.h"
#include <cmath>

namespace haql {

// ── TwoPhaseReservoir ────────────────────────────────────────────────────

TwoPhaseReservoir::TwoPhaseReservoir(
    const PVTTable& pvt, const RelPerm& relperm,
    Real phi, Real k, Real p_i,
    Real dx_block, Real sigma)
  : pvt_(pvt), relperm_(relperm),
    phi_(phi), k_(k), p_i_(p_i),
    flux_scale_(BETA_C * k / (L_ * L_)),
    sigma_(sigma)
{
  // Reference properties at initial pressure (psi)
  auto init = pvt_.evaluate(p_i);
  Bo_ref_ = init.Bo;
  Bg_ref_ = init.Bg;
  Rs_ref_ = init.Rs;
  muo_ref_ = init.muo;
  mug_ref_ = init.mug;

  // Peaceman well index (field units)
  peaceman_.compute(k, h_total_, dx_block);
}

void TwoPhaseReservoir::set_perm_function(
    std::function<Real(Real, Real)> perm) {
  perm_func_ = std::move(perm);
}

Real TwoPhaseReservoir::nd_permeability(Real x, Real y) const {
  return perm_func_(x, y);
}

Real TwoPhaseReservoir::gaussian_factor(
    Real x, Real y, Real wx, Real wy) const {
  Real r2 = (x - wx) * (x - wx) + (y - wy) * (y - wy);
  return math_exp(-r2 / (2.0 * sigma_ * sigma_))
       / (2.0 * HAQL_PI * sigma_ * sigma_);
}

void TwoPhaseReservoir::set_injector(Real rate, Real x, Real y) {
  injector_ = {WellControl::RATE, rate, 14.7, x, y};
}

void TwoPhaseReservoir::set_producer_bhp(Real pwf, Real x, Real y) {
  producer_ = {WellControl::BHP, 0.0, pwf, x, y};
}

void TwoPhaseReservoir::set_producer_rate(Real rate, Real x, Real y) {
  producer_ = {WellControl::RATE, rate, 14.7, x, y};
}

// ── Well source ──────────────────────────────────────────────────────────
// The well source returns a PDE source term in 1/day.
//
// Oil source (producer):
//   q_o [STB/day] → q_o * Bo(p_prod) [RB/day] → /(h*L²) * G [1/day]
//   For BHP control: q_o = WI_base * kro/μo * (p_prod - pwf) [STB/day]
//
// Gas source (injector, rate control):
//   q_g [Mscf/day] → q_g * 1000 * Bg(p_inj) [scf→RB/day] → /(h*L²) * G [1/day]

Real TwoPhaseReservoir::well_source(Real x, Real y, bool is_gas,
                                     Real p_prod, Real Sg_prod,
                                     Real p_inj) const {
  Real total = 0.0;
  Real inv_V = inv_volume();

  // ── Producer (oil) ────────────────────────────────────────────────────
  Real q_o_RB = 0.0;
  if (producer_.control == WellControl::BHP) {
    // Peaceman: q_o = WI_o * (p_well - pwf)  [STB/day]
    Real kro_val = relperm_.kro(Sg_prod);
    Real muo_val = pvt_.muo(p_prod * p_i_);
    Real Bo_val  = pvt_.Bo(p_prod * p_i_);
    Real WI_o = peaceman_.oil_WI(kro_val, muo_val, Bo_val);
    Real dp = (p_prod * p_i_) - producer_.p_wf;  // psi
    if (dp > 0.0) {
      q_o_RB = WI_o * dp * Bo_val;  // RB/day
    }
  } else {
    // Rate-controlled producer
    q_o_RB = producer_.rate * pvt_.Bo(p_prod * p_i_);  // RB/day
  }
  total += gaussian_factor(x, y, producer_.x, producer_.y) * q_o_RB * inv_V;

  // ── Injector (gas) ───────────────────────────────────────────────────
  if (is_gas && injector_.rate != 0.0) {
    // Rate-controlled gas injector: q_g [Mscf/day] → RB/day
    Real Bg_val = pvt_.Bg(p_inj * p_i_);
    Real q_g_RB = injector_.rate * 1000.0 * Bg_val;  // RB/day (Mscf→scf→RB)
    total -= gaussian_factor(x, y, injector_.x, injector_.y) * q_g_RB * inv_V;
  }

  return total;
}

// ── Helper: transmissibilities ──────────────────────────────────────────
// T_o = βc·k/L² · k̃(x,y) · kro(Sg) / (μo(p̃)·Bo(p̃))
// Units: [1/day]/[psi] — when multiplied by dp (psi) and divided by dx̃²,
// the net is 1/day.

static Real compute_To(const TwoPhaseReservoir& res,
                       Real x, Real y, Real p_nd, Real Sg) {
  Real k_val = res.nd_permeability(x, y);
  Real kro_val = res.kro(Sg);
  Real muo_val = res.muo(p_nd);
  Real Bo_val = res.Bo(p_nd);
  return res.flux_scale() * k_val * kro_val / (muo_val * Bo_val);
}

static Real compute_Tg_combined(const TwoPhaseReservoir& res,
                                Real x, Real y, Real p_nd, Real Sg) {
  Real k_val = res.nd_permeability(x, y);
  Real krg_val = res.krg(Sg);
  Real kro_val = res.kro(Sg);
  Real muo_val = res.muo(p_nd);
  Real mug_val = res.mug(p_nd);
  Real Bo_val = res.Bo(p_nd);
  Real Bg_val = res.Bg(p_nd);
  Real Rs_val = res.Rs(p_nd);
  return res.flux_scale() * (
      k_val * krg_val / (mug_val * Bg_val)
    + Rs_val * k_val * kro_val / (muo_val * Bo_val));
}

// ── Spatial divergence of T·∇p via central differences ──────────────────
static Real compute_div_T_grad_p(
    const TwoPhaseReservoir& res,
    Real x, Real y,
    const std::function<std::pair<Real,Real>(Real,Real)>& pg_at_xy,
    Real eps, bool combined_gas) {
  auto get_T = [&](Real xp, Real yp) -> Real {
    auto [p_val, Sg_val] = pg_at_xy(xp, yp);
    return combined_gas
      ? compute_Tg_combined(res, xp, yp, p_val, Sg_val)
      : compute_To(res, xp, yp, p_val, Sg_val);
  };
  auto get_p = [&](Real xp, Real yp) -> Real {
    return pg_at_xy(xp, yp).first;
  };

  Real p_here  = get_p(x, y);
  Real p_xp    = get_p(x + eps, y);
  Real p_xm    = get_p(x - eps, y);
  Real p_yp    = get_p(x, y + eps);
  Real p_ym    = get_p(x, y - eps);

  Real To_xp   = get_T(x + eps, y);
  Real To_xm   = get_T(x - eps, y);
  Real To_yp   = get_T(x, y + eps);
  Real To_ym   = get_T(x, y - eps);
  Real To_here = get_T(x, y);

  Real T_x_plus  = 0.5 * (To_here + To_xp);
  Real T_x_minus = 0.5 * (To_here + To_xm);
  Real T_y_plus  = 0.5 * (To_here + To_yp);
  Real T_y_minus = 0.5 * (To_here + To_ym);

  // dp/dx̃ ≈ (p_xp - p_here) / eps  (non-dim p, non-dim x)
  // div term: d/dx̃[T · dp/dx̃]  → units of 1/day
  Real flux_x_plus  = T_x_plus  * (p_xp  - p_here) / eps;
  Real flux_x_minus = T_x_minus * (p_here - p_xm)  / eps;
  Real flux_y_plus  = T_y_plus  * (p_yp  - p_here) / eps;
  Real flux_y_minus = T_y_minus * (p_here - p_ym)  / eps;

  return (flux_x_plus - flux_x_minus) / eps
       + (flux_y_plus - flux_y_minus) / eps;
}

// ── Oil equation residual ────────────────────────────────────────────────

Real TwoPhaseReservoir::compute_oil_residual(
    Real x, Real y, Real t,
    const std::function<std::pair<Real,Real>(Real,Real,Real)>& nn) const {
  auto [p_t, Sg_t]   = nn(x, y, t);
  auto [p_te, Sg_te] = nn(x, y, t + eps_);
  Real So_t  = 1.0 - Sg_t;
  Real So_te = 1.0 - Sg_te;

  // Accumulation: ∂(φ·So/Bo)/∂t  [1/day]
  Real acc_t  = phi_ * So_t  / Bo(p_t);
  Real acc_te = phi_ * So_te / Bo(p_te);
  Real accumulation = (acc_te - acc_t) / eps_;

  // Spatial flux divergence [1/day]
  auto pg_at = [&](Real xp, Real yp) {
    return nn(xp, yp, t);
  };
  Real div = compute_div_T_grad_p(*this, x, y, pg_at, eps_, false);

  // Well source [1/day] — use well-block p,Sg from NN
  auto [p_prod, Sg_prod] = nn(producer_.x, producer_.y, t);
  auto [p_inj, Sg_inj]   = nn(injector_.x, injector_.y, t);
  (void)Sg_inj;
  Real src = well_source(x, y, false, p_prod, Sg_prod, p_inj);

  return accumulation - div + src;
}

// ── Gas equation residual

Real TwoPhaseReservoir::compute_gas_residual(
    Real x, Real y, Real t,
    const std::function<std::pair<Real,Real>(Real,Real,Real)>& nn) const {
  auto [p_t, Sg_t]   = nn(x, y, t);
  auto [p_te, Sg_te] = nn(x, y, t + eps_);
  Real So_t  = 1.0 - Sg_t;
  Real So_te = 1.0 - Sg_te;

  // Accumulation: ∂/∂t(φ·(Sg/Bg + Rs·So/Bo))  [1/day]
  Real acc_t  = phi_ * (Sg_t / Bg(p_t) + Rs(p_t) * So_t / Bo(p_t));
  Real acc_te = phi_ * (Sg_te / Bg(p_te) + Rs(p_te) * So_te / Bo(p_te));
  Real accumulation = (acc_te - acc_t) / eps_;

  // Spatial flux divergence [1/day]
  auto pg_at = [&](Real xp, Real yp) {
    return nn(xp, yp, t);
  };
  Real div = compute_div_T_grad_p(*this, x, y, pg_at, eps_, true);

  // Well source [1/day]
  auto [p_prod, Sg_prod] = nn(producer_.x, producer_.y, t);
  auto [p_inj, Sg_inj]   = nn(injector_.x, injector_.y, t);
  (void)Sg_inj;
  Real src = well_source(x, y, true, p_prod, Sg_prod, p_inj);

  return accumulation - div + src;
}

// ── BC residual ─────────────────────────────────────────────────────────

Real TwoPhaseReservoir::compute_bc_residual(
    Real x, Real y, Real t,
    const std::function<Real(Real,Real,Real)>& nn_p) const {
  Real tol = 1e-6;
  if (math_abs(x) < tol)
    return (nn_p(x + eps_, y, t) - nn_p(x, y, t)) / eps_;
  if (math_abs(x - 1.0) < tol)
    return (nn_p(x, y, t) - nn_p(x - eps_, y, t)) / eps_;
  if (math_abs(y) < tol)
    return (nn_p(x, y + eps_, t) - nn_p(x, y, t)) / eps_;
  if (math_abs(y - 1.0) < tol)
    return (nn_p(x, y, t) - nn_p(x, y - eps_, t)) / eps_;
  return 0.0;
}

Real TwoPhaseReservoir::compute_ic_pressure(Real x, Real y) const {
  (void)x; (void)y;
  return 1.0;
}

Real TwoPhaseReservoir::compute_ic_saturation(Real x, Real y) const {
  (void)x; (void)y;
  return 0.0;  // S_g(t=0) = 0 (above bubble point)
}

} // namespace haql