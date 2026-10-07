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
    flux_scale_(BETA_C * k * p_i / (L_ * L_)),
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
  injector_phase_ = WellPhase::GAS;
}

void TwoPhaseReservoir::set_injector_water(Real rate, Real x, Real y) {
  injector_ = {WellControl::RATE, rate, 14.7, x, y};
  injector_phase_ = WellPhase::WATER;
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
//   q_o [STB/day] → q_o * Bo(p_prod) [RB/day] → *5.615 [ft³/day] → /(h*L²) * G [1/day]
//   For BHP control: q_o = WI_base * kro/μo * (p_prod - pwf) [STB/day]
//   1 RB = 5.615 ft³ is required: inv_volume() is 1/ft³.
//
// Gas source (injector, rate control):
//   q_g [Mscf/day] → q_g * 1000 * Bg(p_inj) [RB/day] → *5.615 → /(h*L²) * G [1/day]

/// Reservoir barrel → cubic feet (field units). Required because
/// inv_volume() = 1/(h·L²) is 1/ft³ while q·B is RB/day.
static constexpr Real RB_TO_FT3 = 5.615;

Real TwoPhaseReservoir::well_source(Real x, Real y, bool is_gas,
                                     Real p_prod, Real Sg_prod,
                                     Real p_inj) const {
  Real total = 0.0;
  Real inv_V = inv_volume();

  // ── Producer (oil) ────────────────────────────────────────────────────
  Real q_o_RB = 0.0;
  if (producer_.control == WellControl::BHP) {
    // Peaceman: q_o = WI_o * (p_well - pwf)  [STB/day]
    Real kro_val = water_enabled_
      ? relperm_.kro3(Sg_prod, well_Sw_prod_)
      : relperm_.kro(Sg_prod);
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
  total += gaussian_factor(x, y, producer_.x, producer_.y) * q_o_RB * RB_TO_FT3 * inv_V;

  // ── Injector (gas) ───────────────────────────────────────────────────
  if (is_gas && injector_.rate != 0.0 && injector_phase_ == WellPhase::GAS) {
    // Rate-controlled gas injector: q_g [Mscf/day] → RB/day → ft³/day
    Real Bg_val = pvt_.Bg(p_inj * p_i_);
    Real q_g_RB = injector_.rate * 1000.0 * Bg_val;  // RB/day (Mscf→scf→RB)
    total -= gaussian_factor(x, y, injector_.x, injector_.y) * q_g_RB * RB_TO_FT3 * inv_V;
  }

  return total;
}

// ── Water well source ────────────────────────────────────────────────────
// Water accumulation/divergence uses the same 1/day source scaling.
//   producer (BHP):  q_w = WI_w(krw,μw,Bw)·(p_well − pwf)  [STB/day]
//                    q_w_RB = q_w·Bw  [RB/day]
//   injector (water): q_w_RB = rate_w·Bw  [RB/day]  (rate control)

Real TwoPhaseReservoir::well_source_water(
    Real x, Real y, Real p_prod, Real Sw_prod, Real p_inj) const {
  (void)p_inj;
  Real total = 0.0;
  Real inv_V = inv_volume();

  // ── Producer (water) ─────────────────────────────────────────────────
  Real q_w_RB = 0.0;
  if (producer_.control == WellControl::BHP) {
    // Peaceman: q_w = WI_w(krw(Sw), μw, Bw) * (p_well − pwf)  [STB/day]
    Real krw_val = relperm_.krw(Sw_prod);
    Real muw_val = muw_ref_;
    Real Bw_val  = Bw_ref_;
    Real WI_w = peaceman_.water_WI(krw_val, muw_val, Bw_val);
    Real dp = (p_prod * p_i_) - producer_.p_wf;  // psi
    if (dp > 0.0) {
      q_w_RB = WI_w * dp * Bw_val;  // RB/day
    }
  } else {
    // Rate-controlled producer: water produced at injected fraction
    q_w_RB = producer_.rate * Bw_ref_ * 0.0;  // no water cut yet (single prod rate)
  }
  total += gaussian_factor(x, y, producer_.x, producer_.y) * q_w_RB * RB_TO_FT3 * inv_V;

  // ── Injector (water) ─────────────────────────────────────────────────
  if (injector_phase_ == WellPhase::WATER && injector_.rate != 0.0) {
    Real Bw_val = Bw_ref_;
    Real q_w_RB_inj = injector_.rate * Bw_val;  // RB/day
    total -= gaussian_factor(x, y, injector_.x, injector_.y) * q_w_RB_inj * RB_TO_FT3 * inv_V;
  }

  return total;
}

// ── Helper: mobilities (k separated for harmonic averaging) ───────────────
// T_face = flux_scale * k_harm * mob_upwind. k_harm + upstream live in the
// div helpers below; these scalar helpers are kept for tests/tools.

// ── Spatial divergence of T·∇p via upstream mobility + harmonic k ──────
// Face transmissibility: T_face = flux_scale * k_harm * mob_upwind, where
// k_harm = 2*k1*k2/(k1+k2) and mob is kro/(muo*Bo) (oil) or the combined
// gas mobility. Upstream is chosen by the pressure gradient sign so the
// gas front does not smear when Sg→0 (arithmetic averaging conducts
// even when the upstream block is immobile).
static Real compute_div_T_grad_p(
    const TwoPhaseReservoir& res,
    Real x, Real y,
    const std::function<std::pair<Real,Real>(Real,Real)>& pg_at_xy,
    Real eps, bool combined_gas) {
  auto get_k = [&](Real xp, Real yp) -> Real {
    return res.nd_permeability(xp, yp);
  };
  auto get_mob = [&](Real xp, Real yp) -> Real {
    auto [p_val, Sg_val] = pg_at_xy(xp, yp);
    if (!combined_gas)
      return res.kro(Sg_val) / (res.muo(p_val) * res.Bo(p_val));
    return res.krg(Sg_val) / (res.mug(p_val) * res.Bg(p_val))
         + res.Rs(p_val) * res.kro(Sg_val) / (res.muo(p_val) * res.Bo(p_val));
  };
  auto get_p = [&](Real xp, Real yp) -> Real {
    return pg_at_xy(xp, yp).first;
  };
  auto k_harm = [](Real k1, Real k2) -> Real {
    Real denom = k1 + k2;
    if (denom < 1e-30) return 0.0;
    return 2.0 * k1 * k2 / denom;
  };

  Real p_here  = get_p(x, y);
  Real p_xp    = get_p(x + eps, y);
  Real p_xm    = get_p(x - eps, y);
  Real p_yp    = get_p(x, y + eps);
  Real p_ym    = get_p(x, y - eps);

  Real k_here = get_k(x, y);
  Real k_xp = get_k(x + eps, y);
  Real k_xm = get_k(x - eps, y);
  Real k_yp = get_k(x, y + eps);
  Real k_ym = get_k(x, y - eps);

  Real m_here = get_mob(x, y);
  Real m_xp = get_mob(x + eps, y);
  Real m_xm = get_mob(x - eps, y);
  Real m_yp = get_mob(x, y + eps);
  Real m_ym = get_mob(x, y - eps);

  // Upstream mobility: flow xp→here if p_xp > p_here, else here→xp.
  Real T_x_plus  = res.flux_scale() * k_harm(k_here, k_xp) * (p_xp >= p_here ? m_xp : m_here);
  Real T_x_minus = res.flux_scale() * k_harm(k_here, k_xm) * (p_here >= p_xm ? m_here : m_xm);
  Real T_y_plus  = res.flux_scale() * k_harm(k_here, k_yp) * (p_yp >= p_here ? m_yp : m_here);
  Real T_y_minus = res.flux_scale() * k_harm(k_here, k_ym) * (p_here >= p_ym ? m_here : m_ym);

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

// ── Three-phase residuals ────────────────────────────────────────────────

namespace {

// Spatial divergence of T·∇p, three-phase, upstream mobility + harmonic k.
// flux_sel: 0 = oil, 1 = gas (combined), 2 = water.
Real compute_div3(
    const TwoPhaseReservoir& res, Real x, Real y,
    const std::function<std::tuple<Real,Real,Real>(Real,Real)>& psw_at_xy,
    Real eps, int flux_sel) {
  auto get_k = [&](Real xp, Real yp) -> Real {
    return res.nd_permeability(xp, yp);
  };
  auto get_mob = [&](Real xp, Real yp) -> Real {
    auto [p, Sg, Sw] = psw_at_xy(xp, yp);
    if (flux_sel == 0)
      return res.kro3(Sg, Sw) / (res.muo(p) * res.Bo(p));
    if (flux_sel == 1)
      return res.krg(Sg) / (res.mug(p) * res.Bg(p))
           + res.Rs(p) * res.kro3(Sg, Sw) / (res.muo(p) * res.Bo(p));
    return res.krw(Sw) / (res.muw(p) * res.Bw(p));
  };
  auto get_p = [&](Real xp, Real yp) -> Real {
    return std::get<0>(psw_at_xy(xp, yp));
  };
  auto k_harm = [](Real k1, Real k2) -> Real {
    Real denom = k1 + k2;
    if (denom < 1e-30) return 0.0;
    return 2.0 * k1 * k2 / denom;
  };

  Real p_here  = get_p(x, y);
  Real p_xp    = get_p(x + eps, y);
  Real p_xm    = get_p(x - eps, y);
  Real p_yp    = get_p(x, y + eps);
  Real p_ym    = get_p(x, y - eps);

  Real k_here = get_k(x, y);
  Real k_xp = get_k(x + eps, y);
  Real k_xm = get_k(x - eps, y);
  Real k_yp = get_k(x, y + eps);
  Real k_ym = get_k(x, y - eps);

  Real m_here = get_mob(x, y);
  Real m_xp = get_mob(x + eps, y);
  Real m_xm = get_mob(x - eps, y);
  Real m_yp = get_mob(x, y + eps);
  Real m_ym = get_mob(x, y - eps);

  Real T_x_plus  = res.flux_scale() * k_harm(k_here, k_xp) * (p_xp >= p_here ? m_xp : m_here);
  Real T_x_minus = res.flux_scale() * k_harm(k_here, k_xm) * (p_here >= p_xm ? m_here : m_xm);
  Real T_y_plus  = res.flux_scale() * k_harm(k_here, k_yp) * (p_yp >= p_here ? m_yp : m_here);
  Real T_y_minus = res.flux_scale() * k_harm(k_here, k_ym) * (p_here >= p_ym ? m_here : m_ym);

  Real flux_x_plus  = T_x_plus  * (p_xp  - p_here) / eps;
  Real flux_x_minus = T_x_minus * (p_here - p_xm)  / eps;
  Real flux_y_plus  = T_y_plus  * (p_yp  - p_here) / eps;
  Real flux_y_minus = T_y_minus * (p_here - p_ym)  / eps;

  return (flux_x_plus - flux_x_minus) / eps
       + (flux_y_plus - flux_y_minus) / eps;
}

} // namespace

Real TwoPhaseReservoir::compute_oil_residual3(
    Real x, Real y, Real t,
    const std::function<std::tuple<Real,Real,Real>(Real,Real,Real)>& nn) const {
  auto [p_t, Sg_t, Sw_t]   = nn(x, y, t);
  auto [p_te, Sg_te, Sw_te] = nn(x, y, t + eps_);
  Real So_t  = 1.0 - Sg_t - Sw_t;
  Real So_te = 1.0 - Sg_te - Sw_te;

  Real acc_t  = phi_ * So_t  / Bo(p_t);
  Real acc_te = phi_ * So_te / Bo(p_te);
  Real accumulation = (acc_te - acc_t) / eps_;

  auto psw_at = [&](Real xp, Real yp) {
    return nn(xp, yp, t);
  };
  Real div = compute_div3(*this, x, y, psw_at, eps_, 0);

  auto [p_prod, Sg_prod, Sw_prod] = nn(producer_.x, producer_.y, t);
  auto [p_inj, Sg_inj, Sw_inj]   = nn(injector_.x, injector_.y, t);
  (void)Sg_inj; (void)Sw_inj;

  Real p_save  = well_p_prod_; Real s_save = well_Sg_prod_; Real w_save = well_Sw_prod_;
  well_p_prod_ = p_prod; well_Sg_prod_ = Sg_prod; well_Sw_prod_ = Sw_prod;
  Real src = well_source(x, y, false, p_prod, Sg_prod, p_inj);
  well_p_prod_ = p_save; well_Sg_prod_ = s_save; well_Sw_prod_ = w_save;

  return accumulation - div + src;
}

Real TwoPhaseReservoir::compute_gas_residual3(
    Real x, Real y, Real t,
    const std::function<std::tuple<Real,Real,Real>(Real,Real,Real)>& nn) const {
  auto [p_t, Sg_t, Sw_t]   = nn(x, y, t);
  auto [p_te, Sg_te, Sw_te] = nn(x, y, t + eps_);
  Real So_t  = 1.0 - Sg_t - Sw_t;
  Real So_te = 1.0 - Sg_te - Sw_te;

  Real acc_t  = phi_ * (Sg_t / Bg(p_t) + Rs(p_t) * So_t / Bo(p_t));
  Real acc_te = phi_ * (Sg_te / Bg(p_te) + Rs(p_te) * So_te / Bo(p_te));
  Real accumulation = (acc_te - acc_t) / eps_;

  auto psw_at = [&](Real xp, Real yp) {
    return nn(xp, yp, t);
  };
  Real div = compute_div3(*this, x, y, psw_at, eps_, 1);

  auto [p_prod, Sg_prod, Sw_prod] = nn(producer_.x, producer_.y, t);
  auto [p_inj, Sg_inj, Sw_inj]   = nn(injector_.x, injector_.y, t);
  (void)Sg_inj; (void)Sw_inj;
  Real src = well_source(x, y, true, p_prod, Sg_prod, p_inj);
  return accumulation - div + src;
}

Real TwoPhaseReservoir::compute_water_residual(
    Real x, Real y, Real t,
    const std::function<std::tuple<Real,Real,Real>(Real,Real,Real)>& nn) const {
  auto [p_t, Sg_t, Sw_t]   = nn(x, y, t);
  auto [p_te, Sg_te, Sw_te] = nn(x, y, t + eps_);
  (void)Sg_t; (void)Sg_te;

  Real acc_t  = phi_ * Sw_t  / Bw(p_t);
  Real acc_te = phi_ * Sw_te / Bw(p_te);
  Real accumulation = (acc_te - acc_t) / eps_;

  auto psw_at = [&](Real xp, Real yp) {
    return nn(xp, yp, t);
  };
  Real div = compute_div3(*this, x, y, psw_at, eps_, 2);

  auto [p_prod, Sg_prod, Sw_prod] = nn(producer_.x, producer_.y, t);
  (void)Sg_prod;
  auto [p_inj, Sg_inj, Sw_inj]   = nn(injector_.x, injector_.y, t);
  (void)Sg_inj; (void)Sw_inj;
  Real src = well_source_water(x, y, p_prod, Sw_prod, p_inj);
  return accumulation - div + src;
}

} // namespace haql