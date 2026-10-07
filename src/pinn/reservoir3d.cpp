#include "haql/pinn/reservoir3d.h"
#include "haql/core/math.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace haql {

TwoPhaseReservoir3D::TwoPhaseReservoir3D(
    const PVTTable& pvt, const RelPerm& relperm,
    const std::vector<LayerProperties>& layers,
    Real p_i, Real dx_block, Real sigma_xy, Real sigma_z)
  : pvt_(pvt), relperm_(relperm), layers_(layers),
    p_i_(p_i), sigma_xy_(sigma_xy), sigma_z_(sigma_z)
{
  if (layers_.empty())
    throw std::invalid_argument("TwoPhaseReservoir3D: need at least 1 layer");

  for (const auto& l : layers_) H_total_ += l.h;

  // Reference permeability: thickness-weighted HARMONIC average.
  // Vertical communication between layers is series flow, so the effective
  // permeability is the harmonic mean — using the arithmetic mean
  // (pre-2026-09) overstated SPE-1's k_total as 215 md instead of 112 md,
  // roughly doubling vertical communication.
  Real k_total = 0.0;
  Real h_over_k = 0.0;
  for (const auto& l : layers_) {
    if (l.k <= 0.0)
      throw std::invalid_argument("TwoPhaseReservoir3D: layer permeability must be > 0");
    h_over_k += l.h / l.k;
  }
  if (h_over_k <= 0.0)
    throw std::invalid_argument("TwoPhaseReservoir3D: degenerate layer stack");
  k_total = H_total_ / h_over_k;

  // Nondimensional flux scales [1/day]. Both carry p_i — see twophase.h for
  // the dimensional argument. Their ratio (used for the z/xy anisotropy
  // correction) is unaffected by that common factor.
  flux_scale_xy_ = BETA_C * k_total * p_i / (L_ * L_);
  flux_scale_z_  = BETA_C * k_total * p_i / (H_total_ * H_total_);

  auto init = pvt_.evaluate(p_i);
  Bo_ref_ = init.Bo;
  Bg_ref_ = init.Bg;
  Rs_ref_ = init.Rs;
  muo_ref_ = init.muo;
  mug_ref_ = init.mug;

  peaceman_.compute(k_total, H_total_, dx_block);
}

Index TwoPhaseReservoir3D::layer_index(Real z) const noexcept {
  if (z <= 0.0) return 0;
  if (z >= 1.0) return static_cast<Index>(layers_.size() - 1);
  Real cum = 0.0;
  for (Index i = 0; i < static_cast<Index>(layers_.size()); ++i) {
    cum += layers_[i].h / H_total_;
    if (z <= cum) return i;
  }
  return static_cast<Index>(layers_.size() - 1);
}

Real TwoPhaseReservoir3D::k_abs(Real /*x*/, Real /*y*/, Real z) const {
  return layers_[layer_index(z)].k;
}

Real TwoPhaseReservoir3D::phi(Real /*x*/, Real /*y*/, Real z) const {
  return layers_[layer_index(z)].phi;
}

void TwoPhaseReservoir3D::set_perm_function(
    std::function<Real(Real, Real, Real)> perm) {
  perm_func_ = std::move(perm);
}

Real TwoPhaseReservoir3D::nd_permeability(Real x, Real y, Real z) const {
  return perm_func_(x, y, z);
}

void TwoPhaseReservoir3D::set_injector(Real rate, Real x, Real y, Real z) {
  injector_ = {WellControl3D::RATE, rate, 14.7, x, y, z};
}

void TwoPhaseReservoir3D::set_injector_bhp(Real pwf, Real x, Real y, Real z) {
  injector_ = {WellControl3D::BHP, 0.0, pwf, x, y, z};
}

void TwoPhaseReservoir3D::set_producer_rate(Real rate, Real x, Real y, Real z) {
  producer_ = {WellControl3D::RATE, rate, 1000.0, x, y, z};
}

void TwoPhaseReservoir3D::set_producer_bhp(Real pwf, Real x, Real y, Real z) {
  producer_ = {WellControl3D::BHP, 0.0, pwf, x, y, z};
}

Real TwoPhaseReservoir3D::gaussian_factor_3d(
    Real x, Real y, Real z, Real wx, Real wy, Real wz) const {
  Real r2_xy = (x - wx) * (x - wx) + (y - wy) * (y - wy);
  Real r2_z  = (z - wz) * (z - wz);
  Real norm = std::pow(2.0 * HAQL_PI_3D, 1.5) * sigma_xy_ * sigma_xy_ * sigma_z_;
  return std::exp(-r2_xy / (2.0 * sigma_xy_ * sigma_xy_)
                  - r2_z / (2.0 * sigma_z_ * sigma_z_)) / norm;
}

Real TwoPhaseReservoir3D::well_source(Real x, Real y, Real z, bool is_gas) const {
  Real total = 0.0;
  Real inv_V = inv_volume();

  // Producer (oil extraction)
  if (producer_.control == WellControl3D::RATE && producer_.rate > 0.0) {
    Real q_o_RB = producer_.rate * pvt_.Bo(well_p_prod_ * p_i_);
    total += gaussian_factor_3d(x, y, z,
               producer_.x, producer_.y, producer_.z) * q_o_RB * inv_V;
  } else if (producer_.control == WellControl3D::BHP) {
    Real kro_val = relperm_.kro(well_Sg_prod_);
    Real muo_val = pvt_.muo(well_p_prod_ * p_i_);
    Real Bo_val  = pvt_.Bo(well_p_prod_ * p_i_);
    Real WI_o = peaceman_.oil_WI(kro_val, muo_val, Bo_val);
    Real dp = (well_p_prod_ * p_i_) - producer_.p_wf;
    if (dp > 0.0) {
      Real q_o_RB = WI_o * dp * Bo_val;
      total += gaussian_factor_3d(x, y, z,
                 producer_.x, producer_.y, producer_.z) * q_o_RB * inv_V;
    }
  }

  // Gas injector
  if (is_gas && injector_.rate > 0.0) {
    Real Bg_val = pvt_.Bg(well_p_inj_ * p_i_);
    Real q_g_RB = injector_.rate * 1000.0 * Bg_val;
    total -= gaussian_factor_3d(x, y, z,
               injector_.x, injector_.y, injector_.z) * q_g_RB * inv_V;
  }

  return total;
}

// ── Transmissibility helpers ──────────────────────────────────────────────

static Real compute_To_3d(const TwoPhaseReservoir3D& res,
                          Real x, Real y, Real z,
                          Real p_nd, Real Sg) {
  Real k_val = res.nd_permeability(x, y, z);
  Real kro_val = res.kro(Sg);
  Real muo_val = res.muo(p_nd);
  Real Bo_val = res.Bo(p_nd);
  return res.flux_scale_xy() * k_val * kro_val / (muo_val * Bo_val);
}

static Real compute_Tg_combined_3d(const TwoPhaseReservoir3D& res,
                                   Real x, Real y, Real z,
                                   Real p_nd, Real Sg) {
  Real k_val = res.nd_permeability(x, y, z);
  Real krg_val = res.krg(Sg);
  Real kro_val = res.kro(Sg);
  Real muo_val = res.muo(p_nd);
  Real mug_val = res.mug(p_nd);
  Real Bo_val = res.Bo(p_nd);
  Real Bg_val = res.Bg(p_nd);
  Real Rs_val = res.Rs(p_nd);
  return res.flux_scale_xy() * (
      k_val * krg_val / (mug_val * Bg_val)
    + Rs_val * k_val * kro_val / (muo_val * Bo_val));
}

/// 3D divergence of T·∇p with areal and vertical components.
/// Uses finite differences in x, y, z with appropriate flux scaling.
/// Returns the sum of areal divergence + vertical divergence (both 1/day).
/// pg_at_xyz returns (p_nd, Sg) at (xp, yp, zp) at the CURRENT time (captured
/// by the caller's lambda so the function only needs spatial coordinates).
static Real compute_div_T_grad_p_3d(
    const TwoPhaseReservoir3D& res,
    Real x, Real y, Real z,
    const std::function<std::pair<Real,Real>(Real,Real,Real)>& pg_at_xyz,
    Real eps, bool combined_gas) {
  auto get_T_xy = [&](Real xp, Real yp, Real zp) -> Real {
    auto [p_val, Sg_val] = pg_at_xyz(xp, yp, zp);
    return combined_gas
      ? compute_Tg_combined_3d(res, xp, yp, zp, p_val, Sg_val)
      : compute_To_3d(res, xp, yp, zp, p_val, Sg_val);
  };
  auto get_T_z = [&](Real xp, Real yp, Real zp) -> Real {
    auto [p_val, Sg_val] = pg_at_xyz(xp, yp, zp);
    Real T_xy = combined_gas
      ? compute_Tg_combined_3d(res, xp, yp, zp, p_val, Sg_val)
      : compute_To_3d(res, xp, yp, zp, p_val, Sg_val);
    return T_xy * (res.flux_scale_z() / res.flux_scale_xy());
  };
  auto get_p = [&](Real xp, Real yp, Real zp) -> Real {
    return pg_at_xyz(xp, yp, zp).first;
  };

  Real p_here  = get_p(x, y, z);
  Real p_xp    = get_p(x + eps, y, z);
  Real p_xm    = get_p(x - eps, y, z);
  Real p_yp    = get_p(x, y + eps, z);
  Real p_ym    = get_p(x, y - eps, z);
  Real p_zp    = get_p(x, y, z + eps);
  Real p_zm    = get_p(x, y, z - eps);

  Real T_xp   = get_T_xy(x + eps, y, z);
  Real T_xm   = get_T_xy(x - eps, y, z);
  Real T_yp   = get_T_xy(x, y + eps, z);
  Real T_ym   = get_T_xy(x, y - eps, z);
  Real T_zp   = get_T_z(x, y, z + eps);
  Real T_zm   = get_T_z(x, y, z - eps);
  Real T_here_xy = get_T_xy(x, y, z);
  Real T_here_z  = get_T_z(x, y, z);

  Real T_x_plus  = 0.5 * (T_here_xy + T_xp);
  Real T_x_minus = 0.5 * (T_here_xy + T_xm);
  Real T_y_plus  = 0.5 * (T_here_xy + T_yp);
  Real T_y_minus = 0.5 * (T_here_xy + T_ym);
  Real T_z_plus  = 0.5 * (T_here_z  + T_zp);
  Real T_z_minus = 0.5 * (T_here_z  + T_zm);

  Real inv_dx2 = 1.0 / (eps * eps);
  Real div_x = (T_x_plus * (p_xp - p_here) - T_x_minus * (p_here - p_xm)) * inv_dx2;
  Real div_y = (T_y_plus * (p_yp - p_here) - T_y_minus * (p_here - p_ym)) * inv_dx2;
  Real div_z = (T_z_plus * (p_zp - p_here) - T_z_minus * (p_here - p_zm)) * inv_dx2;

  return div_x + div_y + div_z;
}

// ── Oil equation residual (3D) ────────────────────────────────────────────

Real TwoPhaseReservoir3D::compute_oil_residual_3d(
    Real x, Real y, Real z, Real t,
    const std::function<std::pair<Real,Real>(Real,Real,Real,Real)>& nn) const {
  auto [p_t, Sg_t]   = nn(x, y, z, t);
  auto [p_te, Sg_te] = nn(x, y, z, t + eps_);
  Real So_t  = 1.0 - Sg_t;
  Real So_te = 1.0 - Sg_te;

  Real phi_z = phi(x, y, z);
  Real acc_t  = phi_z * So_t  / Bo(p_t);
  Real acc_te = phi_z * So_te / Bo(p_te);
  Real accumulation = (acc_te - acc_t) / eps_;

  auto pg_at = [&](Real xp, Real yp, Real zp) {
    return nn(xp, yp, zp, t);
  };
  Real div = compute_div_T_grad_p_3d(*this, x, y, z, pg_at, eps_, false);

  Real src = well_source(x, y, z, false);

  return accumulation - div + src;
}

// ── Gas equation residual (3D) ────────────────────────────────────────────

Real TwoPhaseReservoir3D::compute_gas_residual_3d(
    Real x, Real y, Real z, Real t,
    const std::function<std::pair<Real,Real>(Real,Real,Real,Real)>& nn) const {
  auto [p_t, Sg_t]   = nn(x, y, z, t);
  auto [p_te, Sg_te] = nn(x, y, z, t + eps_);
  Real So_t  = 1.0 - Sg_t;
  Real So_te = 1.0 - Sg_te;

  Real phi_z = phi(x, y, z);
  Real acc_t  = phi_z * (Sg_t / Bg(p_t) + Rs(p_t) * So_t / Bo(p_t));
  Real acc_te = phi_z * (Sg_te / Bg(p_te) + Rs(p_te) * So_te / Bo(p_te));
  Real accumulation = (acc_te - acc_t) / eps_;

  auto pg_at = [&](Real xp, Real yp, Real zp) {
    return nn(xp, yp, zp, t);
  };
  Real div = compute_div_T_grad_p_3d(*this, x, y, z, pg_at, eps_, true);

  Real src = well_source(x, y, z, true);

  return accumulation - div + src;
}

// ── BC residual (3D, 6 faces) ─────────────────────────────────────────────

Real TwoPhaseReservoir3D::compute_bc_residual_3d(
    Real x, Real y, Real z, Real t,
    const std::function<Real(Real,Real,Real,Real)>& nn_p) const {
  Real tol = 1e-6;
  // x-faces
  if (math_abs(x) < tol)
    return (nn_p(x + eps_, y, z, t) - nn_p(x, y, z, t)) / eps_;
  if (math_abs(x - 1.0) < tol)
    return (nn_p(x, y, z, t) - nn_p(x - eps_, y, z, t)) / eps_;
  // y-faces
  if (math_abs(y) < tol)
    return (nn_p(x, y + eps_, z, t) - nn_p(x, y, z, t)) / eps_;
  if (math_abs(y - 1.0) < tol)
    return (nn_p(x, y, z, t) - nn_p(x, y - eps_, z, t)) / eps_;
  // z-faces
  if (math_abs(z) < tol)
    return (nn_p(x, y, z + eps_, t) - nn_p(x, y, z, t)) / eps_;
  if (math_abs(z - 1.0) < tol)
    return (nn_p(x, y, z, t) - nn_p(x, y, z - eps_, t)) / eps_;
  return 0.0;
}

Real TwoPhaseReservoir3D::compute_ic_pressure(Real /*x*/, Real /*y*/, Real /*z*/) const {
  return 1.0;
}

Real TwoPhaseReservoir3D::compute_ic_saturation(Real /*x*/, Real /*y*/, Real /*z*/) const {
  return 0.0;
}

} // namespace haql