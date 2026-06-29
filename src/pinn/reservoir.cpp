#include "haql/pinn/reservoir.h"
#include "haql/core/math.h"
#include <cmath>

namespace haql {

Real ReservoirPhysics::gaussian_factor(Real x, Real y, Real wx, Real wy) const {
  Real r2 = (x - wx) * (x - wx) + (y - wy) * (y - wy);
  return math_exp(-r2 / (2.0 * well_sigma_ * well_sigma_))
       / (2.0 * 3.14159265358979323846 * well_sigma_ * well_sigma_);
}

ReservoirPhysics::ReservoirPhysics(const ReservoirParams& params)
  : params_(params) {}

Real ReservoirPhysics::compute_pde_residual(
  Real x, Real y, Real t_nd,
  const std::function<Real(Real, Real, Real)>& nn) const
{
  // Non-dimensional PDE: ∂p/∂t̃ = ∂²p/∂x² + ∂²p/∂y² + source_nd
  // All variables are non-dimensional.
  // t_nd = t * α (with L=1)

  Real pt = (nn(x, y, t_nd + eps_) - nn(x, y, t_nd)) / eps_;

  Real src = well_source(x, y);

  Real div_term = compute_div_term(x, y, t_nd, nn).value;

  // Residual: r = ∂p/∂t̃ - ∇·(k̃∇p) - source_nd
  return pt - div_term - src;
}

Real ReservoirPhysics::compute_bc_residual(
  Real x, Real y, Real t_nd,
  const std::function<Real(Real, Real, Real)>& nn) const
{
  // No-flow boundary: ∂p/∂n = 0 (same form in nd and dim).
  Real tol = 1e-6;

  if (math_abs(x) < tol) {
    return (nn(x + eps_, y, t_nd) - nn(x, y, t_nd)) / eps_;
  }
  if (math_abs(x - 1.0) < tol) {
    return (nn(x, y, t_nd) - nn(x - eps_, y, t_nd)) / eps_;
  }
  if (math_abs(y) < tol) {
    return (nn(x, y + eps_, t_nd) - nn(x, y, t_nd)) / eps_;
  }
  if (math_abs(y - 1.0) < tol) {
    return (nn(x, y, t_nd) - nn(x, y - eps_, t_nd)) / eps_;
  }
  return 0.0;
}

Real ReservoirPhysics::compute_ic_residual(
  Real x, Real y,
  const std::function<Real(Real, Real, Real)>& nn) const
{
  // IC: p̃(t_nd=0) = 1.0
  return nn(x, y, 0.0) - 1.0;
}

Real ReservoirPhysics::well_source(Real x, Real y) const {
  Real total = 0.0;

  // Primary well
  total += gaussian_factor(x, y, params_.well_x, params_.well_y)
           * nd_strength(params_.well_rate);

  // Additional wells
  for (const auto& w : extra_wells_) {
    total += gaussian_factor(x, y, w.x, w.y) * nd_strength(w.rate);
  }

  // q > 0 = production → negative source (removing fluid)
  return -total;
}

ReservoirPhysics::DivTerm ReservoirPhysics::compute_div_term(
  Real x, Real y, Real t,
  const std::function<Real(Real, Real, Real)>& nn) const
{
  // ∇·(k̃∇p) = k̃·∇²p + ∇k̃·∇p
  // All computed via central differences.
  Real p0  = nn(x, y, t);
  Real p_xp = nn(x + eps_, y, t);
  Real p_xm = nn(x - eps_, y, t);
  Real p_yp = nn(x, y + eps_, t);
  Real p_ym = nn(x, y - eps_, t);

  Real px = (p_xp - p_xm) / (2.0 * eps_);
  Real py = (p_yp - p_ym) / (2.0 * eps_);
  Real pxx = (p_xp - 2.0 * p0 + p_xm) / (eps_ * eps_);
  Real pyy = (p_yp - 2.0 * p0 + p_ym) / (eps_ * eps_);

  Real kc  = nd_permeability(x, y);
  Real kx  = (nd_permeability(x + eps_, y) - nd_permeability(x - eps_, y))
             / (2.0 * eps_);
  Real ky  = (nd_permeability(x, y + eps_) - nd_permeability(x, y - eps_))
             / (2.0 * eps_);

  DivTerm dt;
  dt.value = kc * (pxx + pyy) + kx * px + ky * py;

  // ∂r/∂p derivatives (used by PINN solver for gradient)
  // div_term = kc*(pxx+pyy) + kx*px + ky*py
  // d(div_term)/dp0  = kc*(-2/ε² + -2/ε²) = -4kc/ε²
  // d(div_term)/dp_xp = kx/(2ε) + kc/ε²
  // d(div_term)/dp_xm = -kx/(2ε) + kc/ε²
  // d(div_term)/dp_yp = ky/(2ε) + kc/ε²
  // d(div_term)/dp_ym = -ky/(2ε) + kc/ε²
  Real inv_eps2 = 1.0 / (eps_ * eps_);
  Real inv_2eps = 1.0 / (2.0 * eps_);
  dt.dp0   = -4.0 * kc * inv_eps2;
  dt.dp_xp = kx * inv_2eps + kc * inv_eps2;
  dt.dp_xm = -kx * inv_2eps + kc * inv_eps2;
  dt.dp_yp = ky * inv_2eps + kc * inv_eps2;
  dt.dp_ym = -ky * inv_2eps + kc * inv_eps2;

  return dt;
}

static Real exponential_integral(Real x) {
  // Ei(x) for x < 0 (drawdown applications)
  if (x > -4.0) {
    Real ei = 0.57721566490153286060 + math_log(math_abs(x));
    Real term = x;
    for (int k = 1; k <= 30; ++k) {
      Real prev = ei;
      term *= x * static_cast<Real>(k) / static_cast<Real>((k + 1) * (k + 1));
      ei += term;
      if (math_abs(ei - prev) < 1e-14) break;
    }
    return ei;
  } else if (x > -20.0) {
    Real ex = math_exp(x);
    Real sum = 1.0;
    Real fact = 1.0;
    for (int k = 1; k <= 15; ++k) {
      fact *= static_cast<Real>(k);
      sum += fact / math_pow(x, static_cast<Real>(k + 1));
    }
    return ex / x * sum;
  }
  return 0.0;
}

static Real line_source_pressure(Real rate, Real x, Real y,
                                  Real wx, Real wy, Real t,
                                  const ReservoirParams& p) {
  Real r2 = (x - wx) * (x - wx) + (y - wy) * (y - wy);
  if (r2 < 1e-10) r2 = 1e-10;
  if (t <= 0.0) return 0.0;

  Real alpha = p.diffusivity();
  Real arg = -r2 / (4.0 * alpha * t);
  Real ei = exponential_integral(arg);

  Real h = 1.0;
  Real prefactor = rate * p.viscosity /
    (4.0 * 3.14159265358979323846 * p.permeability * h);
  return prefactor * ei;
}

Real ReservoirPhysics::analytic_pressure(Real x, Real y, Real t) const {
  // Superposition of line-source solutions.
  // p(r,t) = p_i + Σ (q_i * μ) / (4π * k * h) * Ei(-r_i² / (4αt))
  // q > 0 = production → Ei(-z) < 0 → drawdown at well
  if (t <= 0.0) return params_.initial_pressure;

  Real total = 0.0;
  total += line_source_pressure(params_.well_rate, x, y,
                                params_.well_x, params_.well_y, t, params_);
  for (const auto& w : extra_wells_) {
    total += line_source_pressure(w.rate, x, y, w.x, w.y, t, params_);
  }

  return params_.initial_pressure + total;
}

Real ReservoirPhysics::analytic_pressure_nd(Real x, Real y, Real t_nd) const {
  Real t = dim_time(t_nd);
  return nd_pressure(analytic_pressure(x, y, t));
}

} // namespace haql
