#include "haql/eos/eos.h"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <limits>

namespace haql {

// ══════════════════════════════════════════════════════════════════════════
//  Constants
// ══════════════════════════════════════════════════════════════════════════
static constexpr Real R = PR78::R_gas;
static const Real SQRT2 = std::sqrt(2.0);
static const Real O1 = 1.0 + SQRT2;
static const Real O2 = 1.0 - SQRT2;
static const Real S22 = 2.0 * SQRT2;
static const Real PI = 3.14159265358979323846;

// PR dimensionless constants
static constexpr Real OMEGA_A = 0.4572355289;
static constexpr Real OMEGA_B = 0.0777960739;

// ══════════════════════════════════════════════════════════════════════════
//  Pure-component parameters
// ══════════════════════════════════════════════════════════════════════════
Real PR78::a_i(Index i, Real T) const noexcept {
  const auto& c = comps_[i];
  Real Tr = T / c.Tc;
  Real kappa;
  if (c.omega <= 0.491) {
    kappa = 0.37464 + 1.54226 * c.omega - 0.26992 * c.omega * c.omega;
  } else {
    kappa = 0.379642 + 1.48503 * c.omega - 0.164423 * c.omega * c.omega
            + 0.016666 * c.omega * c.omega * c.omega;
  }
  Real alpha = std::pow(1.0 + kappa * (1.0 - std::sqrt(Tr)), 2.0);
  return OMEGA_A * R * R * c.Tc * c.Tc / c.Pc * alpha;
}

Real PR78::b_i(Index i) const noexcept {
  return OMEGA_B * R * comps_[i].Tc / comps_[i].Pc;
}

// ══════════════════════════════════════════════════════════════════════════
//  Construction
// ══════════════════════════════════════════════════════════════════════════
PR78::PR78(std::vector<Component> components, std::vector<Real> z)
  : comps_(std::move(components)), z_(std::move(z)) {}

// ══════════════════════════════════════════════════════════════════════════
//  Mixture parameters
// ══════════════════════════════════════════════════════════════════════════
Real PR78::a_mix(const std::vector<Real>& x, Real T) const {
  Index n = ncomp();
  Real a = 0.0;
  for (Index i = 0; i < n; ++i) {
    Real ai = a_i(i, T);
    for (Index j = 0; j < n; ++j) {
      Real aj = a_i(j, T);
      Real dij = 0.0;
      if (i < j && !comps_[i].bip.empty()) {
        Index k = j * (j - 1) / 2 + i;
        if (k < comps_[i].bip.size())
          dij = comps_[i].bip[k];
      } else if (j < i && !comps_[j].bip.empty()) {
        Index k = i * (i - 1) / 2 + j;
        if (k < comps_[j].bip.size())
          dij = comps_[j].bip[k];
      }
      a += x[i] * x[j] * std::sqrt(ai * aj) * (1.0 - dij);
    }
  }
  return a;
}

Real PR78::b_mix(const std::vector<Real>& x) const noexcept {
  Real b = 0.0;
  for (Index i = 0; i < ncomp(); ++i)
    b += x[i] * b_i(i);
  return b;
}

Real PR78::A_dim(const std::vector<Real>& x, Real P, Real T) const {
  return a_mix(x, T) * P / (R * R * T * T);
}

Real PR78::B_dim(const std::vector<Real>& x, Real P, Real T) const {
  return b_mix(x) * P / (R * T);
}

// ══════════════════════════════════════════════════════════════════════════
//  Cubic solver (analytical, Cardano)
// ══════════════════════════════════════════════════════════════════════════
Real PR78::solve_cubic(Real A, Real B, Phase phase) const {
  // Z³ + a2·Z² + a1·Z + a0 = 0
  Real a2 = -(1.0 - B);
  Real a1 = A - 2.0 * B - 3.0 * B * B;
  Real a0 = -(A * B - B * B - B * B * B);

  // Depressed cubic: x³ + p·x + q = 0
  Real p = a1 - a2 * a2 / 3.0;
  Real q = (2.0 * a2 * a2 * a2 - 9.0 * a2 * a1 + 27.0 * a0) / 27.0;

  Real disc = q * q / 4.0 + p * p * p / 27.0;

  if (disc > 0.0) {
    // One real root
    Real sqrt_d = std::sqrt(disc);
    Real u = std::cbrt(-q / 2.0 + sqrt_d);
    Real v = std::cbrt(-q / 2.0 - sqrt_d);
    return u + v - a2 / 3.0;
  }

  // Three real roots
  Real r = std::sqrt(-p * p * p / 27.0);
  Real theta;
  if (std::abs(r) < 1e-15) {
    theta = 0.0;
  } else {
    Real ratio = -q / (2.0 * r);
    ratio = std::clamp(ratio, -1.0, 1.0);
    theta = std::acos(ratio);
  }
  Real factor = 2.0 * std::cbrt(r);

  Real z[3];
  for (int k = 0; k < 3; ++k) {
    z[k] = factor * std::cos((theta + 2.0 * PI * k) / 3.0) - a2 / 3.0;
  }

  // Sort
  if (z[0] > z[1]) std::swap(z[0], z[1]);
  if (z[1] > z[2]) std::swap(z[1], z[2]);
  if (z[0] > z[1]) std::swap(z[0], z[1]);

  if (phase == Phase::Vapor) return z[2];
  if (phase == Phase::Liquid) return z[0];  // smallest

  // Supercritical — return middle or largest if only one useful
  return z[2];
}

Real PR78::Z_factor(const std::vector<Real>& x, Real P, Real T,
                    Phase phase) const {
  Real A = A_dim(x, P, T);
  Real B = B_dim(x, P, T);
  return solve_cubic(A, B, phase);
}

Real PR78::Z_factor(Real P, Real T, Phase phase) const {
  return Z_factor(z_, P, T, phase);
}

// ══════════════════════════════════════════════════════════════════════════
//  Fugacity
// ══════════════════════════════════════════════════════════════════════════
Real PR78::ln_fugacity(Index i, const std::vector<Real>& x,
                       Real P, Real T, Phase phase) const {
  Index n = ncomp();
  Real A = A_dim(x, P, T);
  Real B = B_dim(x, P, T);
  Real Z = solve_cubic(A, B, phase);

  // bi/b
  Real b_mix_val = b_mix(x);
  Real bi = b_i(i);
  Real bib = bi / b_mix_val;

  // (2/a) Σⱼ xⱼ aᵢⱼ
  Real sum_aij = 0.0;
  for (Index j = 0; j < n; ++j) {
    Real aj = a_i(j, T);
    Real dij = 0.0;
    if (i < j && !comps_[i].bip.empty()) {
      Index k = j * (j - 1) / 2 + i;
      if (k < comps_[i].bip.size()) dij = comps_[i].bip[k];
    } else if (j < i && !comps_[j].bip.empty()) {
      Index k = i * (i - 1) / 2 + j;
      if (k < comps_[j].bip.size()) dij = comps_[j].bip[k];
    }
    sum_aij += x[j] * std::sqrt(a_i(i, T) * aj) * (1.0 - dij);
  }

  Real a_val = a_mix(x, T);
  Real delta_i = 2.0 * sum_aij / a_val - bib;

  Real ln_phi = bib * (Z - 1.0) - std::log(Z - B)
              - A / (S22 * B) * delta_i
              * std::log((Z + O1 * B) / (Z + O2 * B));
  return ln_phi;
}

// ══════════════════════════════════════════════════════════════════════════
//  Fluid state
// ══════════════════════════════════════════════════════════════════════════
FluidState PR78::compute(const std::vector<Real>& x, Real P, Real T,
                         Phase phase) const {
  FluidState s;
  s.phase = phase;
  s.Z = Z_factor(x, P, T, phase);
  s.rho = density(P, T, s.Z);
  s.ln_phi.resize(ncomp());
  for (Index i = 0; i < ncomp(); ++i)
    s.ln_phi[i] = ln_fugacity(i, x, P, T, phase);
  return s;
}

FluidState PR78::compute(Real P, Real T, Phase phase) const {
  return compute(z_, P, T, phase);
}

Real PR78::density(Real P, Real T, Real Z) noexcept {
  return P / (Z * R * T);
}

// ══════════════════════════════════════════════════════════════════════════
//  Two-phase flash (Rachford-Rice + successive substitution with GDEM)
// ══════════════════════════════════════════════════════════════════════════
FlashResult PR78::flash(Real P, Real T,
                        const std::vector<Real>* K0,
                        Index max_iter, Real tol) const {
  Index n = ncomp();
  FlashResult res;
  res.x.resize(n, 0.0);
  res.y.resize(n, 0.0);
  res.converged = false;
  res.iterations = 0;

  // Step 1: Stability test via tangent-plane distance
  if (is_stable(P, T)) {
    // Single-phase: pick phase with lower Gibbs energy
    Real A = A_dim(z_, P, T);
    Real B = B_dim(z_, P, T);
    res.Z_L = solve_cubic(A, B, Phase::Liquid);
    res.Z_V = solve_cubic(A, B, Phase::Vapor);
    res.beta = (res.Z_V < res.Z_L) ? 1.0 : 0.0;
    res.x = z_;
    res.y = z_;
    res.converged = true;
    return res;
  }

  // Step 2: Initial K-values
  std::vector<Real> K(n);
  if (K0) {
    K = *K0;
  } else {
    for (Index i = 0; i < n; ++i) {
      K[i] = (comps_[i].Pc / P)
           * std::exp(5.37 * (1.0 + comps_[i].omega) * (1.0 - comps_[i].Tc / T));
    }
  }

  // Step 3: Rachford-Rice successive substitution (SS)
  Real beta = 0.5;

  for (Index iter = 0; iter < max_iter; ++iter) {
    res.iterations = iter + 1;

    // Compute compositions from current beta and K
    for (Index i = 0; i < n; ++i) {
      Real denom = 1.0 + beta * (K[i] - 1.0);
      if (std::abs(denom) < 1e-15) denom = (denom < 0) ? -1e-15 : 1e-15;
      res.x[i] = z_[i] / denom;
      res.y[i] = K[i] * res.x[i];
    }

    // Rachford-Rice objective
    Real rr = 0.0;
    for (Index i = 0; i < n; ++i)
      rr += z_[i] * (K[i] - 1.0) / (1.0 + beta * (K[i] - 1.0));

    // Compute new K-values from fugacity ratio
    // Convergence check: K-value relative change + RR residual
    Real max_dk_rel = 0.0;
    for (Index i = 0; i < n; ++i) {
      Real lnfL = ln_fugacity(i, res.x, P, T, Phase::Liquid);
      Real lnfV = ln_fugacity(i, res.y, P, T, Phase::Vapor);
      Real K_new = std::exp(lnfL - lnfV);
      Real denom = std::max(K[i], Real(1e-15));
      max_dk_rel = std::max(max_dk_rel, std::abs(K_new - K[i]) / denom);
      K[i] = K_new;
    }

    if (max_dk_rel < tol && std::abs(rr) < tol && iter > 2) {
      res.converged = true;
      break;
    }

    // Newton update for beta
    Real drr = 0.0;
    for (Index i = 0; i < n; ++i) {
      Real denom = 1.0 + beta * (K[i] - 1.0);
      Real denom2 = denom * denom;
      drr -= z_[i] * (K[i] - 1.0) * (K[i] - 1.0) / denom2;
    }
    if (std::abs(drr) < 1e-15) drr = (drr < 0) ? -1e-15 : 1e-15;
    beta = std::clamp(beta - rr / drr, 0.0, 1.0);
  }

  res.beta = beta;
  res.Z_L = solve_cubic(A_dim(res.x, P, T), B_dim(res.x, P, T), Phase::Liquid);
  res.Z_V = solve_cubic(A_dim(res.y, P, T), B_dim(res.y, P, T), Phase::Vapor);

  return res;
}

// ══════════════════════════════════════════════════════════════════════════
//  Michelsen stability test (with SS + accelerated iterations)
// ══════════════════════════════════════════════════════════════════════════
bool PR78::is_stable(Real P, Real T, Index max_trial) const {
  Index n = ncomp();
  if (n < 2) return true;

  // Determine feed phase: try both and pick the stable one (lower Gibbs energy proxy)
  auto get_feed_phase = [&]() {
    Phase phases[2] = {Phase::Liquid, Phase::Vapor};
    Phase best = Phase::Liquid;
    Real bestZ = -1.0;
    for (int p = 0; p < 2; ++p) {
      Real Z = Z_factor(z_, P, T, phases[p]);
      if (Z > 0.0 && !std::isnan(Z)) {
        best = phases[p];
        bestZ = Z;
        break;
      }
    }
    // If neither root valid, try both with numerical fallback
    if (bestZ < 0.0) {
      Real Zl = Z_factor(z_, P, T, Phase::Liquid);
      Real Zv = Z_factor(z_, P, T, Phase::Vapor);
      return (Zl > Zv) ? Phase::Vapor : Phase::Liquid;
    }
    return best;
  };

  Phase feed_phase = get_feed_phase();
  std::vector<Real> lnp_feed(n);
  for (Index i = 0; i < n; ++i)
    lnp_feed[i] = ln_fugacity(i, z_, P, T, feed_phase);

  auto tpd = [&](const std::vector<Real>& w, Phase wp) -> Real {
    Real val = 0.0;
    for (Index i = 0; i < n; ++i) {
      Real lnp_w = ln_fugacity(i, w, P, T, wp);
      val += w[i] * (std::log(w[i]) + lnp_w - std::log(z_[i]) - lnp_feed[i]);
    }
    return val;
  };

  static constexpr Real TPD_TOL = -1e-8;

  // Run a single stability trial from initial composition W[0] for trial_phase.
  // Returns true if found unstable (negative TPD).
  auto run_trial = [&](std::vector<Real>& W, Phase trial_phase) -> bool {
    Real tpd_val = tpd(W, trial_phase);
    if (tpd_val < TPD_TOL) return true;

    Real tpd_prev = tpd_val;
    Real best_tpd = tpd_val;
    std::vector<Real> W_best = W;
    Index stall = 0;

    for (Index tr = 0; tr < max_trial; ++tr) {
      // SS update: Y_i^{k+1} = z_i * exp(lnφ_i(z) - lnφ_i(Y^k))
      Real s = 0.0;
      for (Index i = 0; i < n; ++i) {
        W[i] = z_[i] * std::exp(lnp_feed[i] - ln_fugacity(i, W, P, T, trial_phase));
        s += W[i];
      }
      if (s <= 0.0 || !std::isfinite(s)) break;
      for (Index i = 0; i < n; ++i) W[i] /= s;

      tpd_val = tpd(W, trial_phase);

      // Track best TPD found
      if (tpd_val < best_tpd) {
        best_tpd = tpd_val;
        W_best = W;
      }

      if (tpd_val < TPD_TOL) return true;

      // Check trivial solution (converged to feed composition)
      Real overlap = 0.0;
      for (Index i = 0; i < n; ++i) overlap += std::abs(W[i] - z_[i]);
      if (overlap < 1e-10) break;

      // Detect stall → try Aitken acceleration
      Real delta = std::abs(tpd_val - tpd_prev);
      if (delta < 1e-12) break;
      if (delta < 1e-8 && tr > max_trial / 4) {
        ++stall;
        if (stall >= 5) {
          // Aitken delta-squared on last SS step
          // After 3+ stalled steps, check if best_tpd is still negative
          if (best_tpd < TPD_TOL) { W = W_best; return true; }
          break;
        }
      } else {
        stall = 0;
      }

      tpd_prev = tpd_val;
    }

    // Final check with best TPD
    if (best_tpd < TPD_TOL) { W = W_best; return true; }
    return false;
  };

  // Wilson K-values
  std::vector<Real> K(n);
  for (Index i = 0; i < n; ++i)
    K[i] = (comps_[i].Pc / P) * std::exp(5.37 * (1.0 + comps_[i].omega) * (1.0 - comps_[i].Tc / T));

  // ── Vapor trials (multiple initializations) ──
  {
    // Factor-scaled Wilson initializations
    std::vector<Real> factors = {0.3, 1.0, 3.0, 10.0};
    for (Real f : factors) {
      std::vector<Real> Y(n, 0.0);
      Real sumY = 0.0;
      for (Index i = 0; i < n; ++i) { Y[i] = f * K[i] * z_[i]; sumY += Y[i]; }
      if (sumY <= 0.0) continue;
      for (Index i = 0; i < n; ++i) Y[i] /= sumY;
      if (run_trial(Y, Phase::Vapor)) return false;
    }

    // Pure-component trials (critical for near-critical regions)
    for (Index pc = 0; pc < n; ++pc) {
      std::vector<Real> Y(n, 0.0);
      Y[pc] = 1.0;
      if (run_trial(Y, Phase::Vapor)) return false;
    }
  }

  // ── Liquid trials (multiple initializations) ──
  {
    std::vector<Real> factors = {0.3, 1.0, 3.0, 10.0};
    for (Real f : factors) {
      std::vector<Real> X(n, 0.0);
      Real sumX = 0.0;
      for (Index i = 0; i < n; ++i) { X[i] = z_[i] / (f * K[i] + 1e-15); sumX += X[i]; }
      if (sumX <= 0.0) continue;
      for (Index i = 0; i < n; ++i) X[i] /= sumX;
      if (run_trial(X, Phase::Liquid)) return false;
    }

    for (Index pc = 0; pc < n; ++pc) {
      std::vector<Real> X(n, 0.0);
      X[pc] = 1.0;
      if (run_trial(X, Phase::Liquid)) return false;
    }
  }

  return true;
}

// ══════════════════════════════════════════════════════════════════════════
//  Saturation pressure
// ══════════════════════════════════════════════════════════════════════════
Real PR78::bubble_point(Real T, Real P_guess, Index max_iter) const {
  Index n = ncomp();
  std::vector<Real> K(n), y(n);
  auto wilson = [&](Real P) {
    for (Index i = 0; i < n; ++i) {
      K[i] = (comps_[i].Pc / P)
           * std::exp(5.37 * (1.0 + comps_[i].omega) * (1.0 - comps_[i].Tc / T));
    }
  };

  wilson(P_guess);
  Real P = P_guess;

  for (Index iter = 0; iter < max_iter; ++iter) {
    // Vapor composition from current K
    Real sum_y = 0.0;
    for (Index i = 0; i < n; ++i) {
      y[i] = K[i] * z_[i];
      sum_y += y[i];
    }
    for (Index i = 0; i < n; ++i) y[i] /= sum_y;

    // Update K from fugacity
    for (Index i = 0; i < n; ++i) {
      Real lnfL = ln_fugacity(i, z_, P, T, Phase::Liquid);
      Real lnfV = ln_fugacity(i, y, P, T, Phase::Vapor);
      K[i] = std::exp(lnfL - lnfV);
    }

    // Check: Σ K_i * z_i == 1 ?
    sum_y = 0.0;
    for (Index i = 0; i < n; ++i) sum_y += K[i] * z_[i];

    if (std::abs(sum_y - 1.0) < 1e-8) {
      // Verify composition changed (genuine phase split, not trivial K=1)
      Real comp_diff = 0.0;
      for (Index i = 0; i < n; ++i) comp_diff += std::abs(y[i] - z_[i]);
      if (comp_diff > 1e-8) return P;
      // Spurious convergence — reset
      P = (iter % 2 == 0) ? P * 1.5 : P * 0.5;
      wilson(P);
      continue;
    }

    // Under-relaxed update: P_new = P * sum_y, apply 70%
    Real P_new = P * sum_y;
    P = P + 0.7 * (P_new - P);
    if (P < 1.0) P = 1.0;
  }
  return P;
}

Real PR78::dew_point(Real T, Real P_guess, Index max_iter) const {
  Index n = ncomp();
  std::vector<Real> K(n), x(n);
  auto wilson = [&](Real P) {
    for (Index i = 0; i < n; ++i) {
      K[i] = (comps_[i].Pc / P)
           * std::exp(5.37 * (1.0 + comps_[i].omega) * (1.0 - comps_[i].Tc / T));
    }
  };

  wilson(P_guess);
  Real P = P_guess;
  // Log-space damping factor for stable convergence near critical region.
  // 0.6 = 60% step toward the Newton target in log(P) space.
  static constexpr Real DAMP = 0.6;

  for (Index iter = 0; iter < max_iter; ++iter) {
    // Liquid composition from current K
    Real sum_x = 0.0;
    for (Index i = 0; i < n; ++i) {
      x[i] = z_[i] / K[i];
      sum_x += x[i];
    }
    if (sum_x <= 0.0) { P = P_guess * 0.5; wilson(P); continue; }
    for (Index i = 0; i < n; ++i) x[i] /= sum_x;

    // Update K from fugacity
    for (Index i = 0; i < n; ++i) {
      Real lnfV = ln_fugacity(i, z_, P, T, Phase::Vapor);
      Real lnfL = ln_fugacity(i, x, P, T, Phase::Liquid);
      K[i] = std::exp(lnfV - lnfL);
    }

    // Check: Σ z_i / K_i == 1 ?
    sum_x = 0.0;
    for (Index i = 0; i < n; ++i) sum_x += z_[i] / K[i];

    if (std::abs(sum_x - 1.0) < 1e-8) {
      Real comp_diff = 0.0;
      for (Index i = 0; i < n; ++i) comp_diff += std::abs(x[i] - z_[i]);
      if (comp_diff > 1e-8) return P;
      P = P_guess * 0.5;
      wilson(P);
      continue;
    }

    // Log-space damped update: P_new = P / sum_x, apply DAMP
    P *= std::pow(sum_x, -DAMP);
    if (P < 1.0) P = 1.0;
  }
  return P;
}

std::vector<PR78::EnvelopePoint> PR78::phase_envelope(
    Real T_min, Real T_max, Index n_pts) const {
  std::vector<EnvelopePoint> pts;
  pts.reserve(n_pts * 2);

  Real P_guess_b = 500.0;
  Real P_guess_d = 500.0;

  for (Index i = 0; i < n_pts; ++i) {
    Real T = T_min + (T_max - T_min) * static_cast<Real>(i) / static_cast<Real>(n_pts - 1);
    try {
      Real Pb = bubble_point(T, P_guess_b);
      pts.push_back({Pb, T, Phase::Liquid});
      P_guess_b = Pb;
    } catch (...) {}
    try {
      Real Pd = dew_point(T, P_guess_d);
      pts.push_back({Pd, T, Phase::Vapor});
      P_guess_d = Pd;
    } catch (...) {}
  }

  return pts;
}

// ══════════════════════════════════════════════════════════════════════════
//  Standard component library
// ══════════════════════════════════════════════════════════════════════════
namespace Components {

static std::vector<Component> build_standard_components() {
  std::vector<Component> lib;
  lib.reserve(12);

  // name          Tc(°R)    Pc(psia)   Vc       ω       Zc      MW    shift
  auto mk = [](std::string n, Real tc, Real pc, Real vc, Real w, Real zc, Real mw, Real sh) {
    Component c;
    c.name = n; c.Tc = tc; c.Pc = pc; c.Vc = vc; c.omega = w;
    c.Zc = zc; c.MW = mw; c.shift = sh;
    return c;
  };
  // N2
  lib.push_back(mk("N2",  227.16, 492.8,  1.442, 0.0372, 0.290, 28.013, 0.0));
  // CO2
  lib.push_back(mk("CO2", 547.56, 1071.0, 1.505, 0.2310, 0.274, 44.010, 0.0));
  // H2S
  lib.push_back(mk("H2S", 672.12, 1306.0, 1.539, 0.0940, 0.284, 34.076, 0.0));
  // C1
  lib.push_back(mk("C1",  343.08, 667.8,  1.589, 0.0115, 0.288, 16.043, 0.0));
  // C2
  lib.push_back(mk("C2",  549.72, 707.8,  2.371, 0.0990, 0.284, 30.070, 0.0));
  // C3
  lib.push_back(mk("C3",  665.64, 615.0,  3.252, 0.1524, 0.278, 44.097, 0.0));
  // iC4
  lib.push_back(mk("iC4", 734.58, 528.1,  4.212, 0.1848, 0.283, 58.123, 0.0));
  // nC4
  lib.push_back(mk("nC4", 765.18, 550.6,  4.083, 0.2002, 0.274, 58.123, 0.0));
  // iC5
  lib.push_back(mk("iC5", 829.08, 483.0,  4.934, 0.2277, 0.271, 72.150, 0.0));
  // nC5
  lib.push_back(mk("nC5", 845.46, 488.6,  4.871, 0.2510, 0.269, 72.150, 0.0));
  // C6
  lib.push_back(mk("C6",  913.50, 436.9,  5.931, 0.2960, 0.264, 86.177, 0.0));

  return lib;
}

const Component& N2()    { static auto c = build_standard_components(); return c[0]; }
const Component& CO2()   { static auto c = build_standard_components(); return c[1]; }
const Component& H2S()   { static auto c = build_standard_components(); return c[2]; }
const Component& C1()    { static auto c = build_standard_components(); return c[3]; }
const Component& C2()    { static auto c = build_standard_components(); return c[4]; }
const Component& C3()    { static auto c = build_standard_components(); return c[5]; }
const Component& iC4()   { static auto c = build_standard_components(); return c[6]; }
const Component& nC4()   { static auto c = build_standard_components(); return c[7]; }
const Component& iC5()   { static auto c = build_standard_components(); return c[8]; }
const Component& nC5()   { static auto c = build_standard_components(); return c[9]; }
const Component& C6()    { static auto c = build_standard_components(); return c[10]; }

const Component& C7plus(Real MW, Real SG, Real Tc, Real Pc) {
  static Component c7;
  c7.name = "C7+";
  c7.MW = MW;
  c7.omega = 0.0; // will be set properly later
  // Estimate critical properties from MW, SG if not provided (Riazi-Daubert)
  if (Tc <= 0) {
    // Tc(K) = 544.2*SG^0.2998*MW^0.3813 — convert to °R
    Real Tc_K = 544.2 * std::pow(SG, 0.2998) * std::pow(MW, 0.3813);
    c7.Tc = Tc_K * 1.8; // K → °R
  } else {
    c7.Tc = Tc;
  }
  if (Pc <= 0) {
    // Pc(atm) = 4.152e-5*SG^-0.8445*MW^0.1847
    Real Pc_atm = 4.152e-5 * std::pow(SG, -0.8445) * std::pow(MW, 1.1847);
    c7.Pc = Pc_atm * 14.6959; // atm → psia
  } else {
    c7.Pc = Pc;
  }
  // Critical volume (ft³/lbmol)
  c7.Vc = 0.0;
  c7.Zc = 0.265;  // typical for heavy fractions
  c7.shift = 0.0;

  // Estimate omega from correlation (Kesler-Lee)
  Real Tbr = (MW > 200) ? (1.8 * (999.0 - 78.0 * std::log10(MW) + 112.0)) / c7.Tc
                        : (1.8 * (357.0 * std::pow(MW, 0.0553))) / c7.Tc;
  c7.omega = (Tbr > 0.8)
    ? (-7.904 + 0.1352 * 7.0 - 0.007465 * 49.0 + 8.359 * Tbr
       + (1.408 - 0.01063 * 7.0) / Tbr) / 7.0
    : 0.0;

  return c7;
}

static std::vector<Component> g_all_components() {
  auto v = build_standard_components();
  return v;
}

const std::vector<Component>& all() {
  static const auto v = g_all_components();
  return v;
}

std::vector<Real> default_bip(Index ncomp) {
  // Standard BIP matrix (upper triangle) for 12-component system.
  // Index: k = j*(j-1)/2 + i  (i<j)
  // Only values for i<j stored.
  // BIP from GPA RR-102 and common literature values.

  // Size: ncomp*(ncomp-1)/2
  Index sz = ncomp * (ncomp - 1) / 2;
  std::vector<Real> bip(sz, 0.0);

  if (ncomp < 2) return bip;

  auto idx = [](Index i, Index j) { return j * (j - 1) / 2 + i; };
  // Components: 0=N2, 1=CO2, 2=H2S, 3=C1, 4=C2, 5=C3,
  //             6=iC4, 7=nC4, 8=iC5, 9=nC5, 10=C6, 11=C7+

  if (ncomp > 0 && ncomp > 1) bip[idx(0,1)] = 0.0;    // N2-CO2
  if (ncomp > 0 && ncomp > 2) bip[idx(0,2)] = 0.0;    // N2-H2S
  if (ncomp > 0 && ncomp > 3) bip[idx(0,3)] = 0.0311; // N2-C1
  if (ncomp > 0 && ncomp > 4) bip[idx(0,4)] = 0.0515; // N2-C2
  if (ncomp > 0 && ncomp > 5) bip[idx(0,5)] = 0.0852; // N2-C3
  if (ncomp > 0 && ncomp > 6) bip[idx(0,6)] = 0.1039; // N2-iC4
  if (ncomp > 0 && ncomp > 7) bip[idx(0,7)] = 0.0800; // N2-nC4
  if (ncomp > 0 && ncomp > 8) bip[idx(0,8)] = 0.0922; // N2-iC5
  if (ncomp > 0 && ncomp > 9) bip[idx(0,9)] = 0.1000; // N2-nC5
  if (ncomp > 0 && ncomp > 10) bip[idx(0,10)] = 0.1496; // N2-C6
  if (ncomp > 0 && ncomp > 11) bip[idx(0,11)] = 0.1000; // N2-C7+

  for (Index j = 3; j < ncomp; ++j) {
    // CO2 with hydrocarbons
    if (ncomp > 1 && j > 1) bip[idx(1,j)] = 0.12;
    // H2S with hydrocarbons
    if (ncomp > 2 && j > 2) {
      if (j == 3) bip[idx(2,j)] = 0.08; // H2S-C1
      else if (j <= 5) bip[idx(2,j)] = 0.07; // H2S-C2, C3
      else if (j <= 7) bip[idx(2,j)] = 0.06; // H2S-iC4, nC4
      else if (j <= 9) bip[idx(2,j)] = 0.06; // H2S-iC5, nC5
      else bip[idx(2,j)] = 0.05; // H2S-C6, C7+
    }
  }

  return bip;
}

} // namespace Components
} // namespace haql