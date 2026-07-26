#ifndef HAQL_EOS_EOS_H
#define HAQL_EOS_EOS_H

#include "haql/core/types.h"
#include "haql/core/math.h"
#include <string>
#include <vector>
#include <functional>

namespace haql {

// ── Phase identification ───────────────────────────────────────────────────
enum class Phase { Vapor, Liquid, Supercritical };

// ── Pure-component descriptor ──────────────────────────────────────────────
struct Component {
  std::string name;
  Real Tc;       // critical temperature, °R
  Real Pc;       // critical pressure, psia
  Real Vc;       // critical volume, ft³/lbmol (optional)
  Real omega;    // acentric factor
  Real Zc;       // critical compressibility (≈0.307 for PR)
  Real MW;       // molecular weight, lbm/lbmol
  Real shift;    // volume-translation parameter

  /// Binary interaction parameters δ_ij for i<j.
  /// Indexed as bip[idx(i,j)] where idx(i,j) = j*(j-1)/2 + i for i<j.
  /// Empty → all δ=0.
  std::vector<Real> bip;
};

// ── Fluid state at a given P,T and phase ──────────────────────────────────
struct FluidState {
  Real Z;                     // compressibility factor
  Real rho;                   // molar density, lbmol/ft³
  std::vector<Real> ln_phi;  // ln(fugacity coefficient) per component
  Phase phase;
};

// ── Two-phase flash result ─────────────────────────────────────────────────
struct FlashResult {
  Real beta;                  // vapor mole fraction [0,1]
  std::vector<Real> x;        // liquid composition (ncomp)
  std::vector<Real> y;        // vapour composition (ncomp)
  Real Z_L;                   // liquid Z-factor
  Real Z_V;                   // vapour Z-factor
  Index iterations;
  bool converged;
};

// ── Peng-Robinson (1978) Equation of State ─────────────────────────────────
class PR78 {
public:
  PR78() = default;

  /// Construct with component list and overall mole fractions.
  PR78(std::vector<Component> components, std::vector<Real> z);

  // ── Accessors ────────────────────────────────────────────────────────
  [[nodiscard]] Index ncomp() const noexcept { return static_cast<Index>(comps_.size()); }
  [[nodiscard]] const Component& component(Index i) const noexcept { return comps_[i]; }
  [[nodiscard]] const std::vector<Component>& components() const noexcept { return comps_; }
  [[nodiscard]] const std::vector<Real>& composition() const noexcept { return z_; }

  // ── Pure-component parameters ────────────────────────────────────────
  /// Temperature-dependent a coefficient for component i.
  [[nodiscard]] Real a_i(Index i, Real T) const noexcept;
  /// Covolume b for component i (temperature independent).
  [[nodiscard]] Real b_i(Index i) const noexcept;

  // ── Mixture parameters ───────────────────────────────────────────────
  /// Mixture a(T) using quadratic mixing with BIP.
  [[nodiscard]] Real a_mix(const std::vector<Real>& x, Real T) const;
  /// Mixture b (linear).
  [[nodiscard]] Real b_mix(const std::vector<Real>& x) const noexcept;
  /// Dimensionless A = a_mix·P/(R·T)².
  [[nodiscard]] Real A_dim(const std::vector<Real>& x, Real P, Real T) const;
  /// Dimensionless B = b_mix·P/(R·T).
  [[nodiscard]] Real B_dim(const std::vector<Real>& x, Real P, Real T) const;

  // ── Compressibility factor ───────────────────────────────────────────
  /// Z-factor for specified phase at P,T.
  [[nodiscard]] Real Z_factor(const std::vector<Real>& x, Real P, Real T,
                              Phase phase) const;
  /// Convenience — uses mixture composition z_.
  [[nodiscard]] Real Z_factor(Real P, Real T, Phase phase) const;

  // ── Fugacity ─────────────────────────────────────────────────────────
  /// ln(φ_i) for component i at given composition, P, T, and phase.
  [[nodiscard]] Real ln_fugacity(Index i, const std::vector<Real>& x,
                                  Real P, Real T, Phase phase) const;
  /// Fugacity coefficient φ_i.
  [[nodiscard]] Real fugacity(Index i, const std::vector<Real>& x,
                               Real P, Real T, Phase phase) const {
    return math_exp(ln_fugacity(i, x, P, T, phase));
  }

  // ── Fluid state ──────────────────────────────────────────────────────
  [[nodiscard]] FluidState compute(const std::vector<Real>& x, Real P, Real T,
                                    Phase phase) const;
  [[nodiscard]] FluidState compute(Real P, Real T, Phase phase) const;

  // ── Two-phase flash (Rachford-Rice) ──────────────────────────────────
  [[nodiscard]] FlashResult flash(Real P, Real T,
                                   const std::vector<Real>* K0 = nullptr,
                                   Index max_iter = 200,
                                   Real tol = 1e-10) const;

  /// Michelsen tangent-plane-distance stability test.
  /// Returns true if the feed is stable (single-phase) at P,T.
  [[nodiscard]] bool is_stable(Real P, Real T, Index max_trial = 3) const;

  // ── Saturation pressure ──────────────────────────────────────────────
  [[nodiscard]] Real bubble_point(Real T,
                                   Real P_guess = 500.0,
                                   Index max_iter = 100) const;
  [[nodiscard]] Real dew_point(Real T,
                                Real P_guess = 500.0,
                                Index max_iter = 100) const;

  /// Enumerate the full phase envelope (P_bubble,T) × (P_dew,T) for plotting.
  struct EnvelopePoint { Real P, T; Phase phase; };
  [[nodiscard]] std::vector<EnvelopePoint> phase_envelope(
      Real T_min, Real T_max, Index n_pts = 50) const;

  // ── Utility ──────────────────────────────────────────────────────────
  /// Molar density from Z.
  static Real density(Real P, Real T, Real Z) noexcept;

  /// Gas constant (psia·ft³)/(lbmol·°R).
  static constexpr Real R_gas = 10.7316;

private:
  std::vector<Component> comps_;
  std::vector<Real> z_;

  /// Solve PR cubic for Z given A,B. Returns the physically meaningful root.
  [[nodiscard]] Real solve_cubic(Real A, Real B, Phase phase) const;
};

// ── Standard component library ─────────────────────────────────────────────
namespace Components {

const Component& N2();
const Component& CO2();
const Component& H2S();
const Component& C1();
const Component& C2();
const Component& C3();
const Component& iC4();
const Component& nC4();
const Component& iC5();
const Component& nC5();
const Component& C6();
const Component& C7plus(Real MW, Real SG, Real Tc = 0, Real Pc = 0);

/// All standard components in order (useful for look-up).
[[nodiscard]] const std::vector<Component>& all();

/// Build a default BIP matrix for the standard component set.
[[nodiscard]] std::vector<Real> default_bip(Index ncomp);

} // namespace Components

} // namespace haql

#endif