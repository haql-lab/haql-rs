#ifndef HAQL_PINN_RESERVOIR_H
#define HAQL_PINN_RESERVOIR_H

#include "haql/core/tensor.h"
#include "haql/core/types.h"
#include <functional>
#include <vector>

namespace haql {

/// Physical parameters for single-phase slightly compressible flow.
struct ReservoirParams {
  Real porosity{0.2};        ///< φ — fraction
  Real permeability{100.0};  ///< k — millidarcy
  Real viscosity{1.0};       ///< μ — centipoise
  Real compressibility{1e-6};///< c — 1/psi
  Real initial_pressure{3000.0};      ///< p_i — psi
  Real well_rate{100.0};     ///< q — STB/day (positive = production)
  Real well_x{0.5};          ///< Well x-location (normalised)
  Real well_y{0.5};          ///< Well y-location (normalised)

  /// Derived: hydraulic diffusivity α = k / (φ * μ * c)
  [[nodiscard]] Real diffusivity() const {
    return permeability / (porosity * viscosity * compressibility);
  }

  /// Non-dimensionalise the parameters.
  struct NonDims {
    Real L_char;  ///< Characteristic length (reservoir extent)
    Real T_char;  ///< Characteristic time (diffusion time = L^2 / α)
    Real P_char;  ///< Characteristic pressure (initial pressure)
    Real Q_char;  ///< Characteristic well rate
  };

  [[nodiscard]] NonDims nondim() const {
    NonDims nd;
    nd.L_char = 1.0;  // Domain normalised to [0,1]
    nd.T_char = 1.0 / diffusivity(); // scaled
    nd.P_char = initial_pressure;
    nd.Q_char = well_rate;
    return nd;
  }
};

/// Reservoir physics for PINN formulation.
/// Single-phase slightly compressible flow in 2-D:
///   ∂p/∂t = α * (∂²p/∂x² + ∂²p/∂y²) + q_well * δ(x - x_w, y - y_w)
///   where α = k / (φ * μ * c)
///
/// Non-dimensionalised with L=1, T=1/α, P=p_i:
///   ∂p̃/∂t̃ = ∂²p̃/∂x̃² + ∂²p̃/∂ỹ² + Q_nd * δ
///   t̃ = t * α
///   Q_nd = q * L² / (α * p_i)   (well source in non-dim form)
///
/// All public methods operate in NON-DIMENSIONAL coordinates.
/// Boundary conditions: no-flow (Neumann): ∂p/∂n = 0
/// Initial condition: p(t̃=0) = 1.0  (non-dim)
class ReservoirPhysics {
public:
  explicit ReservoirPhysics(const ReservoirParams& params);

  /// Non-dimensionalise time: t̃ = t * α / L²
  [[nodiscard]] Real nd_time(Real t) const { return t * params_.diffusivity(); }

  /// Dimensionalise time: t = t̃ * L² / α
  [[nodiscard]] Real dim_time(Real t_nd) const { return t_nd / params_.diffusivity(); }

  /// Non-dimensionalise pressure: p̃ = p / p_i
  [[nodiscard]] Real nd_pressure(Real p) const { return p / params_.initial_pressure; }

  /// Dimensionalise pressure: p = p̃ * p_i
  [[nodiscard]] Real dim_pressure(Real p_nd) const { return p_nd * params_.initial_pressure; }

  /// Non-dimensional well source strength: Q_nd = q / (k * p_i)
  /// Derived from non-dimensionalising ∂p/∂t = α(∂²p/∂x²+∂²p/∂y²)+qδ/(φμc_t)
  /// using t̃=t·α, p̃=p/p_i, giving ∂p̃/∂t̃ = ∇²p̃ + q/(k·p_i)·δ.
  [[nodiscard]] Real nd_well_strength() const {
    return params_.well_rate / (params_.permeability * params_.initial_pressure);
  }

  /// Set a spatially-varying permeability field.
  /// @param perm  Function k(x,y) in millidarcy. Will be normalized by k₀.
  void set_perm_function(std::function<Real(Real, Real)> perm) {
    perm_func_ = std::move(perm);
  }

  /// Evaluate non-dimensional permeability k̃(x,y) = k(x,y)/k₀.
  Real nd_permeability(Real x, Real y) const {
    return perm_func_(x, y) / params_.permeability;
  }

  /// Compute the PDE residual in NON-DIMENSIONAL form:
  ///   r = ∂p/∂t̃ - ∇·(k̃∇p) - source_nd
  /// where the NN predicts p̃(x, y, t̃) in [0,1]³.
  /// The nn_output function takes (x, y, t̃) and returns p̃.
  Real compute_pde_residual(
    Real x, Real y, Real t_nd,
    const std::function<Real(Real, Real, Real)>& nn_output) const;

  /// Compute no-flow BC residual: ∂p/∂n = 0 (same form in both dim and nd).
  Real compute_bc_residual(
    Real x, Real y, Real t_nd,
    const std::function<Real(Real, Real, Real)>& nn_output) const;

  /// Compute IC residual: p̃(t̃=0) - 1.0
  Real compute_ic_residual(
    Real x, Real y,
    const std::function<Real(Real, Real, Real)>& nn_output) const;

  /// Additional well specification.
  struct Well {
    Real rate;  ///< STB/day (positive = production)
    Real x, y;  ///< Location in [0,1]
  };

  /// Add an additional well.
  void add_well(Real rate, Real x, Real y) {
    extra_wells_.push_back({rate, x, y});
  }

  /// Number of additional wells.
  Index num_extra_wells() const noexcept {
    return static_cast<Index>(extra_wells_.size());
  }

  /// Total number of wells (primary + extra).
  Index num_wells() const noexcept {
    return 1 + static_cast<Index>(extra_wells_.size());
  }

  /// Evaluate non-dimensional well source term at (x, y).
  Real well_source(Real x, Real y) const;

  const ReservoirParams& params() const noexcept { return params_; }

  void set_well_sigma(Real s) noexcept { well_sigma_ = s; }
  Real well_sigma() const noexcept { return well_sigma_; }

  /// Analytic pressure (returns dimensional pressure, takes dim coords).
  Real analytic_pressure(Real x, Real y, Real t) const;

  /// Analytic pressure in non-dimensional form.
  Real analytic_pressure_nd(Real x, Real y, Real t_nd) const;

  /// Compute the divergence term: ∇·(k̃∇p) at (x,y,t).
  struct DivTerm {
    Real value;
    Real dp0, dp_xp, dp_xm, dp_yp, dp_ym;
  };
  DivTerm compute_div_term(
    Real x, Real y, Real t,
    const std::function<Real(Real, Real, Real)>& nn) const;

private:
  ReservoirParams params_;

  /// Finite difference step for derivatives (non-dimensional x/y/tilde).
  static constexpr Real eps_ = 1e-4;

  /// Gaussian width for well approximation.
  Real well_sigma_{0.02};

  /// Permeability function: k̃(x,y) = k(x,y)/k₀ (non-dimensional).
  /// Default: returns 1.0 everywhere (homogeneous).
  std::function<Real(Real, Real)> perm_func_{
    [](Real, Real) { return 1.0; }
  };

  /// Non-dimensional strength for a given well rate.
  Real nd_strength(Real q) const {
    return q / (params_.permeability * params_.initial_pressure);
  }

  /// Gaussian factor at (x,y) for well at (wx,wy).
  Real gaussian_factor(Real x, Real y, Real wx, Real wy) const;

  /// Additional wells.
  std::vector<Well> extra_wells_;
};

} // namespace haql

#endif
