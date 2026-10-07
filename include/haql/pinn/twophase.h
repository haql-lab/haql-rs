#ifndef HAQL_PINN_TWOPHASE_H
#define HAQL_PINN_TWOPHASE_H

#include "haql/core/types.h"
#include "haql/pinn/pvt.h"
#include <cmath>
#include <functional>
#include <vector>

namespace haql {

/// Convenience π constant.
constexpr Real HAQL_PI = 3.14159265358979323846;

/// Peaceman well index.
/// WI_base = 2π * k * h / (ln(re/rw) + s) * βc   [md·ft·cp/(day·psi)]
/// Phase WI = WI_base * kr/(μ·B)                   [STB/day/psi]
struct PeacemanWI {
  Real WI_base{0.0};
  void compute(Real k, Real h, Real dx, Real rw = 0.25, Real skin = 0.0) {
    Real re = 0.2 * dx;
    WI_base = 2.0 * HAQL_PI * k * h / (std::log(re / rw) + skin) * 0.001127;
  }
  Real oil_WI(Real kro, Real muo, Real Bo) const {
    return WI_base * kro / (muo * Bo);
  }
  Real gas_WI(Real krg, Real mug, Real Bg) const {
    return WI_base * krg / (mug * Bg);
  }
  Real water_WI(Real krw, Real muw, Real Bw) const {
    return WI_base * krw / (muw * Bw);
  }
};

/// Well control type.
  enum class WellControl { RATE, BHP };

  /// Well phase.
  enum class WellPhase { OIL, GAS, WATER };

/// SPE-1 default PVT table (Odeh 1981).
/// Pressure (psia), Bo (RB/STB), Bg (RB/scf), Rs (scf/STB), μo (cp), μg (cp)
inline std::vector<PVTDataPoint> spe1_pvt_data() {
  return {
    {4014.7, 1.3839, 0.001530, 564.0, 0.7581, 0.0155},
    {4500.0, 1.3591, 0.001348, 564.0, 0.7287, 0.0160},
    {5000.0, 1.3341, 0.001200, 564.0, 0.6993, 0.0165},
    {5500.0, 1.3090, 0.001080, 564.0, 0.6699, 0.0170},
    {6000.0, 1.2840, 0.000982, 564.0, 0.6404, 0.0175},
    {6500.0, 1.2590, 0.000900, 564.0, 0.6110, 0.0180},
    {7000.0, 1.2340, 0.000830, 564.0, 0.5816, 0.0185},
    {7500.0, 1.2090, 0.000771, 564.0, 0.5521, 0.0190},
    {8000.0, 1.1840, 0.000720, 564.0, 0.5227, 0.0195},
    {8500.0, 1.1590, 0.000675, 564.0, 0.4932, 0.0200},
    {9000.0, 1.1340, 0.000636, 564.0, 0.4638, 0.0205}
  };
}

/// PUNQ-S3 PVT (converted from the METRIC deck to FIELD units).
/// Pressure (psia), Bo (RB/STB), Bg (RB/scf), Rs (scf/STB), μo (cp), μg (cp).
/// Source: PVTO/PVDG tables of punq_s3.DATA, bubble point 3400.56 psia.
inline std::vector<PVTDataPoint> punq_pvt_data() {
  return {
    {580.152, 1.064, 0.00517936, 64.3432, 4.338, 0.0088},
    {870.228, 1.078, 0.00335911, 100.445, 3.878, 0.0092},
    {1160.30, 1.092, 0.00247035, 136.547, 3.467, 0.0096},
    {1450.38, 1.106, 0.00194671, 172.705, 3.100, 0.0100},
    {1740.46, 1.120, 0.00160119, 208.807, 2.771, 0.0104},
    {2030.53, 1.134, 0.00135896, 244.908, 2.478, 0.0109},
    {2175.57, 1.141, 0.00126278, 262.987, 2.343, 0.0111},
    {2320.61, 1.148, 0.00117907, 281.010, 2.215, 0.0114},
    {2465.65, 1.155, 0.00110427, 299.089, 2.095, 0.0116},
    {2610.68, 1.162, 0.00103837, 317.168, 1.981, 0.0119},
    {2755.72, 1.169, 0.00098137, 335.191, 1.873, 0.0121},
    {2900.76, 1.176, 0.00092794, 353.270, 1.771, 0.0124},
    {3045.80, 1.183, 0.00088163, 371.293, 1.674, 0.0126},
    {3190.84, 1.190, 0.00083889, 389.372, 1.583, 0.0129},
    {3335.87, 1.197, 0.00079970, 407.451, 1.497, 0.0132},
    {3400.56, 1.200, 0.00078367, 415.480, 1.460, 0.0133},
    {3553.43, 1.220, 0.00089054, 449.167, 1.400, 0.0120}
  };
}

/// Default SPE-1 relative permeability parameters.
inline RelPerm spe1_relperm() {
  // SPE-1 uses: kro = (1 - Sg)^3, krg = Sg^3 * (μg_ref/μo_ref)
  return RelPerm(0.20, 0.05, 0.8, 0.9, 3.0, 3.0);
}

/// Two-phase (oil-gas) reservoir physics (2-D areal, thickness-integrated).
/// Black-oil formulation:
///   Oil:   ∂(φSo/Bo)/∂t = ∇·(βc k kro/(μo Bo) ∇p) + q̃_o
///   Gas:   ∂/∂t(φ(Sg/Bg + Rs·So/Bo)) = ∇·(βc k(krg/(μg Bg) + Rs·kro/(μo Bo))∇p) + q̃_g
///
/// Well term q̃ = q · Bo / (h·L²) · G(x̃,ỹ)  [oil, 1/day]
/// Well term q̃ = q·Bg·1000 / (h·L²) · G(x̃,ỹ)  [gas, 1/day]
/// Peaceman coupling: rate-controlled uses q directly; BHP-controlled
/// computes q = WI·λ·(p_well − pwf).
///
/// All PVT/property functions take NON-DIMENSIONAL pressure p̃ = p/p_i.
class TwoPhaseReservoir {
public:
  TwoPhaseReservoir(const PVTTable& pvt, const RelPerm& relperm,
                    Real phi, Real k, Real p_i,
                    Real dx_block = 1000.0,
                    Real sigma = 0.05);

  /// Set a permeability function k̃(x,y) = k(x,y)/k₀.
  void set_perm_function(std::function<Real(Real, Real)> perm);
  Real nd_permeability(Real x, Real y) const;

  /// --- PDE residuals (all return 1/day, consistent units) ---

  /// Oil equation residual: r_o = ∂(φSo/Bo)/∂t - ∇·(T_o∇p) + q̃_o
  Real compute_oil_residual(
    Real x, Real y, Real t,
    const std::function<std::pair<Real,Real>(Real,Real,Real)>& nn) const;

  /// Gas equation residual.
  Real compute_gas_residual(
    Real x, Real y, Real t,
    const std::function<std::pair<Real,Real>(Real,Real,Real)>& nn) const;

  /// Water equation residual (3-phase):  [1/day]
  ///   r_w = ∂(φSw/Bw)/∂t − ∇·(T_w∇p) + q̃_w
  Real compute_water_residual(
    Real x, Real y, Real t,
    const std::function<std::tuple<Real,Real,Real>(Real,Real,Real)>& nn) const;

  /// Oil equation residual, three-phase (So = 1 − Sg − Sw).
  Real compute_oil_residual3(
    Real x, Real y, Real t,
    const std::function<std::tuple<Real,Real,Real>(Real,Real,Real)>& nn) const;

  /// Gas equation residual, three-phase.
  Real compute_gas_residual3(
    Real x, Real y, Real t,
    const std::function<std::tuple<Real,Real,Real>(Real,Real,Real)>& nn) const;

  /// No-flow BC residual: ∂p/∂n = 0.
  Real compute_bc_residual(
    Real x, Real y, Real t,
    const std::function<Real(Real,Real,Real)>& nn_p) const;

  /// IC residual for pressure: p̃(t=0) = 1.0
  Real compute_ic_pressure(Real x, Real y) const;

  /// IC residual for saturation: S_g(t=0) = 0.0 (above bubble point)
  Real compute_ic_saturation(Real x, Real y) const;

  /// Well source for oil/gas equation at (x,y).
  /// p_prod,Sg_prod = well-block state at producer (for Peaceman BHP coupling)
  /// p_inj          = well-block pressure at injector (for Bg lookup)
  Real well_source(Real x, Real y, bool is_gas,
                   Real p_prod, Real Sg_prod,
                   Real p_inj) const;

  /// Set well parameters.
  void set_injector(Real rate, Real x, Real y);
  void set_injector_water(Real rate, Real x, Real y);
  void set_producer_bhp(Real pwf, Real x, Real y);
  void set_producer_rate(Real rate, Real x, Real y);

  /// Accessors for reservoir parameters.
  Real phi() const noexcept { return phi_; }
  Real k() const noexcept { return k_; }
  Real p_i() const noexcept { return p_i_; }
  Real L() const noexcept { return L_; }
  Real h() const noexcept { return h_total_; }
  Real sigma() const noexcept { return sigma_; }

  /// Fluid property lookups (take NON-DIMENSIONAL p̃).
  Real Bo(Real p) const { return pvt_.Bo(p * p_i_); }
  Real Bg(Real p) const { return pvt_.Bg(p * p_i_); }
  Real Rs(Real p) const { return pvt_.Rs(p * p_i_); }
  Real muo(Real p) const { return pvt_.muo(p * p_i_); }
  Real mug(Real p) const { return pvt_.mug(p * p_i_); }
  Real kro(Real Sg) const { return relperm_.kro(Sg); }
  Real krg(Real Sg) const { return relperm_.krg(Sg); }
  Real kro3(Real Sg, Real Sw) const { return relperm_.kro3(Sg, Sw); }
  Real krw(Real Sw) const { return relperm_.krw(Sw); }

  /// Water-phase control (enables the 3-phase formulation).
  void set_water_enabled(bool en) noexcept { water_enabled_ = en; }
  bool water_enabled() const noexcept { return water_enabled_; }

  /// Water PVT (incompressible water; p_nd is ignored for the constant case).
  Real Bw(Real p) const { (void)p; return Bw_ref_; }
  Real muw(Real p) const { (void)p; return muw_ref_; }

  /// Rock saturation endpoints (for physical well-anchor construction).
  Real S_gc() const noexcept { return relperm_.S_gc(); }
  Real S_or() const noexcept { return relperm_.S_or(); }
  Real S_wc() const noexcept { return relperm_.S_wc(); }
  Real S_orw() const noexcept { return relperm_.S_orw(); }
  Real k_rw_max() const noexcept { return relperm_.k_rw_max(); }

  /// Well source for water equation at (x,y).  [1/day]
  /// Conventions:
  ///   producer (BHP):  q_w = WI_w(krw,μw,Bw) · (p_well − pwf), then ·Bw → RB/day
  ///   injector (water, rate): q_w_RB = rate · Bw
  Real well_source_water(Real x, Real y,
                         Real p_prod, Real Sw_prod,
                         Real p_inj) const;

  /// Reference fluid properties.
  Real Bo_ref() const noexcept { return Bo_ref_; }
  Real Bg_ref() const noexcept { return Bg_ref_; }
  Real Rs_ref() const noexcept { return Rs_ref_; }
  Real muo_ref() const noexcept { return muo_ref_; }
  Real mug_ref() const noexcept { return mug_ref_; }

  /// Flux scaling factor (= βc·k/L²).
  Real flux_scale() const noexcept { return flux_scale_; }

  /// Peaceman well index.
  const PeacemanWI& peaceman() const noexcept { return peaceman_; }

  /// Update stored well-block pressure/saturation from NN predictions.
  void update_well_state(Real p_prod, Real Sg_prod, Real p_inj) {
    well_p_prod_ = p_prod; well_Sg_prod_ = Sg_prod;
    well_p_inj_  = p_inj;
  }

  /// Water-aware well-state update.
  void update_well_state(Real p_prod, Real Sg_prod, Real Sw_prod,
                         Real p_inj, Real Sg_inj, Real Sw_inj) {
    well_p_prod_ = p_prod; well_Sg_prod_ = Sg_prod; well_Sw_prod_ = Sw_prod;
    well_p_inj_  = p_inj; well_Sg_inj_  = Sg_inj;  well_Sw_inj_  = Sw_inj;
  }

  /// Stored well-block water saturations.
  Real well_Sw_prod() const noexcept { return well_Sw_prod_; }
  Real well_Sw_inj() const noexcept { return well_Sw_inj_; }

  /// Water phase composition of injector (for choosing the correct well term).
  bool injector_is_water() const noexcept { return injector_phase_ == WellPhase::WATER; }

  /// Convenience well_source using stored well state.
  Real well_source(Real x, Real y, bool is_gas) const {
    return well_source(x, y, is_gas,
                       well_p_prod_, well_Sg_prod_, well_p_inj_);
  }

  /// Convenience well_source_water using stored well state.
  Real well_source_water(Real x, Real y) const {
    return well_source_water(x, y, well_p_prod_, well_Sw_prod_, well_p_inj_);
  }

  /// Well specs (for use in solver).
  struct WellSpec {
    WellControl control{WellControl::RATE};
    Real rate{0.0};       // STB/day (rate control) or Mscf/day (gas injector)
    Real p_wf{14.7};      // psi (BHP control)
    Real x{0.05}, y{0.05};
  };
  const WellSpec& producer_well() const noexcept { return producer_; }
  const WellSpec& injector_well() const noexcept { return injector_; }

  /// Wellblock volume scaling factor = 1/(h·L²).
  Real inv_volume() const noexcept { return 1.0 / (h_total_ * L_ * L_); }

  /// Set Gaussian well width (for curriculum learning).
  void set_sigma(Real s) noexcept { sigma_ = s; }

private:
  PVTTable pvt_;
  RelPerm relperm_;
  Real phi_, k_, p_i_;

  /// Darcy conversion βc = 0.001127 ft²·cp/(md·day·psi)
  static constexpr Real BETA_C = 0.001127;

  /// Domain & grid.
  Real L_{10000.0};             // domain length (ft)
  Real h_total_{100.0};         // total thickness (ft)

  /// Nondimensional flux scale = βc·k·p_i / L²  [1/day].
  ///
  /// The pressure scale p_i is required, not optional. The residual pairs
  /// T_o·∇²p̃ against a *dimensional* accumulation term (1/day) and a
  /// dimensional well source (1/day). Substituting p = p_i·p̃ into
  /// ∇·(βc·k·kro/(μBo)·∇p) yields [βc·k·kro·p_i/(μ·Bo·L²)]·∇²p̃, so the
  /// transmissibility must carry p_i for both sides to be 1/day. Omitting it
  /// (pre-2026-09) made the flux term p_i≈4800x too weak versus the source,
  /// which forced the network toward ~1e6 psi to balance a local drawdown.
  Real flux_scale_{0.0};

  /// Reference fluid properties (at initial pressure).
  Real Bo_ref_, Bg_ref_, Rs_ref_, muo_ref_, mug_ref_;

  /// Water reference properties (incompressible water).
  Real Bw_ref_{1.0}, muw_ref_{0.5};

  /// Peaceman well index.
  PeacemanWI peaceman_;

  /// Well specifications.
  WellSpec injector_{WellControl::RATE, 0.0, 14.7, 0.05, 0.05};
  WellSpec producer_{WellControl::BHP, 0.0, 1000.0, 0.95, 0.95};

  /// Injector fluid phase.
  WellPhase injector_phase_{WellPhase::GAS};

  /// Water-phase formulation active?
  bool water_enabled_{false};

  /// Gaussian well width (non-dim [0,1]).
  Real sigma_{0.05};

  /// Permeability function k̃(x,y).
  std::function<Real(Real,Real)> perm_func_{
    [](Real, Real) { return 1.0; }
  };

  /// Finite difference step.
  static constexpr Real eps_{1e-4};

  /// Stored well-block state (updated each epoch by solver).
  mutable Real well_p_prod_{0.0}, well_Sg_prod_{0.0}, well_Sw_prod_{0.0};
  mutable Real well_p_inj_{0.0}, well_Sg_inj_{0.0}, well_Sw_inj_{0.0};

  /// Gaussian factor for well source smoothing.
  Real gaussian_factor(Real x, Real y, Real wx, Real wy) const;
};

} // namespace haql

#endif
