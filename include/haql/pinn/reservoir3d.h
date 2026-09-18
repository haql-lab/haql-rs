#ifndef HAQL_PINN_RESERVOIR3D_H
#define HAQL_PINN_RESERVOIR3D_H

#include "haql/core/types.h"
#include "haql/pinn/pvt.h"
#include <cmath>
#include <functional>
#include <vector>

namespace haql {

/// Per-layer properties for 3D reservoir.
struct LayerProperties {
  Real h{0.0};     ///< thickness (ft)
  Real k{0.0};     ///< permeability (md)
  Real phi{0.0};   ///< porosity (fraction)
};

/// Convenience π constant.
constexpr Real HAQL_PI_3D = 3.14159265358979323846;

/// Peaceman well index (same as 2D).
struct PeacemanWI3D {
  Real WI_base{0.0};
  void compute(Real k, Real h, Real dx, Real rw = 0.25, Real skin = 0.0) {
    Real re = 0.2 * dx;
    WI_base = 2.0 * HAQL_PI_3D * k * h / (std::log(re / rw) + skin) * 0.001127;
  }
  Real oil_WI(Real kro, Real muo, Real Bo) const {
    return WI_base * kro / (muo * Bo);
  }
  Real gas_WI(Real krg, Real mug, Real Bg) const {
    return WI_base * krg / (mug * Bg);
  }
};

/// Well control type.
enum class WellControl3D { RATE, BHP };

/// SPE-1 default PVT table.
inline std::vector<PVTDataPoint> spe1_pvt_data_3d() {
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

/// Default SPE-1 relative permeability.
inline RelPerm spe1_relperm_3d() {
  return RelPerm(0.20, 0.05, 0.8, 0.9, 3.0, 3.0);
}

/// Three-dimensional two-phase (oil-gas) reservoir.
///
/// SPE-1 layers (Odeh 1981):
///   Layer 1: h=20ft, k=500md, φ=0.30  (gas injector)
///   Layer 2: h=30ft, k=50md,  φ=0.19
///   Layer 3: h=50ft, k=200md, φ=0.25  (oil producer)
///
/// Non-dimensional z: [0,1] maps to [top of layer 1, bottom of layer 3].
/// Areal x,y: [0,1] maps to [0, L] where L=10000ft.
///
/// The z-direction flux uses aspect-ratio scaling since the physical z-extent
/// (H=100ft) is much smaller than the areal extent (L=10000ft).
class TwoPhaseReservoir3D {
public:
  TwoPhaseReservoir3D(const PVTTable& pvt, const RelPerm& relperm,
                      const std::vector<LayerProperties>& layers,
                      Real p_i, Real dx_block = 1000.0,
                      Real sigma_xy = 0.05, Real sigma_z = 0.05);

  /// Number of layers.
  Index num_layers() const noexcept { return static_cast<Index>(layers_.size()); }

  /// Total thickness (ft).
  Real H_total() const noexcept { return H_total_; }

  /// Domain length (ft).
  Real L() const noexcept { return L_; }

  /// Get layer index at non-dimensional z ∈ [0,1].
  Index layer_index(Real z) const noexcept;

  /// Properties at (x,y,z) — return per-layer values via z lookup.
  Real k_abs(Real x, Real y, Real z) const;
  Real phi(Real x, Real y, Real z) const;

  /// Fluid property lookups (take NON-DIMENSIONAL p̃).
  Real Bo(Real p) const { return pvt_.Bo(p * p_i_); }
  Real Bg(Real p) const { return pvt_.Bg(p * p_i_); }
  Real Rs(Real p) const { return pvt_.Rs(p * p_i_); }
  Real muo(Real p) const { return pvt_.muo(p * p_i_); }
  Real mug(Real p) const { return pvt_.mug(p * p_i_); }
  Real kro(Real Sg) const { return relperm_.kro(Sg); }
  Real krg(Real Sg) const { return relperm_.krg(Sg); }
  Real S_gc() const noexcept { return relperm_.S_gc(); }
  Real S_or() const noexcept { return relperm_.S_or(); }

  /// Initial pressure (psi).
  Real p_i() const noexcept { return p_i_; }

  /// Flux scaling for areal (x,y) directions = βc·k_ref/L².
  Real flux_scale_xy() const noexcept { return flux_scale_xy_; }

  /// Flux scaling for vertical (z) direction = βc·k_ref/H².
  Real flux_scale_z() const noexcept { return flux_scale_z_; }

  /// Permeability function k̃(x,y,z) = k(x,y,z)/k_ref.
  void set_perm_function(std::function<Real(Real, Real, Real)> perm);
  Real nd_permeability(Real x, Real y, Real z) const;

  /// Well specs.
  struct WellSpec3D {
    WellControl3D control{WellControl3D::RATE};
    Real rate{0.0};
    Real p_wf{14.7};
    Real x{0.05}, y{0.05}, z{0.1};
  };
  const WellSpec3D& producer_well() const noexcept { return producer_; }
  const WellSpec3D& injector_well() const noexcept { return injector_; }

  void set_injector(Real rate, Real x, Real y, Real z);
  void set_injector_bhp(Real pwf, Real x, Real y, Real z);
  void set_producer_rate(Real rate, Real x, Real y, Real z);
  void set_producer_bhp(Real pwf, Real x, Real y, Real z);

  /// Gaussian well width.
  Real sigma_xy() const noexcept { return sigma_xy_; }
  Real sigma_z() const noexcept { return sigma_z_; }
  void set_sigma_xy(Real s) noexcept { sigma_xy_ = s; }
  void set_sigma_z(Real s) noexcept { sigma_z_ = s; }

  /// 3D Gaussian factor at (x,y,z) for well at (wx,wy,wz).
  Real gaussian_factor_3d(Real x, Real y, Real z,
                          Real wx, Real wy, Real wz) const;

  /// Well volume scaling = 1/(L²·H_total).
  Real inv_volume() const noexcept { return 1.0 / (L_ * L_ * H_total_); }

  /// Reference fluid properties.
  Real Bo_ref() const noexcept { return Bo_ref_; }
  Real Bg_ref() const noexcept { return Bg_ref_; }
  Real Rs_ref() const noexcept { return Rs_ref_; }
  Real muo_ref() const noexcept { return muo_ref_; }
  Real mug_ref() const noexcept { return mug_ref_; }

  /// Peaceman well index.
  const PeacemanWI3D& peaceman() const noexcept { return peaceman_; }

  /// Update stored well-block state from NN predictions.
  void update_well_state(Real p_prod, Real Sg_prod,
                         Real p_inj, Real Sg_inj) {
    well_p_prod_ = p_prod; well_Sg_prod_ = Sg_prod;
    well_p_inj_  = p_inj;  well_Sg_inj_ = Sg_inj;
  }

  /// 3D well source term (returns 1/day).
  /// is_gas=true for gas equation, false for oil.
  Real well_source(Real x, Real y, Real z, bool is_gas) const;

  /// 3D PDE residuals.
  /// Oil equation residual: r_o = ∂(φ·So/Bo)/∂t - ∇·(T_o∇p) + src_o
  Real compute_oil_residual_3d(
    Real x, Real y, Real z, Real t,
    const std::function<std::pair<Real,Real>(Real,Real,Real,Real)>& nn) const;

  /// Gas equation residual.
  Real compute_gas_residual_3d(
    Real x, Real y, Real z, Real t,
    const std::function<std::pair<Real,Real>(Real,Real,Real,Real)>& nn) const;

  /// No-flow BC residual (all 6 faces).
  Real compute_bc_residual_3d(
    Real x, Real y, Real z, Real t,
    const std::function<Real(Real,Real,Real,Real)>& nn_p) const;

  /// IC residual: p̃(t=0) = 1.0
  Real compute_ic_pressure(Real x, Real y, Real z) const;

  /// IC residual: Sg(t=0) = 0.0
  Real compute_ic_saturation(Real x, Real y, Real z) const;

private:
  PVTTable pvt_;
  RelPerm relperm_;
  std::vector<LayerProperties> layers_;
  Real p_i_;
  Real H_total_{0.0};
  Real L_{10000.0};

  static constexpr Real BETA_C = 0.001127;

  Real flux_scale_xy_{0.0};
  Real flux_scale_z_{0.0};

  Real sigma_xy_{0.05};
  Real sigma_z_{0.05};

  Real Bo_ref_, Bg_ref_, Rs_ref_, muo_ref_, mug_ref_;

  PeacemanWI3D peaceman_;

  WellSpec3D injector_{WellControl3D::RATE, 10000.0, 14.7, 0.05, 0.05, 0.1};
  WellSpec3D producer_{WellControl3D::RATE, 20000.0, 1000.0, 0.95, 0.95, 0.75};

  std::function<Real(Real,Real,Real)> perm_func_{
    [](Real, Real, Real) { return 1.0; }
  };

  static constexpr Real eps_{1e-4};

  /// Stored well-block state.
  mutable Real well_p_prod_{0.0}, well_Sg_prod_{0.0};
  mutable Real well_p_inj_{0.0}, well_Sg_inj_{0.0};
};

} // namespace haql

#endif