#ifndef HAQL_PINN_PVT_H
#define HAQL_PINN_PVT_H

#include "haql/core/types.h"
#include <vector>

namespace haql {

/// Single PVT data point for black-oil fluid description.
struct PVTDataPoint {
  Real p;      ///< pressure (psia)
  Real Bo;     ///< oil FVF (RB/STB)
  Real Bg;     ///< gas FVF (RB/scf)
  Real Rs;     ///< solution GOR (scf/STB)
  Real muo;    ///< oil viscosity (cp)
  Real mug;    ///< gas viscosity (cp)
};

/// Interpolated PVT table for black-oil fluid.
/// Uses piecewise linear interpolation between data points.
class PVTTable {
public:
  PVTTable() = default;

  /// Construct from data points (will be sorted by pressure).
  explicit PVTTable(std::vector<PVTDataPoint> data);

  /// Evaluate all properties at a given pressure.
  PVTDataPoint evaluate(Real p) const;

  /// Individual property lookups.
  Real Bo(Real p) const;
  Real Bg(Real p) const;
  Real Rs(Real p) const;
  Real muo(Real p) const;
  Real mug(Real p) const;

  /// Bubble point pressure (psia).
  Real bubble_point() const noexcept { return pb_; }

  /// Number of data points.
  Index size() const noexcept { return static_cast<Index>(data_.size()); }

private:
  std::vector<PVTDataPoint> data_{};
  Real pb_{0.0};

  /// Pre-extracted property vectors for fast individual interpolation.
  std::vector<Real> Bo_vals_, Bg_vals_, Rs_vals_, muo_vals_, mug_vals_;

  /// Linear interpolation helper (uses pre-extracted vector).
  Real interpolate(Real p, const std::vector<Real>& vals) const;

  /// Find bracketing indices.
  Index find_index(Real p) const;
};

/// Relative permeability functions for oil-gas-water system.
/// The gas-oil pair (kro(Sg), krg(Sg)) describes the two-phase oil-gas
/// formulation where So = 1 - Sg (water absent). When water is present the
/// three-phase form replaces it: So = 1 - Sg - Sw with kro3(Sg, Sw) and an
/// explicit water relative permeability krw(Sw).
class RelPerm {
public:
  RelPerm() = default;

  /// Corey exponents (defaults from SPE-1 literature).
  RelPerm(Real S_or, Real S_gc, Real k_ro_max, Real k_rg_max,
          Real n_o, Real n_g);

  /// Full oil-gas-water endpoints.
  RelPerm(Real S_or, Real S_gc, Real k_ro_max, Real k_rg_max,
          Real n_o, Real n_g,
          Real S_wc, Real S_orw, Real k_rw_max, Real n_w);

  /// Oil relative permeability as function of gas saturation (2-phase).
  Real kro(Real Sg) const;

  /// Gas relative permeability as function of gas saturation.
  Real krg(Real Sg) const;

  /// Three-phase oil relative permeability (Stone-I simplified): So = 1-Sg-Sw.
  Real kro3(Real Sg, Real Sw) const;

  /// Water relative permeability as function of water saturation.
  Real krw(Real Sw) const;

  /// Derivative d(kro)/d(Sg).
  Real dkro_dSg(Real Sg) const;

  /// Derivative d(krg)/d(Sg).
  Real dkrg_dSg(Real Sg) const;

  /// Endpoints.
  Real S_or() const noexcept { return S_or_; }
  Real S_gc() const noexcept { return S_gc_; }
  Real S_wc() const noexcept { return S_wc_; }
  Real S_orw() const noexcept { return S_orw_; }
  Real k_rw_max() const noexcept { return k_rw_max_; }

private:
  Real S_or_{0.20};    ///< residual oil saturation
  Real S_gc_{0.05};    ///< critical gas saturation
  Real k_ro_max_{0.8}; ///< oil rel perm at S_g = S_gc
  Real k_rg_max_{0.9}; ///< gas rel perm at S_o = S_or
  Real n_o_{3.0};      ///< Corey oil exponent
  Real n_g_{3.0};      ///< Corey gas exponent
  Real S_wc_{0.20};    ///< connate water saturation
  Real S_orw_{0.20};   ///< residual oil saturation in water-oil system
  Real k_rw_max_{0.6}; ///< water rel perm at S_w = max
  Real n_w_{3.0};      ///< Corey water exponent
};

} // namespace haql

#endif
