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

/// Relative permeability functions for gas-oil system.
class RelPerm {
public:
  RelPerm() = default;

  /// Corey exponents (defaults from SPE-1 literature).
  RelPerm(Real S_or, Real S_gc, Real k_ro_max, Real k_rg_max,
          Real n_o, Real n_g);

  /// Oil relative permeability as function of gas saturation.
  Real kro(Real Sg) const;

  /// Gas relative permeability as function of gas saturation.
  Real krg(Real Sg) const;

  /// Derivative d(kro)/d(Sg).
  Real dkro_dSg(Real Sg) const;

  /// Derivative d(krg)/d(Sg).
  Real dkrg_dSg(Real Sg) const;

  /// Endpoints.
  Real S_or() const noexcept { return S_or_; }
  Real S_gc() const noexcept { return S_gc_; }

private:
  Real S_or_{0.20};    ///< residual oil saturation
  Real S_gc_{0.05};    ///< critical gas saturation
  Real k_ro_max_{0.8}; ///< oil rel perm at S_g = S_gc
  Real k_rg_max_{0.9}; ///< gas rel perm at S_o = S_or
  Real n_o_{3.0};      ///< Corey oil exponent
  Real n_g_{3.0};      ///< Corey gas exponent
};

} // namespace haql

#endif
