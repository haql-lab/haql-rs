#include "haql/pinn/pvt.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace haql {

Index PVTTable::find_index(Real p) const {
  if (data_.empty()) return 0;
  // Clamp to range
  if (p <= data_.front().p) return 0;
  if (p >= data_.back().p) return static_cast<Index>(data_.size() - 2);
  // Binary search
  Index lo = 0, hi = static_cast<Index>(data_.size()) - 1;
  while (lo + 1 < hi) {
    Index mid = (lo + hi) / 2;
    if (p < data_[mid].p) hi = mid;
    else lo = mid;
  }
  return lo;
}

Real PVTTable::interpolate(Real p, const std::vector<Real>& vals) const {
  if (data_.size() < 2) {
    return vals.empty() ? 0.0 : vals[0];
  }
  if (p <= data_.front().p) return vals.front();
  if (p >= data_.back().p) return vals.back();
  Index i = find_index(p);
  Real t = (p - data_[i].p) / (data_[i+1].p - data_[i].p);
  return vals[i] + t * (vals[i+1] - vals[i]);
}

PVTTable::PVTTable(std::vector<PVTDataPoint> data)
  : data_(std::move(data))
{
  // Sort by pressure
  std::sort(data_.begin(), data_.end(),
            [](const PVTDataPoint& a, const PVTDataPoint& b) {
              return a.p < b.p;
            });
  // Pre-extract property vectors for fast individual lookups
  Index n = static_cast<Index>(data_.size());
  Bo_vals_.resize(n);  Bg_vals_.resize(n);  Rs_vals_.resize(n);
  muo_vals_.resize(n); mug_vals_.resize(n);
  for (Index i = 0; i < n; ++i) {
    Bo_vals_[i] = data_[i].Bo;
    Bg_vals_[i] = data_[i].Bg;
    Rs_vals_[i] = data_[i].Rs;
    muo_vals_[i] = data_[i].muo;
    mug_vals_[i] = data_[i].mug;
  }
  // Bubble point is the lowest pressure in the table
  pb_ = data_.empty() ? 0.0 : data_.front().p;
}

PVTDataPoint PVTTable::evaluate(Real p) const {
  auto extract = [&](auto&& getter) {
    std::vector<Real> v(data_.size());
    for (std::size_t i = 0; i < data_.size(); ++i) v[i] = getter(data_[i]);
    return v;
  };

  PVTDataPoint r;
  r.p = p;
  r.Bo = interpolate(p, extract([](const PVTDataPoint& d) { return d.Bo; }));
  r.Bg = interpolate(p, extract([](const PVTDataPoint& d) { return d.Bg; }));
  r.Rs = interpolate(p, extract([](const PVTDataPoint& d) { return d.Rs; }));
  r.muo = interpolate(p, extract([](const PVTDataPoint& d) { return d.muo; }));
  r.mug = interpolate(p, extract([](const PVTDataPoint& d) { return d.mug; }));
  return r;
}

Real PVTTable::Bo(Real p) const { return interpolate(p, Bo_vals_); }
Real PVTTable::Bg(Real p) const { return interpolate(p, Bg_vals_); }
Real PVTTable::Rs(Real p) const { return interpolate(p, Rs_vals_); }
Real PVTTable::muo(Real p) const { return interpolate(p, muo_vals_); }
Real PVTTable::mug(Real p) const { return interpolate(p, mug_vals_); }

// ── RelPerm ──────────────────────────────────────────────────────────────

RelPerm::RelPerm(Real S_or, Real S_gc, Real k_ro_max, Real k_rg_max,
                 Real n_o, Real n_g)
  : S_or_(S_or), S_gc_(S_gc), k_ro_max_(k_ro_max), k_rg_max_(k_rg_max),
    n_o_(n_o), n_g_(n_g) {}

RelPerm::RelPerm(Real S_or, Real S_gc, Real k_ro_max, Real k_rg_max,
                 Real n_o, Real n_g,
                 Real S_wc, Real S_orw, Real k_rw_max, Real n_w)
  : S_or_(S_or), S_gc_(S_gc), k_ro_max_(k_ro_max), k_rg_max_(k_rg_max),
    n_o_(n_o), n_g_(n_g),
    S_wc_(S_wc), S_orw_(S_orw), k_rw_max_(k_rw_max), n_w_(n_w) {}

Real RelPerm::kro3(Real Sg, Real Sw) const {
  // Stone-I style: oil normalized to its mobile window
  // So in [S_or, 1-S_wc-S_or] with Sg occupying the rest.
  Real So = 1.0 - Sg - Sw;
  if (Sg <= S_gc_ && Sw <= S_wc_) return k_ro_max_;
  if (So <= S_or_) return 0.0;
  if (So >= 1.0 - S_wc_ - S_or_) return k_ro_max_;
  Real denom = (1.0 - S_wc_ - S_gc_ - S_or_);
  if (denom <= 0.0) return k_ro_max_;
  Real Sn = (So - S_or_) / denom;
  if (Sn < 0.0) Sn = 0.0;
  if (Sn > 1.0) Sn = 1.0;
  return k_ro_max_ * std::pow(Sn, n_o_);
}

Real RelPerm::krw(Real Sw) const {
  if (Sw <= S_wc_) return 0.0;
  if (Sw >= 1.0 - S_orw_) return k_rw_max_;
  Real denom = 1.0 - S_wc_ - S_orw_;
  if (denom <= 0.0) return k_rw_max_;
  Real Sn = (Sw - S_wc_) / denom;
  return k_rw_max_ * std::pow(Sn, n_w_);
}

Real RelPerm::kro(Real Sg) const {
  if (Sg <= S_gc_) return k_ro_max_;
  if (Sg >= 1.0 - S_or_) return 0.0;
  Real S_n = (Sg - S_gc_) / (1.0 - S_gc_ - S_or_);
  return k_ro_max_ * std::pow(1.0 - S_n, n_o_);
}

Real RelPerm::krg(Real Sg) const {
  if (Sg <= S_gc_) return 0.0;
  if (Sg >= 1.0 - S_or_) return k_rg_max_;
  Real S_n = (Sg - S_gc_) / (1.0 - S_gc_ - S_or_);
  return k_rg_max_ * std::pow(S_n, n_g_);
}

Real RelPerm::dkro_dSg(Real Sg) const {
  if (Sg <= S_gc_ || Sg >= 1.0 - S_or_) return 0.0;
  Real S_or_gc = 1.0 - S_gc_ - S_or_;
  Real S_n = (Sg - S_gc_) / S_or_gc;
  return -k_ro_max_ * n_o_ * std::pow(1.0 - S_n, n_o_ - 1.0) / S_or_gc;
}

Real RelPerm::dkrg_dSg(Real Sg) const {
  if (Sg <= S_gc_ || Sg >= 1.0 - S_or_) return 0.0;
  Real S_or_gc = 1.0 - S_gc_ - S_or_;
  Real S_n = (Sg - S_gc_) / S_or_gc;
  return k_rg_max_ * n_g_ * std::pow(S_n, n_g_ - 1.0) / S_or_gc;
}

} // namespace haql
