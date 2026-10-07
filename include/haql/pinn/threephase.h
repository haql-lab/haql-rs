#ifndef HAQL_PINN_THREEPHASE_H
#define HAQL_PINN_THREEPHASE_H

#include "haql/core/types.h"
#include "haql/pinn/pvt.h"
#include <cmath>
#include <functional>
#include <vector>

namespace haql {

constexpr Real HAQL_PI_3P = 3.14159265358979323846;

// Peaceman for 3-phase (adds water)
struct PeacemanWI3P {
  Real WI_base{0.0};
  void compute(Real k, Real h, Real dx, Real rw = 0.25, Real skin = 0.0) {
    Real re = 0.2 * dx;
    WI_base = 2.0 * HAQL_PI_3P * k * h / (std::log(re / rw) + skin) * 0.001127;
  }
  Real oil_WI(Real kro, Real muo, Real Bo) const { return WI_base * kro / (muo * Bo); }
  Real gas_WI(Real krg, Real mug, Real Bg) const { return WI_base * krg / (mug * Bg); }
  Real water_WI(Real krw, Real muw, Real Bw) const { return WI_base * krw / (muw * Bw); }
};

enum class WellControl3P { RATE, BHP };

// Water-oil-gas relperm (Corey) simplified for MVP
struct ThreePhaseRelPerm {
  // oil-gas
  Real S_or{0.20}, S_gc{0.05}, k_ro_max{0.8}, k_rg_max{0.9}, n_o{3.0}, n_g{3.0};
  // water-oil
  Real S_wc{0.20}, S_orw{0.20}, k_rw_max{0.6}, n_w{3.0};

  ThreePhaseRelPerm() = default;
  ThreePhaseRelPerm(Real sor, Real sgc, Real krom, Real krgm, Real no, Real ng,
                    Real swc, Real sorw, Real krwm, Real nw)
    : S_or(sor), S_gc(sgc), k_ro_max(krom), k_rg_max(krgm), n_o(no), n_g(ng),
      S_wc(swc), S_orw(sorw), k_rw_max(krwm), n_w(nw) {}

  Real kro(Real Sg, Real Sw) const {
    // Stone-I simplified: So = 1 - Sg - Sw
    Real So = 1.0 - Sg - Sw;
    if (So <= S_or) return 0.0;
    if (Sg <= S_gc && Sw <= S_wc) return k_ro_max;
    // normalize So
    Real denom = 1.0 - S_wc - S_or - S_gc;
    if (denom <= 0) return 0.0;
    Real So_n = (So - S_or) / denom;
    if (So_n < 0) So_n = 0;
    if (So_n > 1) So_n = 1;
    return k_ro_max * std::pow(So_n, n_o);
  }
  Real krg(Real Sg) const {
    if (Sg <= S_gc) return 0.0;
    if (Sg >= 1.0 - S_or) return k_rg_max;
    Real denom = 1.0 - S_gc - S_or;
    Real Sn = (Sg - S_gc) / denom;
    return k_rg_max * std::pow(Sn, n_g);
  }
  Real krw(Real Sw) const {
    if (Sw <= S_wc) return 0.0;
    if (Sw >= 1.0 - S_orw) return k_rw_max;
    Real denom = 1.0 - S_wc - S_orw;
    Real Sn = (Sw - S_wc) / denom;
    return k_rw_max * std::pow(Sn, n_w);
  }
};

inline std::vector<PVTDataPoint> spe1_pvt_data_3p() {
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
// Brooks-Corey capillary: pc = Pe * Se^{-1/lambda}
struct CapillaryModel {
  Real Pe_w{2.0};      // psi entry pressure water-oil
  Real lambda_w{2.0};  // pore size index
  Real Pe_g{1.0};      // gas-oil
  Real lambda_g{2.0};
  Real S_wc{0.20}, S_or{0.20}, S_gc{0.05};
  Real pcow(Real Sw) const {
    if (Sw <= S_wc) return Pe_w * 10.0; // high
    if (Sw >= 1.0 - S_or) return 0.0;
    Real Se = (Sw - S_wc)/(1.0 - S_wc - S_or);
    if (Se < 1e-6) Se = 1e-6;
    return Pe_w * std::pow(Se, -1.0/lambda_w);
  }
  Real pcgo(Real Sg) const {
    if (Sg <= S_gc) return 0.0;
    if (Sg >= 1.0 - S_or) return Pe_g * 10.0;
    Real Se = (Sg - S_gc)/(1.0 - S_gc - S_or);
    if (Se < 1e-6) Se = 1e-6;
    return Pe_g * std::pow(Se, -1.0/lambda_g);
  }
  Real dpcow_dSw(Real Sw) const {
    Real eps=1e-5; return (pcow(Sw+eps)-pcow(Sw-eps))/(2*eps);
  }
  Real dpcgo_dSg(Real Sg) const {
    Real eps=1e-5; return (pcgo(Sg+eps)-pcgo(Sg-eps))/(2*eps);
  }
};

inline ThreePhaseRelPerm spe1_relperm_3p() { return ThreePhaseRelPerm(); }
inline CapillaryModel default_capillary() { return CapillaryModel(); }

// Three-phase (oil-water-gas) reservoir, 2-D areal, thickness-integrated
// Saturations: So + Sg + Sw = 1
// PDEs (pc=0, single p):
//  Oil:   d(phi So/Bo)/dt = div(To grad p) + q_o
//  Water: d(phi Sw/Bw)/dt = div(Tw grad p) + q_w
//  Gas:   d(phi (Sg/Bg + Rs So/Bo))/dt = div(Tg grad p) + q_g
struct Aquifer {
  Real p_aq{5000.0}; // psi aquifer pressure
  Real J{10.0};      // STB/d/psi productivity (Fetkovich)
  Real x{0.5}, y{0.0}; // location (bottom edge centre)
  Real sigma_aq{0.05}; // width
  bool enabled{false};
};

class ThreePhaseReservoir {
public:
  ThreePhaseReservoir(const PVTTable& pvt, const ThreePhaseRelPerm& relperm,
                      Real phi, Real k, Real p_i,
                      Real dx_block = 1000.0,
                      Real sigma = 0.05);

  void set_perm_function(std::function<Real(Real,Real)> perm);
  Real nd_permeability(Real x, Real y) const;

  // PDE residuals (1/day)
  Real compute_oil_residual(Real x, Real y, Real t,
    const std::function<std::tuple<Real,Real,Real>(Real,Real,Real)>& nn) const;
  Real compute_water_residual(Real x, Real y, Real t,
    const std::function<std::tuple<Real,Real,Real>(Real,Real,Real)>& nn) const;
  Real compute_gas_residual(Real x, Real y, Real t,
    const std::function<std::tuple<Real,Real,Real>(Real,Real,Real)>& nn) const;

  Real compute_bc_residual(Real x, Real y, Real t,
    const std::function<Real(Real,Real,Real)>& nn_p) const;
  Real compute_ic_pressure(Real x, Real y) const;
  Real compute_ic_Sg(Real x, Real y) const;
  Real compute_ic_Sw(Real x, Real y) const;

  // well source per phase at (x,y) using stored well state
  Real well_source(Real x, Real y, int phase) const; // 0 oil,1 water,2 gas
  Real well_source(Real x, Real y, int phase,
                   Real p_prod, Real Sg_prod, Real Sw_prod,
                   Real p_inj, Real Sg_inj, Real Sw_inj) const;

  void set_injector_water(Real rate, Real x, Real y); // water injector STB/day
  void set_injector_gas(Real rate, Real x, Real y);    // gas injector Mscf/day
  void set_producer_bhp(Real pwf, Real x, Real y);
  void set_producer_rate(Real rate, Real x, Real y);

  Real phi() const noexcept { return phi_; }
  Real k() const noexcept { return k_; }
  Real p_i() const noexcept { return p_i_; }
  Real L() const noexcept { return L_; }
  Real h() const noexcept { return h_total_; }
  Real sigma() const noexcept { return sigma_; }

  Real Bo(Real p) const { return pvt_.Bo(p * p_i_); }
  Real Bg(Real p) const { return pvt_.Bg(p * p_i_); }
  Real Rs(Real p) const { return pvt_.Rs(p * p_i_); }
  Real muo(Real p) const { return pvt_.muo(p * p_i_); }
  Real mug(Real p) const { return pvt_.mug(p * p_i_); }
  Real Bw(Real /*p*/) const { return Bw_ref_; }   // incompressible
  Real muw(Real /*p*/) const { return muw_ref_; }
  Real kro(Real Sg, Real Sw) const { return relperm_.kro(Sg, Sw); }
  Real krg(Real Sg) const { return relperm_.krg(Sg); }
  Real krw(Real Sw) const { return relperm_.krw(Sw); }
  Real pcow(Real Sw) const { return cap_.pcow(Sw); }
  Real pcgo(Real Sg) const { return cap_.pcgo(Sg); }
  const CapillaryModel& capillary() const noexcept { return cap_; }
  void set_capillary(const CapillaryModel& c){ cap_=c; }

  Real Bo_ref() const noexcept { return Bo_ref_; }
  Real Bg_ref() const noexcept { return Bg_ref_; }
  Real Bw_ref() const noexcept { return Bw_ref_; }
  Real muo_ref() const noexcept { return muo_ref_; }
  Real mug_ref() const noexcept { return mug_ref_; }
  Real muw_ref() const noexcept { return muw_ref_; }
  Real flux_scale() const noexcept { return flux_scale_; }
  const PeacemanWI3P& peaceman() const noexcept { return peaceman_; }
  void update_well_state(Real p_prod, Real Sg_prod, Real Sw_prod,
                         Real p_inj, Real Sg_inj, Real Sw_inj){
    well_p_prod_=p_prod; well_Sg_prod_=Sg_prod; well_Sw_prod_=Sw_prod;
    well_p_inj_=p_inj; well_Sg_inj_=Sg_inj; well_Sw_inj_=Sw_inj;
  }

  struct WellSpec3P {
    WellControl3P control{WellControl3P::RATE};
    Real rate{0.0};
    Real p_wf{14.7};
    Real x{0.05}, y{0.05};
    int phase{0}; // 0 oil,1 water,2 gas injector type
  };
  const WellSpec3P& producer_well() const noexcept { return producer_; }
  const WellSpec3P& injector_well() const noexcept { return injector_; }
  Real inv_volume() const noexcept { return 1.0/(h_total_*L_*L_); }
  void set_sigma(Real s) noexcept { sigma_=s; }
  void set_aquifer(Real p_aq, Real J, Real x=0.5, Real y=0.0, Real sigma_aq=0.1) { aquifer_={p_aq,J,x,y,sigma_aq,true}; }
  void disable_aquifer() noexcept { aquifer_.enabled=false; }
  const Aquifer& aquifer() const noexcept { return aquifer_; }
  Real aquifer_influx(Real x, Real y, Real p_nd) const; // STB/d RB

  // water cut = qw / (qo+qw) at producer
  Real water_cut(Real Sw_prod, Real Sg_prod, Real p_prod) const;

private:
  PVTTable pvt_;
  ThreePhaseRelPerm relperm_;
  CapillaryModel cap_;
  Real phi_, k_, p_i_;
  static constexpr Real BETA_C = 0.001127;
  Real L_{10000.0}, h_total_{100.0};
  /// Nondimensional flux scale = βc·k·p_i / L²  [1/day]. See twophase.h for
  /// why the pressure scale is mandatory.
  Real flux_scale_{0.0};
  Real Bo_ref_, Bg_ref_, Bw_ref_{1.0}, Rs_ref_, muo_ref_, mug_ref_, muw_ref_{0.5};
  PeacemanWI3P peaceman_;
  WellSpec3P injector_{WellControl3P::RATE, 0.0, 14.7, 0.05,0.05,1};
  WellSpec3P producer_{WellControl3P::BHP, 0.0, 1000.0, 0.95,0.95,0};
  Real sigma_{0.05};
  std::function<Real(Real,Real)> perm_func_{[](Real,Real){return 1.0;}};
  Aquifer aquifer_;
  static constexpr Real eps_{1e-4};
  mutable Real well_p_prod_{0.0}, well_Sg_prod_{0.0}, well_Sw_prod_{0.2};
  mutable Real well_p_inj_{0.0}, well_Sg_inj_{0.0}, well_Sw_inj_{0.2};
  Real gaussian_factor(Real x, Real y, Real wx, Real wy) const;
};

} // namespace haql
#endif
