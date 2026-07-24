#ifndef HAQL_PINN_PINN2P_H
#define HAQL_PINN_PINN2P_H

#include "haql/nn/layer.h"
#include "haql/nn/loss.h"
#include "haql/optim/adam.h"
#include "haql/pinn/collocation.h"
#include "haql/pinn/twophase.h"
#include <functional>
#include <memory>
#include <vector>

namespace haql {

/// Two-output MLP for two-phase flow.
/// Architecture:
///   (x, y, t) → [shared layers] → [pressure branch] → p
///                                → [saturation branch] → S_g
class TwoPhaseMLP {
public:
  TwoPhaseMLP(const std::vector<Index>& shared_sizes,
              const std::vector<Index>& p_branch_sizes,
              const std::vector<Index>& s_branch_sizes);

  std::pair<Real, Real> forward_raw(Real x, Real y, Real t);
  void backward_raw(Real dL_dp, Real dL_dSg);
  std::vector<ValuePtr> parameters();
  void zero_grad();

private:
  std::vector<std::unique_ptr<Dense>> shared_layers_;
  std::vector<std::unique_ptr<Dense>> p_branch_;
  std::vector<std::unique_ptr<Dense>> s_branch_;
  std::vector<Index> shared_sizes_;
  std::vector<Index> p_sizes_;
  std::vector<Index> s_sizes_;
};

/// Two-phase PINN solver with self-consistent physics.
///
/// Supports two modes:
///   1. Physics-only: Peaceman well-equation loss + adaptive collocation.
///   2. IDW hard constraints: pressure/Sg pinned exactly at wells via
///      distance-weighted interpolation (NN learns deviation from IDW).
class TwoPhasePINNSolver {
public:
  TwoPhasePINNSolver(const std::vector<Index>& shared_sizes,
                     const std::vector<Index>& p_branch_sizes,
                     const std::vector<Index>& s_branch_sizes,
                     const TwoPhaseReservoir& reservoir,
                     Real lr = 0.001);

  void train(Index n_interior, Index n_boundary, Index n_initial,
             Index n_epochs,
             Real lambda_o = 1.0, Real lambda_g = 1.0,
             Real lambda_bc = 1.0, Real lambda_icp = 1.0,
             Real lambda_ics = 1.0,
             Real lambda_well = 0.0,
             Index verbose = 100);

  std::pair<Real, Real> predict(Real x, Real y, Real t);

  void set_well_pde_collocation(Index n) noexcept { n_well_pde_ = n; }
  void set_t_max(Real t) noexcept { t_max_ = t; }

  /// Enable adaptive collocation with well refinement.
  void set_adaptive_collocation(Real ratio, Real sigma) noexcept {
    cluster_ratio_ = ratio;
    cluster_sigma_ = sigma;
  }

  /// Enable sigma curriculum: start_sigma anneals to end_sigma over n_epochs.
  void set_sigma_curriculum(Real start, Real end) noexcept {
    sigma_start_ = start;
    sigma_end_ = end;
  }

  /// Set well-region loss weighting. Loss at (x,y) is multiplied by
  /// 1 + weight * exp(-r²/(2*sigma²)) where r is distance to nearest well.
  void set_well_weight(Real weight, Real sigma) noexcept {
    well_weight_mag_ = weight;
    well_weight_sigma_ = sigma;
  }

  /// Enable IDW hard-output constraints at well locations.
  /// p and Sg are pinned exactly to targets via Shepard weighting + distance product.
  void set_idw_enabled(bool en) noexcept { use_idw_constraint_ = en; }

  /// Enable global mass conservation constraint.
  /// Adds a loss term: (V_initial - V_current + cumulative_production)²
  /// enforcing integral mass balance over the entire domain.
  void set_mass_conservation(Real lambda) noexcept {
    lambda_mass_conservation_ = lambda;
  }

  /// Set well target values for IDW constraints.
  /// @param p_inj_psi  Injector well-block pressure (psi)
  /// @param p_prod_psi Producer well-block pressure (psi)
  /// @param sg_inj     Injector gas saturation
  /// @param sg_prod    Producer gas saturation
  void set_well_targets(Real p_inj_psi, Real p_prod_psi,
                        Real sg_inj, Real sg_prod) noexcept {
    p_inj_target_ = p_inj_psi;
    p_prod_target_ = p_prod_psi;
    sg_inj_target_ = sg_inj;
    sg_prod_target_ = sg_prod;
  }

  using EpochCallback = std::function<void(int, Real, Real, Real, Real, Real, Real)>;
  void set_epoch_callback(EpochCallback cb) noexcept { epoch_cb_ = std::move(cb); }

private:
  std::unique_ptr<TwoPhaseMLP> model_;
  TwoPhaseReservoir reservoir_;
  CollocationSampler sampler_;
  std::unique_ptr<Adam> optimizer_;
  Index n_well_pde_{0};
  Real t_max_{0.0};

  Real cluster_ratio_{0.0};
  Real cluster_sigma_{0.02};

  Real sigma_start_{0.0};
  Real sigma_end_{0.0};

  Real well_weight_mag_{0.0};
  Real well_weight_sigma_{0.05};

  bool use_idw_constraint_{false};
  Real lambda_mass_conservation_{0.0};

  /// Well target values (dimensional psi for pressure, fraction for Sg).
  Real p_inj_target_{4800.0};
  Real p_prod_target_{3840.0};
  Real sg_inj_target_{0.0};
  Real sg_prod_target_{0.086};

  EpochCallback epoch_cb_;

  /// Compute well-region weight at (x,y).
  Real well_weight(Real x, Real y,
                   const std::vector<std::pair<Real,Real>>& wells) const;

  /// --- IDW hard-output constraints ---
  /// p = p_inj*w_inj + p_prod*w_prod + d_inj*d_prod*tanh(p_raw)
  /// Returns (constrained_p_nd, d(constrained)/d(p_raw)).
  std::pair<Real, Real> constrain_p(Real x, Real y, Real p_raw) const;

  /// Sg = sg_inj*w_inj + sg_prod*w_prod + d_inj*d_prod*tanh(sg_raw)
  std::pair<Real, Real> constrain_s(Real x, Real y, Real sg_raw) const;

  /// Compute Peaceman well-equation residuals at all wells.
  /// Returns (r_oil_producer, r_gas_producer, r_oil_injector, r_gas_injector).
  /// Residuals are dimensionless (rate balance checked against Peaceman).
  void compute_peaceman_residuals(
      Real p_prod, Real Sg_prod,
      Real p_inj, Real Sg_inj,
      Real& r_oil_prod, Real& r_gas_prod,
      Real& r_oil_inj, Real& r_gas_inj) const;
};

} // namespace haql

#endif
