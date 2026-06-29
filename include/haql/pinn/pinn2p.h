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
/// Both branches share the same trunk; each has its own dedicated layers.
class TwoPhaseMLP {
public:
  /// @param shared_sizes     Shared encoder e.g. {3, 64, 64}
  /// @param p_branch_sizes   Pressure branch e.g. {64, 64, 1}
  /// @param s_branch_sizes   Saturation branch e.g. {64, 64, 1}
  TwoPhaseMLP(const std::vector<Index>& shared_sizes,
              const std::vector<Index>& p_branch_sizes,
              const std::vector<Index>& s_branch_sizes);

  /// Forward: returns (pressure_nd, gas_saturation).
  std::pair<Real, Real> forward_raw(Real x, Real y, Real t);

  /// Backward: accumulate gradients from dL/dp and dL/dSg.
  void backward_raw(Real dL_dp, Real dL_dSg);

  /// All parameters.
  std::vector<ValuePtr> parameters();

  /// Zero all gradients.
  void zero_grad();

private:
  std::vector<std::unique_ptr<Dense>> shared_layers_;
  std::vector<std::unique_ptr<Dense>> p_branch_;
  std::vector<std::unique_ptr<Dense>> s_branch_;
  std::vector<Index> shared_sizes_;
  std::vector<Index> p_sizes_;
  std::vector<Index> s_sizes_;
};

/// Two-phase PINN solver.
class TwoPhasePINNSolver {
public:
  TwoPhasePINNSolver(const std::vector<Index>& shared_sizes,
                     const std::vector<Index>& p_branch_sizes,
                     const std::vector<Index>& s_branch_sizes,
                     const TwoPhaseReservoir& reservoir,
                     Real lr = 0.001);

  /// Train the two-phase PINN.
  /// @param n_interior  Interior collocation points per epoch.
  /// @param n_boundary  Boundary collocation points per epoch.
  /// @param n_initial   Initial condition points per epoch.
  /// @param n_epochs    Number of training epochs.
  /// @param lambda_o    Weight for oil PDE residual.
  /// @param lambda_g    Weight for gas PDE residual.
  /// @param lambda_bc   Weight for boundary condition.
  /// @param lambda_icp  Weight for pressure IC.
  /// @param lambda_ics  Weight for saturation IC.
  /// @param verbose     Print every N epochs (0 = quiet).
  void train(Index n_interior, Index n_boundary, Index n_initial,
             Index n_epochs,
             Real lambda_o = 1.0, Real lambda_g = 1.0,
             Real lambda_bc = 1.0, Real lambda_icp = 1.0,
              Real lambda_ics = 1.0,
             Index verbose = 100);

  /// Predict pressure and saturation at a point.
  std::pair<Real, Real> predict(Real x, Real y, Real t);

  /// Hard-constrained pressure: p = φ_inj·p_inj + φ_prod·p_prod + d(x,y)·tanh(p_raw)
  /// where φ_inj = d_p/(d_i+d_p), φ_prod = d_i/(d_i+d_p), d = d_i·d_p.
  /// Returns (constrained_p_nd, d(constrained)/d(p_raw)).
  std::pair<Real, Real> apply_pressure_constraint(Real x, Real y, Real p_raw) const;

  /// Hard-constrained saturation: Sg = φ_inj·Sg_inj + φ_prod·Sg_prod + d(x,y)·tanh(Sg_raw)
  std::pair<Real, Real> apply_saturation_constraint(Real x, Real y, Real s_raw) const;

  /// Set known well saturations (from FDM reference).
  void set_sg_targets(Real sg_inj, Real sg_prod) noexcept {
    sg_inj_target_ = sg_inj;
    sg_prod_target_ = sg_prod;
  }

  /// Access the MLP.
  TwoPhaseMLP& model() noexcept { return *model_; }

  /// Set the number of well-specific PDE collocation points (per well).
  /// These force the NN to learn the localized well source term.
  void set_well_pde_collocation(Index n) noexcept { n_well_pde_ = n; }

  /// Set max training time (days). Default 1000. Should match evaluation window.
  void set_t_max(Real t) noexcept { t_max_ = t; }

  /// Set known well pressures (from FDM reference) as soft constraints.
  /// p_prod = producer pressure (psi), p_inj = injector pressure (psi).
  void set_well_pressures(Real p_prod_psi, Real p_inj_psi) noexcept {
    well_p_prod_target_ = p_prod_psi;
    well_p_inj_target_ = p_inj_psi;
    has_well_targets_ = true;
  }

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

  /// Set a callback invoked after each epoch with (epoch, oil, gas, bc, ic, bounds, total).
  using EpochCallback = std::function<void(int, Real, Real, Real, Real, Real, Real)>;
  void set_epoch_callback(EpochCallback cb) noexcept { epoch_cb_ = std::move(cb); }

private:
  std::unique_ptr<TwoPhaseMLP> model_;
  TwoPhaseReservoir reservoir_;
  CollocationSampler sampler_;
  std::unique_ptr<Adam> optimizer_;
  Index n_well_pde_{0};  // well-specific PDE collocation points per well
  Real t_max_{0.0};      // max training time (days), 0 = default 1000

  // Adaptive collocation params
  Real cluster_ratio_{0.0};
  Real cluster_sigma_{0.02};

  // Sigma curriculum
  Real sigma_start_{0.0};
  Real sigma_end_{0.0};

  // Well pressure targets
  Real well_p_prod_target_{0.0};
  Real well_p_inj_target_{0.0};
  bool has_well_targets_{false};

  // Well saturation targets
  Real sg_inj_target_{0.0};
  Real sg_prod_target_{0.086};

  // Epoch callback
  EpochCallback epoch_cb_;

  /// Internal forward wrapper for the residual computations.
  std::pair<Real, Real> nn_eval(Real x, Real y, Real t) {
    return model_->forward_raw(x, y, t);
  }
};

} // namespace haql

#endif
