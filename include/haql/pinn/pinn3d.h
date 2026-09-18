#ifndef HAQL_PINN_PINN3D_H
#define HAQL_PINN_PINN3D_H

#include "haql/nn/layer.h"
#include "haql/nn/loss.h"
#include "haql/optim/adam.h"
#include "haql/pinn/collocation.h"
#include "haql/pinn/reservoir3d.h"
#include <functional>
#include <memory>
#include <vector>

namespace haql {

/// Two-output MLP for 3D two-phase flow.
/// Architecture: (x, y, z, t) → [shared] → [p-branch] → p
///                                        → [s-branch] → Sg
class TwoPhaseMLP3D {
public:
  TwoPhaseMLP3D(const std::vector<Index>& shared_sizes,
                const std::vector<Index>& p_branch_sizes,
                const std::vector<Index>& s_branch_sizes);

  std::pair<Real, Real> forward_raw(Real x, Real y, Real z, Real t);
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

/// 3D two-phase PINN solver for SPE-1 full cross-section.
///
/// Solves oil + gas black-oil PDEs in 3D (x, y, z) + time.
/// Features: IDW hard constraints, adaptive collocation with well refinement,
/// RAR residual-based point addition, cosine LR decay, gradient clipping,
/// adaptive loss weighting, global mass conservation.
class TwoPhasePINNSolver3D {
public:
  TwoPhasePINNSolver3D(const std::vector<Index>& shared_sizes,
                       const std::vector<Index>& p_branch_sizes,
                       const std::vector<Index>& s_branch_sizes,
                       const TwoPhaseReservoir3D& reservoir,
                       Real lr = 0.001);

  void train(Index n_interior, Index n_boundary, Index n_initial,
             Index n_epochs,
             Real lambda_o = 1.0, Real lambda_g = 1.0,
             Real lambda_bc = 1.0, Real lambda_icp = 1.0,
             Real lambda_ics = 1.0,
             Real lambda_well = 0.0,
             Index verbose = 100,
             Index rar_interval = 0,
             Real grad_clip = 0.0);

  std::pair<Real, Real> predict(Real x, Real y, Real z, Real t);

  void set_well_pde_collocation(Index n) noexcept { n_well_pde_ = n; }
  void set_t_max(Real t) noexcept { t_max_ = t; }
  void set_adaptive_collocation(Real ratio, Real sigma_xy, Real sigma_z) noexcept {
    cluster_ratio_ = ratio;
    cluster_sigma_xy_ = sigma_xy;
    cluster_sigma_z_ = sigma_z;
  }
  void set_sigma_curriculum(Real start_xy, Real end_xy,
                            Real start_z, Real end_z) noexcept {
    sigma_start_xy_ = start_xy; sigma_end_xy_ = end_xy;
    sigma_start_z_ = start_z;   sigma_end_z_ = end_z;
  }
  void set_well_weight(Real weight, Real sigma) noexcept {
    well_weight_mag_ = weight;
    well_weight_sigma_ = sigma;
  }

  void set_idw_enabled(bool en) noexcept { use_idw_constraint_ = en; }
  void set_physics_well_prior(bool en) noexcept {
    use_physics_well_prior_ = en;
  }
  void set_mass_conservation(Real lambda) noexcept {
    lambda_mass_conservation_ = lambda;
  }

  void set_well_targets(Real p_inj_psi, Real p_prod_psi,
                        Real sg_inj, Real sg_prod) noexcept {
    p_inj_target_ = p_inj_psi;
    p_prod_target_ = p_prod_psi;
    sg_inj_target_ = sg_inj;
    sg_prod_target_ = sg_prod;
  }

  using EpochCallback = std::function<void(int, Real, Real, Real, Real, Real, Real)>;
  void set_epoch_callback(EpochCallback cb) noexcept { epoch_cb_ = std::move(cb); }

  void set_lr_decay(Real decay_rate, Index decay_steps) noexcept {
    lr_decay_rate_ = decay_rate;
    lr_decay_steps_ = decay_steps;
  }

  void set_cosine_decay(Real lr_min_ratio = 0.01) noexcept {
    cosine_decay_ = true;
    cosine_lr_min_ratio_ = lr_min_ratio;
  }

  struct Pt4 { Real x, y, z, t; };
  void set_rar_points(const std::vector<Pt4>& pts) noexcept {
    rar_points_ = pts;
  }
  const std::vector<Pt4>& rar_points() const noexcept { return rar_points_; }
  void clear_rar_points() noexcept { rar_points_.clear(); }

  /// Max RAR points to prevent unbounded growth.
  void set_max_rar_points(Index n) noexcept { max_rar_points_ = n; }

  /// Access reservoir for diagnostics.
  const TwoPhaseReservoir3D& reservoir() const noexcept { return reservoir_; }

  /// Access the MLP.
  TwoPhaseMLP3D& model() noexcept { return *model_; }
  const TwoPhaseMLP3D& model() const noexcept { return *model_; }

private:
  std::unique_ptr<TwoPhaseMLP3D> model_;
  TwoPhaseReservoir3D reservoir_;
  CollocationSampler sampler_;
  std::unique_ptr<Adam> optimizer_;
  Index n_well_pde_{0};
  Real t_max_{100.0};

  Real cluster_ratio_{0.0};
  Real cluster_sigma_xy_{0.02};
  Real cluster_sigma_z_{0.02};

  Real sigma_start_xy_{0.0}, sigma_end_xy_{0.0};
  Real sigma_start_z_{0.0}, sigma_end_z_{0.0};

  Real well_weight_mag_{0.0};
  Real well_weight_sigma_{0.05};

  bool use_idw_constraint_{false};
  bool use_physics_well_prior_{false};
  Real lambda_mass_conservation_{0.0};

  Real p_inj_target_{4801.0};
  Real p_prod_target_{3840.0};
  Real sg_inj_target_{0.0};
  Real sg_prod_target_{0.086};

  EpochCallback epoch_cb_;

  Real lr_decay_rate_{1.0};
  Index lr_decay_steps_{0};
  bool cosine_decay_{false};
  Real cosine_lr_min_ratio_{0.01};
  Real base_lr_{0.001};

  std::vector<Pt4> rar_points_;
  Index max_rar_points_{500};

  /// Well-region weight at (x,y,z).
  Real well_weight_3d(Real x, Real y, Real z,
                      const std::vector<std::tuple<Real,Real,Real>>& wells) const;

  /// IDW hard-output constraints (3D inverse-distance weighting).
  std::pair<Real, Real> constrain_p_3d(Real x, Real y, Real z, Real p_raw) const;
  std::pair<Real, Real> constrain_s_3d(Real x, Real y, Real z, Real sg_raw) const;
};

} // namespace haql

#endif