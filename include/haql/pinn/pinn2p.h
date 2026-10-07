#ifndef HAQL_PINN_PINN2P_H
#define HAQL_PINN_PINN2P_H

#include "haql/nn/layer.h"
#include "haql/nn/loss.h"
#include "haql/optim/adam.h"
#include "haql/io/history_data.h"
#include "haql/pinn/collocation.h"
#include "haql/pinn/twophase.h"
#include <functional>
#include <memory>
#include <vector>

namespace haql {

/// Three-output MLP for two/three-phase flow.
/// Architecture:
///   (x, y, t) → [shared layers] → [pressure branch] → p
///                                → [saturation branch] → S_g
///                                → [water branch] → S_w   (water mode only)
class TwoPhaseMLP {
public:
  TwoPhaseMLP(const std::vector<Index>& shared_sizes,
              const std::vector<Index>& p_branch_sizes,
              const std::vector<Index>& s_branch_sizes,
              const std::vector<Index>& w_branch_sizes = {});

  std::pair<Real, Real> forward_raw(Real x, Real y, Real t);
  void backward_raw(Real dL_dp, Real dL_dSg);

  /// Three-output forward (p, Sg, Sw). Water head is only trained when the
  /// water equations are active; otherwise it stays inert (zero grads).
  std::tuple<Real, Real, Real> forward_raw3(Real x, Real y, Real t);
  void backward_raw3(Real dL_dp, Real dL_dSg, Real dL_dSw);

  std::vector<ValuePtr> parameters();
  void zero_grad();
  void sync_weights();
  void flush_grads();

  /// Deep copy with identical sizes (weights synced separately via
  /// sync_raw_from). Used for thread-worker evaluation models.
  std::unique_ptr<TwoPhaseMLP> clone() const;

  /// Copy raw weight mirrors from `master` (call after each optimizer step).
  void sync_raw_from(const TwoPhaseMLP& master);

  /// Add `worker`'s raw gradient accumulators into ours (thread reduction).
  void accumulate_grads_from(const TwoPhaseMLP& worker);

private:
  std::vector<std::unique_ptr<Dense>> shared_layers_;
  std::vector<std::unique_ptr<Dense>> p_branch_;
  std::vector<std::unique_ptr<Dense>> s_branch_;
  std::vector<std::unique_ptr<Dense>> w_branch_;
  std::vector<Index> shared_sizes_;
  std::vector<Index> p_sizes_;
  std::vector<Index> s_sizes_;
  std::vector<Index> w_sizes_;
  Real last_s_raw_ = 0.0; // for hard sigmoid [0,1] backward
  Real last_w_raw_ = 0.0; // for hard sigmoid [0,1] backward
};

/// Two-phase PINN solver with self-consistent physics.
///
/// Supports three modes:
///   1. Physics-only: Peaceman well-equation loss + adaptive collocation.
///   2. IDW hard constraints: pressure/Sg pinned exactly at wells via
///      distance-weighted interpolation (NN learns deviation from IDW).
///      When the physics well prior is enabled (mode 2 + physics prior), the
///      IDW anchor values are re-derived every epoch from the reservoir's own
///      well model (Darcy drawdown around the current far-field pressure)
///      instead of from fixed finite-difference targets — so the well state
///      is physically anchored and the benchmark never reveals the answer.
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
             Index verbose = 100,
             Index rar_interval = 0,
             Real grad_clip = 0.0,
             Real lambda_w = 0.0);

  std::pair<Real, Real> predict(Real x, Real y, Real t);
  std::tuple<Real, Real, Real> predict3(Real x, Real y, Real t);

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
  void set_hard_ic(bool en) noexcept { use_hard_ic_ = en; }

  /// Enable physics-derived well prior (only effective while IDW is on).
  /// Each epoch the IDW well anchors are recomputed from the reservoir's own
  /// well model (Peaceman drawdown around the mean far-field pressure from
  /// the NN's current wellblock state) instead of from fixed FDM targets.
  /// Self-consistent: the anchor equals the NN's wellblock value, then tracks
  /// the physically-converged well state as training proceeds.
  void set_physics_well_prior(bool en) noexcept { use_physics_well_prior_ = en; }

  /// Guarantee a minimum fraction of collocation points inside disks of
  /// radius `radius` around each well (adaptive-collocation mode only).
  /// Uniform random sampling alone under-resolves localized well sources.
  void set_well_cluster_collocation(Real frac, Real radius) noexcept {
    well_cluster_frac_ = frac;
    well_cluster_radius_ = radius;
  }

  /// Toggle per-epoch ledger lines (weights/gradnorms) to stderr.
  /// Default off — the dashboard is the primary training output.
  void set_emit_ledger(bool en) noexcept { emit_ledger_ = en; }

  /// Enable global mass conservation constraint.
  /// Adds a loss term: (V_initial - V_current + cumulative_production)²
  /// enforcing integral mass balance over the entire domain.
  void set_mass_conservation(Real lambda) noexcept {
    lambda_mass_conservation_ = lambda;
  }

  /// Penalise far-field gas saturation at t_anchor (mirrors the far-field
  /// pressure anchor). Physically, in a closed quadrant the injected gas
  /// banks at the producer drainage region (late/pathwise) and does not
  /// reach the far field at t_anchor — the reference solver corroborates
  /// Sg≈0 there. Without this the residual lets the NN smear the bank
  /// across the whole domain (observed Center Sg≈29% vs FDM≈0%).
  void set_sg_far_anchor(Real lambda) noexcept {
    lambda_sg_far_anchor_ = lambda;
  }

  /// Set history data for supervised data-fitting loss.
  void set_history_data(const std::vector<HistoryObservation>& data) noexcept {
    history_data_ = data;
  }
  void set_history_data(std::vector<HistoryObservation>&& data) noexcept {
    history_data_ = std::move(data);
  }
  void set_lambda_data(Real v) noexcept { lambda_data_ = v; }
  Real lambda_data() const noexcept { return lambda_data_; }
  const std::vector<HistoryObservation>& history_data() const noexcept { return history_data_; }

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
  void set_well_targets3(Real p_inj_psi, Real p_prod_psi,
                         Real sg_inj, Real sg_prod,
                         Real sw_inj, Real sw_prod) noexcept {
    set_well_targets(p_inj_psi, p_prod_psi, sg_inj, sg_prod);
    sw_inj_target_ = sw_inj;
    sw_prod_target_ = sw_prod;
  }

  // Extended callback includes well/mass/anchor/data breakdown for spike diagnosis.
  // Signature: (epoch, oil, gas, bc, ic, bounds, well, mass, anchor, data, total)
  using EpochCallback = std::function<void(int, Real, Real, Real, Real, Real, Real, Real, Real, Real, Real)>;
  void set_epoch_callback(EpochCallback cb) noexcept { epoch_cb_ = std::move(cb); }
  // Backward compat: 10-arg callback (without data)
  void set_epoch_callback(std::function<void(int, Real, Real, Real, Real, Real, Real, Real, Real, Real)> cb) noexcept {
    epoch_cb_ = [cb](int ep, Real o, Real g, Real bc, Real ic, Real bnd, Real well, Real mass, Real anchor, Real data, Real tot){
      (void)data;
      cb(ep,o,g,bc,ic,bnd,well,mass,anchor,tot);
    };
  }
  // Backward compat: 6-arg callback (oil,gas,bc,ic,bounds,total)
  void set_epoch_callback(std::function<void(int, Real, Real, Real, Real, Real, Real)> cb) noexcept {
    epoch_cb_ = [cb](int ep, Real o, Real g, Real bc, Real ic, Real bnd, Real well, Real mass, Real anchor, Real data, Real tot){
      (void)well; (void)mass; (void)anchor; (void)data;
      cb(ep,o,g,bc,ic,bnd,tot);
    };
  }
  // Weight callback: effective per-term weights (w_o,w_g,w_bc,w_ic,w_bounds,w_well,w_mass,w_anchor,w_data) per epoch
  using WeightCallback = std::function<void(int, Real, Real, Real, Real, Real, Real, Real, Real, Real)>;
  void set_weight_callback(WeightCallback cb) noexcept { weight_cb_ = std::move(cb); }
  // Backward compat: 8-arg callback
  void set_weight_callback(std::function<void(int, Real, Real, Real, Real, Real, Real, Real, Real)> cb) noexcept {
    weight_cb_ = [cb](int ep, Real w_o, Real w_g, Real w_bc, Real w_ic, Real w_bounds, Real w_well, Real w_mass, Real w_anchor, Real w_data){
      (void)w_data;
      cb(ep,w_o,w_g,w_bc,w_ic,w_bounds,w_well,w_mass,w_anchor);
    };
  }

  void set_lr_decay(Real decay_rate, Index decay_steps) noexcept {
    lr_decay_rate_ = decay_rate;
    lr_decay_steps_ = decay_steps;
  }

  void set_cosine_decay(Real lr_min_ratio = 0.01) noexcept {
    cosine_decay_ = true;
    cosine_lr_min_ratio_ = lr_min_ratio;
  }
  void set_lr(Real lr) noexcept {
    base_lr_ = lr;
    if (optimizer_) optimizer_->set_lr(lr);
  }
  Real get_lr() const noexcept { return base_lr_; }

  /// Set collocation RNG seed for reproducibility (same what-if → same collocation).
  void set_seed(unsigned s) noexcept { sampler_ = CollocationSampler(s); }
  /// Cap training threads (OpenMP builds; <=0 = auto, max 8).
  void set_num_threads(Index n) noexcept { nthreads_env_ = n; }

  struct Pt3 { Real x, y, t; };
  void set_rar_points(const std::vector<Pt3>& pts) noexcept {
    rar_points_ = pts;
  }
  const std::vector<Pt3>& rar_points() const noexcept { return rar_points_; }
  void clear_rar_points() noexcept { rar_points_.clear(); }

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
  bool use_hard_ic_{false};
  bool use_physics_well_prior_{false};
  bool emit_ledger_{false};
  Real lambda_mass_conservation_{0.0};
  Real lambda_sg_far_anchor_{0.0};

  /// Guaranteed near-well disk coverage for adaptive collocation.
  Real well_cluster_frac_{0.0};
  Real well_cluster_radius_{0.15};

  /// Well target values (dimensional psi for pressure, fraction for Sg/Sw).
  Real p_inj_target_{4800.0};
  Real p_prod_target_{3840.0};
  Real sg_inj_target_{0.0};
  Real sg_prod_target_{0.086};
  /// Water saturation well targets (water mode only).
  Real sw_inj_target_{0.80};
  Real sw_prod_target_{0.20};

  std::vector<HistoryObservation> history_data_;
  Real lambda_data_{1.0};

  EpochCallback epoch_cb_;
  WeightCallback weight_cb_;

  Real lr_decay_rate_{1.0};
  Index lr_decay_steps_{0};
  bool cosine_decay_{false};
  Real cosine_lr_min_ratio_{0.01};
  Index nthreads_env_{0};
  Real base_lr_{0.001};

  std::vector<Pt3> rar_points_;

  /// Compute well-region weight at (x,y).
  Real well_weight(Real x, Real y,
                   const std::vector<std::pair<Real,Real>>& wells) const;

  /// --- IDW hard-output constraints ---
  /// p = p_inj*w_inj + p_prod*w_prod + d_inj*d_prod*tanh(p_raw)
  /// Returns (constrained_p_nd, d(constrained)/d(p_raw)).
  std::pair<Real, Real> constrain_p(Real x, Real y, Real p_raw) const;

  /// Sg = sg_inj*w_inj + sg_prod*w_prod + d_inj*d_prod*tanh(sg_raw)
  std::pair<Real, Real> constrain_s(Real x, Real y, Real sg_raw) const;

  /// Sw = sw_inj*w_inj + sw_prod*w_prod + d_inj*d_prod*tanh(sw_raw)
  std::pair<Real, Real> constrain_w(Real x, Real y, Real sw_raw) const;

  /// Hard IC: p = 1 + (t/t_max)*p_raw, Sg = (t/t_max)*sg_raw
  std::pair<Real, Real> hard_ic_adjust(Real p_raw, Real s_raw, Real t, Real& dp, Real& ds) const;

  /// Hard IC with water: Sw = S_wc + (t/t_max)*sw_raw
  std::tuple<Real, Real, Real> hard_ic_adjust3(Real p_raw, Real s_raw, Real w_raw,
                                               Real t, Real& dp, Real& ds, Real& dw) const;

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
