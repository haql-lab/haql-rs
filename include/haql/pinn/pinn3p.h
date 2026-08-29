#ifndef HAQL_PINN_PINN3P_H
#define HAQL_PINN_PINN3P_H

#include "haql/nn/layer.h"
#include "haql/optim/adam.h"
#include "haql/pinn/collocation.h"
#include "haql/pinn/threephase.h"
#include <functional>
#include <memory>
#include <vector>

namespace haql {

// Three-output MLP: (x,y,t) -> p, Sg, Sw
class ThreePhaseMLP {
public:
  ThreePhaseMLP(const std::vector<Index>& shared_sizes,
                const std::vector<Index>& p_branch_sizes,
                const std::vector<Index>& sg_branch_sizes,
                const std::vector<Index>& sw_branch_sizes);
  std::tuple<Real,Real,Real> forward_raw(Real x, Real y, Real t);
  void backward_raw(Real dL_dp, Real dL_dSg, Real dL_dSw);
  std::vector<ValuePtr> parameters();
  void zero_grad();
  void sync_weights();
  void flush_grads();
  std::unique_ptr<ThreePhaseMLP> clone() const;
  void sync_raw_from(const ThreePhaseMLP& master);
  void accumulate_grads_from(const ThreePhaseMLP& worker);
private:
  std::vector<std::unique_ptr<Dense>> shared_layers_;
  std::vector<std::unique_ptr<Dense>> p_branch_;
  std::vector<std::unique_ptr<Dense>> sg_branch_;
  std::vector<std::unique_ptr<Dense>> sw_branch_;
  std::vector<Index> shared_sizes_, p_sizes_, sg_sizes_, sw_sizes_;
};

// PINN solver for three-phase (oil-water-gas) with water cut
class ThreePhasePINNSolver {
public:
  ThreePhasePINNSolver(const std::vector<Index>& shared_sizes,
                       const std::vector<Index>& p_branch_sizes,
                       const std::vector<Index>& sg_branch_sizes,
                       const std::vector<Index>& sw_branch_sizes,
                       const ThreePhaseReservoir& reservoir,
                       Real lr = 0.001);
  void train(Index n_interior, Index n_boundary, Index n_initial,
             Index n_epochs,
             Real lambda_o=1.0, Real lambda_w=1.0, Real lambda_g=1.0,
             Real lambda_bc=1.0, Real lambda_icp=1.0, Real lambda_ics=1.0, Real lambda_ico=1.0,
             Index verbose=100);
  std::tuple<Real,Real,Real> predict(Real x, Real y, Real t);
  void set_t_max(Real t) noexcept { t_max_=t; }
  void set_well_targets(Real p_inj, Real p_prod, Real sg_prod, Real sw_prod) noexcept {
    p_inj_target_=p_inj; p_prod_target_=p_prod; sg_prod_target_=sg_prod; sw_prod_target_=sw_prod;
  }
  void set_idw_enabled(bool en) noexcept { use_idw_=en; }
  Real water_cut_at_producer(Real t) const;
private:
  std::unique_ptr<ThreePhaseMLP> model_;
  ThreePhaseReservoir reservoir_;
  CollocationSampler sampler_;
  std::unique_ptr<Adam> optimizer_;
  Real t_max_{100.0};
  bool use_idw_{false};
  Real p_inj_target_{4800}, p_prod_target_{3400}, sg_prod_target_{0.05}, sw_prod_target_{0.6};
};

} // namespace haql
#endif
