#ifndef RESPIN_PINN_PINN_H
#define RESPIN_PINN_PINN_H

#include "haql/nn/layer.h"
#include "haql/nn/loss.h"
#include "haql/optim/adam.h"
#include "haql/pinn/collocation.h"
#include "haql/pinn/reservoir.h"
#include <functional>
#include <vector>

namespace haql {

/// Physics-Informed Neural Network solver for reservoir simulation.
class PINNSolver {
public:
  /// Construct a PINN solver with NY branched architecture.
  /// @param shared_sizes     Shared layers: [input_dim, ..., shared_out].
  /// @param pressure_sizes   Pressure branch: [shared_out, ..., 1].
  /// @param physics          The reservoir physics object.
  /// @param lr               Learning rate for Adam.
  PINNSolver(const std::vector<Index>& shared_sizes,
             const std::vector<Index>& pressure_sizes,
             ReservoirPhysics physics,
             Real lr = 0.001);

  /// Set the training data (observed measurements).
  /// @param obs_x  Tensor of observation locations [n_obs, 2] (x, y).
  /// @param obs_p  Tensor of observed pressures [n_obs].
  void set_observations(const Tensor& obs_x, const Tensor& obs_p);

  /// Train the PINN.
  /// @param n_interior      Number of interior collocation points per epoch.
  /// @param n_boundary      Number of boundary collocation points per epoch.
  /// @param n_initial       Number of initial condition points per epoch.
  /// @param n_epochs        Number of training epochs.
  /// @param lambda_pde      Weight for PDE residual loss.
  /// @param lambda_bc       Weight for boundary condition loss.
  /// @param lambda_ic       Weight for initial condition loss.
  /// @param lambda_data     Weight for data loss (observations).
  /// @param verbose         Print loss every N epochs (0 = quiet).
  void train(
    Index n_interior,
    Index n_boundary,
    Index n_initial,
    Index n_epochs,
    Real lambda_pde = 1.0,
    Real lambda_bc = 1.0,
    Real lambda_ic = 1.0,
    Real lambda_data = 1.0,
    Index verbose = 100);

  /// Train the PINN with Residual-based Adaptive Refinement (RAR).
  ///
  /// Interior collocation points are re-selected every `refine_every` epochs by
  /// scoring a large uniform candidate pool with the current PDE residual and
  /// keeping the worst-resolved points. This concentrates training effort near
  /// localized well sources, which uniform random collocation cannot resolve.
  ///
  /// @param n_interior    Number of interior collocation points (pool target).
  /// @param n_boundary    Boundary points per epoch.
  /// @param n_initial     Initial condition points per epoch.
  /// @param n_epochs      Total training epochs.
  /// @param refine_every  Re-select interior points every N epochs.
  /// @param pool_factor   RAR candidate pool = pool_factor * n_interior.
  /// @param keep_uniform  Fraction of interior points kept uniform each refine.
  void train_adaptive(
    Index n_interior,
    Index n_boundary,
    Index n_initial,
    Index n_epochs,
    Index refine_every = 50,
    Index pool_factor = 5,
    Real keep_uniform = 0.2,
    Real lambda_pde = 1.0,
    Real lambda_bc = 1.0,
    Real lambda_ic = 1.0,
    Real lambda_data = 1.0,
    Index verbose = 100);

  /// Set the observation time (non-dimensional) for data loss evaluation.
  void set_observation_time(Real t_nd) noexcept { obs_t_nd_ = t_nd; }

  /// Predict pressure at a single point.
  Real predict(Real x, Real y, Real t);

  /// Predict pressure on a grid.
  Tensor predict_grid(const Tensor& points);

  /// Get the BranchedMLP.
  BranchedMLP& model() noexcept { return *model_; }

private:
  std::unique_ptr<BranchedMLP> model_;
  ReservoirPhysics physics_;
  CollocationSampler sampler_;
  std::unique_ptr<Adam> optimizer_;
  Tensor obs_x_;
  Tensor obs_p_;
  Real obs_t_nd_{0.5};
  bool has_observations_{false};

  /// Evaluate the neural network as a function.
  /// Returns nn(x, y, t) as a Real.
  Real nn_eval(Real x, Real y, Real t);
};

} // namespace haql

#endif
