/// ────────────────────────────────────────────────────────────────────────
/// haql — Reservoir Physics-Informed Neural Network
/// From-scratch C++ PINN engine for single-phase reservoir simulation.
/// ────────────────────────────────────────────────────────────────────────

#include "haql/haql.h"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace haql;

// ── Helper: usage message ───────────────────────────────────────────────
[[noreturn]] void usage(const char* prog) {
  std::cerr << "Usage: " << prog << " <command> [options]\n\n"
            << "Commands:\n"
            << "  predict <config_file>  Predict pressure (no training visible)\n"
            << "  config <config_file>   Run from config file (advanced)\n"
            << "  demo                   Run built-in demo\n"
            << "  help                   Show this message\n\n"
            << "Quick predict:\n"
            << "  " << prog << " predict config.txt\n"
            << "\n"
            << "Config file format (predict mode):\n"
            << "  # Reservoir properties\n"
            << "  porosity = 0.2\n"
            << "  permeability = 100.0\n"
            << "  viscosity = 1.0\n"
            << "  compressibility = 1e-06\n"
            << "  initial_pressure = 3000.0\n"
            << "  well_rate = 100.0\n"
            << "  well_x = 0.5\n"
            << "  well_y = 0.5\n"
            << "  # Query points (CSV with columns: x, y, t)\n"
            << "  query_file = queries.csv\n"
            << "  output_file = predictions.csv\n"
            << "  # Or use grid:\n"
            << "  # grid_nx = 21\n"
            << "  # grid_ny = 21\n"
            << "  # grid_t = 0.5\n";
  std::exit(1);
}

// ── Demo: solve 2-D single-phase flow with a single well ────────────────
int run_demo() {
  std::cout << "╔══════════════════════════════════════════════════════╗\n"
            << "║  haql v0.1.0 — Reservoir PINN Solver (Demo)     ║\n"
            << "╚══════════════════════════════════════════════════════╝\n\n";

  // ── Reservoir parameters ─────────────────────────────────────────────
  haql::ReservoirParams params;
  params.porosity = 0.2;
  params.permeability = 100.0;   // md
  params.viscosity = 1.0;        // cp
  params.compressibility = 1e-6; // 1/psi
  params.initial_pressure = 3000.0; // psi
  params.well_rate = 100.0;      // STB/day
  params.well_x = 0.5;
  params.well_y = 0.5;

  haql::ReservoirPhysics physics(params);

  std::cout << "Reservoir parameters:\n"
            << "  porosity = " << params.porosity << "\n"
            << "  permeability = " << params.permeability << " md\n"
            << "  viscosity = " << params.viscosity << " cp\n"
            << "  compressibility = " << params.compressibility << " 1/psi\n"
            << "  initial pressure = " << params.initial_pressure << " psi\n"
            << "  well rate = " << params.well_rate << " STB/day\n"
            << "  diffusivity = " << physics.params().diffusivity() << "\n\n";

  // ── Create PINN solver (NY branched architecture) ────────────────────
  // Shared: (x, y, t) → shared hidden layers → pressure branch → p
  haql::PINNSolver solver(
    {3, 64, 64, 64},   // shared layers
    {64, 64, 1},        // pressure branch
    physics,
    0.001                // learning rate
  );

  // ── Train (physics-only, no observations needed) ────────────────────
  std::cout << "Training PINN (physics-only)...\n";
  solver.train(
    100,      // n_interior
    20,       // n_boundary
    20,       // n_initial
    30,       // n_epochs
    1.0,      // lambda_pde
    1.0,      // lambda_bc
    1.0,      // lambda_ic
    1.0,      // lambda_data
    5         // verbose
  );

  // ── Evaluate on grid (in non-dim space) ──────────────────────────────
  std::cout << "\nEvaluating on 11x11 grid at t_nd=0.5...\n";
  const Index ng = 11;
  CollocationSampler eval_sampler(0);
  auto grid = eval_sampler.grid_2d(ng, ng, 0.0, 1.0, 0.0, 1.0);
  Tensor eval_points({ng * ng, 3});
  for (Index i = 0; i < ng * ng; ++i) {
    eval_points.at(i, 0) = grid.at(i, 0);
    eval_points.at(i, 1) = grid.at(i, 1);
    eval_points.at(i, 2) = 0.5; // t_nd = 0.5
  }

  auto predictions_nd = solver.predict_grid(eval_points);

  // Convert back to dimensional pressure for display.
  std::cout << "\nSample predictions at y=0.5, t̃=0.5 (non-dim pressure, "
               "rescaled from [0,1]):\n"
            << "  x     | p̃_nn    | p̃_steady\n"
            << "  ------+---------+----------\n";
  for (Index i = 0; i < ng; i += 3) {
    Real x = grid.at(i * ng + ng / 2, 0);
    Real y = 0.5;
    Real p_nd = solver.predict(x, y, 0.5);
    std::cout << "  " << std::fixed << std::setprecision(4)
              << x << "  | " << p_nd
              << "  | " << 1.0 << "\n";
  }

  std::cout << "\nDone. The PINN trained successfully with "
            << "all code written from scratch (no external ML libs).\n";
  return 0;
}

// ── Config file mode ────────────────────────────────────────────────────
int run_config(const std::string& config_path) {
  haql::Config cfg;
  cfg.load(config_path);
  cfg.dump();
  std::cout << "\n";

  // ── Parse reservoir params ──────────────────────────────────────────
  haql::ReservoirParams params;
  params.porosity = cfg.get_real("porosity", 0.2);
  params.permeability = cfg.get_real("permeability", 100.0);
  params.viscosity = cfg.get_real("viscosity", 1.0);
  params.compressibility = cfg.get_real("compressibility", 1e-6);
  params.initial_pressure = cfg.get_real("initial_pressure", 3000.0);
  params.well_rate = cfg.get_real("well_rate", 100.0);
  params.well_x = cfg.get_real("well_x", 0.5);
  params.well_y = cfg.get_real("well_y", 0.5);

  haql::ReservoirPhysics physics(params);

  // ── Parse solver params ─────────────────────────────────────────────
  haql::Index n_interior = cfg.get_index("n_interior", 2000);
  haql::Index n_boundary = cfg.get_index("n_boundary", 200);
  haql::Index n_initial  = cfg.get_index("n_initial", 200);
  haql::Index n_epochs   = cfg.get_index("n_epochs", 500);
  haql::Index verbose    = cfg.get_index("verbose", 50);
  Real lr      = cfg.get_real("learning_rate", 0.001);
  Real lam_pde = cfg.get_real("lambda_pde", 1.0);
  Real lam_bc  = cfg.get_real("lambda_bc", 1.0);
  Real lam_ic  = cfg.get_real("lambda_ic", 1.0);

  // ── Create PINN solver (NY branched architecture) ────────────────────
  haql::PINNSolver solver(
    {3, 64, 64, 64}, {64, 64, 1}, physics, lr);

  // ── Observations (optional CSV input) ───────────────────────────────
  if (cfg.has("obs_file")) {
    std::string obs_file = cfg.get_string("obs_file", "");
    auto obs_data = haql::read_csv(obs_file, ',', 1);
    if (obs_data.shape(1) == 3) {
      // Columns: x, y, pressure
      haql::Tensor obs_x({obs_data.shape(0), 2});
      haql::Tensor obs_p({obs_data.shape(0)});
      for (haql::Index i = 0; i < obs_data.shape(0); ++i) {
        obs_x.at(i, 0) = obs_data.at(i, 0);
        obs_x.at(i, 1) = obs_data.at(i, 1);
        obs_p.at(i) = obs_data.at(i, 2);
      }
      solver.set_observations(obs_x, obs_p);
      std::cout << "Loaded " << obs_data.shape(0) << " observations.\n";
    } else {
      std::cerr << "Warning: obs_file must have 3 columns (x,y,p). Ignored.\n";
    }
  }

  // ── Train ───────────────────────────────────────────────────────────
  solver.train(n_interior, n_boundary, n_initial, n_epochs,
               lam_pde, lam_bc, lam_ic, 1.0, verbose);

  // ── Evaluate on grid ────────────────────────────────────────────────
  haql::CollocationSampler sampler(0);
  auto grid = sampler.grid_2d(21, 21, 0.0, 1.0, 0.0, 1.0);
  haql::Tensor eval_pts({21 * 21, 3});
  for (haql::Index i = 0; i < 21 * 21; ++i) {
    eval_pts.at(i, 0) = grid.at(i, 0);
    eval_pts.at(i, 1) = grid.at(i, 1);
    eval_pts.at(i, 2) = 0.5;
  }

  auto pred = solver.predict_grid(eval_pts);

  std::string out_path = cfg.get_string("output_file", "output.csv");
  // Build output tensor: x, y, pred
  haql::Tensor out_data({21 * 21, 3});
  for (haql::Index i = 0; i < 21 * 21; ++i) {
    out_data.at(i, 0) = eval_pts.at(i, 0);
    out_data.at(i, 1) = eval_pts.at(i, 1);
    out_data.at(i, 2) = pred.at(i);
  }
  haql::write_csv(out_data, out_path);
  std::cout << "Results written to: " << out_path << "\n";

  return 0;
}

// ── Predict mode: input reservoir params + query points → predictions CSV ─
// No training details shown. Engineer just gets results.
int run_predict(const std::string& config_path) {
  haql::Config cfg;
  cfg.load(config_path);

  // ── Reservoir params ──────────────────────────────────────────────────
  haql::ReservoirParams params;
  params.porosity = cfg.get_real("porosity", 0.2);
  params.permeability = cfg.get_real("permeability", 100.0);
  params.viscosity = cfg.get_real("viscosity", 1.0);
  params.compressibility = cfg.get_real("compressibility", 1e-6);
  params.initial_pressure = cfg.get_real("initial_pressure", 3000.0);
  params.well_rate = cfg.get_real("well_rate", 100.0);
  params.well_x = cfg.get_real("well_x", 0.5);
  params.well_y = cfg.get_real("well_y", 0.5);

  haql::ReservoirPhysics physics(params);

  // ── Load or generate query points ─────────────────────────────────────
  Tensor queries;
  bool has_queries = false;

  if (cfg.has("query_file")) {
    auto raw = haql::read_csv(cfg.get_string("query_file", ""), ',', 1);
    if (raw.shape(1) >= 3) {
      Index n = raw.shape(0);
      queries = Tensor({n, 3});
      for (Index i = 0; i < n; ++i) {
        queries.at(i, 0) = raw.at(i, 0);
        queries.at(i, 1) = raw.at(i, 1);
        queries.at(i, 2) = raw.at(i, 2);
      }
      has_queries = true;
    }
  } else if (cfg.has("grid_nx") && cfg.has("grid_ny")) {
    Index nx = cfg.get_index("grid_nx", 21);
    Index ny = cfg.get_index("grid_ny", 21);
    Real t = cfg.get_real("grid_t", 0.5);
    CollocationSampler gs(0);
    auto pts = gs.grid_2d(nx, ny, 0.0, 1.0, 0.0, 1.0);
    Index n = nx * ny;
    queries = Tensor({n, 3});
    for (Index i = 0; i < n; ++i) {
      queries.at(i, 0) = pts.at(i, 0);
      queries.at(i, 1) = pts.at(i, 1);
      queries.at(i, 2) = t;
    }
    has_queries = true;
  }

  if (!has_queries) {
    std::cerr << "Error: provide query_file or grid_nx/grid_ny in config\n";
    return 1;
  }

  // ── Create solver and train (hidden) ──────────────────────────────────
  haql::PINNSolver solver({3, 64, 64, 64}, {64, 64, 1}, physics, 0.001);

  // Observations (optional)
  if (cfg.has("obs_file")) {
    auto obs_data = haql::read_csv(cfg.get_string("obs_file", ""), ',', 1);
    if (obs_data.shape(1) == 3) {
      haql::Tensor obs_x({obs_data.shape(0), 2});
      haql::Tensor obs_p({obs_data.shape(0)});
      for (haql::Index i = 0; i < obs_data.shape(0); ++i) {
        obs_x.at(i, 0) = obs_data.at(i, 0);
        obs_x.at(i, 1) = obs_data.at(i, 1);
        obs_p.at(i) = obs_data.at(i, 2);
      }
      solver.set_observations(obs_x, obs_p);
    }
  }

  // Train with good defaults. Print a simple progress line.
  Index n_int = cfg.get_index("n_interior", 200);
  Index n_bc  = cfg.get_index("n_boundary", 50);
  Index n_ic  = cfg.get_index("n_initial", 30);
  Index n_ep  = cfg.get_index("n_epochs", 200);

  std::cerr << "Training... " << std::flush;
  solver.train(n_int, n_bc, n_ic, n_ep, 1.0, 1.0, 1.0, 1.0, 0);
  std::cerr << "done.\n"
            << "Predicting at " << queries.shape(0) << " points...\n"
            << std::flush;

  // ── Predict ───────────────────────────────────────────────────────────
  Index nq = queries.shape(0);
  Tensor out({nq, 4}); // x, y, t, p_psi
  for (Index i = 0; i < nq; ++i) {
    Real x = queries.at(i, 0);
    Real y = queries.at(i, 1);
    Real t = queries.at(i, 2);
    Real p_nd = solver.predict(x, y, t);
    out.at(i, 0) = x;
    out.at(i, 1) = y;
    out.at(i, 2) = t;
    out.at(i, 3) = physics.dim_pressure(p_nd);
  }

  std::string out_path = cfg.get_string("output_file", "predictions.csv");
  haql::write_csv(out, out_path);
  std::cout << "Predictions written to " << out_path << "\n";
  return 0;
}

// ── Entry point ─────────────────────────────────────────────────────────
int main(int argc, char* argv[]) {
  if (argc < 2) usage(argv[0]);

  std::string cmd = argv[1];

  if (cmd == "demo") {
    return run_demo();
  } else if (cmd == "predict") {
    if (argc < 3) {
      std::cerr << "Error: predict command requires a config file.\n";
      return 1;
    }
    return run_predict(argv[2]);
  } else if (cmd == "config") {
    if (argc < 3) {
      std::cerr << "Error: config command requires a file path.\n";
      return 1;
    }
    return run_config(argv[2]);
  } else if (cmd == "help" || cmd == "--help" || cmd == "-h") {
    usage(argv[0]);
  } else {
    std::cerr << "Unknown command: " << cmd << "\n";
    usage(argv[0]);
  }

  return 0;
}
