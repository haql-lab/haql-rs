#include "haql/haql.h"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace haql;

static ReservoirParams params;
static std::unique_ptr<ReservoirPhysics> physics;
static std::unique_ptr<PINNSolver> solver;
static bool solver_created = false;

static Tensor obs_x;   // [n, 2]
static Tensor obs_p;   // [n]
static bool has_obs = false;
static Real obs_t_nd = 0.5; // default observation time

// NY branched architecture: shared + pressure branch
static std::vector<Index> shared_arch = {3, 64, 64, 64};
static std::vector<Index> pressure_arch = {64, 64, 1};

void rebuild_solver(Real lr) {
  if (!physics) physics = std::make_unique<ReservoirPhysics>(params);
  solver = std::make_unique<PINNSolver>(shared_arch, pressure_arch, *physics, lr);
  if (has_obs) solver->set_observations(obs_x, obs_p);
  solver_created = true;
}

void cmd_help() {
  std::cout << R"(
── Reservoir ──
  params                     Show current reservoir parameters
  set <key> <value>          Set parameter (porosity, permeability, etc.)
  load <file>                Load config from file

── Solver (NY Branched Architecture) ──
  shared <n1> <n2> ...       Set shared layers (e.g. shared 3 64 64 64)
  branch <n1> <n2> ...       Set pressure branch (e.g. branch 64 64 1)
  arch                       Show current architecture
  create [lr]                Create solver (optionally set learning rate)
  seed <n>                   Set random seed

── Training ──
  train <n_int> <n_bc> <n_ic> <epochs> [lr] [lam_pde] [lam_bc] [lam_ic]

── Observations ──
  obs <x> <y> <p>           Add a single observation (dimensional psi)
  loadobs <path>             Load observations from CSV (x,y,pressure header)
  obspars                    Show loaded observations
  clearobs                   Clear observations
  obtime <t_nd>              Set observation time (non-dim, default 0.5)
  validate                   Predict at observation points vs truth

── Prediction ──
  predict <x> <y> <t>        Predict non-dimensional pressure
  pdim <x> <y> <t>           Predict dimensional pressure (psi)
  analytic <x> <y> <t>       Analytic line-source solution (psi)
  compare <x> <y> <t>        NN vs analytic (dimensional)
  grid <nx> <ny> <t>         Predict on grid at time t

── General ──
  help                       This message
  quit                       Exit
)";
}

void cmd_params() {
  std::cout << std::left << std::setw(22) << "porosity" << params.porosity << "\n"
            << std::setw(22) << "permeability (md)" << params.permeability << "\n"
            << std::setw(22) << "viscosity (cp)" << params.viscosity << "\n"
            << std::setw(22) << "compressibility (1/psi)" << params.compressibility << "\n"
            << std::setw(22) << "initial_pressure (psi)" << params.initial_pressure << "\n"
            << std::setw(22) << "well_rate (STB/day)" << params.well_rate << "\n"
            << std::setw(22) << "well_x" << params.well_x << "\n"
            << std::setw(22) << "well_y" << params.well_y << "\n"
            << std::setw(22) << "diffusivity" << params.diffusivity() << "\n";
  if (physics) {
    std::cout << std::setw(22) << "nd_well_strength" << physics->nd_well_strength() << "\n";
  }
  if (has_obs) {
    std::cout << std::setw(22) << "observations" << obs_x.shape(0) << " pts at t_nd=" << obs_t_nd << "\n";
  }
}

bool cmd_set(const std::string& key, Real value) {
  if (key == "porosity") params.porosity = value;
  else if (key == "permeability") params.permeability = value;
  else if (key == "viscosity") params.viscosity = value;
  else if (key == "compressibility") params.compressibility = value;
  else if (key == "initial_pressure") params.initial_pressure = value;
  else if (key == "well_rate") params.well_rate = value;
  else if (key == "well_x") params.well_x = value;
  else if (key == "well_y") params.well_y = value;
  else { std::cerr << "Unknown: " << key << "\n"; return false; }
  physics.reset(); solver_created = false;
  std::cout << "Set " << key << " = " << value << " (recreate solver)\n";
  return true;
}

void load_observations_from_csv(const std::string& path) {
  auto data = read_csv(path, ',', 1);
  if (data.shape(1) != 3) {
    std::cerr << "CSV must have 3 columns: x, y, pressure\n";
    return;
  }
  Index n = data.shape(0);
  obs_x = Tensor({n, 2});
  obs_p = Tensor({n});
  for (Index i = 0; i < n; ++i) {
    obs_x.at(i, 0) = data.at(i, 0);
    obs_x.at(i, 1) = data.at(i, 1);
    obs_p.at(i) = data.at(i, 2);
  }
  has_obs = true;
  std::cout << "Loaded " << n << " observations from " << path << "\n";
  if (solver_created) {
    solver->set_observations(obs_x, obs_p);
    std::cout << "Updated solver with observations.\n";
  }
}

int main() {
  std::cout << "╔══════════════════════════════════════════════╗\n"
            << "║  Haql Interactive Test Interface v0.2.0      ║\n"
            << "╚══════════════════════════════════════════════╝\n"
            << "Type 'help' for commands.\n\n";

  std::vector<Index> arch = {3, 64, 64, 64, 1};
  Real lr = 0.001;

  std::string line;
  std::cout << "> " << std::flush;
  while (std::getline(std::cin, line)) {
    std::istringstream iss(line);
    std::string cmd;
    iss >> cmd;
    if (cmd.empty()) { std::cout << "> " << std::flush; continue; }

    if (cmd == "quit" || cmd == "exit") break;

    else if (cmd == "help") cmd_help();

    else if (cmd == "params") cmd_params();

    else if (cmd == "set") {
      std::string key; Real val;
      if (iss >> key >> val) cmd_set(key, val);
      else std::cerr << "Usage: set <key> <value>\n";
    }

    else if (cmd == "seed") {
      Index s; iss >> s;
      if (iss) { std::srand(static_cast<unsigned>(s)); std::cout << "Seed set to " << s << "\n"; }
    }

    else if (cmd == "shared") {
      shared_arch.clear();
      Index n;
      while (iss >> n) shared_arch.push_back(n);
      if (shared_arch.size() < 2)
        std::cerr << "Need at least 2 layers (input output)\n";
      else
        std::cout << "Shared architecture set\n";
    }

    else if (cmd == "branch") {
      pressure_arch.clear();
      Index n;
      while (iss >> n) pressure_arch.push_back(n);
      if (pressure_arch.size() < 2)
        std::cerr << "Need at least 2 layers\n";
      else
        std::cout << "Pressure branch set\n";
    }

    else if (cmd == "arch") {
      std::cout << "Shared: [";
      for (size_t i = 0; i < shared_arch.size(); ++i)
        std::cout << (i ? " " : "") << shared_arch[i];
      std::cout << "]\nBranch (pressure): [";
      for (size_t i = 0; i < pressure_arch.size(); ++i)
        std::cout << (i ? " " : "") << pressure_arch[i];
      std::cout << "]\n";
    }

    else if (cmd == "create") {
      Real new_lr = lr; iss >> new_lr;
      if (iss) lr = new_lr;
      rebuild_solver(lr);
      std::cout << "Solver created:\n  shared [";
      for (size_t i = 0; i < shared_arch.size(); ++i)
        std::cout << (i ? " " : "") << shared_arch[i];
      std::cout << "]\n  branch [";
      for (size_t i = 0; i < pressure_arch.size(); ++i)
        std::cout << (i ? " " : "") << pressure_arch[i];
      std::cout << "]\n  lr=" << lr << "\n";
    }

    else if (cmd == "train") {
      Index ni, nb, ni2, ne;
      if (iss >> ni >> nb >> ni2 >> ne) {
        Real tlr = lr, lp = 1.0, lb = 1.0, li = 1.0, ld = 1.0;
        iss >> tlr; iss >> lp; iss >> lb; iss >> li; iss >> ld;
        if (!physics) physics = std::make_unique<ReservoirPhysics>(params);
        if (!solver_created) rebuild_solver(tlr);
        std::cout << "Training " << ne << " epochs (" << ni << " int, "
                  << nb << " bc, " << ni2 << " ic"
                  << (has_obs ? " + " + std::to_string(obs_x.shape(0)) + " obs" : "")
                  << ") lam_data=" << ld << "...\n";
        solver->train(ni, nb, ni2, ne, lp, lb, li, ld, std::max(Index(1), ne / 10));
        std::cout << "Done.\n";
      } else {
        std::cerr << "Usage: train <n_int> <n_bc> <n_ic> <epochs> [lr] [lam_pde] [lam_bc] [lam_ic] [lam_data]\n";
      }
    }

    else if (cmd == "predict" || cmd == "pdim") {
      Real x, y, t;
      if (iss >> x >> y >> t) {
        if (!solver_created) { std::cerr << "Create solver first\n"; goto prompt; }
        Real p = solver->predict(x, y, t);
        if (cmd == "predict")
          std::cout << "p_nd(" << x << ", " << y << ", " << t << ") = " << p << "\n";
        else
          std::cout << "p(" << x << ", " << y << ", " << t << ") = "
                    << physics->dim_pressure(p) << " psi\n";
      }
    }

    else if (cmd == "analytic") {
      Real x, y, t_nd;
      if (iss >> x >> y >> t_nd) {
        if (!physics) { std::cerr << "Set params first\n"; goto prompt; }
        Real t_dim = physics->dim_time(t_nd);
        Real p = physics->analytic_pressure(x, y, t_dim);
        std::cout << "analytic(" << x << ", " << y << ", t_nd=" << t_nd
                  << ") = " << p << " psi (t_dim=" << t_dim << ")\n";
      }
    }

    else if (cmd == "compare") {
      Real x, y, t;
      if (iss >> x >> y >> t) {
        if (!solver_created || !physics) { std::cerr << "Create solver first\n"; goto prompt; }
        Real p_nn_nd = solver->predict(x, y, t);
        Real p_nn = physics->dim_pressure(p_nn_nd);
        Real p_an = physics->analytic_pressure(x, y, physics->dim_time(t));
        Real err = p_nn - p_an;
        std::cout << "  x=" << x << " y=" << y << " t_nd=" << t << "\n"
                  << "  NN: " << p_nn << " psi\n"
                  << "  Analytic: " << p_an << " psi\n"
                  << "  Error: " << err << " psi (" << (100.0 * err / p_an) << "%)\n";
      }
    }

    else if (cmd == "grid") {
      Index nx, ny; Real t;
      if (iss >> nx >> ny >> t) {
        if (!solver_created) { std::cerr << "Create solver first\n"; goto prompt; }
        CollocationSampler gs(0);
        auto pts = gs.grid_2d(nx, ny, 0.0, 1.0, 0.0, 1.0);
        std::cout << "    x     y   p_nd   p(psi)\n";
        for (Index i = 0; i < nx * ny; ++i) {
          Real x = pts.at(i, 0);
          Real y = pts.at(i, 1);
          Real p_nd = solver->predict(x, y, t);
          std::cout << "  " << std::fixed << std::setprecision(4)
                    << x << " " << y << " " << p_nd << " "
                    << physics->dim_pressure(p_nd) << "\n";
        }
      }
    }

    else if (cmd == "obs") {
      Real x, y, p;
      if (iss >> x >> y >> p) {
        Index n = has_obs ? obs_x.shape(0) : 0;
        Tensor new_x({n + 1, 2});
        Tensor new_p({n + 1});
        for (Index i = 0; i < n; ++i) {
          new_x.at(i, 0) = obs_x.at(i, 0);
          new_x.at(i, 1) = obs_x.at(i, 1);
          new_p.at(i) = obs_p.at(i);
        }
        new_x.at(n, 0) = x;
        new_x.at(n, 1) = y;
        new_p.at(n) = p;
        obs_x = new_x; obs_p = new_p;
        has_obs = true;
        if (solver_created) solver->set_observations(obs_x, obs_p);
        std::cout << "Added obs #" << n << " (x=" << x << " y=" << y << " p=" << p << ")\n";
      }
    }

    else if (cmd == "loadobs") {
      std::string path; iss >> path;
      if (path.empty()) { std::cerr << "Usage: loadobs <csv_path>\n"; goto prompt; }
      load_observations_from_csv(path);
    }

    else if (cmd == "obspars") {
      if (!has_obs) { std::cout << "No observations loaded.\n"; goto prompt; }
      std::cout << "Observations (" << obs_x.shape(0) << " pts at t_nd=" << obs_t_nd << "):\n";
      std::cout << "   x     y   p(psi)\n";
      for (Index i = 0; i < obs_x.shape(0); ++i) {
        std::cout << "  " << std::fixed << std::setprecision(4)
                  << obs_x.at(i, 0) << " " << obs_x.at(i, 1) << " " << obs_p.at(i) << "\n";
      }
    }

    else if (cmd == "clearobs") {
      has_obs = false;
      obs_x = Tensor(); obs_p = Tensor();
      std::cout << "Observations cleared.\n";
    }

    else if (cmd == "obtime") {
      Real t; iss >> t;
      if (iss) {
        obs_t_nd = t;
        if (solver_created) solver->set_observation_time(t);
        std::cout << "Observation time set to t_nd=" << t << "\n";
      }
    }

    else if (cmd == "validate") {
      if (!solver_created) { std::cerr << "Create solver first\n"; goto prompt; }
      if (!has_obs) { std::cerr << "No observations loaded\n"; goto prompt; }
      Real rmse = 0, max_err = 0, mae = 0;
      Index n = obs_x.shape(0);
      std::cout << "  Validation at t_nd=" << obs_t_nd << ":\n"
                << "   x     y     target   predict  error(psi) error(%)\n";
      for (Index i = 0; i < n; ++i) {
        Real x = obs_x.at(i, 0);
        Real y = obs_x.at(i, 1);
        Real target = obs_p.at(i);
        Real pred = physics->dim_pressure(solver->predict(x, y, obs_t_nd));
        Real err = pred - target;
        Real pct = 100.0 * err / target;
        rmse += err * err;
        mae += std::abs(err);
        if (std::abs(err) > max_err) max_err = std::abs(err);
        std::cout << "  " << std::fixed << std::setprecision(4)
                  << x << " " << y << " " << target << " " << pred << " " << err << " " << pct << "\n";
      }
      rmse = std::sqrt(rmse / static_cast<Real>(n));
      mae /= static_cast<Real>(n);
      std::cout << "  RMSE=" << rmse << " psi  MAE=" << mae << " psi  MaxErr=" << max_err << " psi\n";
    }

    else if (cmd == "load") {
      std::string path; iss >> path;
      if (path.empty()) { std::cerr << "Usage: load <path>\n"; goto prompt; }
      Config cfg;
      cfg.load(path);
      params.porosity = cfg.get_real("porosity", params.porosity);
      params.permeability = cfg.get_real("permeability", params.permeability);
      params.viscosity = cfg.get_real("viscosity", params.viscosity);
      params.compressibility = cfg.get_real("compressibility", params.compressibility);
      params.initial_pressure = cfg.get_real("initial_pressure", params.initial_pressure);
      params.well_rate = cfg.get_real("well_rate", params.well_rate);
      params.well_x = cfg.get_real("well_x", params.well_x);
      params.well_y = cfg.get_real("well_y", params.well_y);
      physics.reset(); solver_created = false;
      std::cout << "Loaded from " << path << " (recreate solver)\n";
    }

    else {
      std::cerr << "Unknown: " << cmd << " (type 'help')\n";
    }

  prompt:
    std::cout << "> " << std::flush;
  }

  std::cout << "Bye.\n";
  return 0;
}
