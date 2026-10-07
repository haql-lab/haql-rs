#ifndef HAQL_CLI_CLI_H
#define HAQL_CLI_CLI_H

#include <sstream>
#include <string>

namespace haql {

enum class Command {
  NONE,
  RUN,
  VALIDATE,
  PREDICT,
  STATUS,
  CHAT,
  LICENSE,
  HWID,
  DOCTOR,
  DEMO,
  COMPLETIONS,
  VERSION,
  HELP,
};

struct ParsedArgs {
  Command cmd{Command::NONE};
  bool help{false};
  bool quiet{false};
  bool dim{false};
  bool parse_error{false};

  // Run flags
  int epochs{200};
  double lr{0.001};
  double lambda_oil{1.0};
  double lambda_gas{1.0};
  double lambda_bc{2.0};
  double lambda_ic{5.0};
  double lambda_well{0.5};
  double weight_well{50.0};
  int interior{2000};
  int boundary{200};
  int initial{100};
  double t_max{150.0};
  int well_pde{100};
  double eval_time{100.0};
  double porosity{-1.0};
  double permeability{-1.0};
  double p_init{-1.0};
  double injector_rate{-1.0};
  double producer_rate{-1.0};
  int pvt{0};
  double x_inj{0.05};
  double y_inj{0.05};
  double x_prod{0.95};
  double y_prod{0.95};
  bool disable_idw{false};
  double target_inj_psi{-1.0};
  double target_prod_psi{-1.0};
  double target_sg{-1.0};
  std::string output;
  std::string perm_map;
  int grid{0};
  int rar_interval{0};
  double grad_clip{0.0};
  bool cosine_decay{true};
  int freeze_idw_after{-1};
  int halve_lr_after{-1};
  std::string history_out;
  bool json{false};
  bool verbose{false};
  bool emit_history{false};
  bool emit_ledger{false};

  std::string history_data;
  double lambda_data{1.0};

  // Eclipse import — standalone schema library (no PINN deps)
  std::string from_eclipse;
  // explicit-flag tracking for precedence: explicit flags override file
  bool perm_set{false};
  bool phi_set{false};
  bool pi_set{false};
  bool inj_set{false};
  bool prod_set{false};
  bool tmax_set{false};
  bool x_inj_set{false};
  bool y_inj_set{false};
  bool x_prod_set{false};
  bool y_prod_set{false};

  // Validate flags
  std::string with_data;

  // Predict flags
  double x{0.5};
  double y{0.5};
  double t{100.0};

  // Validate flags
  double tolerance{100.0};

  // License flags
  bool license_hwid{false};

  // Global flags
  bool no_color{false};
  std::string completions_shell;
};

ParsedArgs parse_args(int argc, char* argv[]);
void print_usage(const char* prog, Command cmd);
int cmd_repl();
int cmd_license(const ParsedArgs& args);
int cmd_onboard();

// One-line summary of the effective defaults for a bare `/run`, `/predict`
// or `/validate` invocation (no args). The REPL announces this before
// running so a bare command never executes silently.
inline std::string describe_command_defaults(const std::string& sub) {
  const ParsedArgs d;
  std::ostringstream out;
  if (sub == "predict") {
    out << "--x " << d.x << " --y " << d.y << " --t " << d.t;
  } else if (sub == "validate") {
    out << "--epochs " << d.epochs << " --tolerance " << d.tolerance;
  } else {
    out << "-e " << d.epochs << " -n " << d.interior << " --boundary "
        << d.boundary << " --initial " << d.initial << " --lr " << d.lr
        << " --t-max " << d.t_max;
  }
  return out.str();
}

} // namespace haql

#endif
