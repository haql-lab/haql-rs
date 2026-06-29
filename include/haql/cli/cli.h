#ifndef HAQL_CLI_CLI_H
#define HAQL_CLI_CLI_H

#include <string>

namespace haql {

enum class Command { NONE, RUN, VALIDATE, PREDICT, STATUS };

struct ParsedArgs {
  Command cmd{Command::NONE};
  bool help{false};
  bool quiet{false};
  bool dim{false};

  // Run flags
  int epochs{100};
  double lr{0.001};
  double lambda_oil{1.0};
  double lambda_gas{1.0};
  double lambda_bc{2.0};
  double lambda_ic{5.0};
  int interior{500};
  int boundary{50};
  int initial{40};
  double t_max{150.0};
  int well_pde{250};
  double eval_time{100.0};
  std::string output;

  // Predict flags
  double x{0.5};
  double y{0.5};
  double t{100.0};
};

ParsedArgs parse_args(int argc, char* argv[]);
void print_usage(const char* prog, Command cmd);

} // namespace haql

#endif
