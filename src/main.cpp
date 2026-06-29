/// ────────────────────────────────────────────────────────────────────────
/// haql — Reservoir Physics-Informed Neural Network
/// ────────────────────────────────────────────────────────────────────────

#include "haql/cli/cli.h"
#include "haql/cli/run.h"
#include "haql/cli/predict.h"
#include <cstdlib>
#include <iostream>

int main(int argc, char* argv[]) {
  auto args = haql::parse_args(argc, argv);

  if (args.help) {
    haql::print_usage(argv[0], args.cmd);
    return 0;
  }

  switch (args.cmd) {
  case haql::Command::RUN:
    return haql::cmd_run(args);
  case haql::Command::VALIDATE:
    std::cerr << "validate: not yet implemented\n";
    return 1;
  case haql::Command::PREDICT:
    return haql::cmd_predict(args);
  case haql::Command::STATUS:
    std::cerr << "status: not yet implemented\n";
    return 1;
  default:
    haql::print_usage(argv[0], haql::Command::NONE);
    return 1;
  }
}
