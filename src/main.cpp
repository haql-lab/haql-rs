/// ────────────────────────────────────────────────────────────────────────
/// haql — Reservoir Physics-Informed Neural Network
/// ────────────────────────────────────────────────────────────────────────

#include "haql/cli/cli.h"
#include "haql/cli/predict.h"
#include "haql/cli/run.h"
#include "haql/cli/status.h"
#include "haql/cli/validate.h"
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
    return haql::cmd_validate(args);
  case haql::Command::PREDICT:
    return haql::cmd_predict(args);
  case haql::Command::CHAT:
    return haql::cmd_chat();
  case haql::Command::STATUS:
    return haql::cmd_status(args);
  default:
    haql::print_usage(argv[0], haql::Command::NONE);
    return 1;
  }
}
