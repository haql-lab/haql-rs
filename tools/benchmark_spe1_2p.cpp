#include "haql/cli/cli.h"
#include "haql/cli/run.h"

int main(int argc, char* argv[]) {
  auto args = haql::parse_args(argc, argv);
  if (args.cmd == haql::Command::NONE)
    args.cmd = haql::Command::RUN;
  return haql::cmd_run(args);
}
