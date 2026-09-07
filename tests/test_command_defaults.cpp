#include "haql/cli/cli.h"

#include <iostream>
#include <string>

using namespace haql;

int failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    ++failures;
  } else {
    std::cout << "ok: " << msg << "\n";
  }
}

int main() {
  // Bare `/run` runs with defaults — the label must state them explicitly.
  {
    const std::string label = describe_command_defaults("run");
    check(!label.empty(), "run defaults label non-empty");
    check(label.find("-e 200") != std::string::npos,
          "run defaults label shows -e 200");
    check(label.find("-n 2000") != std::string::npos,
          "run defaults label shows -n 2000");
    check(label.find("--boundary 200") != std::string::npos,
          "run defaults label shows --boundary 200");
    check(label.find("--initial 100") != std::string::npos,
          "run defaults label shows --initial 100");
  }
  {
    const std::string label = describe_command_defaults("predict");
    check(label.find("--x 0.5") != std::string::npos,
          "predict defaults label shows --x 0.5");
    check(label.find("--y 0.5") != std::string::npos,
          "predict defaults label shows --y 0.5");
    check(label.find("--t 100") != std::string::npos,
          "predict defaults label shows --t 100");
  }
  {
    const std::string label = describe_command_defaults("validate");
    check(label.find("--epochs 200") != std::string::npos,
          "validate defaults label shows --epochs 200");
  }
  // Unknown subcommand falls back to the run defaults (never empty output).
  {
    const std::string label = describe_command_defaults("bogus");
    check(!label.empty(), "unknown sub defaults label non-empty");
    check(label.find("-e 200") != std::string::npos,
          "unknown sub falls back to run defaults");
  }
  // The label tracks the ParsedArgs defaults (single source of truth).
  {
    const ParsedArgs d;
    const std::string label = describe_command_defaults("run");
    check(label.find(std::to_string(d.epochs)) != std::string::npos,
          "run label tracks ParsedArgs::epochs");
    check(label.find(std::to_string(d.interior)) != std::string::npos,
          "run label tracks ParsedArgs::interior");
  }

  if (failures == 0) {
    std::cout << "All command-defaults tests passed.\n";
  } else {
    std::cerr << failures << " command-defaults test(s) FAILED.\n";
  }
  return failures;
}
