#ifndef HAQL_CLI_ECLIPSE_BRIDGE_H
#define HAQL_CLI_ECLIPSE_BRIDGE_H

#include "haql/cli/cli.h"
#include <string>
#include <vector>

namespace haql {

struct EclipseImportResult {
  bool ok{false};
  std::string error;
  std::vector<std::string> parser_warnings;
  std::vector<std::string> serializer_warnings;
  std::vector<std::string> unmapped;
  std::string title;
  std::string units_str;
};

// Applies --from-eclipse file to args (explicit flags override file).
// Returns result with warnings/unmapped for printing BEFORE training.
// On parse failure, ok=false and error is set; caller should exit non-zero
// and NOT fall back to defaults.
EclipseImportResult apply_eclipse_file(ParsedArgs& args);

} // namespace haql

#endif // HAQL_CLI_ECLIPSE_BRIDGE_H
