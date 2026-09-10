#ifndef HAQL_SCHEMA_CLI_SERIALIZER_H
#define HAQL_SCHEMA_CLI_SERIALIZER_H

#include "haql/schema/schema.h"
#include <string>
#include <vector>

namespace haql {

struct SerializeResult {
  std::vector<std::string> args;      // flat list: ["--perm","215",...]
  std::vector<std::string> warnings;
  std::vector<std::string> unmapped;  // data that could not be mapped
};

using HaqlCliArgs = SerializeResult;

SerializeResult to_haql_cli(const ReservoirModel& model);

// helpers exposed for testing
std::pair<Real, Real> grid_to_normalized(const Grid& grid, size_t i, size_t j);

} // namespace haql

#endif // HAQL_SCHEMA_CLI_SERIALIZER_H
