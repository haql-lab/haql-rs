#ifndef HAQL_IO_HISTORY_DATA_H
#define HAQL_IO_HISTORY_DATA_H

#include "haql/core/types.h"
#include <optional>
#include <string>
#include <vector>

namespace haql {

struct HistoryObservation {
  std::string well_id;
  Real t{0.0};
  Real x{0.0};
  Real y{0.0};
  std::optional<Real> rate_oil;
  std::optional<Real> rate_gas;
  std::optional<Real> bhp_psi;
};

std::vector<HistoryObservation> parse_history_data(const std::string& path, Real t_max);

} // namespace haql

#endif
