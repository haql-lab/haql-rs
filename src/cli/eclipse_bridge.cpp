#include "haql/cli/eclipse_bridge.h"
#include "haql/schema/eclipse_parser.h"
#include "haql/schema/cli_serializer.h"
#include <iostream>

namespace haql {

EclipseImportResult apply_eclipse_file(ParsedArgs& args) {
  EclipseImportResult res;
  if (args.from_eclipse.empty()) {
    res.ok = true;
    return res;
  }
  ParseResult parsed;
  try {
    parsed = parse_eclipse_file(args.from_eclipse);
  } catch (const ParseError& e) {
    res.ok = false;
    res.error = e.what();
    return res;
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
    return res;
  }
  res.parser_warnings = parsed.warnings;
  res.title = parsed.model.metadata.title;
  res.units_str = (parsed.model.metadata.original_units == UnitSystem::Metric) ? "METRIC->FIELD" : "FIELD";
  // Serialize
  SerializeResult ser = to_haql_cli(parsed.model);
  res.serializer_warnings = ser.warnings;
  res.unmapped = ser.unmapped;

  // Apply serialized args unless explicitly set (precedence: flag > file)
  for (size_t i = 0; i + 1 < ser.args.size(); i += 2) {
    const std::string &k = ser.args[i];
    const std::string &v = ser.args[i+1];
    try {
      if (k == "--perm" && !args.perm_set) { args.permeability = std::stod(v); args.perm_set = true; }
      else if (k == "--phi" && !args.phi_set) { args.porosity = std::stod(v); args.phi_set = true; }
      else if (k == "--pi" && !args.pi_set) { args.p_init = std::stod(v); args.pi_set = true; }
      else if (k == "--inj" && !args.inj_set) { args.injector_rate = std::stod(v); args.inj_set = true; }
      else if (k == "--prod" && !args.prod_set) { args.producer_rate = std::stod(v); args.prod_set = true; }
      else if (k == "--tmax" && !args.tmax_set) { args.t_max = std::stod(v); args.tmax_set = true; }
      else if (k == "--x-inj" && !args.x_inj_set) { args.x_inj = std::stod(v); args.x_inj_set = true; }
      else if (k == "--y-inj" && !args.y_inj_set) { args.y_inj = std::stod(v); args.y_inj_set = true; }
      else if (k == "--x-prod" && !args.x_prod_set) { args.x_prod = std::stod(v); args.x_prod_set = true; }
      else if (k == "--y-prod" && !args.y_prod_set) { args.y_prod = std::stod(v); args.y_prod_set = true; }
    } catch (...) {
      // ignore conversion errors but keep warning
      res.serializer_warnings.push_back("could not apply serialized " + k + " " + v);
    }
  }
  res.ok = true;
  return res;
}

} // namespace haql
