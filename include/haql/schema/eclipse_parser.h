#ifndef HAQL_SCHEMA_ECLIPSE_PARSER_H
#define HAQL_SCHEMA_ECLIPSE_PARSER_H

#include "haql/schema/schema.h"
#include <stdexcept>
#include <string>
#include <vector>

namespace haql {

struct ParseError : public std::runtime_error {
  std::optional<size_t> line;
  explicit ParseError(const std::string& msg, std::optional<size_t> l = std::nullopt)
      : std::runtime_error(msg), line(l) {}
};

struct ParseResult {
  ReservoirModel model;
  std::vector<std::string> warnings;
};

ParseResult parse_eclipse_string(const std::string& content);
ParseResult parse_eclipse_file(const std::string& path);

// Utility for unit tests: strip comments and tokenize exposed for debugging
std::string strip_eclipse_comments(const std::string& input);
std::vector<std::string> tokenize_eclipse(const std::string& cleaned);
std::vector<std::string> expand_repeats(const std::vector<std::string>& raw);

} // namespace haql

#endif // HAQL_SCHEMA_ECLIPSE_PARSER_H
