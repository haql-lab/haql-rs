#include "haql/io/csv.h"
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace haql {

Tensor read_csv(const std::string& path, char delim, Index skip_lines) {
  std::ifstream file(path);
  if (!file.is_open()) {
    throw std::runtime_error("read_csv: cannot open file: " + path);
  }

  std::string line;
  // Skip header lines.
  for (Index i = 0; i < skip_lines; ++i) {
    if (!std::getline(file, line)) {
      throw std::runtime_error("read_csv: file has fewer lines than skip_lines");
    }
  }

  std::vector<std::vector<Real>> rows;

  while (std::getline(file, line)) {
    // Skip empty lines.
    if (line.empty()) continue;

    std::stringstream ss(line);
    std::string token;
    std::vector<Real> row;

    while (std::getline(ss, token, delim)) {
      // Trim whitespace.
      token.erase(0, token.find_first_not_of(" \t\r\n"));
      token.erase(token.find_last_not_of(" \t\r\n") + 1);
      if (token.empty()) {
        throw std::runtime_error("read_csv: empty field in line: " + line);
      }
      try {
        row.push_back(std::stod(token));
      } catch (const std::exception& e) {
        throw std::runtime_error(
          "read_csv: failed to parse number '" + token + "' in line: " + line);
      }
    }

    if (!row.empty()) {
      if (!rows.empty() && row.size() != rows[0].size()) {
        throw std::runtime_error(
          "read_csv: inconsistent column count at line: " + line);
      }
      rows.push_back(std::move(row));
    }
  }

  if (rows.empty()) {
    return Tensor({0, 0});
  }

  return tensor_from_vectors(rows);
}

void write_csv(const Tensor& data, const std::string& path, char delim) {
  if (data.ndim() != 2) {
    throw std::invalid_argument("write_csv: data must be 2-D");
  }

  std::ofstream file(path);
  if (!file.is_open()) {
    throw std::runtime_error("write_csv: cannot open file: " + path);
  }

  Index nrows = data.shape(0);
  Index ncols = data.shape(1);

  for (Index i = 0; i < nrows; ++i) {
    for (Index j = 0; j < ncols; ++j) {
      if (j > 0) file << delim;
      file << data.at(i, j);
    }
    file << "\n";
  }
}

} // namespace haql
