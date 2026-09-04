#include "haql/io/csv.h"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace haql {

Tensor read_csv(const std::string& path, char delim, Index skip_lines) {
  namespace fs = std::filesystem;
  // ── Path sanitization ───────────────────────────────────────────────
  if (path.empty() || path.size() > 4096) {
    throw std::invalid_argument("read_csv: invalid path length");
  }
  if (path.find('\0') != std::string::npos) {
    throw std::invalid_argument("read_csv: path contains null byte");
  }
  // Reject obvious injection patterns
  if (path.find('\n') != std::string::npos || path.find('\r') != std::string::npos) {
    throw std::invalid_argument("read_csv: path contains line break");
  }
  try {
    auto st = fs::status(path);
    if (!fs::is_regular_file(st)) {
      throw std::runtime_error("read_csv: not a regular file: " + path);
    }
    auto fsize = fs::file_size(path);
    constexpr std::uintmax_t kMaxBytes = 20 * 1024 * 1024; // 20 MB
    if (fsize > kMaxBytes) {
      throw std::runtime_error("read_csv: file too large (" + std::to_string(fsize) + " > " + std::to_string(kMaxBytes) + "): " + path);
    }
  } catch (const std::filesystem::filesystem_error& e) {
    throw std::runtime_error(std::string("read_csv: filesystem error: ") + e.what());
  }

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
  constexpr std::size_t kMaxRows = 100000;
  constexpr std::size_t kMaxCols = 1024;
  constexpr std::size_t kMaxLine = 1 << 20; // 1 MB per line
  constexpr std::size_t kMaxToken = 256;

  while (std::getline(file, line)) {
    if (line.size() > kMaxLine) {
      throw std::runtime_error("read_csv: line too long (>" + std::to_string(kMaxLine) + ")");
    }
    // Skip empty lines.
    if (line.empty()) continue;
    // Guard against header injection / malformed headers
    if (line.size() > 0 && line[0] == '#') {
      // Allow but count as comment only if skip_lines handled; otherwise reject
      // For strict numeric CSV, treat as malformed
      throw std::runtime_error("read_csv: unexpected header/comment line: " + line.substr(0, 80));
    }

    std::stringstream ss(line);
    std::string token;
    std::vector<Real> row;
    if (rows.size() >= kMaxRows) {
      throw std::runtime_error("read_csv: too many rows (>" + std::to_string(kMaxRows) + ")");
    }

    while (std::getline(ss, token, delim)) {
      // Trim whitespace.
      token.erase(0, token.find_first_not_of(" \t\r\n"));
      token.erase(token.find_last_not_of(" \t\r\n") + 1);
      if (token.empty()) {
        throw std::runtime_error("read_csv: empty field in line: " + line.substr(0, 200));
      }
      if (token.size() > kMaxToken) {
        throw std::runtime_error("read_csv: token too long");
      }
      // Reject non-numeric injection (allow only [0-9eE+-\.])
      for (char c : token) {
        if (!( (c>='0'&&c<='9') || c=='.' || c=='-' || c=='+' || c=='e' || c=='E')) {
          throw std::runtime_error("read_csv: invalid character in numeric field '" + token + "'");
        }
      }
      try {
        Real v = std::stod(token);
        if (!std::isfinite(v)) {
          throw std::runtime_error("read_csv: non-finite value '" + token + "'");
        }
        if (std::abs(v) > 1e12) {
          // Permeability / pressure values beyond physical range
          throw std::runtime_error("read_csv: value out of physical range '" + token + "'");
        }
        row.push_back(v);
      } catch (const std::exception& e) {
        throw std::runtime_error(
          std::string("read_csv: failed to parse number '") + token + "' in line: " + line.substr(0,200) + " (" + e.what() + ")");
      }
      if (row.size() > kMaxCols) {
        throw std::runtime_error("read_csv: too many columns (>" + std::to_string(kMaxCols) + ")");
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
  if (path.empty() || path.size() > 4096) {
    throw std::invalid_argument("write_csv: invalid path length");
  }
  if (path.find('\0') != std::string::npos || path.find('\n') != std::string::npos) {
    throw std::invalid_argument("write_csv: path contains illegal character");
  }
  // Prevent directory traversal via parent canonicalization
  try {
    std::filesystem::path p(path);
    auto parent = p.parent_path();
    if (!parent.empty() && !std::filesystem::exists(parent)) {
      // Will be created by caller if needed, but reject ".." components
      for (auto& comp : parent) {
        if (comp == "..") throw std::invalid_argument("write_csv: path traversal not allowed");
      }
    }
  } catch (const std::invalid_argument&) { throw; }
  catch (...) {}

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
