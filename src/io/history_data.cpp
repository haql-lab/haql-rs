#include "haql/io/history_data.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace haql {

static inline std::string trim(const std::string& s) {
  size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b-1]))) --b;
  return s.substr(a, b-a);
}

static std::vector<std::string> split_csv_line(const std::string& line) {
  std::vector<std::string> out;
  std::string cur;
  bool in_quotes = false;
  for (size_t i = 0; i < line.size(); ++i) {
    char c = line[i];
    if (c == '"') {
      if (in_quotes && i+1 < line.size() && line[i+1]=='"') {
        cur.push_back('"');
        ++i;
      } else {
        in_quotes = !in_quotes;
      }
    } else if (c == ',' && !in_quotes) {
      out.push_back(cur);
      cur.clear();
    } else {
      cur.push_back(c);
    }
  }
  out.push_back(cur);
  return out;
}

std::vector<HistoryObservation> parse_history_data(const std::string& path, Real t_max) {
  std::ifstream f(path);
  if (!f) {
    throw std::runtime_error("history-data: cannot open file: " + path);
  }
  std::string line;
  // read header
  if (!std::getline(f, line)) {
    throw std::runtime_error("history-data: empty file: " + path);
  }
  // Strip BOM if present
  if (line.size() >= 3 && static_cast<unsigned char>(line[0])==0xEF && static_cast<unsigned char>(line[1])==0xBB && static_cast<unsigned char>(line[2])==0xBF) {
    line = line.substr(3);
  }
  auto header = split_csv_line(line);
  for (auto& h : header) h = trim(h);
  // Expect exactly 7 columns
  const std::vector<std::string> expected = {"well_id","t","x","y","rate_oil","rate_gas","bhp_psi"};
  if (header.size() != expected.size()) {
    throw std::runtime_error("history-data: header must have 7 columns well_id,t,x,y,rate_oil,rate_gas,bhp_psi (got " + std::to_string(header.size()) + ") at row 1");
  }
  for (size_t i=0;i<expected.size();++i) {
    std::string a = header[i];
    std::string b = expected[i];
    // case-insensitive compare
    std::transform(a.begin(), a.end(), a.begin(), ::tolower);
    std::transform(b.begin(), b.end(), b.begin(), ::tolower);
    if (a != b) {
      throw std::runtime_error("history-data: header mismatch at column " + std::to_string(i+1) + ": expected '" + expected[i] + "' got '" + header[i] + "' at row 1");
    }
  }

  std::vector<HistoryObservation> out;
  // Duplicate key is (well_id, t_numeric) — numeric equality so "10" and "10.0" collide.
  std::unordered_set<std::string> seen; // well_id + "|" + hex bits of double t
  int row_num = 1;
  bool has_data = false;
  while (std::getline(f, line)) {
    ++row_num;
    // skip empty lines? Consider them malformed? For now skip purely empty/whitespace lines
    std::string trimmed = trim(line);
    if (trimmed.empty()) continue;
    // handle CRLF
    if (!line.empty() && line.back()=='\r') line.pop_back();
    auto cols = split_csv_line(line);
    if (cols.size() != 7) {
      throw std::runtime_error("history-data: malformed row " + std::to_string(row_num) + ": expected 7 columns, got " + std::to_string(cols.size()));
    }
    for (auto& c : cols) c = trim(c);
    HistoryObservation obs;
    obs.well_id = cols[0];
    if (obs.well_id.empty()) {
      throw std::runtime_error("history-data: malformed row " + std::to_string(row_num) + ": well_id cannot be empty");
    }
    // parse t, x, y
    try {
      obs.t = std::stod(cols[1]);
    } catch (...) {
      throw std::runtime_error("history-data: malformed row " + std::to_string(row_num) + ": invalid t '" + cols[1] + "'");
    }
    try {
      obs.x = std::stod(cols[2]);
    } catch (...) {
      throw std::runtime_error("history-data: malformed row " + std::to_string(row_num) + ": invalid x '" + cols[2] + "'");
    }
    try {
      obs.y = std::stod(cols[3]);
    } catch (...) {
      throw std::runtime_error("history-data: malformed row " + std::to_string(row_num) + ": invalid y '" + cols[3] + "'");
    }
    // validation
    if (!(obs.t >= 0.0 && obs.t <= t_max)) {
      throw std::runtime_error("history-data: row " + std::to_string(row_num) + ": t=" + std::to_string(obs.t) + " outside [0, " + std::to_string(t_max) + "]");
    }
    if (!(obs.x >= 0.0 && obs.x <= 1.0)) {
      throw std::runtime_error("history-data: row " + std::to_string(row_num) + ": x=" + std::to_string(obs.x) + " outside [0,1]");
    }
    if (!(obs.y >= 0.0 && obs.y <= 1.0)) {
      throw std::runtime_error("history-data: row " + std::to_string(row_num) + ": y=" + std::to_string(obs.y) + " outside [0,1]");
    }
    // duplicate check — numeric t so "10" == "10.0"
    {
      uint64_t bits = 0;
      static_assert(sizeof(Real) == sizeof(double) || sizeof(Real) == 4, "Real size");
      double t_d = static_cast<double>(obs.t);
      std::memcpy(&bits, &t_d, sizeof(bits));
      std::string dup_key = obs.well_id + "|" + std::to_string(bits);
      if (seen.find(dup_key) != seen.end()) {
        throw std::runtime_error("history-data: row " + std::to_string(row_num) + ": duplicate (well_id,t) pair '" + obs.well_id + "," + cols[1] + "'");
      }
      seen.insert(dup_key);
    }

    // parse optional fields: blank means no observation
    auto parse_opt = [&](const std::string& s, const char* field_name, int rnum) -> std::optional<Real> {
      if (s.empty()) return std::nullopt;
      try {
        size_t idx=0;
        double v = std::stod(s, &idx);
        if (idx != s.size()) throw std::invalid_argument("trailing");
        if (!std::isfinite(v)) throw std::invalid_argument("non-finite");
        return static_cast<Real>(v);
      } catch (...) {
        throw std::runtime_error("history-data: row " + std::to_string(rnum) + ": invalid " + std::string(field_name) + " '" + s + "'");
      }
    };
    obs.rate_oil = parse_opt(cols[4], "rate_oil", row_num);
    obs.rate_gas = parse_opt(cols[5], "rate_gas", row_num);
    obs.bhp_psi = parse_opt(cols[6], "bhp_psi", row_num);

    if (!obs.rate_oil && !obs.rate_gas && !obs.bhp_psi) {
      throw std::runtime_error("history-data: row " + std::to_string(row_num) + ": at least one of rate_oil,rate_gas,bhp_psi must be non-blank");
    }

    out.push_back(std::move(obs));
    has_data = true;
  }

  if (!has_data) {
    throw std::runtime_error("history-data: empty file or header only (no data rows): " + path);
  }

  return out;
}

} // namespace haql
