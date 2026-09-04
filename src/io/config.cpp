#include "haql/io/config.h"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace haql {

void Config::load(const std::string& path) {
  namespace fs = std::filesystem;
  if (path.empty() || path.size() > 4096) {
    throw std::invalid_argument("Config::load: invalid path length");
  }
  if (path.find('\0') != std::string::npos || path.find('\n') != std::string::npos) {
    throw std::invalid_argument("Config::load: path contains illegal character");
  }
  try {
    auto st = fs::status(path);
    if (!fs::is_regular_file(st)) throw std::runtime_error("Config::load: not a regular file: " + path);
    auto fsize = fs::file_size(path);
    constexpr std::uintmax_t kMaxBytes = 1 * 1024 * 1024; // 1 MB
    if (fsize > kMaxBytes) throw std::runtime_error("Config::load: file too large");
  } catch (const std::filesystem::filesystem_error& e) {
    throw std::runtime_error(std::string("Config::load: filesystem error: ") + e.what());
  }
  std::ifstream file(path);
  if (!file.is_open()) {
    throw std::runtime_error("Config::load: cannot open: " + path);
  }

  std::string line;
  Index lineno = 0;
  constexpr std::size_t kMaxLines = 10000;
  constexpr std::size_t kMaxLineLen = 8192;
  constexpr std::size_t kMaxKeyLen = 256;
  constexpr std::size_t kMaxValLen = 4096;
  while (std::getline(file, line)) {
    ++lineno;
    if (lineno > kMaxLines) throw std::runtime_error("Config::load: too many lines");
    if (line.size() > kMaxLineLen) throw std::runtime_error("Config::load: line too long at " + std::to_string(lineno));
    // Strip leading/trailing whitespace.
    line.erase(0, line.find_first_not_of(" \t\r\n"));
    line.erase(line.find_last_not_of(" \t\r\n") + 1);

    // Skip empty lines and comments.
    if (line.empty() || line[0] == '#') continue;

    auto eq_pos = line.find('=');
    if (eq_pos == std::string::npos) {
      std::cerr << "Config warning: ignoring malformed line " << lineno
                << ": " << line.substr(0,200) << std::endl;
      continue;
    }

    std::string key = line.substr(0, eq_pos);
    std::string value = line.substr(eq_pos + 1);

    // Trim key.
    key.erase(0, key.find_first_not_of(" \t\r\n"));
    key.erase(key.find_last_not_of(" \t\r\n") + 1);

    // Trim value.
    value.erase(0, value.find_first_not_of(" \t\r\n"));
    value.erase(value.find_last_not_of(" \t\r\n") + 1);

    if (key.size() > kMaxKeyLen) throw std::runtime_error("Config::load: key too long at line " + std::to_string(lineno));
    if (value.size() > kMaxValLen) throw std::runtime_error("Config::load: value too long at line " + std::to_string(lineno));
    // Validate key chars: alnum + _ - . only
    for (char c : key) {
      if (!((c>='a'&&c<='z')||(c>='A'&&c<='Z')||(c>='0'&&c<='9')||c=='_'||c=='-'||c=='.')) {
        throw std::runtime_error("Config::load: invalid character in key '" + key + "'");
      }
    }

    store_[key] = value;
  }
}

bool Config::has(const std::string& key) const {
  return store_.count(key) > 0;
}

Real Config::get_real(const std::string& key, Real default_val) const {
  auto it = store_.find(key);
  if (it == store_.end()) return default_val;
  try {
    return std::stod(it->second);
  } catch (...) {
    throw std::runtime_error("Config: cannot parse key '" + key +
                             "' as Real: " + it->second);
  }
}

Index Config::get_index(const std::string& key, Index default_val) const {
  auto it = store_.find(key);
  if (it == store_.end()) return default_val;
  try {
    long long val = std::stoll(it->second);
    if (val < 0) {
      throw std::runtime_error("Config: key '" + key + "' cannot be negative");
    }
    return static_cast<Index>(val);
  } catch (...) {
    throw std::runtime_error("Config: cannot parse key '" + key +
                             "' as Index: " + it->second);
  }
}

std::string Config::get_string(const std::string& key,
                                const std::string& default_val) const {
  auto it = store_.find(key);
  if (it == store_.end()) return default_val;
  return it->second;
}

bool Config::get_bool(const std::string& key, bool default_val) const {
  auto it = store_.find(key);
  if (it == store_.end()) return default_val;
  std::string lower = it->second;
  std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
  if (lower == "true" || lower == "1" || lower == "yes") return true;
  if (lower == "false" || lower == "0" || lower == "no") return false;
  throw std::runtime_error("Config: cannot parse key '" + key +
                           "' as bool: " + it->second);
}

void Config::dump() const {
  for (const auto& [key, value] : store_) {
    std::cout << key << " = " << value << std::endl;
  }
}

} // namespace haql
