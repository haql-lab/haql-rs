#include "haql/schema/schema.h"
#include <algorithm>
#include <cctype>

namespace haql {

std::optional<Date> Date::from_eclipse(uint32_t day, const std::string& month_str, int32_t year) {
  std::string m = month_str;
  std::transform(m.begin(), m.end(), m.begin(), ::toupper);
  uint32_t mon = 0;
  if (m == "JAN") mon = 1;
  else if (m == "FEB") mon = 2;
  else if (m == "MAR") mon = 3;
  else if (m == "APR") mon = 4;
  else if (m == "MAY") mon = 5;
  else if (m == "JUN" || m == "JUNE") mon = 6;
  else if (m == "JUL" || m == "JULY") mon = 7;
  else if (m == "AUG") mon = 8;
  else if (m == "SEP" || m == "SEPT") mon = 9;
  else if (m == "OCT") mon = 10;
  else if (m == "NOV") mon = 11;
  else if (m == "DEC") mon = 12;
  else return std::nullopt;
  return Date(day, mon, year);
}

std::string Date::to_string() const {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%02u-%02u-%04d", day, month, year);
  return std::string(buf);
}

std::optional<Real> RockProperties::mean_permx() const {
  if (permx.empty()) return std::nullopt;
  Real s = 0;
  for (auto v : permx) s += v;
  return s / static_cast<Real>(permx.size());
}
std::optional<Real> RockProperties::mean_permy() const {
  if (permy.empty()) return std::nullopt;
  Real s = 0;
  for (auto v : permy) s += v;
  return s / static_cast<Real>(permy.size());
}
std::optional<Real> RockProperties::mean_poro() const {
  if (poro.empty()) return std::nullopt;
  Real s = 0;
  for (auto v : poro) s += v;
  return s / static_cast<Real>(poro.size());
}

WellPhase well_phase_from_string(const std::string& s) {
  std::string u = s;
  std::transform(u.begin(), u.end(), u.begin(), ::toupper);
  if (u == "OIL") return WellPhase::Oil;
  if (u == "WATER") return WellPhase::Water;
  if (u == "GAS") return WellPhase::Gas;
  if (u == "LIQ" || u == "LIQUID") return WellPhase::Liquid;
  return WellPhase::Unknown;
}
std::string well_phase_to_string(WellPhase p) {
  switch (p) {
    case WellPhase::Oil: return "OIL";
    case WellPhase::Water: return "WATER";
    case WellPhase::Gas: return "GAS";
    case WellPhase::Liquid: return "LIQUID";
    default: return "UNKNOWN";
  }
}

Real Well::x_normalized(const Grid& g) const {
  if (g.nx == 0) return 0.05;
  Real x = (static_cast<Real>(head_i) - 0.5) / static_cast<Real>(g.nx);
  if (x < 0) x = 0;
  if (x > 1) x = 1;
  return x;
}
Real Well::y_normalized(const Grid& g) const {
  if (g.ny == 0) return 0.05;
  Real y = (static_cast<Real>(head_j) - 0.5) / static_cast<Real>(g.ny);
  if (y < 0) y = 0;
  if (y > 1) y = 1;
  return y;
}

std::optional<Real> ReservoirModel::mean_perm() const {
  auto m = rock_properties.mean_permx();
  if (m) return m;
  return rock_properties.mean_permy();
}
std::optional<Real> ReservoirModel::mean_poro() const {
  return rock_properties.mean_poro();
}
std::optional<Real> ReservoirModel::datum_pressure() const {
  if (!initial_conditions.equil.empty()) return initial_conditions.equil.front().datum_pressure;
  return std::nullopt;
}
Real ReservoirModel::total_time() const {
  Real s = 0;
  for (auto &step : schedule) s += step.duration_days;
  return s;
}

} // namespace haql
