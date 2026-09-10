#ifndef HAQL_SCHEMA_SCHEMA_H
#define HAQL_SCHEMA_SCHEMA_H

#include "haql/core/types.h"
#include "haql/io/history_data.h"
#include <optional>
#include <string>
#include <vector>

namespace haql {

// ---------------------------------------------------------------------------
// Units and date
// ---------------------------------------------------------------------------

enum class UnitSystem {
  Field,
  Metric
};

enum class SourceFormat {
  Eclipse,
  Csv
};

struct Date {
  uint32_t day{1};
  uint32_t month{1};
  int32_t year{1970};

  Date() = default;
  Date(uint32_t d, uint32_t m, int32_t y) : day(d), month(m), year(y) {}
  static std::optional<Date> from_eclipse(uint32_t day, const std::string& month_str, int32_t year);
  std::string to_string() const;
  bool operator==(const Date& other) const {
    return day == other.day && month == other.month && year == other.year;
  }
  bool operator!=(const Date& other) const { return !(*this == other); }
};

// ---------------------------------------------------------------------------
// Metadata
// ---------------------------------------------------------------------------

struct Metadata {
  std::string title;
  std::optional<Date> start_date;
  std::string source_format{"ECLIPSE"};
  UnitSystem units{UnitSystem::Field};
  UnitSystem original_units{UnitSystem::Field};
};

// ---------------------------------------------------------------------------
// Grid
// ---------------------------------------------------------------------------

struct Grid {
  size_t nx{0};
  size_t ny{0};
  size_t nz{0};
  std::vector<Real> dx;
  std::vector<Real> dy;
  std::vector<Real> dz;
  std::optional<std::vector<Real>> tops;
  bool is_corner_point{false};

  size_t num_cells() const { return nx * ny * nz; }
  size_t num_columns() const { return nx * ny; }
};

// ---------------------------------------------------------------------------
// Rock
// ---------------------------------------------------------------------------

struct RockProperties {
  std::vector<Real> permx;
  std::vector<Real> permy;
  std::vector<Real> permz;
  std::vector<Real> poro;

  std::optional<Real> mean_permx() const;
  std::optional<Real> mean_permy() const;
  std::optional<Real> mean_poro() const;
};

// ---------------------------------------------------------------------------
// Fluids
// ---------------------------------------------------------------------------

struct PvtoRow {
  Real pressure{0}; // psia FIELD
  Real bo{0};       // RB/STB
  Real viscosity{0}; // cp
};

struct PvtoTable {
  Real rs{0}; // scf/STB
  std::vector<PvtoRow> rows;
};

struct PvdgRow {
  Real pressure{0}; // psia
  Real bg{0};       // RB/scf
  Real viscosity{0}; // cp
};

struct SwofRow {
  Real sw{0};
  Real krw{0};
  Real krow{0};
  Real pcow{0}; // psi
};

struct Density {
  Real oil{0};
  Real water{0};
  Real gas{0};
};

struct PvtPoint {
  Real pressure{0};
  Real bo{0};
  Real bg{0};
  Real rs{0};
  Real muo{0};
  Real mug{0};
};

struct FluidProperties {
  std::vector<PvtoTable> pvto;
  std::vector<PvtPoint> pvt_table;
  std::vector<PvdgRow> pvdg;
  std::vector<SwofRow> swof;
  std::vector<SwofRow> swfn;
  std::optional<Density> density;
  std::optional<Real> bubble_point;
};

// ---------------------------------------------------------------------------
// Initial conditions
// ---------------------------------------------------------------------------

struct Equil {
  Real datum_depth{0}; // ft TVD
  Real datum_pressure{0}; // psia
  Real owc_depth{0}; // ft
  Real owc_pcow{0}; // psi
  Real goc_depth{0}; // ft
  Real goc_pcog{0}; // psi
  Real rsvd{1};
  Real rvvd{1};
  int accuracy{0};
};

struct InitialConditions {
  std::vector<Equil> equil;
};

// ---------------------------------------------------------------------------
// Wells
// ---------------------------------------------------------------------------

enum class WellType {
  Injector,
  Producer,
  Unknown
};

enum class WellPhase {
  Oil,
  Water,
  Gas,
  Liquid,
  Unknown
};

WellPhase well_phase_from_string(const std::string& s);
std::string well_phase_to_string(WellPhase p);

enum class InjectedFluid {
  Water,
  Gas
};

struct Completion {
  size_t i{0}; // 1-indexed
  size_t j{0};
  size_t k1{0};
  size_t k2{0};
  std::string status{"OPEN"};
  std::optional<Real> transmissibility;
  std::optional<Real> wellbore_diameter;
  std::optional<Real> effective_kh;
  std::optional<Real> skin;
};

struct Well {
  std::string name;
  std::string group{"G1"};
  size_t head_i{0}; // 1-indexed
  size_t head_j{0};
  Real datum_depth{0}; // ft
  WellPhase phase{WellPhase::Unknown};
  WellType well_type{WellType::Unknown};
  std::vector<Completion> completions;
  std::optional<Real> bhp_depth;

  // Helpers for task sketch compatibility
  std::string id() const { return name; }
  Real x_normalized(const Grid& g) const;
  Real y_normalized(const Grid& g) const;
};

// ---------------------------------------------------------------------------
// Schedule
// ---------------------------------------------------------------------------

enum class ControlType {
  Rate,
  Bhp,
  Thp,
  Unknown
};

struct WellControl {
  std::string well_name;
  std::optional<std::string> injector_type; // WATER/GAS/OIL
  std::string status{"OPEN"};
  ControlType control{ControlType::Unknown};
  std::optional<Real> rate; // STB/day
  std::optional<Real> reservoir_rate;
  std::optional<Real> bhp; // psia
  std::optional<Real> thp;

  // Task sketch aliases
  std::string well_id() const { return well_name; }
  std::optional<Real> oil_rate_bbl_day() const { return rate; }
  std::optional<Real> bhp_psi() const { return bhp; }
};

struct ScheduleStep {
  Real start_day{0};
  Real duration_days{0};
  std::vector<WellControl> controls;
  size_t index{0};
};

// ---------------------------------------------------------------------------
// Top-level model
// ---------------------------------------------------------------------------

struct ReservoirModel {
  Metadata metadata;
  Grid grid;
  RockProperties rock_properties;
  FluidProperties fluid_properties;
  InitialConditions initial_conditions;
  std::vector<Well> wells;
  std::vector<ScheduleStep> schedule;
  std::optional<std::vector<HistoryObservation>> observed_data;

  std::optional<Real> mean_perm() const;
  std::optional<Real> mean_poro() const;
  std::optional<Real> datum_pressure() const;
  Real total_time() const;
};

// Provide alias for spec sketch naming
using RockProps = RockProperties;
using PvtEntry = PvtPoint;
using RelPermEntry = SwofRow;

} // namespace haql

#endif // HAQL_SCHEMA_SCHEMA_H
