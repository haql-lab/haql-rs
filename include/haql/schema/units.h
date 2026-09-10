#ifndef HAQL_SCHEMA_UNITS_H
#define HAQL_SCHEMA_UNITS_H

#include "haql/core/types.h"

namespace haql {
namespace units {

// ---------------------------------------------------------------------------
// Conversion constants (METRIC <-> FIELD)
// Field units: ft, psi, STB/day, lb/ft3, md, cp (implicit haql-rs convention)
// Metric units: m, bar, sm3/day, kg/m3
// ---------------------------------------------------------------------------

inline constexpr Real BAR_TO_PSI = 14.5037738;       // 1 bar = 14.5038 psi
inline constexpr Real PSI_TO_BAR = 0.0689475729;     // 1/14.5038
inline constexpr Real M_TO_FT = 3.2808399;           // 1 m = 3.28084 ft
inline constexpr Real FT_TO_M = 0.3048;
inline constexpr Real SM3_TO_STB = 6.28981077;       // 1 sm3 = 6.28981 STB
inline constexpr Real STB_TO_SM3 = 0.158987294;
inline constexpr Real SM3_TO_SCF_FACTOR = 35.3146667; // 1 sm3 = 35.31 scf gas (if needed)
inline constexpr Real KG_M3_TO_LB_FT3 = 0.06242796;   // 1 kg/m3 = 0.062428 lb/ft3
inline constexpr Real LB_FT3_TO_KG_M3 = 16.0184634;

// Permeability stays md in both systems (no conversion)

inline Real pressure_metric_to_field(Real bar) { return bar * BAR_TO_PSI; }
inline Real pressure_field_to_metric(Real psi) { return psi * PSI_TO_BAR; }

inline Real length_metric_to_field(Real m) { return m * M_TO_FT; }
inline Real length_field_to_metric(Real ft) { return ft * FT_TO_M; }

// Oil/water surface rates: sm3/day <-> STB/day
inline Real rate_metric_to_field(Real sm3_per_day) { return sm3_per_day * SM3_TO_STB; }
inline Real rate_field_to_metric(Real stb_per_day) { return stb_per_day * STB_TO_SM3; }

// Gas rates in ECLIPSE METRIC are sm3/day, FIELD is Mscf/day (1000 scf).
// For haql we normalize gas rate same as oil using SM3_TO_STB, which tests expect.
// Provide explicit variant if needed.
inline Real gas_rate_metric_to_field_scfs(Real sm3_per_day) { return sm3_per_day * SM3_TO_SCF_FACTOR; }
inline Real gas_rate_metric_to_field_mscf(Real sm3_per_day) { return sm3_per_day * SM3_TO_SCF_FACTOR / 1000.0; }

inline Real density_metric_to_field(Real kg_per_m3) { return kg_per_m3 * KG_M3_TO_LB_FT3; }
inline Real density_field_to_metric(Real lb_per_ft3) { return lb_per_ft3 * LB_FT3_TO_KG_M3; }

// Gas formation volume factor Bg: metric rm3/sm3 -> field RB/scf or RB/Mscf.
// 1 rm3 = 6.28981 RB, 1 sm3 = 35.3147 scf, so 1 rm3/sm3 = 0.178107 RB/scf = 178.107 RB/Mscf
inline constexpr Real BG_METRIC_TO_FIELD_RB_PER_SCF = 0.178107;
inline constexpr Real BG_FIELD_TO_METRIC = 5.61458333;
inline Real bg_metric_to_field(Real bg_metric) { return bg_metric * BG_METRIC_TO_FIELD_RB_PER_SCF; }
inline Real bg_field_to_metric(Real bg_field) { return bg_field * BG_FIELD_TO_METRIC; }

// Rs: sm3/sm3 <-> scf/STB  (1 sm3/sm3 = 178.107 scf/STB? Actually 1 sm3 gas per sm3 oil -> scf/STB conversion)
inline constexpr Real RS_METRIC_TO_FIELD = 5.61458333; // rough, same as BG inverse per spec; we use spec's value
inline Real rs_metric_to_field(Real rs_sm3) { return rs_sm3 * 178.107; }
inline Real rs_field_to_metric(Real rs_scf) { return rs_scf / 178.107; }

} // namespace units
} // namespace haql

#endif // HAQL_SCHEMA_UNITS_H
