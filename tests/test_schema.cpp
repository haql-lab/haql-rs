#include "haql/schema/schema.h"
#include "haql/schema/eclipse_parser.h"
#include "haql/schema/cli_serializer.h"
#include "haql/schema/units.h"
#include <cmath>
#include <iostream>
#include <unordered_map>

using namespace haql;

int failures = 0;

#define CHECK(cond, msg) do { \
  if (!(cond)) { std::cerr << "FAIL: " << msg << " (" << __FILE__ << ":" << __LINE__ << ")\n"; ++failures; } \
  else { std::cout << "ok: " << msg << "\n"; } \
} while(0)

static std::unordered_map<std::string,std::string> args_to_map(const std::vector<std::string>& args) {
  std::unordered_map<std::string,std::string> m;
  for (size_t i=0;i+1<args.size();i+=2) m[args[i]] = args[i+1];
  return m;
}

static std::string lower_copy(const std::string& s) {
  std::string u=s;
  for (auto &c: u) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return u;
}

// ---------------------------------------------------------------------------
// Fixtures as raw strings (mirroring haql-schema/tests/fixtures/*.DATA)
// ---------------------------------------------------------------------------

static const char* MINIMAL_DATA = R"DATA(
TITLE
  'MINIMAL TEST' /

START
  1 JAN 2020 /

FIELD

DIMENS
  10 10 1 /

DX
  100*100 /

DY
  100*100 /

DZ
  100*10 /

PERMX
  100*215 /

PERMY
  100*215 /

PERMZ
  100*21.5 /

PORO
  100*0.242 /

PVTO
  300 1.100 0.80 /
  4000 1.200 0.70 /
 /

PVDG
  300 0.0015 0.015 /
  4000 0.0012 0.016 /
 /

SWOF
  0.2 0.0 1.0 0.0 /
  1.0 1.0 0.0 0.0 /
 /

EQUIL
  1000 4000 1500 0 1000 0 1 0 0 /

WELSPECS
  'INJ' 'G1' 1 1 1000 'WATER' /
  'PROD' 'G1' 10 10 1000 'OIL' /
 /

COMPDAT
  'INJ' 1 1 1 1 'OPEN' 0 100 /
  'PROD' 10 10 1 1 'OPEN' 0 100 /
 /

WCONINJE
  'INJ' 'WATER' 'OPEN' 'RATE' 10000 /
 /

WCONPROD
  'PROD' 'OPEN' 'ORAT' 20000 0 0 0 0 1000 /
 /

TSTEP
  10 20 30 /

END
)DATA";

static const char* METRIC_DATA = R"DATA(
TITLE
  'METRIC TEST' /

START
  15 JUN 2021 /

METRIC

DIMENS
  10 10 1 /

DX
  100*30.48 /

DY
  100*30.48 /

DZ
  100*3.048 /

PERMX
  100*215 /

PERMY
  100*215 /

PERMZ
  100*21.5 /

PORO
  100*0.242 /

PVTO
  20.6843 1.100 0.80 /
  275.79 1.200 0.70 /
 /

PVDG
  20.6843 0.0015 0.015 /
  275.79 0.0012 0.016 /
 /

SWOF
  0.2 0.0 1.0 0.0 /
  1.0 1.0 0.0 0.0 /
 /

EQUIL
  304.8 275.79 457.2 0 304.8 0 1 0 0 /

WELSPECS
  'INJ' 'G1' 1 1 304.8 'WATER' /
  'PROD' 'G1' 10 10 304.8 'OIL' /
 /

COMPDAT
  'INJ' 1 1 1 1 'OPEN' 0 100 /
  'PROD' 10 10 1 1 'OPEN' 0 100 /
 /

WCONINJE
  'INJ' 'WATER' 'OPEN' 'RATE' 1590.0 /
 /

WCONPROD
  'PROD' 'OPEN' 'ORAT' 3180.0 0 0 0 0 68.948 /
 /

TSTEP
  10 20 30 /
)DATA";

static const char* UNSUPPORTED_DATA = R"DATA(
TITLE
  'UNSUPPORTED TEST' /

FIELD

DIMENS
  5 5 1 /

DX
  25*100 /

DY
  25*100 /

DZ
  25*10 /

PERMX
  25*200 /

PORO
  25*0.2 /

AQUCT
  1 1000 100 1000 0.1 1e-5 3000 1 1 /
 /

EDIT

MULTX
  25*1.5 /

PVTO
  300 1.1 0.8 /
 /
SWOF
  0.2 0 1 0 /
  1 1 0 0 /
 /

EQUIL
  1000 4000 1500 0 1000 0 1 0 0 /

WELSPECS
  'INJ' 'G1' 1 1 1000 'WATER' /
  'PROD' 'G1' 5 5 1000 'OIL' /
 /

COMPDAT
  'INJ' 1 1 1 1 'OPEN' 0 100 /
  'PROD' 5 5 1 1 'OPEN' 0 100 /
 /

WCONINJE
  'INJ' 'WATER' 'OPEN' 'RATE' 5000 /
 /

WCONPROD
  'PROD' 'OPEN' 'ORAT' 10000 /
 /

TSTEP
  10 /
)DATA";

static const char* MALFORMED_DATA = R"DATA(
TITLE
  'MALFORMED' /

FIELD

DIMENS
  10 10 1 /
DX
  100*100 /
PERMX
  100*215
)DATA"; // truncated: missing slash and outer terminator

int main() {
  // ── Test 1: minimal valid file ───────────────────────────────────
  {
    try {
      auto res = parse_eclipse_string(MINIMAL_DATA);
      auto &m = res.model;
      CHECK(m.metadata.title == "MINIMAL TEST", "minimal title");
      CHECK(m.metadata.original_units == UnitSystem::Field, "minimal units FIELD");
      CHECK(m.metadata.units == UnitSystem::Field, "minimal canonical FIELD");
      CHECK(m.grid.nx==10 && m.grid.ny==10 && m.grid.nz==1, "minimal DIMENS 10 10 1");
      CHECK(m.grid.dx.size()==100, "minimal DX size 100");
      CHECK(m.grid.dy.size()==100, "minimal DY size 100");
      CHECK(m.grid.dz.size()==100, "minimal DZ size 100");
      CHECK(std::abs(m.grid.dx[0]-100.0) < 1e-6, "minimal DX first 100 ft");
      CHECK(std::abs(m.rock_properties.permx[0]-215.0) < 1e-6, "minimal PERMX 215");
      CHECK(std::abs(m.rock_properties.poro[0]-0.242) < 1e-6, "minimal PORO 0.242");
      CHECK(m.wells.size()==2, "minimal 2 wells");
      // TSTEP 10 20 30 => 3 steps, total 60
      CHECK(m.schedule.size()==3, "minimal schedule 3 TSTEPs");
      CHECK(std::abs(m.total_time() - 60.0) < 1e-6, "minimal total_time 60");
      // start date
      CHECK(m.metadata.start_date.has_value(), "minimal has start_date");
      if (m.metadata.start_date) {
        CHECK(m.metadata.start_date->day==1 && m.metadata.start_date->month==1 && m.metadata.start_date->year==2020, "minimal start_date 1 JAN 2020");
      }
    } catch (const std::exception& e) {
      CHECK(false, std::string("minimal file should parse, got: ") + e.what());
    }
  }

  // ── Test 2: METRIC conversion to FIELD ──────────────────────────────
  {
    try {
      auto res = parse_eclipse_string(METRIC_DATA);
      auto &m = res.model;
      CHECK(m.metadata.original_units==UnitSystem::Metric, "metric original_units METRIC");
      CHECK(m.metadata.units==UnitSystem::Field, "metric canonical must be FIELD");
      // DX 30.48 m -> 100 ft
      CHECK(std::abs(m.grid.dx[0]-100.0) < 1e-2, std::string("DX conversion failed: got ") + std::to_string(m.grid.dx[0]));
      CHECK(std::abs(m.grid.dy[0]-100.0) < 1e-2, "DY conversion 100 ft");
      CHECK(std::abs(m.grid.dz[0]-10.0) < 1e-2, "DZ conversion 10 ft");
      auto pi = m.datum_pressure();
      CHECK(pi.has_value(), "metric pi exists");
      if (pi) CHECK(std::abs(*pi - 4000.0) < 5.0, std::string("datum pressure conversion failed: got ") + std::to_string(*pi));
      // PVTO pressure 20.6843 bar -> 300 psi
      CHECK(!m.fluid_properties.pvto.empty(), "metric pvto exists");
      if (!m.fluid_properties.pvto.empty() && !m.fluid_properties.pvto[0].rows.empty()) {
        Real p0 = m.fluid_properties.pvto[0].rows[0].pressure;
        CHECK(std::abs(p0 - 300.0) < 2.0, std::string("PVTO pressure conversion failed: got ") + std::to_string(p0));
      }
      // Rate 1590 sm3/day -> ~10000 STB/day
      Real inj_rate = -1;
      for (auto &s: m.schedule) for (auto &c: s.controls) if (c.injector_type) { if (c.rate) inj_rate = *c.rate; }
      CHECK(inj_rate > 0, "metric inj rate found");
      if (inj_rate>0) CHECK(std::abs(inj_rate - 10000.0) < 50.0, std::string("rate conversion failed: got ") + std::to_string(inj_rate));
      Real prod_rate=-1;
      for (auto &s: m.schedule) for (auto &c: s.controls) if (!c.injector_type && c.control==ControlType::Rate && c.rate) { prod_rate=*c.rate; break; }
      CHECK(prod_rate>0, "metric prod rate found");
      if (prod_rate>0) CHECK(std::abs(prod_rate - 20000.0) < 100.0, std::string("prod rate conversion failed: got ") + std::to_string(prod_rate));
      CHECK(std::abs(m.initial_conditions.equil[0].datum_depth - 1000.0) < 1.0, "datum depth conversion 304.8m->1000ft");
    } catch (const std::exception& e) {
      CHECK(false, std::string("metric file should parse, got: ") + e.what());
    }
  }

  // ── Test 3: explicit unit conversion table (not inline ad-hoc) ───────
  {
    using namespace units;
    CHECK(std::abs(pressure_metric_to_field(1.0) - 14.5037738) < 1e-6, "BAR_TO_PSI 1 bar");
    CHECK(std::abs(pressure_field_to_metric(14.5037738) - 1.0) < 1e-6, "PSI_TO_BAR inverse");
    CHECK(std::abs(length_metric_to_field(1.0) - 3.2808399) < 1e-6, "M_TO_FT");
    CHECK(std::abs(length_field_to_metric(3.2808399) - 1.0) < 1e-6, "FT_TO_M inverse");
    CHECK(std::abs(rate_metric_to_field(1.0) - 6.28981077) < 1e-6, "SM3_TO_STB");
    CHECK(std::abs(rate_field_to_metric(6.28981077) - 1.0) < 1e-6, "STB_TO_SM3 inverse");
    CHECK(std::abs(density_metric_to_field(1000.0) - 62.42796) < 1e-4, "KG_M3_TO_LB_FT3");
    // Hand-computed checks Matching fixtures:
    CHECK(std::abs(length_metric_to_field(30.48) - 100.0) < 0.01, "hand 30.48m -> 100ft");
    CHECK(std::abs(pressure_metric_to_field(275.79) - 4000.0) < 1.0, "hand 275.79 bar -> 4000 psi");
    CHECK(std::abs(pressure_metric_to_field(20.6843) - 300.0) < 0.5, "hand 20.6843 bar -> 300 psi");
    CHECK(std::abs(rate_metric_to_field(1590.0) - 10000.0) < 1.0, "hand 1590 sm3 -> 10000 STB");
    CHECK(std::abs(rate_metric_to_field(3180.0) - 20000.0) < 2.0, "hand 3180 sm3 -> 20000 STB");
  }

  // ── Test 4: unsupported keyword warns not crash ─────────────────────
  {
    try {
      auto res = parse_eclipse_string(UNSUPPORTED_DATA);
      CHECK(!res.warnings.empty(), "unsupported should have warnings");
      std::string w = lower_copy(res.warnings[0]);
      for (auto &s: res.warnings) w += " " + lower_copy(s);
      CHECK(w.find("aquct") != std::string::npos || w.find("multx") != std::string::npos || w.find("edit") != std::string::npos, std::string("warnings should name unsupported keywords, got: ") + w);
      CHECK(res.model.grid.nx==5, "unsupported still has core DIMENS 5");
      CHECK(res.model.wells.size()==2, "unsupported still has 2 wells");
    } catch (const std::exception& e) {
      CHECK(false, std::string("unsupported file should still parse, got error: ") + e.what());
    }
  }

  // ── Test 5: malformed / truncated file → clear error, not crash/UB ─
  {
    bool threw=false;
    try {
      auto res = parse_eclipse_string(MALFORMED_DATA);
      (void)res;
    } catch (const ParseError& e) {
      threw=true;
      std::string msg = lower_copy(e.what());
      CHECK(msg.find("missing")!=std::string::npos || msg.find("truncated")!=std::string::npos || msg.find("terminator")!=std::string::npos || msg.find("expected")!=std::string::npos, std::string("error message should be clear and mention missing terminator, got: ") + e.what());
    } catch (const std::exception& e) {
      threw=true;
      std::string msg = lower_copy(e.what());
      CHECK(msg.find("missing")!=std::string::npos || msg.find("truncated")!=std::string::npos || msg.find("terminator")!=std::string::npos, std::string("malformed error should mention terminator, got: ") + e.what());
    }
    CHECK(threw, "malformed file should throw");
  }

  // ── Test 6: missing DIMENS → error ─────────────────────────────────
  {
    const char* no_dimens = R"DATA(
TITLE 'NO DIMENS' /
FIELD
DX 100*100 /
)DATA";
    bool threw=false;
    try { parse_eclipse_string(no_dimens); } catch (const std::exception& e) {
      threw=true;
      CHECK(std::string(e.what()).find("DIMENS")!=std::string::npos, "missing DIMENS error mentions DIMENS");
    }
    CHECK(threw, "missing DIMENS should error");
  }

  // ── Test 7: repeat syntax expansion ──────────────────────────────────
  {
    const char* repeat = R"DATA(
TITLE 'REPEAT' /
FIELD
DIMENS 2 2 1 /
DX 4*50 /
DY 4*60 /
DZ 4*10 /
PERMX 4*100 /
PORO 4*0.2 /
PVTO 300 1.1 0.8 /
 /
SWOF 0 0 1 0 / 1 1 0 0 / /
EQUIL 1000 3000 1500 0 1000 0 1 0 0 /
WELSPECS 'INJ' 'G1' 1 1 1000 'WATER' / 'PROD' 'G1' 2 2 1000 'OIL' / /
COMPDAT 'INJ' 1 1 1 1 'OPEN' 0 100 / 'PROD' 2 2 1 1 'OPEN' 0 100 / /
WCONINJE 'INJ' 'WATER' 'OPEN' 'RATE' 1000 / /
WCONPROD 'PROD' 'OPEN' 'ORAT' 2000 / /
TSTEP 10 /
)DATA";
    try {
      auto res = parse_eclipse_string(repeat);
      CHECK(res.model.grid.dx.size()==4, "repeat DX size 4");
      CHECK(std::abs(res.model.grid.dx[0]-50.0)<1e-6, "repeat DX[0] 50");
      CHECK(std::abs(res.model.grid.dx[3]-50.0)<1e-6, "repeat DX[3] 50");
      CHECK(std::abs(res.model.rock_properties.permx[2]-100.0)<1e-6, "repeat PERMX 100");
    } catch (const std::exception& e) {
      CHECK(false, std::string("repeat syntax should parse, got: ")+e.what());
    }
  }

  // ── Test 8: round-trip minimal → haql CLI ────────────────────────────
  {
    try {
      auto res = parse_eclipse_string(MINIMAL_DATA);
      auto ser = to_haql_cli(res.model);
      auto map = args_to_map(ser.args);
      CHECK(map.find("--perm")!=map.end(), "roundtrip has --perm");
      if (map.find("--perm")!=map.end()) {
        double perm = std::stod(map["--perm"]);
        CHECK(std::abs(perm-215.0)<1e-6, std::string("perm mismatch: got ")+std::to_string(perm));
      }
      CHECK(map.find("--phi")!=map.end(), "roundtrip has --phi");
      if (map.find("--phi")!=map.end()) {
        double phi = std::stod(map["--phi"]);
        CHECK(std::abs(phi-0.242)<1e-6, std::string("phi mismatch: got ")+std::to_string(phi));
      }
      CHECK(map.find("--pi")!=map.end(), "roundtrip has --pi");
      if (map.find("--pi")!=map.end()) {
        double pi = std::stod(map["--pi"]);
        CHECK(std::abs(pi-4000.0)<1e-6, std::string("pi mismatch: got ")+std::to_string(pi));
      }
      CHECK(map.find("--inj")!=map.end(), "roundtrip has --inj");
      if (map.find("--inj")!=map.end()) {
        double inj = std::stod(map["--inj"]);
        CHECK(std::abs(inj-10000.0)<1e-6, std::string("inj mismatch: got ")+std::to_string(inj));
      }
      CHECK(map.find("--prod")!=map.end(), "roundtrip has --prod");
      if (map.find("--prod")!=map.end()) {
        double prod = std::stod(map["--prod"]);
        CHECK(std::abs(prod-20000.0)<1e-6, std::string("prod mismatch: got ")+std::to_string(prod));
      }
      // well locations: 10x10 grid, INJ at 1,1 -> (0.05,0.05), PROD at 10,10 -> (0.95,0.95)
      CHECK(map.find("--x-inj")!=map.end(), "roundtrip has --x-inj");
      CHECK(map.find("--y-inj")!=map.end(), "roundtrip has --y-inj");
      CHECK(map.find("--x-prod")!=map.end(), "roundtrip has --x-prod");
      CHECK(map.find("--y-prod")!=map.end(), "roundtrip has --y-prod");
      if (map.find("--x-inj")!=map.end()) {
        double x_inj = std::stod(map["--x-inj"]);
        CHECK(std::abs(x_inj-0.05)<1e-6, std::string("x_inj mismatch: got ")+std::to_string(x_inj));
      }
      if (map.find("--y-inj")!=map.end()) {
        double y_inj = std::stod(map["--y-inj"]);
        CHECK(std::abs(y_inj-0.05)<1e-6, std::string("y_inj mismatch: got ")+std::to_string(y_inj));
      }
      if (map.find("--x-prod")!=map.end()) {
        double x_prod = std::stod(map["--x-prod"]);
        CHECK(std::abs(x_prod-0.95)<1e-6, std::string("x_prod mismatch: got ")+std::to_string(x_prod));
      }
      if (map.find("--y-prod")!=map.end()) {
        double y_prod = std::stod(map["--y-prod"]);
        CHECK(std::abs(y_prod-0.95)<1e-6, std::string("y_prod mismatch: got ")+std::to_string(y_prod));
      }
      CHECK(map.find("--tmax")!=map.end(), "roundtrip has --tmax");
      if (map.find("--tmax")!=map.end()) {
        double tmax = std::stod(map["--tmax"]);
        CHECK(std::abs(tmax-60.0)<1e-6, std::string("tmax mismatch: got ")+std::to_string(tmax));
      }
      // warnings/unmapped should mention fluid
      std::string combined;
      for (auto &s: ser.warnings) combined += " " + s;
      for (auto &s: ser.unmapped) combined += " " + s;
      std::string lc = lower_copy(combined);
      CHECK(lc.find("fluid")!=std::string::npos || lc.find("pvt")!=std::string::npos, "should warn about fluid unmapped");
    } catch (const std::exception& e) {
      CHECK(false, std::string("roundtrip minimal failed: ")+e.what());
    }
  }

  // ── Test 9: round-trip metric conversion preserved in CLI ───────────
  {
    try {
      auto res = parse_eclipse_string(METRIC_DATA);
      auto ser = to_haql_cli(res.model);
      auto map = args_to_map(ser.args);
      double perm = std::stod(map["--perm"]);
      CHECK(std::abs(perm-215.0)<1e-6, "metric roundtrip perm 215");
      double pi = std::stod(map["--pi"]);
      CHECK(std::abs(pi-4000.0)<5.0, std::string("metric pi after conversion should be ~4000, got ")+std::to_string(pi));
      double inj = std::stod(map["--inj"]);
      CHECK(std::abs(inj-10000.0)<50.0, std::string("metric inj conversion: got ")+std::to_string(inj));
      double tmax = std::stod(map["--tmax"]);
      CHECK(std::abs(tmax-60.0)<1e-6, "metric tmax 60");
    } catch (const std::exception& e) {
      CHECK(false, std::string("metric roundtrip failed: ")+e.what());
    }
  }

  // ── Test 10: serializer warns on multiple wells and time-varying ─────
  {
    const char* multi = R"DATA(
TITLE 'MULTI' /
FIELD
DIMENS 5 5 1 /
DX 25*100 /
DY 25*100 /
DZ 25*10 /
PERMX 25*100 /
PORO 25*0.2 /
PVTO 300 1.1 0.8 /
 /
SWOF 0 0 1 0 / 1 1 0 0 / /
EQUIL 1000 3000 1500 0 1000 0 1 0 0 /
WELSPECS 'INJ' 'G1' 1 1 1000 'WATER' / 'PROD1' 'G1' 5 5 1000 'OIL' / 'PROD2' 'G1' 3 3 1000 'OIL' / /
COMPDAT 'INJ' 1 1 1 1 'OPEN' 0 100 / 'PROD1' 5 5 1 1 'OPEN' 0 100 / 'PROD2' 3 3 1 1 'OPEN' 0 100 / /
WCONINJE 'INJ' 'WATER' 'OPEN' 'RATE' 5000 / /
WCONPROD 'PROD1' 'OPEN' 'ORAT' 10000 / 'PROD2' 'OPEN' 'ORAT' 8000 / /
TSTEP 10 /
TSTEP 20 /
)DATA";
    try {
      auto res = parse_eclipse_string(multi);
      auto ser = to_haql_cli(res.model);
      std::string combined;
      for (auto &s: ser.warnings) combined += "\n" + s;
      for (auto &s: ser.unmapped) combined += "\n" + s;
      std::string lc = lower_copy(combined);
      CHECK(lc.find("3 wells")!=std::string::npos || lc.find("multiple wells")!=std::string::npos || lc.find("ignoring")!=std::string::npos, std::string("should warn about multiple wells, got: ")+combined);
      auto map = args_to_map(ser.args);
      double tmax = std::stod(map["--tmax"]);
      CHECK(std::abs(tmax-30.0)<1e-6, std::string("tmax collapsed should be 30, got ")+std::to_string(tmax));
    } catch (const std::exception& e) {
      CHECK(false, std::string("multi-well test failed: ")+e.what());
    }
  }

  // ── Test 11: CLI args format matches existing haql flags ───────────
  {
    try {
      auto res = parse_eclipse_string(MINIMAL_DATA);
      auto ser = to_haql_cli(res.model);
      auto map = args_to_map(ser.args);
      // allowed flags are those accepted by haql-rs run (src/cli/cli.cpp)
      // --perm, --phi, --pi, --inj, --prod, --x-inj, --y-inj, --x-prod, --y-prod, --tmax
      for (auto &kv: map) {
        bool allowed = kv.first=="--perm"||kv.first=="--phi"||kv.first=="--pi"||kv.first=="--inj"||kv.first=="--prod"||kv.first=="--x-inj"||kv.first=="--y-inj"||kv.first=="--x-prod"||kv.first=="--y-prod"||kv.first=="--tmax";
        CHECK(allowed, std::string("unexpected flag ")+kv.first);
        double v = std::stod(kv.second);
        CHECK(std::isfinite(v), std::string("flag ")+kv.first+" value not finite");
      }
    } catch (const std::exception& e) {
      CHECK(false, std::string("cli format test failed: ")+e.what());
    }
  }

  // ── Test 12: corner-point detection warns ───────────────────────────
  {
    const char* corner = R"DATA(
TITLE 'CORNER' /
FIELD
DIMENS 2 2 1 /
COORD
  0 0 0 0 0 10 /
 /
ZCORN
  4*0 4*10 /
 /
DX 4*100 /
DY 4*100 /
DZ 4*10 /
PERMX 4*100 /
PORO 4*0.2 /
PVTO 300 1.1 0.8 / /
SWOF 0 0 1 0 / 1 1 0 0 / /
EQUIL 1000 3000 1500 0 1000 0 1 0 0 /
WELSPECS 'INJ' 'G1' 1 1 1000 'WATER' / /
COMPDAT 'INJ' 1 1 1 1 'OPEN' 0 100 / /
WCONINJE 'INJ' 'WATER' 'OPEN' 'RATE' 1000 / /
TSTEP 10 /
)DATA";
    try {
      auto res = parse_eclipse_string(corner);
      CHECK(res.model.grid.is_corner_point, "corner point flag set");
      std::string w; for (auto &s: res.warnings) w+=lower_copy(s)+" ";
      CHECK(w.find("corner")!=std::string::npos, "corner warning present");
      // serializer should also warn
      auto ser = to_haql_cli(res.model);
      std::string u; for (auto &s: ser.unmapped) u+=lower_copy(s)+" ";
      CHECK(u.find("corner")!=std::string::npos, "serializer corner unmapped");
    } catch (const std::exception& e) {
      CHECK(false, std::string("corner test failed: ")+e.what());
    }
  }

  // ── Test 13: TOPS parsing ───────────────────────────────────────────
  {
    const char* tops = R"DATA(
TITLE 'TOPS' /
FIELD
DIMENS 2 2 1 /
TOPS 4*1000 /
DX 4*100 /
DY 4*100 /
DZ 4*10 /
PERMX 4*100 /
PORO 4*0.2 /
PVTO 300 1.1 0.8 / /
SWOF 0 0 1 0 / 1 1 0 0 / /
EQUIL 1000 3000 1500 0 1000 0 1 0 0 /
WELSPECS 'INJ' 'G1' 1 1 1000 'WATER' / /
COMPDAT 'INJ' 1 1 1 1 'OPEN' 0 100 / /
WCONINJE 'INJ' 'WATER' 'OPEN' 'RATE' 1000 / /
TSTEP 10 /
)DATA";
    try {
      auto res = parse_eclipse_string(tops);
      CHECK(res.model.grid.tops.has_value(), "TOPS present");
      if (res.model.grid.tops) CHECK(res.model.grid.tops->size()==4, "TOPS size 4");
      CHECK(std::abs(res.model.grid.tops->at(0)-1000.0)<1e-6, "TOPS first 1000");
    } catch (const std::exception& e) {
      CHECK(false, std::string("TOPS test failed: ")+e.what());
    }
  }

  if (failures==0) std::cout << "All schema tests passed.\n";
  else std::cerr << failures << " test(s) FAILED.\n";
  return failures;
}
