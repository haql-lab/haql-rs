#include "haql/io/history_data.h"
#include <cstdio>
#include <fstream>
#include <iostream>

using namespace haql;

static int failures = 0;

#define CHECK(cond, msg) do { \
  if (!(cond)) { std::cerr << "FAIL: " << msg << "\n"; ++failures; } \
  else { std::cout << "ok: " << msg << "\n"; } \
} while(0)

static std::string write_tmp(const std::string& content) {
  static int ctr = 0;
  ++ctr;
  std::string path = "/tmp/haql_test_history_" + std::to_string(ctr) + ".csv";
  std::ofstream f(path);
  f << content;
  f.close();
  return path;
}

int main() {
  // ── valid file ───────────────────────────────────────────────────
  {
    auto p = write_tmp(
      "well_id,t,x,y,rate_oil,rate_gas,bhp_psi\n"
      "PROD-1,10,0.95,0.95,850.2,,3920.5\n"
      "PROD-1,20,0.95,0.95,812.1,,3854.0\n"
      "INJ-1,10,0.05,0.05,,120.5,5100.0\n");
    try {
      auto v = parse_history_data(p, 150.0);
      CHECK(v.size()==3, "valid file parses 3 rows");
      CHECK(v[0].well_id=="PROD-1" && v[0].t==10, "first row well_id/t");
      CHECK(v[0].rate_oil && !v[0].rate_gas && v[0].bhp_psi, "blank cells are nullopt not zero");
      CHECK(*v[0].rate_oil==850.2, "rate_oil value");
      CHECK(!v[0].rate_gas, "rate_gas blank");
      CHECK(*v[0].bhp_psi==3920.5, "bhp value");
      CHECK(v[1].rate_oil && *v[1].rate_oil==812.1, "second row rate");
      CHECK(v[2].rate_gas && *v[2].rate_gas==120.5, "third row gas");
    } catch (const std::exception& e) {
      CHECK(false, std::string("valid file should not throw: ") + e.what());
    }
    std::remove(p.c_str());
  }

  // ── malformed row / wrong column count → hard error naming row number ──
  {
    auto p = write_tmp(
      "well_id,t,x,y,rate_oil,rate_gas,bhp_psi\n"
      "PROD-1,10,0.95,0.95,850.2,3920.5\n");
    bool threw=false;
    try { parse_history_data(p, 150.0); } catch (const std::exception& e) {
      threw=true;
      std::string msg=e.what();
      CHECK(msg.find("row 2")!=std::string::npos, "malformed row error names row 2");
      CHECK(msg.find("7 columns")!=std::string::npos || msg.find("expected 7")!=std::string::npos, "malformed mentions column count");
    }
    CHECK(threw, "malformed row throws");
    std::remove(p.c_str());
  }

  // ── t outside [0,t_max] → hard error ──
  {
    auto p = write_tmp(
      "well_id,t,x,y,rate_oil,rate_gas,bhp_psi\n"
      "PROD-1,200,0.95,0.95,850,,3920\n");
    bool threw=false;
    try { parse_history_data(p, 150.0); } catch (const std::exception& e) {
      threw=true;
      CHECK(std::string(e.what()).find("outside")!=std::string::npos, "t out-of-range mentions outside");
    }
    CHECK(threw, "t out-of-range throws");
    std::remove(p.c_str());
  }
  {
    auto p = write_tmp(
      "well_id,t,x,y,rate_oil,rate_gas,bhp_psi\n"
      "PROD-1,-5,0.95,0.95,850,,3920\n");
    bool threw=false;
    try { parse_history_data(p, 150.0); } catch (...) { threw=true; }
    CHECK(threw, "negative t throws");
    std::remove(p.c_str());
  }

  // ── x or y outside [0,1] → hard error ──
  {
    auto p = write_tmp(
      "well_id,t,x,y,rate_oil,rate_gas,bhp_psi\n"
      "PROD-1,10,1.5,0.95,850,,3920\n");
    bool threw=false;
    try { parse_history_data(p, 150.0); } catch (const std::exception& e) {
      threw=true;
      CHECK(std::string(e.what()).find("x=")!=std::string::npos, "x out-of-range mentions x");
    }
    CHECK(threw, "x out-of-range throws");
    std::remove(p.c_str());
  }
  {
    auto p = write_tmp(
      "well_id,t,x,y,rate_oil,rate_gas,bhp_psi\n"
      "PROD-1,10,0.95,1.2,850,,3920\n");
    bool threw=false;
    try { parse_history_data(p, 150.0); } catch (const std::exception& e) {
      threw=true;
      CHECK(std::string(e.what()).find("y=")!=std::string::npos, "y out-of-range mentions y");
    }
    CHECK(threw, "y out-of-range throws");
    std::remove(p.c_str());
  }

  // ── duplicate (well_id,t) pairs → hard error ──
  {
    auto p = write_tmp(
      "well_id,t,x,y,rate_oil,rate_gas,bhp_psi\n"
      "PROD-1,10,0.95,0.95,850,,3920\n"
      "PROD-1,10,0.95,0.95,850,,3920\n");
    bool threw=false;
    try { parse_history_data(p, 150.0); } catch (const std::exception& e) {
      threw=true;
      CHECK(std::string(e.what()).find("duplicate")!=std::string::npos, "duplicate mentions duplicate");
    }
    CHECK(threw, "duplicate exact string throws");
    std::remove(p.c_str());
  }
  {
    // numeric duplicate: "10" vs "10.0" should also be duplicate
    auto p = write_tmp(
      "well_id,t,x,y,rate_oil,rate_gas,bhp_psi\n"
      "PROD-1,10,0.95,0.95,850,,3920\n"
      "PROD-1,10.0,0.95,0.95,850,,3920\n");
    bool threw=false;
    try { parse_history_data(p, 150.0); } catch (const std::exception& e) {
      threw=true;
      CHECK(std::string(e.what()).find("duplicate")!=std::string::npos, "numeric duplicate mentions duplicate");
    }
    CHECK(threw, "duplicate numeric 10 vs 10.0 throws");
    std::remove(p.c_str());
  }
  {
    // same t but different well_id should NOT be duplicate
    auto p = write_tmp(
      "well_id,t,x,y,rate_oil,rate_gas,bhp_psi\n"
      "PROD-1,10,0.95,0.95,850,,3920\n"
      "INJ-1,10,0.05,0.05,850,,3920\n");
    bool threw=false;
    try {
      auto v=parse_history_data(p, 150.0);
      CHECK(v.size()==2, "same t different well_id allowed");
    } catch (const std::exception& e) {
      threw=true;
      CHECK(false, std::string("should not throw for different well_id: ")+e.what());
    }
    CHECK(!threw, "different well_id not duplicate");
    std::remove(p.c_str());
  }

  // ── empty file or header only → hard error ──
  {
    auto p = write_tmp("");
    bool threw=false;
    try { parse_history_data(p, 150.0); } catch (const std::exception& e) {
      threw=true;
      CHECK(std::string(e.what()).find("empty")!=std::string::npos, "empty file mentions empty");
    }
    CHECK(threw, "empty file throws");
    std::remove(p.c_str());
  }
  {
    auto p = write_tmp("well_id,t,x,y,rate_oil,rate_gas,bhp_psi\n");
    bool threw=false;
    try { parse_history_data(p, 150.0); } catch (const std::exception& e) {
      threw=true;
      CHECK(std::string(e.what()).find("header only")!=std::string::npos || std::string(e.what()).find("no data")!=std::string::npos, "header only mentions header");
    }
    CHECK(threw, "header only throws");
    std::remove(p.c_str());
  }

  // ── blank cells handling: blank means no observation, not zero ──
  {
    auto p = write_tmp(
      "well_id,t,x,y,rate_oil,rate_gas,bhp_psi\n"
      "PROD-1,10,0.95,0.95,,,3920\n"
      "PROD-1,20,0.95,0.95,850,,\n"
      "INJ-1,10,0.05,0.05,,120,\n");
    try {
      auto v=parse_history_data(p, 150.0);
      CHECK(v.size()==3, "blank variations parse");
      CHECK(!v[0].rate_oil && !v[0].rate_gas && v[0].bhp_psi, "first row only bhp");
      CHECK(v[1].rate_oil && !v[1].rate_gas && !v[1].bhp_psi, "second row only oil");
      CHECK(!v[2].rate_oil && v[2].rate_gas && !v[2].bhp_psi, "third row only gas");
    } catch (const std::exception& e) {
      CHECK(false, std::string("blank variations should not throw: ")+e.what());
    }
    std::remove(p.c_str());
  }
  {
    // all three blank → should throw (at least one must be non-blank)
    auto p = write_tmp(
      "well_id,t,x,y,rate_oil,rate_gas,bhp_psi\n"
      "PROD-1,10,0.95,0.95,,,\n");
    bool threw=false;
    try { parse_history_data(p, 150.0); } catch (const std::exception& e) {
      threw=true;
      CHECK(std::string(e.what()).find("at least one")!=std::string::npos, "all blank mentions at least one");
    }
    CHECK(threw, "all blank fields throws");
    std::remove(p.c_str());
  }

  // ── t at boundaries [0,t_max] inclusive ──
  {
    auto p = write_tmp(
      "well_id,t,x,y,rate_oil,rate_gas,bhp_psi\n"
      "PROD-1,0,0.5,0.5,,,4000\n"
      "PROD-1,150,0.5,0.5,,,4000\n");
    try {
      auto v=parse_history_data(p, 150.0);
      CHECK(v.size()==2, "t at boundaries 0 and t_max allowed");
    } catch (const std::exception& e) {
      CHECK(false, std::string("boundary t should not throw: ")+e.what());
    }
    std::remove(p.c_str());
  }
  {
    auto p = write_tmp(
      "well_id,t,x,y,rate_oil,rate_gas,bhp_psi\n"
      "PROD-1,150.001,0.5,0.5,,,4000\n");
    bool threw=false;
    try { parse_history_data(p, 150.0); } catch (...) { threw=true; }
    CHECK(threw, "t just over t_max throws");
    std::remove(p.c_str());
  }

  // ── x,y at boundaries [0,1] inclusive ──
  {
    auto p = write_tmp(
      "well_id,t,x,y,rate_oil,rate_gas,bhp_psi\n"
      "P,10,0,0,,,4000\n"
      "P,20,1,1,,,4000\n");
    try {
      auto v=parse_history_data(p, 150.0);
      CHECK(v.size()==2, "x,y at 0 and 1 allowed");
    } catch (const std::exception& e) {
      CHECK(false, std::string("boundary x,y should not throw: ")+e.what());
    }
    std::remove(p.c_str());
  }

  if (failures==0) std::cout << "All history_data tests passed.\n";
  else std::cerr << failures << " test(s) FAILED.\n";
  return failures;
}
