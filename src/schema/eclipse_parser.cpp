#include "haql/schema/eclipse_parser.h"
#include "haql/schema/units.h"
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_set>

namespace haql {

using namespace units;

// days-from-civil (Howard Hinnant) and day difference for DATES records
static int64_t days_from_civil(int32_t y, uint32_t m, uint32_t d) {
  y -= static_cast<int32_t>(m <= 2);
  int32_t era = (y >= 0 ? y : y - 399) / 400;
  uint32_t yoe = static_cast<uint32_t>(y - era * 400);
  uint32_t doy =
      (153u * (m + (m > 2 ? 0u : 12u) - 3u) + 2u) / 5u + d - 1u;
  uint32_t doe = yoe * 365u + yoe / 4u - yoe / 100u + doy;
  return static_cast<int64_t>(era) * 146097 + static_cast<int64_t>(doe) - 719468;
}

static int64_t days_between(const Date& a, const Date& b) {
  return days_from_civil(b.year, b.month, b.day) -
         days_from_civil(a.year, a.month, a.day);
}

static std::string to_upper_copy(const std::string& s) {
  std::string u = s;
  std::transform(u.begin(), u.end(), u.begin(), ::toupper);
  return u;
}

static std::string strip_quotes_cpp(const std::string& s) {
  if (s.size() >= 2 && s.front() == '\'' && s.back() == '\'') {
    std::string inner = s.substr(1, s.size()-2);
    std::string out;
    out.reserve(inner.size());
    for (size_t i=0;i<inner.size();++i) {
      if (inner[i]=='\'' && i+1<inner.size() && inner[i+1]=='\'') {
        out.push_back('\'');
        ++i;
      } else {
        out.push_back(inner[i]);
      }
    }
    return out;
  }
  if (s.size() >= 2 && s.front()=='"' && s.back()=='"') {
    return s.substr(1, s.size()-2);
  }
  return s;
}

std::string strip_eclipse_comments(const std::string& input) {
  std::string out;
  out.reserve(input.size());
  std::istringstream iss(input);
  std::string line;
  while (std::getline(iss, line)) {
    // handle \r
    if (!line.empty() && line.back()=='\r') line.pop_back();
    bool in_quote = false;
    size_t cut = line.size();
    for (size_t i=0;i+1<line.size();++i) {
      if (line[i]=='\'') {
        if (in_quote && i+1<line.size() && line[i+1]=='\'') {
          ++i; // skip escaped
          continue;
        }
        in_quote = !in_quote;
      }
      if (!in_quote && line[i]=='-' && line[i+1]=='-') {
        cut = i;
        break;
      }
    }
    out.append(line.substr(0, cut));
    out.push_back('\n');
  }
  return out;
}

std::vector<std::string> tokenize_eclipse(const std::string& cleaned) {
  std::vector<std::string> tokens;
  size_t n = cleaned.size();
  size_t i=0;
  while (i<n) {
    char c = cleaned[i];
    if (std::isspace(static_cast<unsigned char>(c))) { ++i; continue; }
    if (c=='/') { tokens.emplace_back("/"); ++i; continue; }
    if (c=='=') { ++i; continue; }
    if (c=='\'') {
      size_t start = i;
      ++i;
      while (i<n) {
        if (cleaned[i]=='\'') {
          if (i+1<n && cleaned[i+1]=='\'') { i+=2; continue; }
          else { ++i; break; }
        }
        ++i;
      }
      tokens.push_back(cleaned.substr(start, i-start));
      continue;
    }
    size_t start=i;
    while (i<n) {
      char ch = cleaned[i];
      if (std::isspace(static_cast<unsigned char>(ch)) || ch=='/' || ch=='\'' || ch=='=') break;
      ++i;
    }
    std::string s = cleaned.substr(start, i-start);
    if (!s.empty()) tokens.push_back(s);
  }
  return tokens;
}

std::vector<std::string> expand_repeats(const std::vector<std::string>& raw) {
  std::vector<std::string> out;
  for (auto &tok : raw) {
    auto pos = tok.find('*');
    if (pos != std::string::npos) {
      std::string left = tok.substr(0,pos);
      std::string right = tok.substr(pos+1);
      if (right.empty()) {
        continue; // default placeholder, skip
      }
      size_t count = 1;
      if (!left.empty()) {
        try { count = static_cast<size_t>(std::stoul(left)); } catch(...) { count=1; }
      }
      for (size_t k=0;k<count;++k) out.push_back(right);
    } else {
      out.push_back(tok);
    }
  }
  return out;
}

static bool is_supported_keyword(const std::string& tok) {
  static const std::unordered_set<std::string> S = {
    "TITLE","START","FIELD","METRIC","DIMENS","NDIVIX","NDIVIY","NDIVIZ","SPECGRID","DX","DY","DZ","TOPS","PERMX","PERMY","PERMZ","PORO","PVTO","PVDG","PVTW","PVTWS","DENSITY","ROCK","SWOF","SGOF","SOF3","SWFN","SGFN","EQUIL","WELSPECS","COMPDAT","WCONINJE","WCONPROD","TSTEP","DATES"
  };
  return S.find(tok)!=S.end();
}
static bool is_section_marker(const std::string& tok) {
  static const std::unordered_set<std::string> S = {
    "RUNSPEC","GRID","PROPS","REGIONS","SOLUTION","SUMMARY","SCHEDULE","EDIT","END","ENDBOX","BOX","NOECHO","ECHO","MESSAGES","INIT","ENDSCALE"
  };
  return S.find(tok)!=S.end();
}
static bool is_corner_point_keyword(const std::string& tok) {
  static const std::unordered_set<std::string> S = {"COORD","ZCORN","COORDSYS","ACTNUM"};
  return S.find(tok)!=S.end();
}

// ---------------------------------------------------------------------------
// EclipseParser class
// ---------------------------------------------------------------------------

class EclipseParser {
public:
  std::vector<std::string> tokens;
  size_t pos{0};
  std::vector<std::string> warnings;
  Metadata metadata;
  std::optional<size_t> grid_nx, grid_ny, grid_nz;
  std::optional<std::vector<Real>> grid_dx, grid_dy, grid_dz;
  std::optional<std::vector<Real>> grid_tops;
  bool is_corner_point{false};
  std::optional<std::vector<Real>> rock_permx, rock_permy, rock_permz, rock_poro;
  std::vector<PvtoTable> fluid_pvto;
  std::vector<PvdgRow> fluid_pvdg;
  std::vector<SwofRow> fluid_swof;
  std::optional<Density> fluid_density;
  std::vector<Equil> equil;
  std::vector<Well> wells;
  std::vector<ScheduleStep> schedule_steps;
  std::vector<Real> tstep_durations;
  bool seen_dimens{false};

  explicit EclipseParser(std::vector<std::string> t) : tokens(std::move(t)) {
    metadata.title = "";
    metadata.start_date = std::nullopt;
    metadata.source_format = "ECLIPSE";
    metadata.units = UnitSystem::Field;
    metadata.original_units = UnitSystem::Field;
  }

  std::optional<std::string> peek() const {
    if (pos < tokens.size()) return tokens[pos];
    return std::nullopt;
  }
  std::optional<std::string> peek_upper() const {
    if (pos < tokens.size()) return to_upper_copy(tokens[pos]);
    return std::nullopt;
  }
  bool original_is_metric() const { return metadata.original_units == UnitSystem::Metric; }

  std::vector<std::string> collect_until_slash() {
    std::vector<std::string> out;
    while (pos < tokens.size()) {
      std::string tok = tokens[pos];
      if (tok == "/") { ++pos; return out; }
      out.push_back(tok);
      ++pos;
    }
    throw ParseError("missing '/' terminator (truncated or malformed file)");
  }
  std::vector<std::string> collect_record() { return collect_until_slash(); }

  std::vector<Real> parse_float_array(const std::vector<std::string>& toks, const std::string& ctx) {
    std::vector<Real> out;
    out.reserve(toks.size());
    for (auto &tok : toks) {
      if (tok.find('*') != std::string::npos) continue;
      std::string stripped = strip_quotes_cpp(tok);
      try {
        size_t idx=0;
        double v = std::stod(stripped, &idx);
        if (idx != stripped.size()) throw std::invalid_argument("trailing");
        out.push_back(static_cast<Real>(v));
      } catch (...) {
        throw ParseError(ctx + " invalid numeric value '" + tok + "'");
      }
    }
    return out;
  }
  std::vector<Real> convert_lengths_vec(std::vector<Real> vals) {
    if (original_is_metric()) {
      for (auto &v : vals) v = length_metric_to_field(v);
    }
    return vals;
  }

  ParseResult parse() {
    while (pos < tokens.size()) {
      auto tok_upper_opt = peek_upper();
      if (!tok_upper_opt) break;
      std::string tok_upper = *tok_upper_opt;
      if (tok_upper == "/") {
        warnings.push_back("stray '/' outside keyword — ignored");
        ++pos; continue;
      }
      std::string raw_tok = tokens[pos];
      std::string stripped_upper = to_upper_copy(strip_quotes_cpp(raw_tok));
      if (stripped_upper == "METRIC" && !is_supported_keyword(tok_upper)) {
        metadata.original_units = UnitSystem::Metric;
        metadata.units = UnitSystem::Field;
        ++pos;
        if (pos < tokens.size() && tokens[pos]=="/") ++pos;
        continue;
      }
      if (stripped_upper == "FIELD" && !is_supported_keyword(tok_upper)) {
        metadata.original_units = UnitSystem::Field;
        ++pos;
        if (pos < tokens.size() && tokens[pos]=="/") ++pos;
        continue;
      }
      bool is_keyword_like = !raw_tok.empty() && std::isalpha(static_cast<unsigned char>(raw_tok[0]));
      if (!is_keyword_like) {
        warnings.push_back("unexpected token '" + raw_tok + "' outside keyword context — ignored");
        ++pos; continue;
      }

      // dispatch
      if (tok_upper == "TITLE") {
        ++pos;
        auto rec = collect_until_slash();
        std::string title;
        for (size_t i=0;i<rec.size();++i) {
          if (i) title += " ";
          title += strip_quotes_cpp(rec[i]);
        }
        metadata.title = title;
      } else if (tok_upper == "START") {
        ++pos;
        auto rec = collect_until_slash();
        auto expanded = expand_repeats(rec);
        if (expanded.size() < 3) throw ParseError("START requires day month year, got " + std::to_string(rec.size()) + " tokens");
        uint32_t day;
        try { day = static_cast<uint32_t>(std::stoul(expanded[0])); } catch(...) { throw ParseError("START invalid day '" + expanded[0] + "'"); }
        std::string month_str = strip_quotes_cpp(expanded[1]);
        int32_t year;
        try { year = static_cast<int32_t>(std::stol(expanded[2])); } catch(...) { throw ParseError("START invalid year '" + expanded[2] + "'"); }
        auto d = Date::from_eclipse(day, month_str, year);
        if (!d) throw ParseError("START invalid month '" + month_str + "'");
        metadata.start_date = *d;
      } else if (tok_upper == "FIELD") {
        metadata.original_units = UnitSystem::Field;
        metadata.units = UnitSystem::Field;
        ++pos;
        if (pos < tokens.size() && tokens[pos]=="/") ++pos;
      } else if (tok_upper == "METRIC") {
        metadata.original_units = UnitSystem::Metric;
        ++pos;
        if (pos < tokens.size() && tokens[pos]=="/") ++pos;
      } else if (tok_upper == "DIMENS") {
        ++pos;
        if (pos < tokens.size() && tokens[pos] == "/") ++pos; // '='-style "DIMENS / NX NY NZ /"
        auto rec = collect_until_slash();
        auto expanded = expand_repeats(rec);
        if (expanded.size() < 3) throw ParseError("DIMENS requires 3 integers NX NY NZ");
        size_t nx, ny, nz;
        try { nx = static_cast<size_t>(std::stoul(expanded[0])); } catch(...) { throw ParseError("DIMENS invalid NX '" + expanded[0] + "'"); }
        try { ny = static_cast<size_t>(std::stoul(expanded[1])); } catch(...) { throw ParseError("DIMENS invalid NY '" + expanded[1] + "'"); }
        try { nz = static_cast<size_t>(std::stoul(expanded[2])); } catch(...) { throw ParseError("DIMENS invalid NZ '" + expanded[2] + "'"); }
        if (nx==0||ny==0||nz==0) throw ParseError("DIMENS dimensions must be >0");
        if (nx>10000||ny>10000||nz>10000) throw ParseError("DIMENS dimensions unreasonably large");
        grid_nx=nx; grid_ny=ny; grid_nz=nz; seen_dimens=true;
      } else if (tok_upper=="NDIVIX" || tok_upper=="NDIVIY" || tok_upper=="NDIVIZ" || tok_upper=="SPECGRID") {
        // Handles classic per-axis records (NDIVIX 19 / ...) and the '='-style
        // grouped RUNSPEC form "NDIVIX NDIVIY NDIVIZ / 19 28 5 /".
        ++pos;
        while (pos < tokens.size()) {
          std::string up = to_upper_copy(tokens[pos]);
          if (up=="NDIVIX" || up=="NDIVIY" || up=="NDIVIZ" || up=="SPECGRID") { ++pos; continue; }
          if (tokens[pos] == "/") { ++pos; continue; }
          break;
        }
        auto rec = collect_until_slash();
        auto expanded = expand_repeats(rec);
        if (expanded.size() < 3) throw ParseError("NDIVIX/SPECGRID requires 3 integers NX NY NZ");
        size_t nx, ny, nz;
        try { nx = static_cast<size_t>(std::stoul(expanded[0])); } catch(...) { throw ParseError("NDIVIX/SPECGRID invalid NX '" + expanded[0] + "'"); }
        try { ny = static_cast<size_t>(std::stoul(expanded[1])); } catch(...) { throw ParseError("NDIVIX/SPECGRID invalid NY '" + expanded[1] + "'"); }
        try { nz = static_cast<size_t>(std::stoul(expanded[2])); } catch(...) { throw ParseError("NDIVIX/SPECGRID invalid NZ '" + expanded[2] + "'"); }
        if (nx==0||ny==0||nz==0) throw ParseError("NDIVIX/SPECGRID dimensions must be >0");
        if (nx>10000||ny>10000||nz>10000) throw ParseError("NDIVIX/SPECGRID dimensions unreasonably large");
        grid_nx=nx; grid_ny=ny; grid_nz=nz; seen_dimens=true;
        // optional spec-system token following the record (e.g. "SPECGRID ... / F")
        if (pos < tokens.size()) {
          const std::string& pk = tokens[pos];
          if (!pk.empty() && std::isalpha(static_cast<unsigned char>(pk[0]))) {
            std::string up = to_upper_copy(pk);
            if (!is_supported_keyword(up) && !is_section_marker(up) && !is_corner_point_keyword(up)) ++pos;
          }
        }
      } else if (tok_upper == "DX") {
        ++pos;
        auto rec = collect_until_slash();
        auto expanded = expand_repeats(rec);
        auto vals = parse_float_array(expanded, "DX");
        grid_dx = convert_lengths_vec(vals);
      } else if (tok_upper == "DY") {
        ++pos;
        auto rec = collect_until_slash();
        auto expanded = expand_repeats(rec);
        auto vals = parse_float_array(expanded, "DY");
        grid_dy = convert_lengths_vec(vals);
      } else if (tok_upper == "DZ") {
        ++pos;
        auto rec = collect_until_slash();
        auto expanded = expand_repeats(rec);
        auto vals = parse_float_array(expanded, "DZ");
        grid_dz = convert_lengths_vec(vals);
      } else if (tok_upper == "TOPS") {
        ++pos;
        auto rec = collect_until_slash();
        auto expanded = expand_repeats(rec);
        auto vals = parse_float_array(expanded, "TOPS");
        grid_tops = convert_lengths_vec(vals);
      } else if (tok_upper == "PERMX") {
        ++pos;
        auto rec = collect_until_slash();
        auto expanded = expand_repeats(rec);
        auto vals = parse_float_array(expanded, "PERMX");
        rock_permx = vals;
      } else if (tok_upper == "PERMY") {
        ++pos;
        auto rec = collect_until_slash();
        auto expanded = expand_repeats(rec);
        auto vals = parse_float_array(expanded, "PERMY");
        rock_permy = vals;
      } else if (tok_upper == "PERMZ") {
        ++pos;
        auto rec = collect_until_slash();
        auto expanded = expand_repeats(rec);
        auto vals = parse_float_array(expanded, "PERMZ");
        rock_permz = vals;
      } else if (tok_upper == "PORO") {
        ++pos;
        auto rec = collect_until_slash();
        auto expanded = expand_repeats(rec);
        auto vals = parse_float_array(expanded, "PORO");
        for (auto v: vals) if (v<0||v>1) warnings.push_back("PORO value " + std::to_string(v) + " outside [0,1] — may be invalid");
        rock_poro = vals;
      } else if (tok_upper == "PVTO") {
        ++pos;
        std::vector<PvtoTable> tables;
        while (true) {
          if (pos >= tokens.size()) throw ParseError("PVTO missing outer '/' terminator (truncated file)");
          if (tokens[pos]=="/") { ++pos; break; }
          auto rec = collect_record();
          if (rec.empty()) break;
          auto expanded = expand_repeats(rec);
          auto nums = parse_float_array(expanded, "PVTO record");
          if (nums.size()==3) {
            Real p = nums[0]; Real bo = nums[1]; Real mu = nums[2];
            if (original_is_metric()) p = pressure_metric_to_field(p);
            if (tables.empty()) tables.push_back(PvtoTable{0, {}});
            tables.back().rows.push_back(PvtoRow{p, bo, mu});
          } else if (nums.size()==4) {
            Real rs = nums[0]; Real p = nums[1]; Real bo = nums[2]; Real mu = nums[3];
            if (original_is_metric()) { rs = rs * RS_METRIC_TO_FIELD; p = pressure_metric_to_field(p); }
            tables.push_back(PvtoTable{rs, {PvtoRow{p,bo,mu}}});
          } else if (nums.size()==2) {
            Real p = nums[0]; Real bo = nums[1];
            if (original_is_metric()) p = pressure_metric_to_field(p);
            if (tables.empty()) tables.push_back(PvtoTable{0,{}});
            tables.back().rows.push_back(PvtoRow{p,bo,1.0});
          } else {
            warnings.push_back("PVTO record with " + std::to_string(nums.size()) + " values not standard 3 or 4 — stored as generic");
            Real p = nums[0];
            if (original_is_metric()) p = pressure_metric_to_field(p);
            if (tables.empty()) tables.push_back(PvtoTable{0,{}});
            tables.back().rows.push_back(PvtoRow{p, nums.size()>1?nums[1]:1.0, nums.size()>2?nums[2]:1.0});
          }
        }
        if (tables.empty()) throw ParseError("PVTO requires at least one data record before outer '/'");
        fluid_pvto = std::move(tables);
      } else if (tok_upper == "PVDG") {
        ++pos;
        std::vector<PvdgRow> rows;
        while (true) {
          if (pos>=tokens.size()) throw ParseError("PVDG missing outer '/' terminator (truncated file)");
          if (tokens[pos]=="/") { ++pos; break; }
          auto rec = collect_record();
          if (rec.empty()) break;
          auto expanded = expand_repeats(rec);
          auto nums = parse_float_array(expanded, "PVDG record");
          if (nums.size()<3) { warnings.push_back("PVDG record needs 3 values (p, bg, mu)"); continue; }
          Real p = nums[0]; Real bg = nums[1]; Real mu = nums[2];
          if (original_is_metric()) p = pressure_metric_to_field(p);
          rows.push_back(PvdgRow{p,bg,mu});
        }
        fluid_pvdg = std::move(rows);
      } else if (tok_upper=="PVTW" || tok_upper=="PVTWS") {
        ++pos;
        int skipped=0;
        while (true) {
          if (pos>=tokens.size()) throw ParseError(tok_upper + " missing outer '/' terminator");
          if (tokens[pos]=="/") { ++pos; if (skipped==0) break; else { ++skipped; if (skipped>1) break; else continue; } }
          auto rec = collect_record();
          if (rec.empty()) break;
          ++skipped;
        }
        warnings.push_back(tok_upper + " present but water PVT not mapped to haql model — values preserved as generic");
      } else if (tok_upper=="DENSITY") {
        ++pos;
        auto rec = collect_until_slash();
        auto expanded = expand_repeats(rec);
        if (expanded.size()<3) throw ParseError("DENSITY requires 3 values oil water gas");
        Real oil, water, gas;
        try { oil = std::stod(strip_quotes_cpp(expanded[0])); } catch(...) { throw ParseError("DENSITY invalid oil '" + expanded[0] + "'"); }
        try { water = std::stod(strip_quotes_cpp(expanded[1])); } catch(...) { throw ParseError("DENSITY invalid water '" + expanded[1] + "'"); }
        try { gas = std::stod(strip_quotes_cpp(expanded[2])); } catch(...) { throw ParseError("DENSITY invalid gas '" + expanded[2] + "'"); }
        if (original_is_metric()) { oil = density_metric_to_field(oil); water = density_metric_to_field(water); gas = density_metric_to_field(gas); }
        fluid_density = Density{oil, water, gas};
        if (pos < tokens.size() && tokens[pos]=="/") ++pos;
      } else if (tok_upper=="ROCK") {
        ++pos;
        auto rec = collect_until_slash();
        // ignore contents but warn
        if (pos < tokens.size() && tokens[pos]=="/") ++pos;
        warnings.push_back("ROCK present but rock compressibility not mapped to haql model");
        (void)rec;
      } else if (tok_upper=="SWOF" || tok_upper=="SGOF" || tok_upper=="SOF3" || tok_upper=="SWFN" || tok_upper=="SGFN") {
        bool is_swof = tok_upper=="SWOF";
        ++pos;
        std::vector<SwofRow> rows;
        while (true) {
          if (pos>=tokens.size()) throw ParseError(tok_upper + " missing outer '/' terminator (truncated file)");
          if (tokens[pos]=="/") { ++pos; break; }
          auto rec = collect_record();
          if (rec.empty()) break;
          auto expanded = expand_repeats(rec);
          auto nums = parse_float_array(expanded, tok_upper);
          if (nums.size()<2) { warnings.push_back(tok_upper + " record needs at least 2 values"); continue; }
          Real sw = nums[0]; Real krw = nums[1];
          Real krow=0, pcow=0;
          if (nums.size()==2) { krow=0; pcow=0; }
          else if (nums.size()==3) { krow=nums[2]; pcow=0; }
          else { krow=nums[2]; pcow=nums[3]; }
          if (original_is_metric() && pcow!=0) pcow = pressure_metric_to_field(pcow);
          rows.push_back(SwofRow{sw,krw,krow,pcow});
        }
        if (is_swof) fluid_swof = rows;
        else {
          if (fluid_swof.empty()) fluid_swof = rows;
          else { fluid_swof.insert(fluid_swof.end(), rows.begin(), rows.end()); }
          warnings.push_back(tok_upper + " parsed but mapped to generic SWOF table (haql uses Corey, not table)");
        }
      } else if (tok_upper=="EQUIL") {
        ++pos;
        std::vector<Equil> equils;
        while (true) {
          if (pos>=tokens.size()) {
            if (equils.empty()) throw ParseError("EQUIL missing outer '/' terminator (truncated file)");
            else break; // implicit termination at EOF after records - treat as outer
          }
          if (tokens[pos]=="/") { ++pos; break; }
          if (auto up = peek_upper()) {
            if (is_supported_keyword(*up) || is_section_marker(*up) || is_corner_point_keyword(*up)) {
              if (equils.empty()) throw ParseError("EQUIL requires at least one record");
              break; // implicit outer: next keyword starts, no extra "/"
            }
          }
          auto rec = collect_record();
          if (rec.empty()) break;
          auto expanded = expand_repeats(rec);
          auto nums = parse_float_array(expanded, "EQUIL");
          if (nums.size()<3) throw ParseError("EQUIL record needs at least datum_depth, datum_pressure, owc_depth");
          Real datum_depth = nums[0];
          Real datum_pressure = nums[1];
          Real owc_depth = nums[2];
          Real owc_pcow = nums.size()>3?nums[3]:0;
          Real goc_depth = nums.size()>4?nums[4]:0;
          Real goc_pcog = nums.size()>5?nums[5]:0;
          Real rsvd = nums.size()>6?nums[6]:1.0;
          Real rvvd = nums.size()>7?nums[7]:1.0;
          int acc = nums.size()>8?static_cast<int>(nums[8]):0;
          if (original_is_metric()) {
            datum_depth = length_metric_to_field(datum_depth);
            owc_depth = length_metric_to_field(owc_depth);
            if (goc_depth!=0) goc_depth = length_metric_to_field(goc_depth);
            datum_pressure = pressure_metric_to_field(datum_pressure);
            owc_pcow = pressure_metric_to_field(owc_pcow);
            goc_pcog = pressure_metric_to_field(goc_pcog);
          }
          equils.push_back(Equil{datum_depth, datum_pressure, owc_depth, owc_pcow, goc_depth, goc_pcog, rsvd, rvvd, acc});
        }
        if (equils.empty()) throw ParseError("EQUIL requires at least one record");
        equil = std::move(equils);
      } else if (tok_upper=="WELSPECS") {
        ++pos;
        std::vector<Well> wells_in_this;
        while (true) {
          if (pos>=tokens.size()) throw ParseError("WELSPECS missing outer '/' terminator (truncated file)");
          if (tokens[pos]=="/") { ++pos; break; }
          auto rec = collect_record();
          if (rec.empty()) break;
          if (rec.size()<5) throw ParseError("WELSPECS record too short, need 'WELL' 'GROUP' I J depth PHASE");
          std::string well_name = strip_quotes_cpp(rec[0]);
          std::string group = strip_quotes_cpp(rec[1]);
          size_t i,j; Real datum_depth;
          try { i = static_cast<size_t>(std::stoul(rec[2])); } catch(...) { throw ParseError("WELSPECS invalid I '" + rec[2] + "'"); }
          try { j = static_cast<size_t>(std::stoul(rec[3])); } catch(...) { throw ParseError("WELSPECS invalid J '" + rec[3] + "'"); }
          try { datum_depth = std::stod(strip_quotes_cpp(rec[4])); } catch(...) { throw ParseError("WELSPECS invalid datum depth '" + rec[4] + "'"); }
          std::string phase_str = rec.size()>5?strip_quotes_cpp(rec[5]):"OIL";
          if (original_is_metric()) datum_depth = length_metric_to_field(datum_depth);
          WellPhase phase = well_phase_from_string(phase_str);
          wells_in_this.push_back(Well{well_name, group, i, j, datum_depth, phase, WellType::Unknown, {}, std::nullopt});
        }
        for (auto &w : wells_in_this) {
          auto it = std::find_if(wells.begin(), wells.end(), [&](const Well& e){return e.name==w.name;});
          if (it!=wells.end()) *it=w; else wells.push_back(w);
        }
      } else if (tok_upper=="COMPDAT") {
        ++pos;
        while (true) {
          if (pos>=tokens.size()) throw ParseError("COMPDAT missing outer '/' terminator (truncated file)");
          if (tokens[pos]=="/") { ++pos; break; }
          auto rec = collect_record();
          if (rec.empty()) break;
          if (rec.size()<5) throw ParseError("COMPDAT record too short, need 'WELL' I J K1 K2");
          std::string well_name = strip_quotes_cpp(rec[0]);
          size_t i,j,k1,k2;
          try { i = static_cast<size_t>(std::stoul(rec[1])); } catch(...) { throw ParseError("COMPDAT invalid I '" + rec[1] + "'"); }
          try { j = static_cast<size_t>(std::stoul(rec[2])); } catch(...) { throw ParseError("COMPDAT invalid J '" + rec[2] + "'"); }
          try { k1 = static_cast<size_t>(std::stoul(rec[3])); } catch(...) { throw ParseError("COMPDAT invalid K1 '" + rec[3] + "'"); }
          try { k2 = static_cast<size_t>(std::stoul(rec[4])); } catch(...) { throw ParseError("COMPDAT invalid K2 '" + rec[4] + "'"); }
          std::string status = rec.size()>5?strip_quotes_cpp(rec[5]):"OPEN";
          auto it = std::find_if(wells.begin(), wells.end(), [&](const Well& w){return w.name==well_name;});
          if (it!=wells.end()) {
            it->completions.push_back(Completion{i,j,k1,k2,status,std::nullopt,std::nullopt,std::nullopt,std::nullopt});
          } else {
            warnings.push_back("COMPDAT references undefined well '" + well_name + "' — creating stub");
            Well stub;
            stub.name=well_name; stub.group="G1"; stub.head_i=i; stub.head_j=j; stub.datum_depth=0; stub.phase=WellPhase::Unknown; stub.well_type=WellType::Unknown;
            stub.completions.push_back(Completion{i,j,k1,k2,status,std::nullopt,std::nullopt,std::nullopt,std::nullopt});
            wells.push_back(stub);
          }
        }
      } else if (tok_upper=="WCONINJE") {
        ++pos;
        std::vector<WellControl> controls;
        while (true) {
          if (pos>=tokens.size()) throw ParseError("WCONINJE missing outer '/' terminator (truncated file)");
          if (tokens[pos]=="/") { ++pos; break; }
          auto rec = collect_record();
          if (rec.empty()) break;
          if (rec.size()<4) throw ParseError("WCONINJE record too short, need well type status control");
          std::string well_name = strip_quotes_cpp(rec[0]);
          std::string inj_type = strip_quotes_cpp(rec[1]);
          std::string status = strip_quotes_cpp(rec[2]);
          std::string control_str = strip_quotes_cpp(rec[3]);
          std::string u = to_upper_copy(control_str);
          ControlType control = ControlType::Unknown;
          if (u=="RATE"||u=="RESV"||u=="BHP"||u=="THP") {
            if (u=="RATE"||u=="RESV") control=ControlType::Rate;
            else if (u=="BHP") control=ControlType::Bhp;
            else control=ControlType::Thp;
          }
          std::vector<std::optional<Real>> nums;
          for (size_t idx=4; idx<rec.size(); ++idx) {
            std::string tok = rec[idx];
            if (tok.find('*')!=std::string::npos) { nums.push_back(std::nullopt); continue; }
            try { double v = std::stod(strip_quotes_cpp(tok)); nums.push_back(static_cast<Real>(v)); } catch(...) { nums.push_back(std::nullopt); }
          }
          std::optional<Real> rate, bhp, thp;
          if (!nums.empty() && nums[0]) {
            Real v = *nums[0];
            if (original_is_metric()) v = rate_metric_to_field(v);
            rate = v;
          }
          if (nums.size()>2 && nums[2]) {
            Real v = *nums[2];
            if (original_is_metric()) v = pressure_metric_to_field(v);
            bhp = v;
          }
          if (nums.size()>3 && nums[3]) {
            Real v = *nums[3];
            if (original_is_metric()) v = pressure_metric_to_field(v);
            thp = v;
          }
          auto wit = std::find_if(wells.begin(), wells.end(), [&](const Well& w){return w.name==well_name;});
          if (wit!=wells.end()) wit->well_type = WellType::Injector;
          controls.push_back(WellControl{well_name, inj_type, status, control, rate, std::nullopt, bhp, thp});
        }
        if (schedule_steps.empty()) schedule_steps.push_back(ScheduleStep{0,0,controls,0});
        else schedule_steps.push_back(ScheduleStep{0,0,controls, schedule_steps.size()});
      } else if (tok_upper=="WCONPROD") {
        ++pos;
        std::vector<WellControl> controls;
        while (true) {
          if (pos>=tokens.size()) throw ParseError("WCONPROD missing outer '/' terminator (truncated file)");
          if (tokens[pos]=="/") { ++pos; break; }
          auto rec = collect_record();
          if (rec.empty()) break;
          if (rec.size()<3) throw ParseError("WCONPROD record too short, need well status control");
          std::string well_name = strip_quotes_cpp(rec[0]);
          std::string status = strip_quotes_cpp(rec[1]);
          std::string control_str = strip_quotes_cpp(rec[2]);
          std::string u = to_upper_copy(control_str);
          ControlType control = ControlType::Unknown;
          if (u=="ORAT"||u=="WRAT"||u=="GRAT"||u=="LRAT"||u=="RESV"||u=="RATE") control=ControlType::Rate;
          else if (u=="BHP") control=ControlType::Bhp;
          else if (u=="THP") control=ControlType::Thp;
          std::vector<std::optional<Real>> nums;
          for (size_t idx=3; idx<rec.size(); ++idx) {
            std::string tok = rec[idx];
            if (tok.find('*')!=std::string::npos) { nums.push_back(std::nullopt); continue; }
            try { double v = std::stod(strip_quotes_cpp(tok)); nums.push_back(static_cast<Real>(v)); } catch(...) { nums.push_back(std::nullopt); }
          }
          std::optional<Real> rate, bhp, thp;
          if (control==ControlType::Rate) {
            if (!nums.empty() && nums[0]) {
              Real v=*nums[0];
              if (original_is_metric()) v=rate_metric_to_field(v);
              rate=v;
            }
            if (nums.size()>5 && nums[5]) {
              Real v=*nums[5];
              if (original_is_metric()) v=pressure_metric_to_field(v);
              bhp=v;
            }
          } else if (control==ControlType::Bhp) {
            for (auto it = nums.rbegin(); it!=nums.rend(); ++it) if (*it) { Real v=**it; if (original_is_metric()) v=pressure_metric_to_field(v); bhp=v; break; }
          }
          auto wit = std::find_if(wells.begin(), wells.end(), [&](const Well& w){return w.name==well_name;});
          if (wit!=wells.end()) wit->well_type = WellType::Producer;
          controls.push_back(WellControl{well_name, std::nullopt, status, control, rate, std::nullopt, bhp, thp});
        }
        if (schedule_steps.empty()) schedule_steps.push_back(ScheduleStep{0,0,controls,0});
        else schedule_steps.push_back(ScheduleStep{0,0,controls, schedule_steps.size()});
      } else if (tok_upper=="DATES") {
        // Multi-record: "DAY 'MON' YEAR /" repeated until next keyword. Each
        // record contributes a step whose duration is the elapsed days since
        // the previous record/start, appended to tstep_durations.
        ++pos;
        bool have_start = metadata.start_date.has_value();
        Date last = metadata.start_date.value_or(Date(1, 1, 1970));
        bool first_record = true;
        while (pos < tokens.size()) {
          const std::string& pk = tokens[pos];
          if (pk == "/") { ++pos; continue; }
          if (!pk.empty() && std::isalpha(static_cast<unsigned char>(pk[0]))) {
            std::string up = to_upper_copy(pk);
            if (is_supported_keyword(up) || is_section_marker(up) || is_corner_point_keyword(up)) break;
            break; // unknown keyword terminates DATES block
          }
          auto rec = collect_until_slash();
          auto expanded = expand_repeats(rec);
          if (expanded.size() < 3) throw ParseError("DATES record requires DAY MONTH YEAR");
          uint32_t day;
          try { day = static_cast<uint32_t>(std::stoul(expanded[0])); } catch(...) { throw ParseError("DATES invalid day '" + expanded[0] + "'"); }
          std::string month_str = strip_quotes_cpp(expanded[1]);
          int32_t year;
          try { year = static_cast<int32_t>(std::stol(expanded[2])); } catch(...) { throw ParseError("DATES invalid year '" + expanded[2] + "'"); }
          auto d = Date::from_eclipse(day, month_str, year);
          if (!d) throw ParseError("DATES invalid month '" + month_str + "'");
          if (day == 1 && month_str == "JAN" && year == 0) { last = Date(1, 1, 1970); continue; } // ECLIPSE reset date
          int64_t delta = days_between(last, *d);
          if (delta < 0) throw ParseError("DATES out of order: " + d->to_string() + " before " + last.to_string());
          if (first_record && !have_start) {
            // no START: first DATES only establishes the reference
            last = *d; first_record = false; continue;
          }
          tstep_durations.push_back(static_cast<Real>(delta));
          last = *d;
          first_record = false;
        }
        if (first_record && !have_start) warnings.push_back("DATES keyword with no records — ignored");
      } else if (tok_upper=="TSTEP") {
        ++pos;
        auto rec = collect_until_slash();
        auto expanded = expand_repeats(rec);
        std::vector<Real> vals;
        for (auto &tok: expanded) {
          double v;
          try { v = std::stod(tok); } catch(...) { throw ParseError("TSTEP invalid duration '" + tok + "'"); }
          if (v<=0) throw ParseError("TSTEP duration must be >0, got " + std::to_string(v));
          vals.push_back(static_cast<Real>(v));
        }
        if (vals.empty()) throw ParseError("TSTEP requires at least one duration");
        tstep_durations.insert(tstep_durations.end(), vals.begin(), vals.end());
      } else if (is_section_marker(tok_upper)) {
        ++pos;
      } else if (is_corner_point_keyword(tok_upper)) {
        ++pos;
        is_corner_point = true;
        warnings.push_back("corner-point grid keyword '" + raw_tok + "' detected — cartesian only in this pass; grid will be incomplete");
        // try skip data until slash
        if (pos < tokens.size() && tokens[pos]!="/") {
          size_t p = pos;
          bool found=false;
          while (p<tokens.size()) {
            if (tokens[p]=="/") { found=true; break; }
            std::string up = to_upper_copy(tokens[p]);
            if (is_supported_keyword(up) || is_section_marker(up) || is_corner_point_keyword(up)) break;
            ++p;
          }
          if (found) {
            while (pos < tokens.size() && tokens[pos]!="/") ++pos;
            if (pos<tokens.size() && tokens[pos]=="/") ++pos;
          }
        }
        if (pos<tokens.size() && tokens[pos]=="/") ++pos;
      } else {
        // unsupported
        warnings.push_back("unsupported keyword '" + raw_tok + "' encountered — data will be ignored");
        ++pos;
        if (pos<tokens.size() && tokens[pos]=="/") ++pos;
        else {
          size_t p = pos;
          std::optional<size_t> slashPos;
          while (p<tokens.size()) {
            if (tokens[p]=="/") { slashPos=p; break; }
            std::string up = to_upper_copy(tokens[p]);
            if (is_supported_keyword(up) || is_section_marker(up) || is_corner_point_keyword(up)) break;
            ++p;
          }
          if (slashPos) pos = *slashPos + 1;
        }
        while (pos<tokens.size()) {
          std::string nxt = tokens[pos];
          if (nxt=="/") { ++pos; continue; }
          bool alpha = !nxt.empty() && std::isalpha(static_cast<unsigned char>(nxt[0]));
          if (alpha) {
            std::string up = to_upper_copy(nxt);
            if (is_supported_keyword(up) || is_section_marker(up) || is_corner_point_keyword(up)) break;
            break;
          }
          warnings.push_back("skipping unsupported data token '" + nxt + "' following '" + raw_tok + "'");
          ++pos;
        }
      }
    }

    if (!seen_dimens) throw ParseError("missing required keyword DIMENS (grid dimensions)");
    size_t nx = *grid_nx, ny = *grid_ny, nz = *grid_nz;
    size_t n_cells = nx*ny*nz;
    size_t n_cols = nx*ny;

    std::vector<Real> dx = grid_dx.value_or(std::vector<Real>(n_cells, 100.0));
    std::vector<Real> dy = grid_dy.value_or(std::vector<Real>(n_cells, 100.0));
    std::vector<Real> dz = grid_dz.value_or(std::vector<Real>(n_cells, 10.0));
    if (dx.size()!=n_cells) throw ParseError("DX length " + std::to_string(dx.size()) + " does not match NX*NY*NZ=" + std::to_string(n_cells));
    if (dy.size()!=n_cells) throw ParseError("DY length " + std::to_string(dy.size()) + " does not match NX*NY*NZ=" + std::to_string(n_cells));
    if (dz.size()!=n_cells) throw ParseError("DZ length " + std::to_string(dz.size()) + " does not match NX*NY*NZ=" + std::to_string(n_cells));
    if (grid_tops) {
      if (grid_tops->size()!=n_cols) throw ParseError("TOPS length " + std::to_string(grid_tops->size()) + " does not match NX*NY=" + std::to_string(n_cols));
    }
    std::vector<Real> permx = rock_permx.value_or(std::vector<Real>(n_cells, 215.0));
    std::vector<Real> permy = rock_permy.value_or(permx);
    std::vector<Real> permz;
    if (rock_permz) permz=*rock_permz; else { permz.assign(n_cells, permx[0]*0.1); }
    std::vector<Real> poro = rock_poro.value_or(std::vector<Real>(n_cells, 0.242));
    if (permx.size()!=n_cells) throw ParseError("PERMX length " + std::to_string(permx.size()) + " does not match NX*NY*NZ=" + std::to_string(n_cells));
    if (permy.size()!=n_cells) throw ParseError("PERMY length " + std::to_string(permy.size()) + " does not match NX*NY*NZ=" + std::to_string(n_cells));
    if (permz.size()!=n_cells) throw ParseError("PERMZ length " + std::to_string(permz.size()) + " does not match NX*NY*NZ=" + std::to_string(n_cells));
    if (poro.size()!=n_cells) throw ParseError("PORO length " + std::to_string(poro.size()) + " does not match NX*NY*NZ=" + std::to_string(n_cells));

    // Build schedule steps from TSTEP and WCON controls
    std::vector<ScheduleStep> final_schedule;
    if (!tstep_durations.empty()) {
      std::vector<WellControl> controls_for_steps;
      if (!schedule_steps.empty()) {
        std::unordered_set<std::string> seen;
        std::vector<WellControl> merged;
        for (auto it = schedule_steps.rbegin(); it!=schedule_steps.rend(); ++it) {
          for (auto &ctrl : it->controls) {
            if (seen.find(ctrl.well_name)==seen.end()) {
              seen.insert(ctrl.well_name);
              merged.push_back(ctrl);
            }
          }
        }
        std::reverse(merged.begin(), merged.end());
        controls_for_steps = merged;
      }
      for (size_t idx=0; idx<tstep_durations.size(); ++idx) {
        final_schedule.push_back(ScheduleStep{0, tstep_durations[idx], controls_for_steps, idx});
      }
    } else {
      if (!schedule_steps.empty()) {
        final_schedule = schedule_steps;
        bool allZero = true;
        for (auto &s: final_schedule) if (s.duration_days!=0) allZero=false;
        if (allZero) warnings.push_back("schedule has well controls but no TSTEP — total time (tmax) will be 0, serializer will warn");
      }
    }

    Grid grid{nx,ny,nz,dx,dy,dz,grid_tops,is_corner_point};
    RockProperties rock{permx, permy, permz, poro};
    FluidProperties fluid;
    fluid.pvto = fluid_pvto;
    fluid.pvdg = fluid_pvdg;
    fluid.swof = fluid_swof;
    fluid.density = fluid_density;
    if (!fluid_pvto.empty() && !fluid_pvto[0].rows.empty()) fluid.bubble_point = fluid_pvto[0].rows[0].pressure;
    InitialConditions init{equil};
    metadata.units = UnitSystem::Field;
    ReservoirModel model{metadata, grid, rock, fluid, init, wells, final_schedule, std::nullopt};
    return ParseResult{model, warnings};
  }
};

ParseResult parse_eclipse_string(const std::string& content) {
  std::string cleaned = strip_eclipse_comments(content);
  auto tokens = tokenize_eclipse(cleaned);
  if (tokens.empty()) throw ParseError("empty or comment-only file");
  EclipseParser parser(tokens);
  return parser.parse();
}

static std::string read_file_or_throw(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw ParseError("cannot read file '" + path + "'");
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// Resolves `INCLUDE 'file' /` statements (single-level, path relative to the
// including deck) by splicing the included deck's tokens in place. Cycle-safe
// and depth-bounded so a malformed deck fails loudly instead of silently
// running with defaults.
static std::vector<std::string> tokenize_with_includes(
    const std::string& path, int depth, std::unordered_set<std::string>& active) {
  if (depth > 8) throw ParseError("INCLUDE nesting too deep at '" + path + "'");
  std::string cleaned = strip_eclipse_comments(read_file_or_throw(path));
  auto toks = tokenize_eclipse(cleaned);
  std::vector<std::string> out;
  out.reserve(toks.size());
  size_t i = 0;
  while (i < toks.size()) {
    if (to_upper_copy(toks[i]) == "INCLUDE") {
      ++i;
      std::vector<std::string> rec;
      while (i < toks.size() && toks[i] != "/") rec.push_back(toks[i++]);
      if (i < toks.size()) ++i; // consume '/'
      if (rec.empty()) throw ParseError("INCLUDE requires a filename after '" + path + "'");
      std::string fname = strip_quotes_cpp(rec[0]);
      std::filesystem::path inc = std::filesystem::path(path).parent_path() / fname;
      std::string inc_path = inc.lexically_normal().string();
      if (!std::filesystem::is_regular_file(inc) && std::filesystem::is_regular_file(fname)) {
        inc_path = fname; // cwd fallback
      }
      if (!std::filesystem::is_regular_file(inc_path)) {
        throw ParseError("INCLUDE file not found: '" + inc_path + "' (referenced from " + path + ")");
      }
      if (active.count(inc_path)) throw ParseError("recursive INCLUDE of '" + inc_path + "'");
      active.insert(inc_path);
      auto included = tokenize_with_includes(inc_path, depth + 1, active);
      active.erase(inc_path);
      out.insert(out.end(), included.begin(), included.end());
    } else {
      out.push_back(toks[i]);
      ++i;
    }
  }
  return out;
}

ParseResult parse_eclipse_file(const std::string& path) {
  std::unordered_set<std::string> active{std::filesystem::absolute(path).lexically_normal().string()};
  auto tokens = tokenize_with_includes(path, 0, active);
  if (tokens.empty()) throw ParseError("empty or comment-only file");
  EclipseParser parser(tokens);
  auto res = parser.parse();
  res.model.metadata.source_format = "ECLIPSE";
  return res;
}

} // namespace haql
