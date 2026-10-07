#include "haql/cli/cli.h"
#include "haql/cli/doctor.h"
#include "haql/cli/router.h"
#include "haql/version.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace haql {
namespace {

// ── Known flags for typo suggestions (keep in sync with the parsers) ──────
const std::vector<std::string>& known_flags() {
  static const std::vector<std::string> k{
      "--help",   "--quiet", "--epochs", "--lr",         "--lambda-oil",
      "--lambda-gas", "--lambda-bc", "--lambda-ic", "--lambda-well",
      "--lambda-data", "--history-data", "--weight-well", "--interior",
      "--boundary", "--initial", "--t-max", "--well-pde", "--eval-time",
      "--output", "--perm-map", "--injector-rate", "--producer-rate",
      "--porosity", "--permeability", "--p-init", "--pvt", "--x-inj",
      "--y-inj", "--x-prod", "--y-prod", "--disable-idw", "--target-inj",
      "--target-prod", "--target-sg", "--grid", "--rar-interval",
      "--grad-clip", "--no-cosine-decay", "--x", "--y", "--t", "--tolerance",
      "--dim", "--freeze-idw-after", "--halve-lr-after", "--history-out",
      "--from-eclipse", "--json", "--verbose", "--emit-history",
      "--emit-ledger", "--no-color", "--with-data"};
  return k;
}

std::string to_lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

// Levenshtein distance (small strings only — bounded by caller).
std::size_t lev_distance(const std::string& a, const std::string& b) {
  const std::size_t n = a.size(), m = b.size();
  if (n == 0) return m;
  if (m == 0) return n;
  std::vector<std::size_t> prev(m + 1), cur(m + 1);
  for (std::size_t j = 0; j <= m; ++j) prev[j] = j;
  for (std::size_t i = 1; i <= n; ++i) {
    cur[0] = i;
    for (std::size_t j = 1; j <= m; ++j) {
      std::size_t cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
      cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost});
    }
    std::swap(prev, cur);
  }
  return prev[m];
}

// Returns the closest known command, or "" when nothing is close enough.
std::string suggest_command(const std::string& input) {
  static const std::vector<std::string> k{
      "run", "validate", "predict", "status", "license", "hwid",
      "doctor", "demo", "completions", "version", "help", "chat"};
  std::string best;
  std::size_t best_d = static_cast<std::size_t>(-1);
  for (const auto& c : k) {
    std::size_t d = lev_distance(to_lower(input), c);
    if (d < best_d) {
      best_d = d;
      best = c;
    }
  }
  // Threshold scales with word length (1 for ≤4 chars, 2 for ≤7, 3 beyond).
  std::size_t limit = input.size() <= 4 ? 1 : (input.size() <= 7 ? 2 : 3);
  return best_d <= limit ? best : "";
}

// Returns the closest known flag, or "" when nothing is close enough.
std::string suggest_flag(const std::string& input) {
  std::string best;
  std::size_t best_d = static_cast<std::size_t>(-1);
  std::string in = to_lower(input);
  for (const auto& f : known_flags()) {
    std::size_t d = lev_distance(in, f);
    if (d < best_d) {
      best_d = d;
      best = f;
    }
  }
  std::size_t limit = in.size() <= 5 ? 2 : 3;
  return best_d <= limit ? best : "";
}

bool parse_int_checked(const char* s, int& out, int lo, int hi, const char* name) {
  if (!s || !*s) { std::cerr << "Missing value for " << name << "\n"; return false; }
  char* end = nullptr;
  errno = 0;
  long v = std::strtol(s, &end, 10);
  if (errno != 0 || end==s || *end!='\0') {
    std::cerr << "Invalid integer for " << name << ": " << s << "\n";
    return false;
  }
  if (v < lo || v > hi) {
    std::cerr << name << " out of range [" << lo << "," << hi << "]: " << v << "\n";
    return false;
  }
  out = static_cast<int>(v);
  return true;
}
bool parse_double_checked(const char* s, double& out, double lo, double hi, const char* name) {
  if (!s || !*s) { std::cerr << "Missing value for " << name << "\n"; return false; }
  char* end = nullptr;
  errno = 0;
  double v = std::strtod(s, &end);
  if (errno != 0 || end==s || *end!='\0') {
    std::cerr << "Invalid number for " << name << ": " << s << "\n";
    return false;
  }
  if (!std::isfinite(v)) {
    std::cerr << name << " must be finite: " << s << "\n";
    return false;
  }
  if (v < lo || v > hi) {
    std::cerr << name << " out of range [" << lo << "," << hi << "]: " << v << "\n";
    return false;
  }
  out = v;
  return true;
}
bool validate_path(const std::string& p, bool must_exist, const char* name) {
  if (p.empty() || p.size()>4096) {
    std::cerr << name << ": invalid path length\n"; return false;
  }
  if (p.find('\0')!=std::string::npos || p.find('\n')!=std::string::npos || p.find('\r')!=std::string::npos) {
    std::cerr << name << ": path contains illegal character\n"; return false;
  }
  // Reject shell metachars to prevent injection if path ever used in shell context
  for(char c: p){
    if(c=='|'||c==';'||c=='&'||c=='$'||c=='`'){
      std::cerr << name << ": path contains shell metacharacter\n"; return false;
    }
  }
  // Check traversal component ".." as path element
  std::filesystem::path fp(p);
  for(auto& comp: fp){
    if(comp==".."){
      std::cerr << name << ": path traversal '..' not allowed: " << p << "\n"; return false;
    }
  }
  if(must_exist){
    std::error_code ec;
    auto st = std::filesystem::status(fp, ec);
    if(ec){ std::cerr << name << ": cannot stat " << p << " (" << ec.message() << ")\n"; return false; }
    if(!std::filesystem::is_regular_file(st)){
      std::cerr << name << ": not a regular file: " << p << "\n"; return false;
    }
    auto sz = std::filesystem::file_size(fp, ec);
    if(!ec && sz > 20*1024*1024){
      std::cerr << name << ": file too large: " << p << " (" << sz << " bytes)\n"; return false;
    }
  } else {
    // For output: ensure parent exists or is creatable and not traversal
    auto parent = fp.parent_path();
    if(!parent.empty()){
      std::error_code ec;
      if(std::filesystem::exists(parent, ec)){
        if(!std::filesystem::is_directory(parent, ec)){
          std::cerr << name << ": parent not a directory: " << parent << "\n"; return false;
        }
      }
    }
  }
  return true;
}

bool match(const char* arg, const char* long_name) {
  return std::strcmp(arg, long_name) == 0;
}

}  // namespace

ParsedArgs parse_args(int argc, char* argv[]) {
  ParsedArgs args;

  if (argc < 2) {
    args.cmd = Command::NONE;
    return args;
  }

  const char* cmd_str = argv[1];
  int flag_start = 2;
  if (match(cmd_str, "run"))              args.cmd = Command::RUN;
  else if (match(cmd_str, "validate"))    args.cmd = Command::VALIDATE;
  else if (match(cmd_str, "predict"))     args.cmd = Command::PREDICT;
  else if (match(cmd_str, "chat"))        args.cmd = Command::CHAT;
  else if (match(cmd_str, "status"))      args.cmd = Command::STATUS;
  else if (match(cmd_str, "license"))     args.cmd = Command::LICENSE;
  else if (match(cmd_str, "hwid"))        { args.cmd = Command::HWID; return args; }
  else if (match(cmd_str, "doctor"))      { args.cmd = Command::DOCTOR; return args; }
  else if (match(cmd_str, "demo"))        { args.cmd = Command::DEMO; return args; }
  else if (match(cmd_str, "completions")) {
    args.cmd = Command::COMPLETIONS;
    if (argc >= 3) args.completions_shell = argv[2];
    return args;
  }
  else if (match(cmd_str, "version"))     { args.cmd = Command::VERSION; flag_start = 2; }  // fall through: --json parsed below
  else if (match(cmd_str, "help")) {
    args.cmd = Command::HELP;
    // `help <command>` → per-command help (reuse the args.help path in main).
    if (argc >= 3) {
      const char* sub = argv[2];
      if      (match(sub, "run"))      args.cmd = Command::RUN;
      else if (match(sub, "validate")) args.cmd = Command::VALIDATE;
      else if (match(sub, "predict"))  args.cmd = Command::PREDICT;
      else if (match(sub, "status"))   args.cmd = Command::STATUS;
      else if (match(sub, "license"))  args.cmd = Command::LICENSE;
      if (args.cmd != Command::HELP) { args.help = true; return args; }
    }
    return args;
  }
  else if (match(cmd_str, "--help") || match(cmd_str, "-h")) {
    args.cmd = Command::HELP;
    return args;
  } else if (match(cmd_str, "--version") || match(cmd_str, "-v")) {
    args.cmd = Command::VERSION;
    return args;
  } else if (match(cmd_str, "--hwid")) {
    // Back-compat: `haql-rs --hwid` still works, but `haql-rs hwid` is canonical.
    args.cmd = Command::HWID;
    return args;
  } else if (cmd_str[0] == '-') {
    // Bare flags before a command (e.g. `haql-rs --no-color run …`) —
    // handled in the flag loop below with an implicit RUN default preserved.
    args.cmd = Command::RUN;
    flag_start = 1;
  } else {
    // Unknown word — try a typo suggestion.
    std::string sug = suggest_command(cmd_str);
    std::cerr << "Unknown command: " << cmd_str << "\n";
    if (!sug.empty())
      std::cerr << "\nDid you mean: haql-rs " << sug << "?\n";
    std::cerr << "Run haql-rs help for the command list.\n";
    args.cmd = Command::HELP;
    args.parse_error = true;
    return args;
  }

  for (int i = flag_start; i < argc; ++i) {
    const char* a = argv[i];
    if (match(a, "--help") || match(a, "-h")) {
      args.help = true;
    } else if (match(a, "--quiet") || match(a, "-q")) {
      args.quiet = true;
    } else if (match(a, "--no-color")) {
      args.no_color = true;
    } else if ((match(a, "--epochs") || match(a, "-e")) && i + 1 < argc) {
      int v=args.epochs;
      if(!parse_int_checked(argv[++i], v, 1, 100000, "--epochs")) { args.parse_error=true; args.help=true; return args; }
      args.epochs=v;
    } else if (match(a, "--lr") && i + 1 < argc) {
      double v=args.lr;
      if(!parse_double_checked(argv[++i], v, 1e-9, 1.0, "--lr")) { args.parse_error=true; args.help=true; return args; }
      args.lr=v;
    } else if (match(a, "--lambda-oil") && i + 1 < argc) {
      double v=args.lambda_oil;
      if(!parse_double_checked(argv[++i], v, 0, 1e6, "--lambda-oil")) { args.parse_error=true; args.help=true; return args; }
      args.lambda_oil=v;
    } else if (match(a, "--lambda-gas") && i + 1 < argc) {
      double v=args.lambda_gas;
      if(!parse_double_checked(argv[++i], v, 0, 1e6, "--lambda-gas")) { args.parse_error=true; args.help=true; return args; }
      args.lambda_gas=v;
    } else if (match(a, "--lambda-bc") && i + 1 < argc) {
      double v=args.lambda_bc;
      if(!parse_double_checked(argv[++i], v, 0, 1e6, "--lambda-bc")) { args.parse_error=true; args.help=true; return args; }
      args.lambda_bc=v;
    } else if (match(a, "--lambda-ic") && i + 1 < argc) {
      double v=args.lambda_ic;
      if(!parse_double_checked(argv[++i], v, 0, 1e6, "--lambda-ic")) { args.parse_error=true; args.help=true; return args; }
      args.lambda_ic=v;
    } else if (match(a, "--lambda-well") && i + 1 < argc) {
      double v=args.lambda_well;
      if(!parse_double_checked(argv[++i], v, 0, 1e6, "--lambda-well")) { args.parse_error=true; args.help=true; return args; }
      args.lambda_well=v;
    } else if (match(a, "--lambda-data") && i + 1 < argc) {
      double v=args.lambda_data;
      if(!parse_double_checked(argv[++i], v, 0, 1e6, "--lambda-data")) { args.parse_error=true; args.help=true; return args; }
      args.lambda_data=v;
    } else if (match(a, "--history-data") && i + 1 < argc) {
      const char* val = argv[++i];
      std::string s(val);
      if(!validate_path(s, true, "--history-data")) { args.parse_error=true; args.help=true; return args; }
      args.history_data=s;
    } else if (match(a, "--with-data") && i + 1 < argc) {
      const char* val = argv[++i];
      std::string s(val);
      if(!validate_path(s, true, "--with-data")) { args.parse_error=true; args.help=true; return args; }
      args.with_data=s;
    } else if (match(a, "--weight-well") && i + 1 < argc) {
      double v=args.weight_well;
      if(!parse_double_checked(argv[++i], v, 0, 1e6, "--weight-well")) { args.parse_error=true; args.help=true; return args; }
      args.weight_well=v;
    } else if ((match(a, "--interior") || match(a, "-n") || match(a, "--n")) && i + 1 < argc) {
      int v=args.interior;
      if(!parse_int_checked(argv[++i], v, 1, 100000, "--interior")) { args.parse_error=true; args.help=true; return args; }
      if (v < 300) {
        std::cerr << "[haql] --interior " << v << " too small, clamping to 300 (use >=500 recommended)\n";
        v = 300;
      }
      args.interior=v;
    } else if (match(a, "--boundary") && i + 1 < argc) {
      int v=args.boundary;
      if(!parse_int_checked(argv[++i], v, 0, 10000, "--boundary")) { args.parse_error=true; args.help=true; return args; }
      args.boundary=v;
    } else if (match(a, "--initial") && i + 1 < argc) {
      int v=args.initial;
      if(!parse_int_checked(argv[++i], v, 0, 10000, "--initial")) { args.parse_error=true; args.help=true; return args; }
      args.initial=v;
    } else if ((match(a, "--t-max") || match(a, "--tmax")) && i + 1 < argc) {
      double v=args.t_max;
      if(!parse_double_checked(argv[++i], v, 0.1, 1e6, "--t-max")) { args.parse_error=true; args.help=true; return args; }
      args.t_max=v;
      args.tmax_set=true;
    } else if (match(a, "--well-pde") && i + 1 < argc) {
      int v=args.well_pde;
      if(!parse_int_checked(argv[++i], v, 0, 10000, "--well-pde")) { args.parse_error=true; args.help=true; return args; }
      args.well_pde=v;
    } else if (match(a, "--eval-time") && i + 1 < argc) {
      double v=args.eval_time;
      if(!parse_double_checked(argv[++i], v, 0, 1e6, "--eval-time")) { args.parse_error=true; args.help=true; return args; }
      args.eval_time=v;
    } else if ((match(a, "--output") || match(a, "-o")) && i + 1 < argc) {
      const char* val = argv[++i];
      std::string s(val);
      if(!validate_path(s, false, "--output")) { args.parse_error=true; args.help=true; return args; }
      if(s.size()>4 && s.find("..")!=std::string::npos){ std::cerr<<"--output: double dot not allowed\n"; args.parse_error=true; args.help=true; return args; }
      args.output=s;
    } else if ((match(a, "--perm-map") || match(a, "--perm_map")) && i + 1 < argc) {
      const char* val = argv[++i];
      std::string s(val);
      if(!validate_path(s, true, "--perm-map")) { args.parse_error=true; args.help=true; return args; }
      args.perm_map=s;
    } else if ((match(a, "--injector-rate") || match(a, "--inj")) && i + 1 < argc) {
      double v=args.injector_rate;
      if(!parse_double_checked(argv[++i], v, 0, 1e7, "--inj")) { args.parse_error=true; args.help=true; return args; }
      args.injector_rate=v;
      args.inj_set=true;
    } else if ((match(a, "--producer-rate") || match(a, "--prod")) && i + 1 < argc) {
      double v=args.producer_rate;
      if(!parse_double_checked(argv[++i], v, 0, 1e7, "--prod")) { args.parse_error=true; args.help=true; return args; }
      args.producer_rate=v;
      args.prod_set=true;
    } else if ((match(a, "--porosity") || match(a, "--phi")) && i + 1 < argc) {
      double v=args.porosity;
      if(!parse_double_checked(argv[++i], v, 0.01, 1.0, "--phi")) { args.parse_error=true; args.help=true; return args; }
      args.porosity=v;
      args.phi_set=true;
    } else if ((match(a, "--permeability") || match(a, "--perm") || match(a, "-k")) && i + 1 < argc) {
      double v=args.permeability;
      if(!parse_double_checked(argv[++i], v, 0.1, 1e6, "--perm")) { args.parse_error=true; args.help=true; return args; }
      args.permeability=v;
      args.perm_set=true;
    } else if ((match(a, "--p-init") || match(a, "--pi")) && i + 1 < argc) {
      double v=args.p_init;
      if(!parse_double_checked(argv[++i], v, 100, 20000, "--pi")) { args.parse_error=true; args.help=true; return args; }
      args.p_init=v;
      args.pi_set=true;
    } else if (match(a, "--pvt") && i + 1 < argc) {
      std::string v = argv[++i];
      if(v!="spe1" && v!="punq"){ std::cerr<<"--pvt must be spe1 or punq\n"; args.parse_error=true; args.help=true; return args; }
      args.pvt = (v == "punq") ? 1 : 0;
    } else if (match(a, "--x-inj") && i + 1 < argc) {
      double v=args.x_inj;
      if(!parse_double_checked(argv[++i], v, 0.0, 1.0, "--x-inj")) { args.parse_error=true; args.help=true; return args; }
      args.x_inj=v;
      args.x_inj_set=true;
    } else if (match(a, "--y-inj") && i + 1 < argc) {
      double v=args.y_inj;
      if(!parse_double_checked(argv[++i], v, 0.0, 1.0, "--y-inj")) { args.parse_error=true; args.help=true; return args; }
      args.y_inj=v;
      args.y_inj_set=true;
    } else if (match(a, "--x-prod") && i + 1 < argc) {
      double v=args.x_prod;
      if(!parse_double_checked(argv[++i], v, 0.0, 1.0, "--x-prod")) { args.parse_error=true; args.help=true; return args; }
      args.x_prod=v;
      args.x_prod_set=true;
    } else if (match(a, "--y-prod") && i + 1 < argc) {
      double v=args.y_prod;
      if(!parse_double_checked(argv[++i], v, 0.0, 1.0, "--y-prod")) { args.parse_error=true; args.help=true; return args; }
      args.y_prod=v;
      args.y_prod_set=true;
    } else if (match(a, "--disable-idw") || match(a, "--no-idw")) {
      args.disable_idw = true;
    } else if (match(a, "--target-inj") && i + 1 < argc) {
      double v=args.target_inj_psi;
      if(!parse_double_checked(argv[++i], v, 100, 20000, "--target-inj")) { args.parse_error=true; args.help=true; return args; }
      args.target_inj_psi=v;
    } else if (match(a, "--target-prod") && i + 1 < argc) {
      double v=args.target_prod_psi;
      if(!parse_double_checked(argv[++i], v, 100, 20000, "--target-prod")) { args.parse_error=true; args.help=true; return args; }
      args.target_prod_psi=v;
    } else if (match(a, "--target-sg") && i + 1 < argc) {
      double v=args.target_sg;
      if(!parse_double_checked(argv[++i], v, 0, 1.0, "--target-sg")) { args.parse_error=true; args.help=true; return args; }
      args.target_sg=v;
    } else if (match(a, "--grid") && i + 1 < argc) {
      int v=args.grid;
      if(!parse_int_checked(argv[++i], v, 0, 500, "--grid")) { args.parse_error=true; args.help=true; return args; }
      args.grid=v;
    } else if (match(a, "--rar-interval") && i + 1 < argc) {
      int v=args.rar_interval;
      if(!parse_int_checked(argv[++i], v, 0, 10000, "--rar-interval")) { args.parse_error=true; args.help=true; return args; }
      args.rar_interval=v;
    } else if (match(a, "--grad-clip") && i + 1 < argc) {
      double v=args.grad_clip;
      if(!parse_double_checked(argv[++i], v, 0, 1e6, "--grad-clip")) { args.parse_error=true; args.help=true; return args; }
      args.grad_clip=v;
    } else if (match(a, "--no-cosine-decay")) {
      args.cosine_decay = false;
    } else if (match(a, "--x") && i + 1 < argc) {
      double v=args.x;
      if(!parse_double_checked(argv[++i], v, 0.0, 1.0, "--x")) { args.parse_error=true; args.help=true; return args; }
      args.x=v;
    } else if (match(a, "--y") && i + 1 < argc) {
      double v=args.y;
      if(!parse_double_checked(argv[++i], v, 0.0, 1.0, "--y")) { args.parse_error=true; args.help=true; return args; }
      args.y=v;
    } else if (match(a, "--t") && i + 1 < argc) {
      double v=args.t;
      if(!parse_double_checked(argv[++i], v, 0, 1e6, "--t")) { args.parse_error=true; args.help=true; return args; }
      args.t=v;
    } else if (match(a, "--tolerance") && i + 1 < argc) {
      double v=args.tolerance;
      if(!parse_double_checked(argv[++i], v, 0, 1e6, "--tolerance")) { args.parse_error=true; args.help=true; return args; }
      args.tolerance=v;
    } else if (match(a, "--dim")) {
      args.dim = true;
    } else if (match(a, "--freeze-idw-after") && i + 1 < argc) {
      int v=args.freeze_idw_after;
      if(!parse_int_checked(argv[++i], v, 0, 100000, "--freeze-idw-after")) { args.parse_error=true; args.help=true; return args; }
      args.freeze_idw_after=v;
    } else if (match(a, "--halve-lr-after") && i + 1 < argc) {
      int v=args.halve_lr_after;
      if(!parse_int_checked(argv[++i], v, 0, 100000, "--halve-lr-after")) { args.parse_error=true; args.help=true; return args; }
      args.halve_lr_after=v;
    } else if ((match(a, "--history-out") || match(a, "--history_out")) && i + 1 < argc) {
      const char* val = argv[++i];
      std::string s(val);
      if(!validate_path(s, false, "--history-out")) { args.parse_error=true; args.help=true; return args; }
      args.history_out = s;
    } else if (match(a, "--from-eclipse") && i + 1 < argc) {
      const char* val = argv[++i];
      std::string s(val);
      if(!validate_path(s, true, "--from-eclipse")) { args.parse_error=true; args.help=true; return args; }
      args.from_eclipse = s;
    } else if (match(a, "--json")) {
      args.json = true;
      args.emit_history = true;
    } else if (match(a, "--verbose")) {
      args.verbose = true;
      args.emit_history = true;
    } else if (match(a, "--emit-history") || match(a, "--emit_history")) {
      args.emit_history = true;
    } else if (match(a, "--emit-ledger") || match(a, "--emit_ledger")) {
      args.emit_ledger = true;
    } else if (args.cmd == Command::LICENSE && match(a, "--hwid")) {
      args.license_hwid = true;
    } else if (args.cmd == Command::LICENSE && a[0] != '-') {
      // `license status | add | hwid` — subcommand word, not a flag.
      if (match(a, "hwid")) {
        args.license_hwid = true;
      } else if (match(a, "status") || match(a, "add")) {
        // default behaviors: status = default view, add = interactive path
      } else {
        std::cerr << "Unknown license subcommand: " << a
                  << " (expected: status | add | hwid)\n";
        args.parse_error = true;
        args.help = true;
        return args;
      }
    } else if (args.cmd == Command::VERSION && match(a, "--json")) {
      // handled by --json above
    } else {
      std::cerr << "Unknown flag: " << a << "\n";
      std::string sug = suggest_flag(a);
      if (!sug.empty())
        std::cerr << "Did you mean: " << sug << "?\n";
      args.parse_error=true;
      args.help=true;
      return args;
    }
  }

  return args;
}

// ── Help ──────────────────────────────────────────────────────────────────
// Grouped, aligned, per-command. `haql-rs help` shows the command tree;
// `haql-rs help run` (or `haql-rs run --help`) shows only that command's flags.
void print_usage(const char* prog, Command cmd) {
  const bool no_color = cli_no_color(false);
  const char* B = no_color ? "" : "\033[1m";
  const char* DIM = no_color ? "" : "\033[2m";
  const char* R = no_color ? "" : "\033[0m";

  if (cmd == Command::LICENSE) {
    std::cerr << "Usage: " << prog << " license [status|add]\n\n"
              << "  license status   Show current license (HWID-bound, expiry)\n"
              << "  license add      Paste a HAQL1. license key (saved to ~/.haql/license.key)\n"
              << "  license --hwid   Show this machine Device ID for ordering\n\n"
              << "Shortcut: " << prog << " hwid  prints the Device ID only.\n";
    return;
  }
  if (cmd == Command::RUN || cmd == Command::VALIDATE || cmd == Command::PREDICT ||
      cmd == Command::CHAT || cmd == Command::STATUS) {
    // Per-command help — only the flags that command accepts, grouped.
    const char* name = (cmd == Command::RUN) ? "run"
                     : (cmd == Command::VALIDATE) ? "validate"
                     : (cmd == Command::PREDICT) ? "predict"
                     : (cmd == Command::CHAT) ? "chat" : "status";
    std::cerr << B << "haql-rs " << name << R << "\n\n";
    if (cmd == Command::RUN) {
      std::cerr
        << "Train and evaluate the two-phase PINN reservoir model.\n\n"
        << B << "Simulation" << R << "\n"
        << "  -e, --epochs <n>        Training epochs (default: 200)\n"
        << "  -n, --interior <n>      Interior collocation points (default: 2000)\n"
        << "      --boundary <n>      Boundary collocation points (default: 200)\n"
        << "      --initial <n>       Initial collocation points (default: 100)\n"
        << "      --lr <val>          Learning rate (default: 0.001)\n"
        << "      --t-max <days>      Simulation end time (default: 150.0)\n"
        << "      --rar-interval <n>  Adaptive resampling frequency (default: 0=off)\n"
        << "      --grad-clip <v>     Gradient clipping threshold (default: 0=off)\n"
        << "      --no-cosine-decay   Disable cosine LR decay\n\n"
        << B << "Reservoir" << R << "\n"
        << "  -k, --perm <md>         Permeability (default: 215)\n"
        << "      --phi <frac>        Porosity (default: 0.242)\n"
        << "      --pi <psi>          Initial pressure (default: 4800)\n"
        << "      --pvt <spe1|punq>   PVT table (default: spe1)\n"
        << "      --perm-map <csv>    Permeability map CSV (any grid, bilinear)\n"
        << "      --from-eclipse <f>  Import ECLIPSE .DATA (FIELD/METRIC auto-detected)\n\n"
        << B << "Wells" << R << "\n"
        << "      --inj <bbl/d>       Injector rate\n"
        << "      --prod <bbl/d>      Producer rate\n"
        << "      --x-inj/--y-inj     Injector location (default: 0.05, 0.05)\n"
        << "      --x-prod/--y-prod   Producer location (default: 0.95, 0.95)\n"
        << "      --no-idw            Disable hard well constraints\n\n"
        << B << "Output" << R << "\n"
        << "  -o, --output <file>     CSV output path\n"
        << "      --history-out <p>   Per-epoch JSON history file\n"
        << "      --json              Machine-readable history to stdout\n"
        << "  -q, --quiet             Suppress progress output\n"
        << "      --no-color          Disable ANSI colors (also: NO_COLOR env)\n\n"
        << B << "Advanced (loss weights)" << R << "\n"
        << "      --lambda-oil <v>    Oil PDE weight (default: 1.0)\n"
        << "      --lambda-gas <v>    Gas PDE weight (default: 1.0)\n"
        << "      --lambda-bc <v>     BC weight (default: 2.0)\n"
        << "      --lambda-ic <v>     IC weight (default: 5.0)\n"
        << "      --lambda-well <v>   Peaceman well weight (default: 0.5)\n"
        << "      --lambda-data <v>   Data-fit weight (default: 1.0)\n"
        << "      --weight-well <v>   Well-region weighting (default: 50)\n"
        << "      --history-data <f>  History CSV for data-assimilation runs\n"
        << "      --well-pde <n>      Well PDE collocation points (default: 100)\n"
        << "      --eval-time <days>  Evaluation time (default: 100.0)\n"
        << "      --target-inj/--target-prod/--target-sg  Override FDM targets\n"
        << "      --grid <n>          Output grid resolution (max 500)\n\n"
        << "Examples:\n"
        << "  " << prog << " run -e 50 -n 800 -k 215 --phi 0.24\n"
        << "  " << prog << " run --perm-map spe10_layer42_51x51.csv -e 20\n"
        << "  " << prog << " demo                     # 5-second benchmark run\n";
    } else if (cmd == Command::PREDICT) {
      std::cerr
        << "Predict pressure and gas saturation at a single point.\n\n"
        << B << "Options" << R << "\n"
        << "      --x <val>           X coordinate (default: 0.5)\n"
        << "      --y <val>           Y coordinate (default: 0.5)\n"
        << "      --t <days>          Time (default: 100.0)\n"
        << "      --dim               Output dimensional pressure (psi)\n"
        << "  -q, --quiet             Suppress progress output\n\n"
        << "Example: " << prog << " predict --x 0.5 --y 0.5 --t 100 --dim\n";
    } else if (cmd == Command::VALIDATE) {
      std::cerr
        << "Run validation benchmarks against reference solutions.\n\n"
        << B << "Options" << R << "\n"
        << "  -e, --epochs <n>        Training epochs (default: 200)\n"
        << "      --lr <val>          Learning rate (default: 0.001)\n"
        << "      --tolerance <psi>   Pressure tolerance (default: 100.0)\n"
        << "      --with-data <csv>   Also evaluate data-fit loss on CSV\n"
        << "  -q, --quiet             Suppress progress output\n";
    } else if (cmd == Command::STATUS) {
      std::cerr
        << "Show version, license, and engine capabilities.\n\n"
        << B << "Options" << R << "\n"
        << "      --json              Machine-readable output for scripts\n";
    } else {
      std::cerr
        << "Start the full-screen chat TUI (same as bare `" << prog << "`).\n\n"
        << "Free text asks the AI. Slash commands run the engine in place:\n"
        << "  /run /predict /validate /status   Run locally in place\n"
        << "  /license                          Add a license key (HAQL1.)\n"
        << "  /clear /help /exit\n\n"
        << "API key (auto-detected by prefix):\n"
        << "  export HAQL_API_KEY=sk-ant-...   (Anthropic)\n"
        << "  export HAQL_API_KEY=sk-...       (OpenAI)\n"
        << "  export HAQL_API_KEY=sk-or-...    (OpenRouter)\n"
        << "  export HAQL_API_KEY=gsk_...      (Groq)\n";
    }
    return;
  }

  // Top-level command tree.
  std::cerr << B << "haql-rs " << version_string() << R
            << DIM << "  ·  Physics-Informed Neural Network for Reservoir Simulation" << R
            << "\n\n"
            << B << "Commands" << R << "\n"
            << "  run          Train and evaluate the two-phase PINN\n"
            << "  validate     Run validation benchmarks\n"
            << "  predict      Predict pressure/Sg at a single point\n"
            << "  demo         5-second benchmark run — start here\n"
            << "  status       Version, license, engine capabilities (--json supported)\n"
            << "  license      Manage the HWID-bound license (status | add)\n"
            << "  hwid         Print this machine's Device ID\n"
            << "  doctor       Diagnose environment problems with exact fixes\n"
            << "  completions  Emit shell completions (bash | zsh | fish)\n"
            << "  version      Show version info (--json supported)\n"
            << "  chat         Full-screen chat TUI (same as running bare " << prog << ")\n"
            << "  help         Show help for a command: help run\n\n"
            << B << "Global flags" << R << "\n"
            << "  --no-color   Disable ANSI colors (also: NO_COLOR env, TERM=dumb)\n"
            << "  --version    Show version\n"
            << "  --help       Show help\n\n"
            << B << "ECLIPSE import" << R << "\n"
            << "  run --from-eclipse <file>  Import ECLIPSE .DATA (FIELD/METRIC auto-detected; explicit flags override file)\n\n"
            << DIM << "Tips: " << R << DIM
            << prog << " demo          first run in 5 seconds" << R << "\n"
            << "      " << prog << " doctor        if anything fails" << R << "\n"
            << "      " << prog << " help run      all simulation flags" << R << "\n";
}

}  // namespace haql
