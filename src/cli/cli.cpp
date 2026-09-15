#include "haql/cli/cli.h"
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#if !defined(_WIN32)
#include <unistd.h>
#include <sys/wait.h>
#endif

namespace haql {
namespace {
static bool match(const char* arg, const char* long_name) {
  return std::strcmp(arg, long_name) == 0;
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
  const std::string bad = "|;&$`\\\"'<>*?"; // *? allowed but caution
  // We allow *? in globs but not here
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
      // Check parent traversal already done
    }
  }
  return true;
}
} // anon

ParsedArgs parse_args(int argc, char* argv[]) {
  ParsedArgs args;

  if (argc < 2) {
    args.cmd = Command::NONE;
    return args;
  }

  const char* cmd_str = argv[1];
  int flag_start = 2;
  if (match(cmd_str, "run"))         args.cmd = Command::RUN;
  else if (match(cmd_str, "validate")) args.cmd = Command::VALIDATE;
  else if (match(cmd_str, "predict")) args.cmd = Command::PREDICT;
  else if (match(cmd_str, "chat"))    args.cmd = Command::CHAT;
  else if (match(cmd_str, "status"))  args.cmd = Command::STATUS;
  else if (match(cmd_str, "license")) args.cmd = Command::LICENSE;
  else if (match(cmd_str, "--help") || match(cmd_str, "-h")) {
    args.cmd = Command::NONE;
    args.help = true;
    return args;
  } else if (match(cmd_str, "--version") || match(cmd_str, "-v") || match(cmd_str, "version")) {
    args.cmd = Command::STATUS;
    return args;
  } else if (match(cmd_str, "--hwid")) {
    args.cmd = Command::LICENSE;
    args.license_hwid = true;
    return args;
  } else if (cmd_str[0] == '-') {
    args.cmd = Command::RUN;
    flag_start = 1;
  } else {
    args.cmd = Command::NONE;
    args.help = true;
    return args;
  }

  for (int i = flag_start; i < argc; ++i) {
    const char* a = argv[i];
    if (match(a, "--help") || match(a, "-h")) {
      args.help = true;
    } else if (match(a, "--quiet") || match(a, "-q")) {
      args.quiet = true;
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
      // Also enforce extension sanity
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
    } else if (args.cmd == Command::LICENSE) {
      if (match(a, "--hwid")) args.license_hwid = true;
    } else {
      std::cerr << "Unknown flag: " << a << "\n";
      args.parse_error=true;
      args.help=true;
      return args;
    }
  }

  return args;
}

void print_usage(const char* prog, Command cmd) {
  if (cmd == Command::LICENSE) {
    std::cerr << "Usage: " << prog << " license [status|add]\n\n"
              << "  license status   Show current license (HWID-bound, expiry)\n"
              << "  license add      Chat to add/paste HAQL1. license key (saved to ~/.haql/license.key)\n"
              << "  license --hwid   Show this machine HWID for ordering\n";
    return;
  }
  if (cmd == Command::CHAT) {
    std::cerr << "Usage: " << prog << " chat\n\n"
              << "Start the full-screen chat TUI (same as bare `" << prog << "`).\n\n"
              << "Requires only:\n"
              << "  export HAQL_API_KEY=sk-ant-...   (Anthropic)\n"
              << "  export HAQL_API_KEY=sk-...       (OpenAI)\n"
              << "  export HAQL_API_KEY=sk-or-...    (OpenRouter)\n"
              << "  export HAQL_API_KEY=gsk_...      (Groq)\n\n"
              << "Provider is auto-detected from the key prefix.\n\n"
              << "Commands in chat:\n"
              << "  /run /predict /validate /status  Run locally in place\n"
              << "  /license  Add license key (HAQL1.)\n"
              << "  /exit     Quit\n"
              << "  /clear    Clear transcript\n";
    return;
  }

  std::cerr << "Usage: " << prog << " [command] [options]\n\n"
            << "Default (no args): full-screen chat TUI (opencode-style)\n"
            << "  Just run `" << prog << "` — transcript + input box, /help inside\n\n"
            << "Commands:\n"
            << "  run         Train and evaluate two-phase PINN\n"
            << "  validate    Run validation benchmarks\n"
            << "  predict     Train and predict at a single point\n"
            << "  status      Show model status + license + HWID\n"
            << "  license     Manage HWID-bound license (paste/verify)\n"
            << "  license --hwid  Show Device ID only (for ordering)\n"
            << "  chat        AI assistant (with /license to add key)\n\n"
            << "Run options (short aliases in []):\n"
            << "  -e, --epochs <n>              Training epochs (default: 200)\n"
            << "  --lr <val>                    Learning rate (default: 0.001)\n"
            << "  -n, --interior <n>            Interior collocation points (default: 2000)\n"
            << "  -k, --perm, --permeability <v> Permeability in md (default: 215)  [was --permeability]\n"
            << "  --phi, --porosity <v>         Porosity (default: 0.242)  [was --porosity]\n"
            << "  --pi, --p-init <v>            Initial pressure psi (default: 4800)\n"
            << "  --inj, --injector-rate <v>    Injector rate (bbl/d)\n"
            << "  --prod, --producer-rate <v>   Producer rate (bbl/d)\n"
            << "  --tmax, --t-max <val>         Max time days (default: 150.0)\n"
            << "  --no-idw, --disable-idw       Disable hard well constraints\n"
            << "  -o, --output <file>           CSV output path\n"
            << "  -q, --quiet                   Suppress progress bar\n"
            << "  --lambda-oil <v>   Oil PDE loss weight (default: 1.0)\n"
            << "  --lambda-gas <v>   Gas PDE loss weight (default: 1.0)\n"
            << "  --lambda-bc <v>    BC loss weight (default: 2.0)\n"
            << "  --lambda-ic <v>    IC loss weight (default: 5.0)\n"
            << "  --lambda-well <v>  Peaceman well-equation weight (default: 0.5)\n"
            << "  --lambda-data <v>   Data-fit loss weight (default: 1.0)\n"
            << "  --history-data <file>   History CSV (well_id,t,x,y,rate_oil,rate_gas,bhp_psi)\n"
            << "  --weight-well <v>  Well-region loss weighting (default: 50)\n"
            << "  --boundary <n>     Boundary collocation points (default: 200)\n"
            << "  --initial <n>      Initial collocation points (default: 100)\n"
            << "  --well-pde <n>     Well PDE collocation points (default: 100)\n"
            << "  --eval-time <val>  Evaluation time in days (default: 100.0)\n"
              << "  --pvt <spe1|punq>   PVT table (default: spe1, punq = PUNQ-S3)\n"
              << "  --perm-map <csv>    Permeability map CSV (51×51 or any grid, bilinear)\n"
              << "  --from-eclipse <file> ECLIPSE .DATA file (FIELD/METRIC auto-detected; explicit flags override file)\n"
              << "  --x-inj <v>         Injector x (default: 0.05)\n"
              << "  --y-inj <v>         Injector y (default: 0.05)\n"
              << "  --x-prod <v>        Producer x (default: 0.95)\n"
              << "  --y-prod <v>        Producer y (default: 0.95)\n"
              << "  --rar-interval <n>  RAR adaptive sampling frequency (default: 0=off)\n"
              << "  --grad-clip <v>     Gradient clipping threshold (default: 0=off)\n"
              << "  --no-cosine-decay   Disable cosine LR decay (enabled by default)\n"
              << "  --freeze-idw-after <n> Freeze IDW/well pinning after epoch n (debug)\n"
              << "  --halve-lr-after <n> Halve LR after epoch n (debug)\n"
              << "  --history-out <path> Write per-epoch JSON history to file (default ~/.haql/history/<run_id>.json + /tmp/haql-last-run.json)\n"
              << "  --emit-history      Dump history JSON to stdout (opt-in, default off)\n"
              << "  --json              Alias for --emit-history\n"
              << "  --verbose           Alias for --emit-history\n"
              << "  --emit-ledger       Per-epoch weights/gradnorm to stderr (debug, default off)\n\n"
            << "Examples:\n"
            << "  " << prog << " run -e 50 -n 800 -k 215 --phi 0.24\n"
            << "  " << prog << " run --perm 100 --phi 0.3 --pi 5000 --inj 8000 --prod 15000\n"
            << "  " << prog << " run --perm-map spe10_layer42_51x51.csv -e 50 --phi 0.171\n\n"
            << "Predict options:\n"
            << "  --x <val>  X coordinate (default: 0.5)\n"
            << "  --y <val>  Y coordinate (default: 0.5)\n"
            << "  --t <val>  Time in days (default: 100.0)\n"
            << "  --dim      Output dimensional pressure (psi)\n\n"
             << "Validate options:\n"
              << "  --epochs <n>      Training epochs (default: 200)\n"
              << "  --lr <val>        Learning rate (default: 0.001)\n"
              << "  --tolerance <v>   Pressure tolerance in psi (default: 100.0)\n"
              << "  --with-data <csv>   Also evaluate data-fit loss on CSV (warn if physics degrades)\n\n"
             << "Status: no options required.\n\n"
             << "Global flags:\n"
             << "  --help     Show this message\n";
}

int cmd_chat() {
#if defined(_WIN32)
  std::cerr << "[haql] chat not yet hardened on Windows; use haql-chat.py directly\n";
  return 1;
#else
  const char* candidates[] = {
    "../tools/haql-chat.py",
    "/home/cakepc/Desktop/haql/tools/haql-chat.py",
    "/usr/local/share/haql/tools/haql-chat.py",
    "tools/haql-chat.py",
    "./tools/haql-chat.py",
  };
  std::string script;
  for (auto c : candidates) {
    if (std::filesystem::exists(c) && std::filesystem::is_regular_file(c)) { script = c; break; }
  }
  if (script.empty()) {
    std::cerr << "[haql] haql-chat.py not found (searched ../tools/haql-chat.py)\n";
    return 1;
  }
  // Safe fork+exec without shell — no string-built command
  pid_t pid = fork();
  if (pid < 0) { std::cerr << "fork failed: " << strerror(errno) << "\n"; return 1; }
  if (pid == 0) {
    // child
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wold-style-cast"
    execlp("python3", "python3", script.c_str(), (char*)nullptr);
#pragma GCC diagnostic pop
    _exit(127);
  }
  int status=0;
  if (waitpid(pid, &status, 0) < 0) { std::cerr << "waitpid failed\n"; return 1; }
  if (WIFEXITED(status)) return WEXITSTATUS(status);
  if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
  return 1;
#endif
}

} // namespace haql
