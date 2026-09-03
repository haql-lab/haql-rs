#include "haql/cli/cli.h"
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

namespace haql {

static bool match(const char* arg, const char* long_name) {
  return std::strcmp(arg, long_name) == 0;
}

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
    // Bare flags with no command: treat as `run` and parse from argv[1]
    args.cmd = Command::RUN;
    flag_start = 1;
  } else {
    // Unknown command: show onboarding help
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
      args.epochs = static_cast<int>(std::atol(argv[++i]));
    } else if (match(a, "--lr") && i + 1 < argc) {
      args.lr = std::atof(argv[++i]);
    } else if (match(a, "--lambda-oil") && i + 1 < argc) {
      args.lambda_oil = std::atof(argv[++i]);
    } else if (match(a, "--lambda-gas") && i + 1 < argc) {
      args.lambda_gas = std::atof(argv[++i]);
    } else if (match(a, "--lambda-bc") && i + 1 < argc) {
      args.lambda_bc = std::atof(argv[++i]);
    } else if (match(a, "--lambda-ic") && i + 1 < argc) {
      args.lambda_ic = std::atof(argv[++i]);
    } else if (match(a, "--lambda-well") && i + 1 < argc) {
      args.lambda_well = std::atof(argv[++i]);
    } else if (match(a, "--weight-well") && i + 1 < argc) {
      args.weight_well = std::atof(argv[++i]);
    } else if ((match(a, "--interior") || match(a, "-n") || match(a, "--n")) && i + 1 < argc) {
      args.interior = static_cast<int>(std::atol(argv[++i]));
      if (args.interior < 300) {
        std::cerr << "[haql] --interior " << args.interior << " too small, clamping to 300 (use >=500 recommended)\n";
        args.interior = 300;
      }
    } else if (match(a, "--boundary") && i + 1 < argc) {
      args.boundary = static_cast<int>(std::atol(argv[++i]));
    } else if (match(a, "--initial") && i + 1 < argc) {
      args.initial = static_cast<int>(std::atol(argv[++i]));
    } else if ((match(a, "--t-max") || match(a, "--tmax")) && i + 1 < argc) {
      args.t_max = std::atof(argv[++i]);
    } else if (match(a, "--well-pde") && i + 1 < argc) {
      args.well_pde = static_cast<int>(std::atol(argv[++i]));
    } else if (match(a, "--eval-time") && i + 1 < argc) {
      args.eval_time = std::atof(argv[++i]);
    } else if ((match(a, "--output") || match(a, "-o")) && i + 1 < argc) {
      args.output = argv[++i];
    } else if ((match(a, "--perm-map") || match(a, "--perm_map")) && i + 1 < argc) {
      args.perm_map = argv[++i];
    } else if ((match(a, "--injector-rate") || match(a, "--inj")) && i + 1 < argc) {
      args.injector_rate = std::atof(argv[++i]);
    } else if ((match(a, "--producer-rate") || match(a, "--prod")) && i + 1 < argc) {
      args.producer_rate = std::atof(argv[++i]);
    } else if ((match(a, "--porosity") || match(a, "--phi")) && i + 1 < argc) {
      args.porosity = std::atof(argv[++i]);
    } else if ((match(a, "--permeability") || match(a, "--perm") || match(a, "-k")) && i + 1 < argc) {
      args.permeability = std::atof(argv[++i]);
    } else if ((match(a, "--p-init") || match(a, "--pi")) && i + 1 < argc) {
      args.p_init = std::atof(argv[++i]);
    } else if (match(a, "--pvt") && i + 1 < argc) {
      std::string v = argv[++i];
      args.pvt = (v == "punq") ? 1 : 0;
    } else if (match(a, "--x-inj") && i + 1 < argc) {
      args.x_inj = std::atof(argv[++i]);
    } else if (match(a, "--y-inj") && i + 1 < argc) {
      args.y_inj = std::atof(argv[++i]);
    } else if (match(a, "--x-prod") && i + 1 < argc) {
      args.x_prod = std::atof(argv[++i]);
    } else if (match(a, "--y-prod") && i + 1 < argc) {
      args.y_prod = std::atof(argv[++i]);
    } else if (match(a, "--disable-idw") || match(a, "--no-idw")) {
      args.disable_idw = true;
    } else if (match(a, "--target-inj") && i + 1 < argc) {
      args.target_inj_psi = std::atof(argv[++i]);
    } else if (match(a, "--target-prod") && i + 1 < argc) {
      args.target_prod_psi = std::atof(argv[++i]);
    } else if (match(a, "--target-sg") && i + 1 < argc) {
      args.target_sg = std::atof(argv[++i]);
    } else if (match(a, "--grid") && i + 1 < argc) {
      args.grid = std::atoi(argv[++i]);
    } else if (match(a, "--rar-interval") && i + 1 < argc) {
      args.rar_interval = static_cast<int>(std::atol(argv[++i]));
    } else if (match(a, "--grad-clip") && i + 1 < argc) {
      args.grad_clip = std::atof(argv[++i]);
    } else if (match(a, "--no-cosine-decay")) {
      args.cosine_decay = false;
    } else if (match(a, "--x") && i + 1 < argc) {
      args.x = std::atof(argv[++i]);
    } else if (match(a, "--y") && i + 1 < argc) {
      args.y = std::atof(argv[++i]);
    } else if (match(a, "--t") && i + 1 < argc) {
      args.t = std::atof(argv[++i]);
    } else if (match(a, "--tolerance") && i + 1 < argc) {
      args.tolerance = std::atof(argv[++i]);
    } else if (match(a, "--dim")) {
      args.dim = true;
    } else if (args.cmd == Command::LICENSE) {
      if (match(a, "--hwid")) args.license_hwid = true;
      // else ignore subcommand status/add
    } else {
      std::cerr << "Unknown flag: " << a << "\n";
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
              << "Start an interactive AI reservoir engineering assistant.\n\n"
              << "Requires only:\n"
              << "  export HAQL_API_KEY=sk-ant-...   (Anthropic)\n"
              << "  export HAQL_API_KEY=sk-...       (OpenAI)\n"
              << "  export HAQL_API_KEY=sk-or-...    (OpenRouter)\n"
              << "  export HAQL_API_KEY=gsk_...      (Groq)\n\n"
              << "Provider is auto-detected from the key prefix.\n\n"
              << "Commands in chat:\n"
              << "  /exit     Quit\n"
              << "  /clear    Clear conversation\n"
              << "  /license  Add license key (HAQL1.)\n";
    return;
  }

  std::cerr << "Usage: " << prog << " [command] [options]\n\n"
            << "Default (no args): welcome + Device ID + license activation (Claude Code-style)\n"
            << "  Just run `" << prog << "` — shows banner, auto-detected HWID, and paste prompt\n\n"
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
            << "  --weight-well <v>  Well-region loss weighting (default: 50)\n"
            << "  --boundary <n>     Boundary collocation points (default: 200)\n"
            << "  --initial <n>      Initial collocation points (default: 100)\n"
            << "  --well-pde <n>     Well PDE collocation points (default: 100)\n"
            << "  --eval-time <val>  Evaluation time in days (default: 100.0)\n"
              << "  --pvt <spe1|punq>   PVT table (default: spe1, punq = PUNQ-S3)\n"
              << "  --perm-map <csv>    Permeability map CSV (51×51 or any grid, bilinear)\n"
              << "  --x-inj <v>         Injector x (default: 0.05)\n"
              << "  --y-inj <v>         Injector y (default: 0.05)\n"
              << "  --x-prod <v>        Producer x (default: 0.95)\n"
              << "  --y-prod <v>        Producer y (default: 0.95)\n"
              << "  --rar-interval <n>  RAR adaptive sampling frequency (default: 0=off)\n"
              << "  --grad-clip <v>     Gradient clipping threshold (default: 0=off)\n"
              << "  --no-cosine-decay   Disable cosine LR decay (enabled by default)\n\n"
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
             << "  --tolerance <v>   Pressure tolerance in psi (default: 100.0)\n\n"
             << "Status: no options required.\n\n"
             << "Global flags:\n"
             << "  --help     Show this message\n";
}

int cmd_chat() {
  const char* candidates[] = {
    "../tools/haql-chat.py",
    "/home/cakepc/Desktop/haql/tools/haql-chat.py",
    "/usr/local/share/haql/tools/haql-chat.py",
  };
  std::string script = candidates[0];
  for (auto c : candidates) {
    if (FILE* f = std::fopen(c, "r")) { std::fclose(f); script = c; break; }
  }
  std::string cmd = "python3 " + script;
  return std::system(cmd.c_str());
}

} // namespace haql
