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
    args.cmd = Command::CHAT;
    return args;
  }

  const char* cmd_str = argv[1];
  if (match(cmd_str, "run"))         args.cmd = Command::RUN;
  else if (match(cmd_str, "validate")) args.cmd = Command::VALIDATE;
  else if (match(cmd_str, "predict")) args.cmd = Command::PREDICT;
  else if (match(cmd_str, "chat"))    args.cmd = Command::CHAT;
  else if (match(cmd_str, "status"))  args.cmd = Command::STATUS;
  else if (match(cmd_str, "--help") || match(cmd_str, "-h")) {
    args.cmd = Command::NONE;
    args.help = true;
    return args;
  } else {
    // Default to chat on unrecognized command
    args.cmd = Command::CHAT;
    return args;
  }

  for (int i = 2; i < argc; ++i) {
    const char* a = argv[i];
    if (match(a, "--help") || match(a, "-h")) {
      args.help = true;
    } else if (match(a, "--quiet")) {
      args.quiet = true;
    } else if (match(a, "--epochs") && i + 1 < argc) {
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
    } else if (match(a, "--interior") && i + 1 < argc) {
      args.interior = static_cast<int>(std::atol(argv[++i]));
    } else if (match(a, "--boundary") && i + 1 < argc) {
      args.boundary = static_cast<int>(std::atol(argv[++i]));
    } else if (match(a, "--initial") && i + 1 < argc) {
      args.initial = static_cast<int>(std::atol(argv[++i]));
    } else if (match(a, "--t-max") && i + 1 < argc) {
      args.t_max = std::atof(argv[++i]);
    } else if (match(a, "--well-pde") && i + 1 < argc) {
      args.well_pde = static_cast<int>(std::atol(argv[++i]));
    } else if (match(a, "--eval-time") && i + 1 < argc) {
      args.eval_time = std::atof(argv[++i]);
    } else if (match(a, "--output") && i + 1 < argc) {
      args.output = argv[++i];
    } else if (match(a, "--injector-rate") && i + 1 < argc) {
      args.injector_rate = std::atof(argv[++i]);
    } else if (match(a, "--producer-rate") && i + 1 < argc) {
      args.producer_rate = std::atof(argv[++i]);
    } else if (match(a, "--porosity") && i + 1 < argc) {
      args.porosity = std::atof(argv[++i]);
    } else if (match(a, "--permeability") && i + 1 < argc) {
      args.permeability = std::atof(argv[++i]);
    } else if (match(a, "--p-init") && i + 1 < argc) {
      args.p_init = std::atof(argv[++i]);
    } else if (match(a, "--disable-idw")) {
      args.disable_idw = true;
    } else if (match(a, "--target-inj") && i + 1 < argc) {
      args.target_inj_psi = std::atof(argv[++i]);
    } else if (match(a, "--target-prod") && i + 1 < argc) {
      args.target_prod_psi = std::atof(argv[++i]);
    } else if (match(a, "--target-sg") && i + 1 < argc) {
      args.target_sg = std::atof(argv[++i]);
    } else if (match(a, "--grid") && i + 1 < argc) {
      args.grid = std::atoi(argv[++i]);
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
    } else {
      std::cerr << "Unknown flag: " << a << "\n";
    }
  }

  return args;
}

void print_usage(const char* prog, Command cmd) {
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
              << "  /clear    Clear conversation\n";
    return;
  }

  std::cerr << "Usage: " << prog << " [command] [options]\n\n"
            << "Default (no args): start AI reservoir engineering assistant\n\n"
            << "Commands:\n"
            << "  run         Train and evaluate two-phase PINN\n"
            << "  validate    Run validation benchmarks\n"
            << "  predict     Train and predict at a single point\n"
            << "  status      Show model status\n\n"
            << "Run options:\n"
            << "  --epochs <n>       Training epochs (default: 200)\n"
            << "  --lr <val>         Learning rate (default: 0.001)\n"
            << "  --lambda-oil <v>   Oil PDE loss weight (default: 1.0)\n"
            << "  --lambda-gas <v>   Gas PDE loss weight (default: 1.0)\n"
            << "  --lambda-bc <v>    BC loss weight (default: 2.0)\n"
            << "  --lambda-ic <v>    IC loss weight (default: 5.0)\n"
            << "  --lambda-well <v>  Peaceman well-equation weight (default: 0.5)\n"
            << "  --weight-well <v>  Well-region loss weighting (default: 50)\n"
            << "  --interior <n>     Interior collocation points (default: 2000)\n"
            << "  --boundary <n>     Boundary collocation points (default: 200)\n"
            << "  --initial <n>      Initial collocation points (default: 100)\n"
            << "  --t-max <val>      Max simulation time (default: 150.0)\n"
            << "  --well-pde <n>     Well PDE collocation points (default: 100)\n"
            << "  --eval-time <val>  Evaluation time in days (default: 100.0)\n"
<< "  --output <file>    CSV output path\n"
             << "  --injector-rate <v> Override injector rate (bbl/d)\n"
             << "  --producer-rate <v> Override producer rate (bbl/d)\n"
             << "  --porosity <v>      Override porosity (default: 0.242)\n"
             << "  --permeability <v>  Override permeability in md (default: 215)\n"
             << "  --p-init <v>        Override initial pressure in psi (default: 4800)\n"
             << "  --disable-idw       Disable hard well constraints\n"
             << "  --quiet            Suppress progress bar\n\n"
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
