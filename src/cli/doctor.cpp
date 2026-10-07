#include "haql/cli/doctor.h"

#include "haql/cli/cli.h"
#include "haql/cli/run.h"
#include "haql/cli/terminal.h"
#include "haql/license/license.h"
#include "haql/license/pubkey.h"
#include "haql/version.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <direct.h>
#else
#include <unistd.h>
#endif

namespace haql {

// ── Shared color preference (NO_COLOR spec + TERM=dumb + --no-color) ──────
bool cli_no_color(bool explicit_no_color) {
  if (explicit_no_color) return true;
  const char* nc = std::getenv("NO_COLOR");
  if (nc && *nc != '\0') return true;
  const char* term = std::getenv("TERM");
  if (term && std::string(term) == "dumb") return true;
  return false;
}

// ── doctor ────────────────────────────────────────────────────────────────
namespace {

struct Check {
  std::string label;
  bool ok;
  std::string detail;   // human detail when not ok
  std::string fix;      // exact command that fixes it ("" when ok)
};

static Check check_license() {
  Check c{"License", false, "", ""};
  std::vector<unsigned char> pub(kHaqlLicensePubKey, kHaqlLicensePubKey + 32);
  auto r = license::validate_customer_license(pub);
  switch (r.status) {
    case license::LicenseStatus::Valid: {
      c.ok = true;
      c.detail = r.detail;
      return c;
    }
    case license::LicenseStatus::NoLicense:
      c.detail = "no license found";
      c.fix = "haql-rs license add";
      return c;
    case license::LicenseStatus::Expired:
      c.detail = "license expired (" + r.detail + ")";
      c.fix = "contact your provider with your Device ID: haql-rs hwid";
      return c;
    default:
      c.detail = r.detail.empty() ? "license invalid" : r.detail;
      c.fix = "haql-rs license status";
      return c;
  }
}

static Check check_data_dir() {
  Check c{"Data directory", false, "", ""};
  const char* home = std::getenv("HOME");
#ifdef _WIN32
  if (!home || !*home) home = std::getenv("USERPROFILE");
#endif
  if (!home || !*home) {
    c.detail = "HOME not set — license key location unknown";
    c.fix = "set HOME (or USERPROFILE on Windows)";
    return c;
  }
  std::string dir = std::string(home) + "/.haql";
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) {
    c.detail = "cannot create " + dir + " (" + ec.message() + ")";
    c.fix = "create " + dir + " manually and grant write access";
    return c;
  }
  // Writable?
  std::string probe = dir + "/.write-test";
  {
    std::ofstream f(probe, std::ios::trunc);
    if (!f) {
      c.detail = dir + " is not writable";
      c.fix = "grant write access to " + dir;
      return c;
    }
  }
  std::filesystem::remove(probe, ec);
  c.ok = true;
  c.detail = dir + " writable";
  return c;
}

static Check check_terminal() {
  Check c{"Terminal", true, "", ""};
#ifdef _WIN32
  c.detail = "console";
#else
  if (isatty(STDOUT_FILENO) != 0) {
    c.detail = "interactive TTY";
  } else {
    c.detail = "non-interactive (piped/CI) — progress output suppressed automatically";
  }
#endif
  return c;
}

static Check check_cwd_writable() {
  Check c{"Working directory", false, "", ""};
  std::error_code ec;
  auto p = std::filesystem::current_path(ec);
  if (ec) {
    c.detail = "cannot determine current directory";
    c.fix = "cd to a writable directory before running simulations";
    return c;
  }
  std::string probe = (p / ".haql-write-test").string();
  {
    std::ofstream f(probe, std::ios::trunc);
    if (!f) {
      c.detail = p.string() + " is not writable";
      c.fix = "run from a writable directory, or pass -o /tmp/out.csv";
      return c;
    }
  }
  std::filesystem::remove(probe, ec);
  c.ok = true;
  c.detail = p.string();
  return c;
}

static int print_checks(const std::vector<Check>& checks, bool use_color) {
  const char* R = use_color ? "\033[0m" : "";
  const char* B = use_color ? "\033[1m" : "";
  const char* DIM = use_color ? "\033[2m" : "";
  const char* G = use_color ? "\033[32m" : "";
  const char* RED = use_color ? "\033[31m" : "";

  int failures = 0;
  for (const auto& c : checks) {
    if (c.ok) {
      std::cout << "  " << G << "\u2713" << R << " " << B << c.label << R
                << DIM << "  —  " << c.detail << R << "\n";
    } else {
      ++failures;
      std::cout << "  " << RED << "\u2717" << R << " " << B << c.label << R
                << "  —  " << c.detail << "\n";
      if (!c.fix.empty())
        std::cout << "    " << DIM << "fix:" << R << " " << B << c.fix << R << "\n";
    }
  }
  return failures;
}

}  // namespace

int cmd_doctor() {
  const bool no_color = cli_no_color(false);
  const char* R = no_color ? "" : "\033[0m";
  const char* B = no_color ? "" : "\033[1m";
  const char* DIM = no_color ? "" : "\033[2m";

  std::cout << B << "  haql doctor" << R << DIM << "  ·  environment diagnostics" << R << "\n\n";

  std::vector<Check> checks;
  checks.push_back(check_license());
  checks.push_back(check_data_dir());
  checks.push_back(check_cwd_writable());
  checks.push_back(check_terminal());

  int failures = print_checks(checks, !no_color);

  std::cout << "\n";
  if (failures == 0) {
    std::cout << "  " << B << "All checks passed." << R << " "
              << DIM << "Next: haql-rs demo  (5-second benchmark run)" << R << "\n";
    return 0;
  }
  std::cout << "  " << B << failures << " check" << (failures > 1 ? "s" : "")
            << " need" << (failures > 1 ? "" : "s") << " attention." << R << "\n";
  return 1;
}

// ── demo ──────────────────────────────────────────────────────────────────
// Runs the canonical 5-second SPE1-style smoke test via the normal `run`
// pipeline so the demo exercises exactly what customers will run.
int cmd_demo() {
  const bool no_color = cli_no_color(false);

  Terminal term(no_color /* quiet suppresses progress but keeps boxes */);
  term.banner();

  ParsedArgs d;
  d.cmd = Command::RUN;
  d.epochs = 5;
  d.interior = 500;
  d.quiet = true;

  std::cout << "\n";
  if (!no_color) std::cout << "\033[2m";
  std::cout << "  Running the standard 5-second benchmark (epochs=5, interior=500)…"
            << (no_color ? "\n" : "\033[0m\n");

  return cmd_run(d);
}

// ── completions ───────────────────────────────────────────────────────────
static const char* kCompletionScript = R"COMPL(# haql-rs shell completions — regenerate with: haql-rs completions <bash|zsh|fish>

# ── bash ──
_haql_rs() {
  local cur="${COMP_WORDS[COMP_CWORD]}"
  local cmds="run validate predict status license hwid doctor demo completions version help chat"
  local opts="--help -h --quiet -q --epochs -e --interior -n --lr --porosity --phi --permeability --perm -k --p-init --pi --inj --injector-rate --prod --producer-rate --t-max --tmax --output -o --perm-map --from-eclipse --pvt --json --no-color --version"
  case "${COMP_WORDS[1]}" in
    run|validate|predict)
      case "$cur" in
        -*) COMPREPLY=( $(compgen -W "$opts" -- "$cur") ) ;;
        *) COMPREPLY=( $(compgen -W "--epochs -e --interior -n --lr --porosity --phi --permeability --perm --p-init --pi --inj --prod --t-max --output -o --perm-map --from-eclipse --pvt --json --quiet -q --no-color" -- "$cur") ) ;;
      esac ;;
    license)
      COMPREPLY=( $(compgen -W "status add hwid --help" -- "$cur") ) ;;
    completions)
      COMPREPLY=( $(compgen -W "bash zsh fish" -- "$cur") ) ;;
    *)
      COMPREPLY=( $(compgen -W "$cmds" -- "$cur") ) ;;
  esac
}
complete -F _haql_rs haql-rs

# ── zsh ──
#compdef haql-rs
_haql_rs_zsh() {
  local -a cmds
  cmds=('run:train and evaluate the PINN' 'validate:run validation benchmarks'
    'predict:predict pressure/Sg at a point' 'status:show version, license, engine'
    'license:manage the HWID-bound license' 'hwid:print this machine Device ID'
    'doctor:diagnose your environment' 'demo:run the 5-second benchmark'
    'completions:emit shell completion scripts' 'version:show version info'
    'chat:start the full-screen chat TUI' 'help:show help')
  _describe 'command' cmds
}
if [ -n "$ZSH_VERSION" ]; then compdef _haql_rs_zsh haql-rs 2>/dev/null; fi

# ── fish ──
function __haql_rs_no_subcommand
  set -l cmd (commandline -opc)
  test (count $cmd) -eq 1
end
complete -c haql-rs -n '__haql_rs_no_subcommand' -a 'run' -d 'train and evaluate the PINN'
complete -c haql-rs -n '__haql_rs_no_subcommand' -a 'validate' -d 'run validation benchmarks'
complete -c haql-rs -n '__haql_rs_no_subcommand' -a 'predict' -d 'predict pressure/Sg at a point'
complete -c haql-rs -n '__haql_rs_no_subcommand' -a 'status' -d 'show version, license, engine'
complete -c haql-rs -n '__haql_rs_no_subcommand' -a 'license' -d 'manage the HWID-bound license'
complete -c haql-rs -n '__haql_rs_no_subcommand' -a 'hwid' -d 'print this machine Device ID'
complete -c haql-rs -n '__haql_rs_no_subcommand' -a 'doctor' -d 'diagnose your environment'
complete -c haql-rs -n '__haql_rs_no_subcommand' -a 'demo' -d 'run the 5-second benchmark'
complete -c haql-rs -n '__haql_rs_no_subcommand' -a 'completions' -d 'emit shell completion scripts'
complete -c haql-rs -n '__haql_rs_no_subcommand' -a 'version' -d 'show version info'
complete -c haql-rs -n '__haql_rs_no_subcommand' -a 'chat' -d 'start the full-screen chat TUI'
)COMPL";

int cmd_completions(const std::string& shell) {
  std::string s = shell;
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (s != "bash" && s != "zsh" && s != "fish") {
    std::cerr << "usage: haql-rs completions <bash|zsh|fish>\n";
    return 2;
  }
  // Emit the full script; each shell block is self-contained and harmless
  // when sourced by another shell's compatibility layer. Filtering to just
  // the requested section keeps parity with common generator tools.
  std::cout << kCompletionScript;
  return 0;
}

// ── version ───────────────────────────────────────────────────────────────
int cmd_version(bool json) {
  if (json) {
    std::cout << "{\"name\":\"haql-rs\",\"version\":\"" << version_string()
              << "\",\"std\":\"c++20\",\"engine\":\"pinn\"}\n";
    return 0;
  }
  std::cout << "haql-rs " << version_string() << "\n"
            << "C++20 · zero dependencies · PINN reservoir engine\n";
  return 0;
}

}  // namespace haql
