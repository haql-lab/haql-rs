#include "haql/cli/terminal.h"
#include "haql/core/types.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

// POSIX terminal width
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <sys/ioctl.h>
#include <unistd.h>
#endif

namespace haql {

static const char* BOLD    = "\033[1m";
static const char* GREEN   = "\033[32m";
static const char* YELLOW  = "\033[33m";
static const char* RED     = "\033[31m";

static const char* RESET   = "\033[0m";

int Terminal::width() const {
#ifdef _WIN32
  CONSOLE_SCREEN_BUFFER_INFO csbi;
  if (GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &csbi))
    return static_cast<int>(csbi.srWindow.Right - csbi.srWindow.Left + 1);
#else
  struct winsize w;
  if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &w) == 0 && w.ws_col > 0)
    return static_cast<int>(w.ws_col);
#endif
  return 80;
}

void Terminal::progress(int current, int total, double total_loss, double) {
  if (quiet_) return;

  int w = width() - 18; // reserve for "[epoch NNN/E]"
  if (w < 10) w = 10;

  double frac = static_cast<double>(current) / static_cast<double>(total);
  int bar_w = w - 2;
  int filled = static_cast<int>(std::round(frac * static_cast<double>(bar_w)));
  if (filled < 0) filled = 0;
  if (filled > bar_w) filled = bar_w;

  std::string bar;
  bar.reserve(static_cast<std::size_t>(bar_w));
  for (int i = 0; i < bar_w; ++i)
    bar += (i < filled) ? '=' : ' ';

  // Color the filled portion green if done, yellow otherwise
  const char* color = (current >= total) ? GREEN : YELLOW;
  std::cout << "\r" << BOLD << "[" << RESET
            << std::setw(4) << current << "/" << std::setw(4) << total
            << BOLD << "] " << RESET
            << "[" << color << bar << RESET << "]"
            << " loss=" << std::scientific << std::setprecision(2) << total_loss
            << std::flush;

  if (current >= total)
    std::cout << "\n";
}

static std::string bar_graph(double fraction, int width) {
  if (fraction < 0.0) fraction = 0.0;
  if (fraction > 1.0) fraction = 1.0;
  int filled = static_cast<int>(std::round(fraction * static_cast<double>(width)));
  std::string out;
  out.reserve(static_cast<std::size_t>(width));
  for (int i = 0; i < width; ++i)
    out += (i < filled) ? '#' : ' ';
  return out;
}

void Terminal::results_table(const PINNResults& r, const FDMTargets& fdm) {
  // ── Loss Breakdown ─────────────────────────────────────────────────
  std::cout << BOLD << "\n Loss Breakdown\n" << RESET
            << " ┌─────────────────────────────────────────────────────────────────┐\n";

  double losses[] = {r.loss_oil, r.loss_gas, r.loss_bc, r.loss_ic, r.loss_bounds};
  const char* names[] = {"Oil PDE  ", "Gas PDE  ", "BC       ", "IC       ", "Bounds   "};
  Real max_loss = 0;
  for (auto l : losses)
    if (l > max_loss) max_loss = l;

  int bar_w = 36;

  for (int i = 0; i < 5; ++i) {
    double frac = (max_loss > 1e-30) ? losses[i] / max_loss : 0.0;
    std::cout << " │ " << names[i] << " " << std::scientific << std::setprecision(2)
              << losses[i] << " "
              << GREEN << bar_graph(frac, bar_w) << RESET << " │\n";
  }
  std::cout << " └─────────────────────────────────────────────────────────────────┘\n"
            << BOLD << " Total Loss: " << RESET
            << std::scientific << std::setprecision(4) << r.total_loss
            << " (" << r.epochs << " epochs)\n\n";

  // ── Well Results Table ──────────────────────────────────────────────
  // Column widths: setw values: name=12, pressure=9, sg=6, target=14, match=5
  // Between │ separators: 1+W+1 → header dashes = W+2
  std::cout << BOLD << " Well Results\n" << RESET
            << " ┌──────────────┬───────────┬─────────┬────────────────┬───────┐\n"
            << " │ Well         │  Pressure │    Sg   │ Target         │ Match │\n"
            << " ├──────────────┼───────────┼─────────┼────────────────┼───────┤\n";

  for (const auto& w : r.wells) {
    bool has_target = (w.p_target > 0.0 || w.sg_target >= 0.0);
    bool p_match = has_target && std::abs(w.p_psi - w.p_target) < 5.0;
    bool sg_match = has_target && (w.sg_target < 0.0 || std::abs(w.sg - w.sg_target) < 0.005);
    bool match = (w.sg_target < 0.0) ? p_match : (p_match && sg_match);

    std::cout << " │ " << std::left << std::setw(12) << w.name << " │"
              << " " << std::right << std::fixed << std::setprecision(0)
              << std::setw(9) << w.p_psi << " │"
              << " " << std::fixed << std::setprecision(1)
              << std::setw(6) << (w.sg * 100.0) << "% │";

    if (has_target) {
      std::string t = std::to_string(static_cast<int>(w.p_target)) + " psi";
      if (w.sg_target >= 0.0)
        t += " / " + std::to_string(static_cast<int>(w.sg_target * 100.0)) + "%";
      std::cout << " " << std::left << std::setw(14) << t << " │"
                << " " << (match ? GREEN : RED) << "  ✓  " << RESET << " │\n";
    } else {
      std::cout << " " << std::left << std::setw(14) << "N/A" << " │"
                << "       │\n";
    }
  }

  std::cout << " └──────────────┴───────────┴─────────┴────────────────┴───────┘\n";

  // ── FDM Reference Comparison ───────────────────────────────────────
  std::cout << "\n " << BOLD << "FDM Reference Comparison" << RESET << "\n"
            << " ┌────────────────────┬────────────┬────────────┬──────────┐\n"
            << " │ Variable           │ PINN       │ FDM        │ Δ        │\n"
            << " ├────────────────────┼────────────┼────────────┼──────────┤\n";

  auto row = [&](const std::string& name, double pinn_val, double fdm_val,
                  const char*) {
    double diff = std::abs(pinn_val - fdm_val);
    const char* color = (diff < 10.0) ? GREEN : (diff < 50.0 ? YELLOW : RED);
    std::cout << " │ " << std::left << std::setw(18) << name << " │"
              << std::right << std::fixed << std::setprecision(0)
              << std::setw(10) << pinn_val << " │"
              << std::setw(10) << fdm_val << " │"
              << color << std::setw(8) << diff << RESET << " │\n";
  };

  row("Inj Pressure", r.p_inj_psi, fdm.p_inj, "psi");
  row("Prod Pressure", r.p_prod_psi, fdm.p_prod, "psi");

  auto sg_row = [&](const std::string& name, double pinn_val, double fdm_val) {
    double diff = std::abs(pinn_val - fdm_val);
    const char* color = (diff < 0.005) ? GREEN : (diff < 0.02 ? YELLOW : RED);
    std::cout << " │ " << std::left << std::setw(18) << name << " │"
              << std::right << std::fixed << std::setprecision(1)
              << std::setw(9) << (pinn_val * 100.0) << "% │"
              << std::setw(9) << (fdm_val * 100.0) << "% │"
              << color << std::setw(7) << (diff * 100.0) << "%" << RESET << " │\n";
  };

  sg_row("Prod Sg", r.sg_prod, fdm.sg_prod);

  std::cout << " └────────────────────┴────────────┴────────────┴──────────┘\n\n";

  // ── Verdict ────────────────────────────────────────────────────────
  bool all_pass =
    std::abs(r.p_inj_psi - fdm.p_inj) < 5.0 &&
    std::abs(r.p_prod_psi - fdm.p_prod) < 5.0 &&
    std::abs(r.sg_prod - fdm.sg_prod) < 0.005;

  if (all_pass) {
    std::cout << GREEN << " ✓ All targets matched within tolerance.\n" << RESET;
  } else {
    std::cout << YELLOW << " ⚠ Results outside tolerance — more training may help.\n" << RESET;
  }
}

void Terminal::error(const std::string& msg) {
  std::cerr << RED << "Error: " << RESET << msg << "\n";
}

void Terminal::success(const std::string& msg) {
  std::cout << GREEN << "✓ " << RESET << msg << "\n";
}

} // namespace haql
