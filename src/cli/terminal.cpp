#include "haql/cli/terminal.h"
#include "haql/core/types.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#else
#include <sys/ioctl.h>
#include <unistd.h>
#endif

namespace haql {

// ── Theme Palette ──────────────────────────────────────────────────────────
//   Brand accent: magenta (logo, headers, phase markers, progress, oil PDE)
//   Secondary:    cyan    (data bars, sub-headers, gas PDE, timing)
//   Success:      green   (matched targets, done)
//   Warning:      yellow  (loss value, caution)
//   Error:        red     (mismatch, failure)
//   Layout:       blue    (tables)

static const char* RESET   = "\033[0m";
static const char* BOLD    = "\033[1m";
static const char* DIM     = "\033[2m";

// Color assignments — codes 31-37, 41-47
static const char* MAGENTA = "\033[35m";   // brand
static const char* CYAN    = "\033[36m";   // secondary
static const char* GREEN   = "\033[32m";   // success
static const char* YELLOW  = "\033[33m";   // warning
static const char* RED     = "\033[31m";   // error
static const char* BLUE    = "\033[34m";   // layout
static const char* WHITE   = "\033[37m";

static const char* BG_MAGENTA = "\033[45m";
static const char* BG_GREEN   = "\033[42m";
static const char* BG_YELLOW  = "\033[43m";
static const char* BG_RED     = "\033[41m";

// ── Terminal width ─────────────────────────────────────────────────────────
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

// ── Timer ──────────────────────────────────────────────────────────────────
Terminal::Terminal(bool quiet) : quiet_(quiet), t0_(Clock::now()), phase_t0_(t0_) {}

void Terminal::reset_timer() { t0_ = Clock::now(); phase_t0_ = t0_; }

double Terminal::elapsed_ms() const {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0_).count();
}

// ── Helpers ────────────────────────────────────────────────────────────────
static std::string format_ms(double ms) {
  if (ms < 1000.0) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.0fms", ms);
    return buf;
  }
  double s = ms / 1000.0;
  if (s < 60.0) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1fs", s);
    return buf;
  }
  int m = static_cast<int>(s) / 60;
  double rem = s - m * 60.0;
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%dm%.0fs", m, rem);
  return buf;
}

static std::string format_time(double seconds) {
  if (seconds < 60.0) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1fs", seconds);
    return buf;
  }
  int m = static_cast<int>(seconds) / 60;
  double rem = seconds - m * 60.0;
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%dm %.1fs", m, rem);
  return buf;
}

static std::string progress_bar(int filled, int total_w, bool done) {
  // Unicode block characters
  const char* empty = "░";
  const char* color = done ? BG_GREEN : BG_MAGENTA;
  std::string out;
  out.reserve(static_cast<std::size_t>(total_w) * 4);
  for (int i = 0; i < total_w; ++i) {
    if (i < filled)
      out += color, out += " ", out += RESET;
    else
      out += DIM, out += empty, out += RESET;
  }
  return out;
}

static bool stdout_is_tty() {
#ifdef _WIN32
  return _isatty(_fileno(stdout)) != 0;
#else
  return isatty(STDOUT_FILENO) != 0;
#endif
}

// Sparkline: maps a loss window (lo→hi) onto unicode half-block levels.
static std::string sparkline(const std::deque<double>& vals, std::size_t width) {
  static const char* levels[] = {"▁","▂","▃","▄","▅","▆","▇","█"};
  if (vals.empty()) return std::string(width, ' ');
  if (width < 2) width = 2;
  double lo = *std::min_element(vals.begin(), vals.end());
  double hi = *std::max_element(vals.begin(), vals.end());
  double rng = hi - lo;
  std::string out;
  out.reserve(width * 4);
  std::size_t n = vals.size();
  for (std::size_t i = 0; i < width; ++i) {
    std::size_t idx = (n > 1) ? (i * (n - 1)) / (width - 1) : 0;
    double v = vals[idx];
    int lvl = 0;
    if (rng > 1e-30) {
      double f = (v - lo) / rng * 7.0;
      lvl = static_cast<int>(f + 0.5);
      if (lvl < 0) lvl = 0;
      if (lvl > 7) lvl = 7;
    }
    out += levels[lvl];
  }
  return out;
}

// A row segment: optional color applied around text; visible width = text.size().
struct Seg { const char* color; std::string text; };
static std::string compose_row(int inner, const std::vector<Seg>& segs) {
  std::string out;
  std::size_t vis = 0;
  for (const auto& s : segs) {
    if (s.color) out += s.color;
    out += s.text;
    if (s.color) out += RESET;
    vis += s.text.size();
  }
  if (vis < static_cast<std::size_t>(inner)) {
    long pad = static_cast<long>(inner) - static_cast<long>(vis);
    if (pad > 0) out += std::string(static_cast<std::size_t>(pad), ' ');
  }
  return out;
}

// Repeat a (possibly multi-byte UTF-8) char literal.
static std::string repeat(const char* s, std::size_t n) {
  std::string out;
  out.reserve(n * 4);
  for (std::size_t i = 0; i < n; ++i) out += s;
  return out;
}

// ── Banner ─────────────────────────────────────────────────────────────────
void Terminal::banner() {
  if (quiet_) return;

  const char* logo[] = {
    "",
    "  ██╗  ██╗ █████╗   ██████╗ ██╗         ██████╗ ███████╗",
    "  ██║  ██║██╔══██╗ ██╔═══██╗██║         ██╔══██╗██╔════╝",
    "  ███████║███████║ ██║   ██║██║         ██████╔╝███████╗",
    "  ██╔══██║██╔══██║ ██║▄▄ ██║██║         ██╔══██╗╚════██║",
    "  ██║  ██║██║  ██║ ╚██████╔╝███████╗    ██║  ██║███████║",
    "  ╚═╝  ╚═╝╚═╝  ╚═╝  ╚══▀▀═╝ ╚══════╝    ╚═╝  ╚═╝╚══════╝",
    "",
  };

  for (const auto& line : logo)
    std::cout << MAGENTA << line << RESET << "\n";

  std::cout << MAGENTA << DIM << "  ─── Physics-Informed Neural Network for Reservoir Simulation ───"
             << RESET << "\n";
  // version line like Claude Code — dim, right under banner
  std::cout << DIM << "  " << RESET << MAGENTA << BOLD << "≡ " << RESET << DIM
            << "haql v0.1.0  ·  C++20  ·  PINN Reservoir Engine"
            << "  ·  " << DIM << "https://github.com/No1MLEngineer/haql-rs" << RESET << "\n\n";
}

// ── Onboarding (Claude Code-style welcome + license boxes) ───────────────
void Terminal::welcome_box(const std::string& hwid,
                           const std::string& license_detail,
                           bool is_valid, int days_remaining,
                           bool has_license) {
  if (quiet_) return;
  const std::size_t inner = 58;
  auto line = [&](const std::string& txt, const char* color = nullptr) {
    std::cout << DIM << "  │ " << RESET;
    if (color) std::cout << color;
    std::cout << txt;
    // pad to inner (account for visible chars only — we assume txt has no ANSI; caller handles)
    std::size_t vis = txt.size();
    // rough: strip ANSI would be complex; we keep pad based on last segment without ANSI
    // For our usage txt is plain, so fine.
    if (vis < inner) std::cout << std::string(inner - vis, ' ');
    std::cout << DIM << " │" << RESET << "\n";
  };
  auto blank = [&]() { line(std::string(inner, ' ')); };

  if (is_valid) {
    // Licensed state — green header
    std::cout << BOLD << "  ┌─ License active " << std::string(inner - 18, '-') << "┐" << RESET << "\n";
    std::cout << DIM << "  │ " << RESET << GREEN << BOLD << "  ✓ " << license_detail << RESET;
    // pad manually
    std::size_t vis = 4 + license_detail.size();
    if (vis < inner) std::cout << std::string(inner - vis, ' ');
    std::cout << DIM << " │" << RESET << "\n";
    std::string sub = std::to_string(days_remaining) + " days remaining  ·  HWID: " + hwid;
    if (days_remaining < 0) sub = "expired  ·  HWID: " + hwid;
    std::cout << DIM << "  │   " << RESET << DIM << sub << RESET;
    std::size_t vis2 = 3 + sub.size();
    if (vis2 < inner) std::cout << std::string(inner - vis2, ' ');
    std::cout << DIM << " │" << RESET << "\n";
    std::cout << DIM << "  └" << std::string(inner + 2, '-') << "┘" << RESET << "\n\n";
    std::cout << DIM << "  Try: " << RESET << "haql-rs run -e 50 -n 800" << DIM << "  ·  "
              << RESET << "haql-rs status" << DIM << "  ·  " << RESET << "haql-rs --help" << DIM << " for all commands" << RESET << "\n\n";
  } else {
    std::string title = has_license ? "License issue" : "Welcome to haql";
    std::cout << BOLD << "  ┌─ " << title << " " << std::string(inner - title.size() - 3, '-') << "┐" << RESET << "\n";
    if (!has_license) {
      line("First run — no license found.", YELLOW);
    } else {
      // show detail truncated to inner
      std::string d = license_detail;
      if (d.size() > inner) d = d.substr(0, inner - 3) + "...";
      line(d, RED);
    }
    blank();
    // HWID line — highlight with cyan + bold
    std::cout << DIM << "  │ " << RESET << "  Your Device ID (HWID):  " << CYAN << BOLD << hwid << RESET;
    std::size_t vis = 26 + hwid.size();
    if (vis < inner) std::cout << std::string(inner - vis, ' ');
    std::cout << DIM << " │" << RESET << "\n";
    line("  Send this ID to your provider to receive your", DIM);
    line("  HAQL1. license key.", DIM);
    blank();
    line("  Then activate (pick one):", BOLD);
    line("    haql-rs license              # paste interactively", nullptr);
    line("    HAQL_LICENSE=HAQL1... haql-rs run -e 5", DIM);
    line("    echo HAQL1... > ~/.haql/license.key", DIM);
    blank();
    line("  Tip: haql-rs status  ·  haql-rs license --hwid  ·  haql-rs --help", DIM);
    std::cout << DIM << "  └" << std::string(inner + 2, '-') << "┘" << RESET << "\n\n";
  }
}

void Terminal::license_box(const std::string& hwid,
                           const std::string& license_detail,
                           bool is_valid) {
  // Reuse welcome_box with has_license=true for consistency
  welcome_box(hwid, license_detail, is_valid, 0, !is_valid ? true : true);
}

void Terminal::hint(const std::string& msg) {
  if (quiet_) return;
  std::cout << DIM << "  " << msg << RESET << "\n";
}

// ── Config summary ────────────────────────────────────────────────────────
void Terminal::config_summary(int epochs, int interior, int boundary,
                              int initial, double lr, double t_max) {
  if (quiet_) return;

  std::cout << BOLD << "  ┌─────────────────────────────────────────────────────┐\n" << RESET
            << BOLD << "  │" << BG_MAGENTA << WHITE << "  Configuration                                     " << RESET << BOLD << "│\n" << RESET
            << "  ├──────────────────────┬──────────────────────────────┤\n";

  auto row = [](const char* k, const std::string& v) {
    std::cout << "  │ " << DIM << std::left << std::setw(20) << k << RESET
              << " │ " << std::setw(28) << std::right << v << " │\n";
  };

  row("Epochs", std::to_string(epochs));
  row("Learning rate", std::to_string(lr).substr(0, 6));
  row("Interior pts", std::to_string(interior));
  row("Boundary pts", std::to_string(boundary));
  row("Initial pts", std::to_string(initial));
  row("T max", std::to_string(t_max).substr(0, 5) + " days");

  std::cout << "  └──────────────────────┴──────────────────────────────┘\n\n";
}

// ── Phase markers ─────────────────────────────────────────────────────────
void Terminal::phase_start(const std::string& name) {
  if (quiet_) return;
  phase_t0_ = Clock::now();
  std::cout << BOLD << "  ▸ " << MAGENTA << name << RESET << " " << DIM << "..." << RESET << " " << std::flush;
}

void Terminal::phase_done() {
  if (quiet_) return;
  double ms = std::chrono::duration<double, std::milli>(Clock::now() - phase_t0_).count();
  std::cout << GREEN << BOLD << "done" << RESET << DIM << " (" << format_ms(ms) << ")" << RESET << "\n";
}

// ── Progress bar ──────────────────────────────────────────────────────────
void Terminal::progress(int current, int total, double total_loss, double gas_loss,
                        double well_loss, double mass_loss, double center_sg) {
  if (quiet_) return;

  const bool done = current >= total;

  // ── Convergence tracking (best loss / best epoch / improvement) ────────
  if (current == 1) {
    first_loss_ = total_loss;
    best_loss_ = total_loss;
    best_epoch_ = 1;
    loss_window_.clear();
    gas_window_.clear();
  } else if (total_loss <= best_loss_) {
    best_loss_ = total_loss;
    best_epoch_ = current;
  }
  loss_window_.push_back(total_loss);
  gas_window_.push_back(gas_loss);
  while (loss_window_.size() > 64) loss_window_.pop_front();
  while (gas_window_.size() > 64) gas_window_.pop_front();

  double ms = elapsed_ms();
  std::string elapsed_str = format_ms(ms);
  std::string eta_str = "?";
  if (current > 0 && current < total) {
    double per_epoch = ms / static_cast<double>(current);
    eta_str = format_ms(per_epoch * static_cast<double>(total - current));
  }

  // Improvement vs epoch 1 (used by the live chip + log rows).
  std::string imp;
  const char* imp_color = GREEN;
  if (first_loss_ > 1e-30 && current > 1) {
    double pct = (1.0 - best_loss_ / first_loss_) * 100.0;
    if (pct > 0.5) {
      imp = "\xe2\x86\x93" + std::to_string(static_cast<int>(pct)) + "%";  // ↓
    } else if (pct < -0.5) {
      imp = "\xe2\x86\x91" + std::to_string(static_cast<int>(-pct)) + "%"; // ↑
      imp_color = RED;
    } else {
      imp = "\xe2\x86\x92" + std::to_string(static_cast<int>(pct)) + "%";  // →
      imp_color = YELLOW;
    }
  }

  // ── Non-TTY: compact log rows (throttled for long runs) ───────────────
  if (!stdout_is_tty()) {
    if (current < total) {
      int stride = std::max(1, total / 40);
      if ((current - 1) % stride != 0) return;
    }
    int nd = static_cast<int>(std::to_string(total).size());
    std::ostringstream ep;
    ep << std::setw(nd) << current << "/" << total;

    std::ostringstream loss_v;
    loss_v << std::scientific << std::setprecision(2) << total_loss;
    std::ostringstream gas_v;
    gas_v << std::scientific << std::setprecision(2) << gas_loss;

    std::ostringstream best_v;
    if (current > 1 && best_epoch_ < current) {
      best_v << "  best " << std::scientific << std::setprecision(2) << best_loss_
             << " @" << best_epoch_;
    }

    std::cout << "  ep " << BOLD << ep.str() << RESET
              << "  loss " << YELLOW << loss_v.str() << RESET
              << "  gas " << CYAN << gas_v.str() << RESET;
    if (!imp.empty()) std::cout << "  " << imp_color << imp << RESET;
    if (!best_v.str().empty()) std::cout << best_v.str();
    std::cout << DIM << "  · " << elapsed_str << RESET << "\n";
    return;
  }

  // ── Narrow terminal (< 60 cols): fall back to the single-line spinner ──
  int w = width();
  if (w < 60) {
    int bar_w = w - 46;
    if (bar_w < 6) bar_w = 6;
    if (bar_w > 40) bar_w = 40;
    double frac = static_cast<double>(current) / static_cast<double>(total);
    int filled = static_cast<int>(std::round(frac * static_cast<double>(bar_w)));
    if (filled < 0) filled = 0;
    if (filled > bar_w) filled = bar_w;
    int nd = static_cast<int>(std::to_string(total).size());
    std::ostringstream ep;
    ep << std::setw(nd) << current << "/" << total;
    std::cout << "\r"
              << DIM << "  " << ep.str() << RESET
              << "  " << progress_bar(filled, bar_w, done)
              << "  " << (done ? GREEN : YELLOW) << BOLD << std::fixed << std::setprecision(0)
              << std::setw(6) << total_loss << RESET;
    if (done) best_epoch_ = current;  // keep best loader state
    std::cout << DIM << "  " << elapsed_str << RESET;
    if (!done) std::cout << DIM << "  ETA " << eta_str << RESET;
    std::cout << std::flush;
    if (done) std::cout << "\n";
    return;
  }

  // ── TTY dashboard ──────────────────────────────────────────────────────
  const int inner = w - 6;
  const int nd = static_cast<int>(std::to_string(total).size());
  const double frac = static_cast<double>(current) / static_cast<double>(total);

  if (dashboard_active_) std::cout << "\033[5A\r";
  dashboard_active_ = true;

  // Row 0: top border + title
  {
    int fill = w - 15;
    if (fill < 0) fill = 0;
    std::cout << BOLD << "  ┌─ Training " << RESET
              << DIM << repeat("─", static_cast<std::size_t>(fill)) << RESET
              << BOLD << "┐" << RESET << "\n";
  }

  // Row 1: [bar]  cur/total · pct%   ETA · elapsed
  {
    int sw = inner - (2 * nd + 39);
    if (sw < 8) sw = 8;
    if (sw > 42) sw = 42;
    int filled = static_cast<int>(std::round(frac * static_cast<double>(sw)));
    if (filled < 0) filled = 0;
    if (filled > sw) filled = sw;
    std::string bar;
    bar.reserve(static_cast<std::size_t>(sw) * 3);
    if (done) {
      bar += GREEN;
      bar += repeat("█", static_cast<std::size_t>(sw));
      bar += RESET;
    } else {
      bar += MAGENTA;
      bar += repeat("█", static_cast<std::size_t>(filled));
      bar += RESET;
      bar += DIM;
      bar += repeat("░", static_cast<std::size_t>(sw - filled));
      bar += RESET;
    }
    std::ostringstream ep;
    ep << std::setw(nd) << current << "/" << total;
    std::string pct = std::to_string(static_cast<int>(std::round(frac * 100.0))) + "%";

    std::vector<Seg> segs;
    segs.push_back({nullptr, "["});
    segs.push_back({nullptr, bar});
    segs.push_back({nullptr, "] " + ep.str()});
    segs.push_back({DIM, "  ·  "});
    if (done) segs.push_back({GREEN, pct});
    else segs.push_back({nullptr, pct});
    if (!done) {
      segs.push_back({DIM, "   ETA " + eta_str});
    }
    segs.push_back({DIM, "   ·   "});
    segs.push_back({DIM, elapsed_str});
    std::cout << "  │ " << compose_row(inner, segs) << " │\n";
  }

  // Row 2: loss sparkline + value + best chip + center saturation
  {
    int sw = inner - 60;
    if (sw < 8) sw = 8;
    if (sw > 40) sw = 40;
    std::ostringstream v;
    v << std::scientific << std::setprecision(2) << total_loss;
    std::ostringstream b;
    if (current > 1) b << " " << std::scientific << std::setprecision(2) << best_loss_
                       << " @" << best_epoch_;

    std::ostringstream sg;
    sg << std::fixed << std::setprecision(3) << center_sg;
    bool in_bounds = (center_sg >= -1e-4 && center_sg <= 1.0 + 1e-4);

    std::vector<Seg> segs;
    segs.push_back({BOLD, "loss  "});
    segs.push_back({nullptr, sparkline(loss_window_, static_cast<std::size_t>(sw))});
    segs.push_back({YELLOW, "  " + v.str()});
    if (!imp.empty()) segs.push_back({imp_color, "  " + imp});
    if (!b.str().empty()) {
      segs.push_back({DIM, "   best"});
      segs.push_back({GREEN, b.str()});
    }
    segs.push_back({DIM, "   Sg   "});
    segs.push_back({in_bounds ? GREEN : RED, sg.str()});
    segs.push_back({DIM, in_bounds ? "  ✓" : "  ✗ out of [0,1]"});
    std::cout << "  │ " << compose_row(inner, segs) << " │\n";
  }

  // Row 3: gas sparkline + value · well / mass losses
  {
    int sw = inner - 58;
    if (sw < 8) sw = 8;
    if (sw > 36) sw = 36;
    std::ostringstream gv;
    gv << std::scientific << std::setprecision(2) << gas_loss;
    std::ostringstream wv;
    wv << std::scientific << std::setprecision(2) << well_loss;
    std::ostringstream mv;
    mv << std::scientific << std::setprecision(2) << mass_loss;

    std::vector<Seg> segs;
    segs.push_back({BOLD, "gas   "});
    segs.push_back({CYAN, sparkline(gas_window_, static_cast<std::size_t>(sw))});
    segs.push_back({CYAN, "  " + gv.str()});
    segs.push_back({DIM, "   well "});
    segs.push_back({nullptr, wv.str()});
    segs.push_back({DIM, "   mass "});
    segs.push_back({nullptr, mv.str()});
    std::cout << "  │ " << compose_row(inner, segs) << " │\n";
  }

  // Row 4: bottom border
  {
    int fill = w - 4;
    if (fill < 0) fill = 0;
    std::cout << DIM << "  └" << repeat("─", static_cast<std::size_t>(fill)) << "┘" << RESET << "\n";
  }

  std::cout << std::flush;
  if (done) last_loss_ = 0.0;
}

// ── Epoch line (printed every N epochs) ───────────────────────────────────
void Terminal::epoch_line(int ep, int total, double loss, double dt_ms) {
  if (quiet_) return;
  std::cout << DIM << "    ep " << RESET << BOLD << std::setw(4) << ep << RESET
            << "/" << total
            << "  loss=" << std::scientific << std::setprecision(2) << loss
            << "  " << DIM << format_ms(dt_ms) << RESET << "\n";
}

// ── Train summary ─────────────────────────────────────────────────────────
void Terminal::train_summary(int epochs, double total_time_s, double final_loss) {
  // Back-compat: headline = final (old behaviour) — delegate to best/final overload
  train_summary(epochs, total_time_s, final_loss, epochs - 1, final_loss);
}
void Terminal::train_summary(int epochs, double total_time_s, double best_loss, int best_epoch, double final_loss) {
  // Always show — headline is best checkpoint (what-if fix), final shown separately
  // (previously suppressed when --quiet, which hid the mismatch the user reported)

  std::cout << "\n"
            << BOLD << "  ┌─────────────────────────────────────────────────────┐\n" << RESET
            << BOLD << "  │" << BG_GREEN << WHITE << "  Training Complete                                 " << RESET << BOLD << "│\n" << RESET
            << "  ├──────────────────────┬──────────────────────────────┤\n";

  auto row = [](const char* k, const std::string& v, const char* color = nullptr) {
    std::cout << "  │ " << DIM << std::left << std::setw(20) << k << RESET
              << " │ " << (color ? color : "") << std::setw(28) << std::right << v
              << RESET << " │\n";
  };

  row("Epochs", std::to_string(epochs));
  row("Total time", format_time(total_time_s), MAGENTA);
  // Headline is best checkpoint (what-if fix), final epoch shown separately to avoid conflation
  std::string best_str = std::to_string(best_loss).substr(0, 8) + "  (epoch " + std::to_string(best_epoch + 1) + ", best)";
  row("Best loss", best_str, GREEN);
  std::string final_str = std::to_string(final_loss).substr(0, 8) + "  (epoch " + std::to_string(epochs) + ", final)";
  row("Final epoch loss", final_str, YELLOW);
  double ms_per = (total_time_s * 1000.0) / epochs;
  row("Speed", format_ms(ms_per) + "/epoch", DIM);

  std::cout << "  └──────────────────────┴──────────────────────────────┘\n";
}

// ── Results table ─────────────────────────────────────────────────────────
void Terminal::results_table(const PINNResults& r, const FDMTargets& fdm) {
  std::cout << "\n";

  // ── Header ──────────────────────────────────────────────────────────
  std::cout << BOLD << "  ┌─────────────────────────────────────────────────────────────────────┐\n" << RESET
            << BOLD << "  │" << BG_MAGENTA << WHITE << "  Results                                                           " << RESET << BOLD << "│\n" << RESET;

  // ── Loss Breakdown ─────────────────────────────────────────────────
  std::cout << "  ├─────────────────────────────────────────────────────────────────────┤\n"
            << "  │ " << BOLD << "Loss Breakdown" << RESET << "                                                  │\n"
            << "  │                                                                     │\n";

  double losses[] = {r.loss_oil, r.loss_gas, r.loss_bc, r.loss_ic, r.loss_bounds};
  const char* names[] = {"Oil PDE", "Gas PDE", "BC", "IC", "Bounds"};
  const char* colors[] = {MAGENTA, CYAN, GREEN, YELLOW, BLUE};
  double max_loss = 0;
  for (auto l : losses)
    if (l > max_loss) max_loss = l;

  int bar_w = 32;
  for (int i = 0; i < 5; ++i) {
    double frac = (max_loss > 1e-30) ? losses[i] / max_loss : 0.0;
    int filled = static_cast<int>(std::round(frac * static_cast<double>(bar_w)));
    std::cout << "  │  " << colors[i] << BOLD << std::left << std::setw(8) << names[i]
              << RESET << "  " << DIM << "│" << RESET;
    for (int j = 0; j < bar_w; ++j) {
      if (j < filled)
        std::cout << colors[i] << "█" << RESET;
      else
        std::cout << DIM << "░" << RESET;
    }
    std::cout << "│  " << std::scientific << std::setprecision(2) << std::setw(6) << losses[i] << "\n";
  }

  std::cout << "  │                                                                     │\n"
            << "  │  " << BOLD << "Total" << RESET << "  " << YELLOW << std::scientific << std::setprecision(4)
            << std::setw(12) << r.total_loss << RESET
            << "  " << DIM << "(" << r.epochs << " epochs)" << RESET
            << std::string(36 - 12 - 8, ' ') << "│\n";

  // ── Well Results ───────────────────────────────────────────────────
  std::cout << "  ├─────────────────────────────────────────────────────────────────────┤\n"
            << "  │ " << BOLD << "Well Results" << RESET << "                                                     │\n"
            << "  │                                                                     │\n"
            << "  │  " << DIM << "┌─────────────┬──────────┬────────┬──────────────┬───────┐" << RESET << "  │\n"
            << "  │  " << DIM << "│" << RESET << " Well        " << DIM << "│" << RESET << " Pressure " << DIM << "│" << RESET << "   Sg   " << DIM << "│" << RESET << " Target       " << DIM << "│" << RESET << " Match " << DIM << "│" << RESET << "  │\n"
            << "  │  " << DIM << "├─────────────┼──────────┼────────┼──────────────┼───────┤" << RESET << "  │\n";

  for (const auto& w : r.wells) {
    bool has_target = (w.p_target > 0.0 || w.sg_target >= 0.0);
    bool p_match = has_target && std::abs(w.p_psi - w.p_target) < 5.0;
    bool sg_match = has_target && (w.sg_target < 0.0 || std::abs(w.sg - w.sg_target) < 0.005);
    bool match = (w.sg_target < 0.0) ? p_match : (p_match && sg_match);

    std::cout << "  │  " << DIM << "│" << RESET
              << " " << BOLD << std::left << std::setw(11) << w.name << RESET << " "
              << DIM << "│" << RESET
              << " " << std::right << std::fixed << std::setprecision(0) << std::setw(8) << w.p_psi << " "
              << DIM << "│" << RESET
              << " " << std::fixed << std::setprecision(1) << std::setw(6) << (w.sg * 100.0) << "% "
              << DIM << "│" << RESET;

    if (has_target) {
      std::string t = std::to_string(static_cast<int>(w.p_target)) + " psi";
      if (w.sg_target >= 0.0)
        t += " / " + std::to_string(static_cast<int>(w.sg_target * 100.0)) + "%";
      std::cout << " " << std::left << std::setw(12) << t << " "
                << DIM << "│" << RESET;

      if (match)
        std::cout << " " << BG_GREEN << WHITE << " ✓ " << RESET << "  "
                  << DIM << "│" << RESET;
      else
        std::cout << " " << BG_RED << WHITE << " ✗ " << RESET << "  "
                  << DIM << "│" << RESET;
    } else {
      std::cout << " " << std::left << std::setw(12) << DIM << "no target" << RESET << " "
                << DIM << "│" << RESET
                << "       "
                << DIM << "│" << RESET;
    }
    std::cout << "  │\n";
  }

  std::cout << "  │  " << DIM << "└─────────────┴──────────┴────────┴──────────────┴───────┘" << RESET << "  │\n";

  // ── FDM Comparison ─────────────────────────────────────────────────
  std::cout << "  ├─────────────────────────────────────────────────────────────────────┤\n"
            << "  │ " << BOLD << "FDM Reference Comparison" << RESET << "                                          │\n"
            << "  │                                                                     │\n"
            << "  │  " << DIM << "┌──────────────────┬────────────┬────────────┬──────────┐" << RESET << "  │\n"
            << "  │  " << DIM << "│" << RESET << " Variable         " << DIM << "│" << RESET << " PINN       " << DIM << "│" << RESET << " FDM        " << DIM << "│" << RESET << "       Δ  " << DIM << "│" << RESET << "  │\n"
            << "  │  " << DIM << "├──────────────────┼────────────┼────────────┼──────────┤" << RESET << "  │\n";

  auto row = [&](const std::string& name, double pinn_val, double fdm_val, int prec, const char* unit) {
    double diff = std::abs(pinn_val - fdm_val);
    const char* dcolor = (diff < 10.0) ? GREEN : (diff < 50.0 ? YELLOW : RED);
    std::cout << "  │  " << DIM << "│" << RESET
              << " " << std::left << std::setw(16) << name
              << DIM << "│" << RESET
              << " " << std::right << std::fixed << std::setprecision(prec) << std::setw(10) << pinn_val << " "
              << DIM << "│" << RESET
              << " " << std::setw(10) << fdm_val << " "
              << DIM << "│" << RESET
              << " " << dcolor << std::setw(7) << diff << " " << unit
              << RESET << " "
              << DIM << "│" << RESET << "  │\n";
  };

  row("Injector pressure", r.p_inj_psi, fdm.p_inj, 0, "psi");
  row("Producer pressure", r.p_prod_psi, fdm.p_prod, 0, "psi");

  auto sg_row = [&](const std::string& name, double pinn_val, double fdm_val) {
    double diff = std::abs(pinn_val - fdm_val);
    const char* dcolor = (diff < 0.005) ? GREEN : (diff < 0.02 ? YELLOW : RED);
    std::cout << "  │  " << DIM << "│" << RESET
              << " " << std::left << std::setw(16) << name
              << DIM << "│" << RESET
              << " " << std::right << std::fixed << std::setprecision(1) << std::setw(9) << (pinn_val * 100.0) << "% "
              << DIM << "│" << RESET
              << " " << std::setw(9) << (fdm_val * 100.0) << "% "
              << DIM << "│" << RESET
              << " " << dcolor << std::setw(6) << (diff * 100.0) << "%  "
              << RESET
              << DIM << "│" << RESET << "  │\n";
  };

  sg_row("Producer Sg", r.sg_prod, fdm.sg_prod);

  std::cout << "  │  " << DIM << "└──────────────────┴────────────┴────────────┴──────────┘" << RESET << "  │\n";

  // ── Verdict ────────────────────────────────────────────────────────
  std::cout << "  ├─────────────────────────────────────────────────────────────────────┤\n";

  bool all_pass =
    std::abs(r.p_inj_psi - fdm.p_inj) < 5.0 &&
    std::abs(r.p_prod_psi - fdm.p_prod) < 5.0 &&
    std::abs(r.sg_prod - fdm.sg_prod) < 0.005;

  if (all_pass) {
    std::cout << "  │  " << BG_GREEN << WHITE << BOLD << "  ✓ ALL TARGETS MATCHED  " << RESET
              << "                                                              │\n";
  } else {
    std::cout << "  │  " << BG_YELLOW << WHITE << BOLD << "  ⚠ OUTSIDE TOLERANCE   " << RESET
              << "  " << DIM << "More training may help                                      " << RESET << "│\n";
  }

  std::cout << "  └─────────────────────────────────────────────────────────────────────┘\n\n";

  // ── Timing ─────────────────────────────────────────────────────────
  std::cout << "  " << DIM << "Total time: " << RESET
            << BOLD << format_time(elapsed_ms() / 1000.0) << RESET << "\n\n";
}

// ── Misc ──────────────────────────────────────────────────────────────────
void Terminal::separator() {
  int w = width() - 4;
  if (w < 0) w = 0;
  std::cout << DIM << "  " << std::string(static_cast<std::size_t>(w), '-') << RESET << "\n";
}

void Terminal::error(const std::string& msg) {
  std::cerr << RED << BOLD << "  ✗ " << RESET << RED << msg << RESET << "\n";
}

void Terminal::success(const std::string& msg) {
  std::cout << GREEN << BOLD << "  ✓ " << RESET << GREEN << msg << RESET << "\n";
}

} // namespace haql
