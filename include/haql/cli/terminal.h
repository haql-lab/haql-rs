#ifndef HAQL_CLI_TERMINAL_H
#define HAQL_CLI_TERMINAL_H

#include <chrono>
#include <deque>
#include <string>
#include <vector>

namespace haql {

struct WellResult {
  std::string name;
  double p_psi;
  double sg;
  double p_target;
  double sg_target;
};

struct PINNResults {
  double loss_oil;
  double loss_gas;
  double loss_bc;
  double loss_ic;
  double loss_bounds;
  double total_loss;
  int epochs;
  double p_inj_psi;
  double sg_inj;
  double p_center_psi;
  double sg_center;
  double p_prod_psi;
  double sg_prod;
  std::vector<WellResult> wells;
};

struct FDMTargets {
  double p_inj{4801.0};
  double p_prod{3840.0};
  double sg_prod{0.086};
};

class Terminal {
public:
  explicit Terminal(bool quiet = false);

  // ── Lifecycle ───────────────────────────────────────────────────────
  void banner();
  void config_summary(int epochs, int interior, int boundary, int initial,
                      double lr, double t_max);
  void phase_start(const std::string& name);
  void phase_done();

  // ── Training ────────────────────────────────────────────────────────
  void progress(int current, int total, double total_loss, double gas_loss,
                double well_loss, double mass_loss, double center_sg);
  void epoch_line(int ep, int total, double loss, double dt_ms);
  void train_summary(int epochs, double total_time_s, double final_loss);
  void train_summary(int epochs, double total_time_s, double best_loss, int best_epoch, double final_loss);

  // ── Results ─────────────────────────────────────────────────────────
  void results_table(const PINNResults& r, const FDMTargets& fdm);

  // ── Onboarding (Claude Code-style) ──────────────────────────────────
  void welcome_box(const std::string& hwid, const std::string& license_detail,
                   bool is_valid, int days_remaining, bool has_license);
  void license_box(const std::string& hwid, const std::string& license_detail,
                   bool is_valid);
  void hint(const std::string& msg);

  // ── Misc ────────────────────────────────────────────────────────────
  void error(const std::string& msg);
  void success(const std::string& msg);
  void separator();
  int width() const;

  using Clock = std::chrono::steady_clock;
  void reset_timer();
  double elapsed_ms() const;

private:
  bool quiet_;
  Clock::time_point t0_;
  Clock::time_point phase_t0_;
  double last_loss_{0.0};
  double best_loss_{0.0};
  double first_loss_{0.0};
  int best_epoch_{0};
  std::deque<double> loss_window_;
  std::deque<double> gas_window_;
  bool dashboard_active_{false};
};

} // namespace haql

#endif
