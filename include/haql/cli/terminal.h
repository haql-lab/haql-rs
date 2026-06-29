#ifndef HAQL_CLI_TERMINAL_H
#define HAQL_CLI_TERMINAL_H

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
  explicit Terminal(bool quiet = false) : quiet_(quiet) {}

  void progress(int current, int total, double total_loss, double gas_loss);
  void results_table(const PINNResults& r, const FDMTargets& fdm);
  void error(const std::string& msg);
  void success(const std::string& msg);

  int width() const;

private:
  bool quiet_;
};

} // namespace haql

#endif
