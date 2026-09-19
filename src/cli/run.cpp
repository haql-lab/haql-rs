#include "haql/cli/run.h"
#include "haql/cli/terminal.h"
#include "haql/cli/eclipse_bridge.h"
#include "haql/core/types.h"
#include "haql/io/csv.h"
#include "haql/io/history_data.h"
#include "haql/pinn/pinn2p.h"
#include "haql/pinn/twophase.h"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#if !defined(_WIN32)
#include <unistd.h>
#else
#include <windows.h>
#endif

namespace haql {

int cmd_run(const ParsedArgs& args_in) {
  // Make mutable copy to allow --from-eclipse to fill defaults
  ParsedArgs args = args_in;
  Terminal term(args.quiet);
  term.reset_timer();

  // ── Eclipse import (haql-schema, isolated via bridge) ────────────
  // Precedence: explicit flags override file values.
  if (!args.from_eclipse.empty()) {
    // Save which flags were explicitly set before applying file values
    ParsedArgs before = args;
    EclipseImportResult er = apply_eclipse_file(args);
    if (!er.ok) {
      std::cerr << "[haql] --from-eclipse: parse error: " << er.error << "\n";
      std::cerr << "[haql] file is malformed or truncated — not falling back to defaults.\n";
      return 1;
    }
    if (!er.parser_warnings.empty()) {
      std::cout << "[eclipse] warnings (" << er.parser_warnings.size() << "):\n";
      for (auto &w : er.parser_warnings) std::cout << "  - " << w << "\n";
    }
    if (!er.unmapped.empty() || !er.serializer_warnings.empty()) {
      if (!er.unmapped.empty()) {
        std::cout << "[eclipse] unmapped — the following in '" << args.from_eclipse
                  << "' could not be represented as haql-rs flags and will be ignored for this run:\n";
        for (auto &u : er.unmapped) std::cout << "  * " << u << "\n";
        std::cout << "  -> run will proceed as a simplified approximation. Override with explicit flags if needed.\n";
      }
      if (!er.serializer_warnings.empty()) {
        std::cout << "[eclipse] serializer warnings:\n";
        for (auto &w : er.serializer_warnings) std::cout << "  - " << w << "\n";
      }
    }
    // Print resolved parameters BEFORE training (transparency)
    std::cout << "[eclipse] resolved parameters from '" << args.from_eclipse << "' (explicit flags override file):\n";
    auto perm_src = before.perm_set ? "flag" : (args.perm_set ? "file" : "default");
    auto phi_src = before.phi_set ? "flag" : (args.phi_set ? "file" : "default");
    auto pi_src = before.pi_set ? "flag" : (args.pi_set ? "file" : "default");
    auto inj_src = before.inj_set ? "flag" : (args.inj_set ? "file" : "default");
    auto prod_src = before.prod_set ? "flag" : (args.prod_set ? "file" : "default");
    auto tmax_src = before.tmax_set ? "flag" : (args.tmax_set ? "file" : "default");
    auto xinj_src = before.x_inj_set ? "flag" : (args.x_inj_set ? "file" : "default");
    auto yinj_src = before.y_inj_set ? "flag" : (args.y_inj_set ? "file" : "default");
    auto xprod_src = before.x_prod_set ? "flag" : (args.x_prod_set ? "file" : "default");
    auto yprod_src = before.y_prod_set ? "flag" : (args.y_prod_set ? "file" : "default");
    std::cout << "  --perm " << (args.permeability>0?args.permeability:215.0) << " (" << perm_src << ")\n";
    std::cout << "  --phi " << (args.porosity>0?args.porosity:0.242) << " (" << phi_src << ")\n";
    std::cout << "  --pi " << (args.p_init>0?args.p_init:4800.0) << " (" << pi_src << ")\n";
    std::cout << "  --inj " << (args.injector_rate>=0?args.injector_rate:10000.0) << " (" << inj_src << ")\n";
    std::cout << "  --prod " << (args.producer_rate>=0?args.producer_rate:20000.0) << " (" << prod_src << ")\n";
    std::cout << "  --x-inj " << args.x_inj << " (" << xinj_src << ") --y-inj " << args.y_inj << " (" << yinj_src << ")\n";
    std::cout << "  --x-prod " << args.x_prod << " (" << xprod_src << ") --y-prod " << args.y_prod << " (" << yprod_src << ")\n";
    std::cout << "  --tmax " << args.t_max << " (" << tmax_src << ")\n";
    if (!er.title.empty()) std::cout << "  title: " << er.title << "\n";
    std::cout << "  units: " << er.units_str << " (normalized to FIELD)\n";
  }

  // ── Banner ──────────────────────────────────────────────────────────
  term.banner();
  term.config_summary(args.epochs, args.interior, args.boundary, args.initial,
                      args.lr, args.t_max);

  // ── Setup ───────────────────────────────────────────────────────────
  term.phase_start("Setting up reservoir");
  PVTTable pvt(args.pvt == 1 ? punq_pvt_data() : spe1_pvt_data());
  RelPerm relperm = spe1_relperm();
  Real p_i = args.p_init > 0 ? static_cast<Real>(args.p_init) : 4800.0;
  Real phi = args.porosity > 0 ? static_cast<Real>(args.porosity) : 0.242;
  Real k_md = args.permeability > 0 ? static_cast<Real>(args.permeability) : 215.0;

  TwoPhaseReservoir res(pvt, relperm, phi, k_md, p_i, 1000.0, 0.05);

  // Optional heterogeneous permeability map (SPE-10 etc): CSV  N×M bilinear
  if (!args.perm_map.empty()) {
    Tensor perm_grid;
    try {
      perm_grid = haql::read_csv(args.perm_map);
    } catch (const std::exception& e) {
      std::cerr << "[haql] perm-map error: " << e.what() << "\n";
      return 1;
    }
    if (perm_grid.shape(0) == 0 || perm_grid.shape(1) == 0) {
      std::cerr << "perm-map: empty or unreadable: " << args.perm_map << "\n";
      return 1;
    }
    if (perm_grid.shape(0) > 5000 || perm_grid.shape(1) > 5000) {
      std::cerr << "perm-map: grid too large (max 5000×5000)\n";
      return 1;
    }
    Index nr = perm_grid.shape(0), nc = perm_grid.shape(1);
    Real perm_avg = 0; for (Index i=0;i<nr;i++) for (Index j=0;j<nc;j++) perm_avg += perm_grid.at(i,j);
    perm_avg /= static_cast<Real>(nr*nc);
    if (!args.quiet) std::cout << "[perm-map] loaded " << nr << "×" << nc << " from " << args.perm_map << " avg " << perm_avg << " md\n";
    // Capture grid by value for lambda (copy)
    res.set_perm_function([perm_grid, nr, nc](Real x, Real y) -> Real {
      // x,y in [0,1] → grid indices
      Real fx = x * static_cast<Real>(nc-1);
      Real fy = y * static_cast<Real>(nr-1);
      Index ix = static_cast<Index>(fx); Index iy = static_cast<Index>(fy);
      if (ix >= nc-1) ix = nc-2; if (iy >= nr-1) iy = nr-2;
      if (ix < 0) ix = 0; if (iy < 0) iy = 0;
      Real dx = fx - static_cast<Real>(ix);
      Real dy = fy - static_cast<Real>(iy);
      Real v00 = perm_grid.at(iy, ix);
      Real v10 = perm_grid.at(iy, ix+1);
      Real v01 = perm_grid.at(iy+1, ix);
      Real v11 = perm_grid.at(iy+1, ix+1);
      Real v0 = v00*(1-dx) + v10*dx;
      Real v1 = v01*(1-dx) + v11*dx;
      Real v = v0*(1-dy) + v1*dy;
      if (v < 0.1) v = 0.1;
      return v;
    });
  }

  // Override well rates if provided via CLI (defaults are -1.0 = unset)
  double prod_rate = args.producer_rate >= 0 ? args.producer_rate : 20000.0;
  double inj_rate = args.injector_rate >= 0 ? args.injector_rate : 10000.0;
  res.set_producer_rate(prod_rate, args.x_prod, args.y_prod);
  res.set_injector(inj_rate, args.x_inj, args.y_inj);

  TwoPhasePINNSolver solver(
    {3, 64, 64, 64}, {64, 64, 1}, {64, 64, 1}, res, args.lr);
  if (args.disable_idw) solver.set_hard_ic(true); // P0.1: hard IC for physics-only
  solver.set_seed(42); // explicit determinism: same what-if → same collocation → reproducible threshold
  solver.set_well_pde_collocation(static_cast<Index>(args.well_pde));
  solver.set_t_max(args.t_max);
  solver.set_adaptive_collocation(0.60, 0.030);
  solver.set_well_cluster_collocation(0.30, 0.15); // hard per-well disk minimum
  solver.set_sigma_curriculum(0.15, 0.06);
  solver.set_well_weight(args.weight_well, 0.12);
  solver.set_emit_ledger(args.emit_ledger);
  // IDW hard-output constraints pin well block values. Default: the IDW
  // anchors are derived each epoch from the reservoir's own well model
  // (physics-derived well prior) — the FDM reference is never told to the
  // solver, so the benchmark stays honest. An explicit --target-* pins the
  // well to a user-supplied value instead (legacy override).
  if (!args.disable_idw) {
    solver.set_idw_enabled(true);
    bool explicit_target =
      (args.target_inj_psi > 0 || args.target_prod_psi > 0 || args.target_sg > 0);
    if (explicit_target) {
      double t_inj = args.target_inj_psi > 0 ? args.target_inj_psi : 4801.0;
      double t_prod = args.target_prod_psi > 0 ? args.target_prod_psi : 3840.0;
      double t_sg = args.target_sg > 0 ? args.target_sg : 0.086;
      solver.set_well_targets(t_inj, t_prod, 0.0, t_sg);
      if (!args.quiet) {
        std::cout << "[well-constraint] wells pinned to user-supplied targets ("
                  << t_inj << "/" << t_prod << " psi Sg=" << t_sg << ").\n";
      }
    } else {
      solver.set_physics_well_prior(true);
      if (!args.quiet) {
        std::cout << "[well-constraint] wells anchored to the reservoir's own well model "
                     "(physics-derived prior, no FDM targets). "
                     "Pass --target-* to pin manually.\n";
      }
    }
    solver.set_mass_conservation(0.1);
    solver.set_sg_far_anchor(3.0);
  } else {
    if (!args.quiet) {
      std::cout << "[honesty] Physics-only mode (--disable-idw): IDW OFF, solving PDEs without well constraints.\n";
    }
  }
  if (args.cosine_decay) solver.set_cosine_decay(0.01);
  // ── History data (supervised) ─────────────────────────────────────
  if (!args.history_data.empty()) {
    try {
      auto obs = parse_history_data(args.history_data, args.t_max);
      solver.set_history_data(std::move(obs));
      solver.set_lambda_data(args.lambda_data);
      if (!args.quiet) {
        std::cout << "[history] loaded " << solver.history_data().size() << " observations from " << args.history_data
                  << " (lambda_data=" << args.lambda_data << ")\n";
      }
    } catch (const std::exception& e) {
      std::cerr << "[history-data] " << e.what() << "\n";
      return 1;
    }
  } else {
    solver.set_lambda_data(args.lambda_data);
  }
  term.phase_done();

  // ── Train ───────────────────────────────────────────────────────────
  term.phase_start("Training PINN");
  Index ne = static_cast<Index>(args.epochs);

  struct LossRec { Real oil{}, gas{}, bc{}, ic{}, bounds{}, well{}, mass{}, anchor{}, data{}, total{}; };
  struct WeightRec { Real w_o{}, w_g{}, w_bc{}, w_ic{}, w_bounds{}, w_well{}, w_mass{}, w_anchor{}, w_data{}; };
  LossRec last{};
  WeightRec last_w{};
  std::vector<LossRec> history;
  std::vector<WeightRec> whistory;
  std::vector<Real> center_sg_history;
  history.reserve(static_cast<size_t>(ne));
  whistory.reserve(static_cast<size_t>(ne));
  center_sg_history.reserve(static_cast<size_t>(ne));
  double train_start = term.elapsed_ms();

  solver.set_epoch_callback(
    [&](int ep, Real lo, Real lg, Real lbc, Real lic, Real lbnd, Real well, Real mass, Real anchor, Real data, Real tot) {
      last = {lo, lg, lbc, lic, lbnd, well, mass, anchor, data, tot};
      history.push_back(last);
      // Log Center Sg (no-target node) every epoch to verify [0,1] throughout
      auto pc_ = solver.predict(0.5, 0.5, args.eval_time);
      Real sg_c = pc_.second;
      center_sg_history.push_back(sg_c);
      if (sg_c < -1e-6 || sg_c > 1.0 + 1e-6) {
        std::cerr << "__HAQL_CENTER_SG_VIOLATION__ epoch=" << ep << " sg_center=" << sg_c << " (outside [0,1])\n";
      }
      term.progress(ep + 1, static_cast<int>(ne), static_cast<double>(tot),
                    static_cast<double>(lg), static_cast<double>(well),
                    static_cast<double>(mass), static_cast<double>(sg_c));
      // Debug experiments: freeze IDW / halve LR after N
      if (args.freeze_idw_after >= 0 && ep == args.freeze_idw_after) {
        std::cerr << "__HAQL_EXPERIMENT__ freeze_idw_after=" << args.freeze_idw_after << " disabling IDW at epoch " << ep << "\n";
        solver.set_idw_enabled(false);
        solver.set_mass_conservation(0.0);
        solver.set_well_weight(0.0, 0.05);
      }
      if (args.halve_lr_after >= 0 && ep == args.halve_lr_after) {
        Real old_lr = solver.get_lr();
        Real new_lr = old_lr * 0.5;
        std::cerr << "__HAQL_EXPERIMENT__ halve_lr_after=" << args.halve_lr_after << " halving LR " << old_lr << " -> " << new_lr << " at epoch " << ep << "\n";
        solver.set_lr(new_lr);
      }
    });
  solver.set_weight_callback(
    [&](int ep, Real w_o, Real w_g, Real w_bc, Real w_ic, Real w_bounds, Real w_well, Real w_mass, Real w_anchor, Real w_data) {
      (void)ep;
      last_w = {w_o, w_g, w_bc, w_ic, w_bounds, w_well, w_mass, w_anchor, w_data};
      whistory.push_back(last_w);
    });

  std::cout << "\n";
  solver.train(
    static_cast<Index>(args.interior),
    static_cast<Index>(args.boundary),
    static_cast<Index>(args.initial),
    ne,
    args.lambda_oil, args.lambda_gas,
    args.lambda_bc, args.lambda_ic, args.lambda_ic,
    args.lambda_well,
    0,
    static_cast<Index>(args.rar_interval),
    static_cast<Real>(args.grad_clip));

  double train_time_s = (term.elapsed_ms() - train_start) / 1000.0;
  // Headline should be best checkpoint (what-if fix), not raw last epoch — label final separately
  double best_loss = static_cast<double>(last.total);
  int best_epoch = args.epochs - 1;
  if (!history.empty()) {
    best_loss = static_cast<double>(history[0].total);
    best_epoch = 0;
    for (size_t i = 1; i < history.size(); ++i) {
      double tot = static_cast<double>(history[i].total);
      if (tot < best_loss) {
        best_loss = tot;
        best_epoch = static_cast<int>(i);
      }
    }
  }
  term.train_summary(args.epochs, train_time_s, best_loss, best_epoch, static_cast<double>(last.total));
  // Persist per-epoch history as JSON to file; stdout dump is now opt-in via --emit-history (default off)
  // Default: ~/.haql/history/<run_id>.json + /tmp/haql-last-run.json (for quick tail)
  // If --history-out is given, use that path; if --emit-history/--json/--verbose, also echo to stdout
  {
    // Build JSON strings (history + weights + center) in memory
    std::ostringstream hist_os;
    hist_os << std::setprecision(15) << std::scientific << "[";
    for (size_t i = 0; i < history.size(); ++i) {
      if (i) hist_os << ",";
      hist_os << "{\"epoch\":" << (i+1)
              << ",\"oil\":" << static_cast<double>(history[i].oil)
              << ",\"gas\":" << static_cast<double>(history[i].gas)
              << ",\"bc\":" << static_cast<double>(history[i].bc)
              << ",\"ic\":" << static_cast<double>(history[i].ic)
              << ",\"bounds\":" << static_cast<double>(history[i].bounds)
              << ",\"well\":" << static_cast<double>(history[i].well)
              << ",\"mass\":" << static_cast<double>(history[i].mass)
              << ",\"anchor\":" << static_cast<double>(history[i].anchor)
              << ",\"data\":" << static_cast<double>(history[i].data)
              << ",\"total\":" << static_cast<double>(history[i].total) << "}";
    }
    hist_os << "]";
    std::string hist_json = hist_os.str();

    std::ostringstream w_os;
    w_os << std::setprecision(8) << std::scientific << "[";
    for (size_t i = 0; i < whistory.size(); ++i) {
      if (i) w_os << ",";
      w_os << "{\"epoch\":" << (i+1)
           << ",\"w_o\":" << static_cast<double>(whistory[i].w_o)
           << ",\"w_g\":" << static_cast<double>(whistory[i].w_g)
           << ",\"w_bc\":" << static_cast<double>(whistory[i].w_bc)
           << ",\"w_ic\":" << static_cast<double>(whistory[i].w_ic)
           << ",\"w_bounds\":" << static_cast<double>(whistory[i].w_bounds)
           << ",\"w_well\":" << static_cast<double>(whistory[i].w_well)
           << ",\"w_mass\":" << static_cast<double>(whistory[i].w_mass)
           << ",\"w_anchor\":" << static_cast<double>(whistory[i].w_anchor)
           << ",\"w_data\":" << static_cast<double>(whistory[i].w_data) << "}";
    }
    w_os << "]";
    std::string weights_json = w_os.str();

    std::ostringstream center_os;
    center_os << std::setprecision(8) << std::scientific << "[";
    for (size_t i = 0; i < center_sg_history.size(); ++i) {
      if (i) center_os << ",";
      center_os << "{\"epoch\":" << (i+1) << ",\"sg_center\":" << static_cast<double>(center_sg_history[i]) << "}";
    }
    center_os << "]";
    std::string center_json = center_os.str();

    // Determine output path
    std::string out_path = args.history_out;
    if (out_path.empty()) {
      const char* home = std::getenv("HOME");
      std::string base = home ? std::string(home) + "/.haql/history" : "history";
      // run_id: YYYYMMDD-HHMMSS-<pid>
      auto now = std::chrono::system_clock::now();
      std::time_t t = std::chrono::system_clock::to_time_t(now);
      std::tm tm{};
#if defined(_WIN32)
      localtime_s(&tm, &t);
      int pid = static_cast<int>(GetCurrentProcessId());
#else
      localtime_r(&t, &tm);
      int pid = static_cast<int>(getpid());
#endif
      char buf[32];
      std::snprintf(buf, sizeof(buf), "%04d%02d%02d-%02d%02d%02d-%d",
                    tm.tm_year+1900, tm.tm_mon+1, tm.tm_mday,
                    tm.tm_hour, tm.tm_min, tm.tm_sec, pid);
      out_path = base + "/" + buf + ".json";
    }
    try {
      std::filesystem::path p(out_path);
      if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
      std::ofstream f(out_path, std::ios::trunc);
      if (!f) throw std::runtime_error("cannot open " + out_path);
      f << "{\"history\":" << hist_json << ",\"weights\":" << weights_json << ",\"center\":" << center_json << "}\n";
      f.close();
      if (!args.quiet) std::cout << "[haql] history written to " << out_path << "\n";
      else std::cerr << "[haql] history written to " << out_path << "\n";
      // Always also mirror to /tmp/haql-last-run.json for quick opt-in-off access
      try {
        std::filesystem::path last_run("/tmp/haql-last-run.json");
        std::ofstream lf(last_run, std::ios::trunc);
        if (lf) {
          lf << "{\"history\":" << hist_json << ",\"weights\":" << weights_json << ",\"center\":" << center_json << "}\n";
          lf.close();
        }
        // Also mirror to run's output dir if --output was given (e.g. field.csv -> field.history.json)
        if (!args.output.empty()) {
          std::filesystem::path outp(args.output);
          std::filesystem::path hist_in_output = outp.parent_path() / (outp.stem().string() + ".history.json");
          if (hist_in_output != p) {
            std::ofstream of2(hist_in_output, std::ios::trunc);
            if (of2) {
              of2 << "{\"history\":" << hist_json << ",\"weights\":" << weights_json << ",\"center\":" << center_json << "}\n";
              of2.close();
            }
          }
        }
      } catch (...) {}
    } catch (const std::exception& e) {
      std::cerr << "[haql] failed to write history to " << out_path << ": " << e.what() << "\n";
    }
    // Opt-in stdout dump (default off) — use --emit-history / --json / --verbose
    if (args.emit_history) {
      std::cout << "__HAQL_HISTORY_JSON__ " << hist_json << "\n";
      std::cout << "__HAQL_WEIGHTS_JSON__ " << weights_json << "\n";
      std::cout << "__HAQL_CENTER_SG_JSON__ " << center_json << "\n";
    }
  }
  term.phase_done();

  // ── Evaluate ────────────────────────────────────────────────────────
  term.phase_start("Evaluating predictions");
  Real eval_time = args.eval_time;
  PINNResults r;
  r.loss_oil = static_cast<double>(last.oil);
  r.loss_gas = static_cast<double>(last.gas);
  r.loss_bc = static_cast<double>(last.bc);
  r.loss_ic = static_cast<double>(last.ic);
  r.loss_bounds = static_cast<double>(last.bounds);
  r.total_loss = static_cast<double>(last.total);
  r.epochs = args.epochs;

  auto eval = [&](Real x, Real y) -> std::pair<Real, Real> {
    auto [p_nd, sg] = solver.predict(x, y, eval_time);
    return {p_nd * p_i, sg};
  };

  r.p_inj_psi  = eval(args.x_inj, args.y_inj).first;
  r.sg_inj     = eval(args.x_inj, args.y_inj).second;
  auto cp      = eval(0.50, 0.50);
  r.p_center_psi = cp.first;
  r.sg_center    = cp.second;
  r.p_prod_psi = eval(args.x_prod, args.y_prod).first;
  r.sg_prod    = eval(args.x_prod, args.y_prod).second;
  term.phase_done();

  r.wells = {
    {"Injector", r.p_inj_psi, r.sg_inj, 4801.0, 0.0},
    {"Center",   r.p_center_psi, r.sg_center, 0.0, -1.0},
    {"Producer", r.p_prod_psi, r.sg_prod, 3840.0, 0.086},
  };

  FDMTargets fdm{4801.0, 3840.0, 0.086};
  term.results_table(r, fdm);

  // ── Write CSV ───────────────────────────────────────────────────────
  if (!args.output.empty()) {
    term.phase_start("Writing CSV");
    Tensor out({11, 4});
    for (Index s = 0; s <= 10; ++s) {
      Real frac = static_cast<Real>(s) / 10.0;
      Real x = 0.05 + frac * 0.90;
      Real y = 0.05 + frac * 0.90;
      auto [p_nd, sg] = solver.predict(x, y, eval_time);
      out.at(s, 0) = x;
      out.at(s, 1) = y;
      out.at(s, 2) = p_nd * p_i;
      out.at(s, 3) = sg;
    }
    try {
      haql::write_csv(out, args.output);
    } catch (const std::exception& e) {
      std::cerr << "[haql] write_csv failed: " << e.what() << "\n";
      return 1;
    }
    term.phase_done();
    term.success("Results written to " + args.output);
  }

  // ── Grid output ────────────────────────────────────────────────────
  if (args.grid > 1) {
    // Overflow-safe grid allocation (grid*grid)
    Size gsz = 0;
    try { gsz = safe_mul(static_cast<Size>(args.grid), static_cast<Size>(args.grid)); }
    catch (const std::exception& e) { std::cerr << "[haql] grid overflow: " << e.what() << "\n"; return 1; }
    if (gsz > 250000) { std::cerr << "[haql] grid too large (max 500 => 250k cells, got " << gsz << ")\n"; return 1; }
    std::string grid_path = args.output.empty() ? "field.csv" : args.output;
    // Validate grid path
    if (grid_path.size() > 4096 || grid_path.find('\0')!=std::string::npos) {
      std::cerr << "[haql] invalid grid path\n"; return 1;
    }
    term.phase_start("Writing grid");
    Tensor grid({static_cast<Index>(gsz), 4});
    Index idx = 0;
    for (int i = 0; i < args.grid; ++i) {
      Real x = (static_cast<Real>(i) + 0.5) / static_cast<Real>(args.grid);
      for (int j = 0; j < args.grid; ++j) {
        Real y = (static_cast<Real>(j) + 0.5) / static_cast<Real>(args.grid);
        auto [p_nd, sg] = solver.predict(x, y, eval_time);
        grid.at(idx, 0) = x;
        grid.at(idx, 1) = y;
        grid.at(idx, 2) = p_nd * p_i;
        grid.at(idx, 3) = sg;
        ++idx;
      }
    }
    try { haql::write_csv(grid, grid_path); }
    catch (const std::exception& e) { std::cerr << "[haql] write_csv grid failed: " << e.what() << "\n"; return 1; }
    term.phase_done();
    term.success("Field grid written to " + grid_path);
  }

  return 0;
}

} // namespace haql
