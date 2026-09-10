// Regression tests for history-data loss (loss_data):
//  T1  non-adaptive collocation path trains without throwing (empty-initial fix)
//  T2  mirror-formula drift pin: independent recompute == train-reported loss
//  T3  data-only self-consistency: loss decreases; restored model keeps the fit
//      (best-checkpoint selection includes the data term)
//  T4  cross-quantity balance: per-field terms comparable at natural scales
//
// NOTE on the mirror helpers below: they intentionally duplicate the two
// formulas inside TwoPhasePINNSolver::train() (pred_for_data + per-field
// scales). T2 pins them to the implementation exactly (relative drift 0);
// if the implementation formula ever changes legitimately, T2 fails loudly
// telling the maintainer to update the mirror — not silently testing stale math.
#include "haql/pinn/pinn2p.h"
#include "haql/pinn/twophase.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

using namespace haql;

static int failures = 0;
#define CHECK(cond, msg) do { \
  if (!(cond)) { std::cerr << "FAIL: " << msg << "\n"; ++failures; } \
  else { std::cout << "ok: " << msg << "\n"; } \
} while (0)

// ── mirror of pred_for_data in pinn2p.cpp ──
static std::tuple<Real,Real,Real> mirror_pred(const TwoPhaseReservoir& res,
    Real p_nd, Real Sg) {
  Real p_dim = p_nd * res.p_i();
  Real kro = res.kro(Sg), krg = res.krg(Sg);
  Real muo = res.muo(p_nd), mug = res.mug(p_nd);
  Real Bo = res.Bo(p_nd), Bg = res.Bg(p_nd), Rs = res.Rs(p_nd);
  Real WI_o = res.peaceman().oil_WI(kro, muo, Bo);
  Real WI_g = res.peaceman().gas_WI(krg, mug, Bg);
  Real dp = p_dim - res.producer_well().p_wf;
  if (dp < 0) dp = 0;
  Real qo = WI_o * dp;
  Real qg = WI_g * dp / 1000.0 + Rs * qo / 1000.0;
  return {qo, qg, p_dim};
}
// ── mirror of per-field scales in compute_obs_loss ──
static Real mirror_sc_oil(Real o) { Real s = std::max(std::abs(o), 1.0); if (s < 10.0) s = 10.0; return s; }
static Real mirror_sc_gas(Real o) { Real s = std::max(std::abs(o), 1.0); if (s < 10.0) s = 10.0; return s; }
static Real mirror_sc_bhp(Real o) { return std::max(std::abs(o), 100.0); }

// Per-field normalized terms for one observation (mirror).
static std::tuple<Real,Real,Real> mirror_fields(TwoPhasePINNSolver& solver,
    const TwoPhaseReservoir& res, const HistoryObservation& ob) {
  auto [p_nd, Sg] = solver.predict(ob.x, ob.y, ob.t);
  auto [qo, qg, bhp] = mirror_pred(res, p_nd, Sg);
  Real lo = 0, lg = 0, lb = 0;
  if (ob.rate_oil) { Real e = (qo - *ob.rate_oil) / mirror_sc_oil(*ob.rate_oil); lo = e*e; }
  if (ob.rate_gas) { Real e = (qg - *ob.rate_gas) / mirror_sc_gas(*ob.rate_gas); lg = e*e; }
  if (ob.bhp_psi)  { Real e = (bhp - *ob.bhp_psi) / mirror_sc_bhp(*ob.bhp_psi);   lb = e*e; }
  return {lo, lg, lb};
}
static Real mirror_total(TwoPhasePINNSolver& solver,
    const TwoPhaseReservoir& res, const std::vector<HistoryObservation>& obs) {
  Real t = 0;
  for (auto& o : obs) { auto [a, b, c] = mirror_fields(solver, res, o); t += a + b + c; }
  return t;
}

static TwoPhaseReservoir make_res() {
  PVTTable pvt(spe1_pvt_data());
  TwoPhaseReservoir res(pvt, spe1_relperm(), 0.242, 215.0, 4800.0, 1000.0, 0.05);
  res.set_producer_rate(20000.0, 0.95, 0.95);
  res.set_injector(10000.0, 0.05, 0.05);
  return res;
}

// Self-consistent obs from an IDW-pinned reference (no training needed:
// pinning alone gives sane well-block values deterministically).
static std::vector<HistoryObservation> make_obs(TwoPhaseReservoir& resA) {
  TwoPhasePINNSolver ref({3,16,16},{16,8,1},{16,8,1}, resA, 0.001);
  ref.set_t_max(100.0);
  ref.set_idw_enabled(true);
  ref.set_well_targets(4801.0, 3840.0, 0.0, 0.086);
  std::vector<HistoryObservation> obs;
  {
    auto [p_nd, Sg] = ref.predict(0.95, 0.95, 50.0);
    auto [qo, qg, bhp] = mirror_pred(resA, p_nd, Sg);
    (void)qg;
    HistoryObservation o; o.well_id = "P50"; o.t = 50; o.x = 0.95; o.y = 0.95;
    o.rate_oil = qo; o.bhp_psi = bhp;
    obs.push_back(o);
  }
  {
    auto [p_nd, Sg] = ref.predict(0.05, 0.05, 50.0);
    auto [qo, qg, bhp] = mirror_pred(resA, p_nd, Sg);
    (void)qo;
    HistoryObservation o; o.well_id = "I50"; o.t = 50; o.x = 0.05; o.y = 0.05;
    o.rate_gas = qg; o.bhp_psi = bhp;
    obs.push_back(o);
  }
  return obs;
}

int main() {
  // ── T1: non-adaptive path (default) must not throw ──
  {
    TwoPhaseReservoir res = make_res();
    TwoPhasePINNSolver solver({3,16,16},{16,8,1},{16,8,1}, res, 0.001);
    solver.set_t_max(100.0);
    solver.set_seed(7);
    solver.set_num_threads(1);
    solver.set_idw_enabled(false);
    // NOTE: no set_adaptive_collocation -> non-adaptive path
    HistoryObservation o; o.well_id = "P"; o.t = 50; o.x = 0.5; o.y = 0.5;
    o.bhp_psi = 4000.0;
    solver.set_history_data(std::vector<HistoryObservation>{o});
    bool threw = false;
    Real last_data = -1;
    solver.set_epoch_callback([&](int, Real, Real, Real, Real, Real, Real, Real, Real, Real data, Real) {
      last_data = data;
    });
    try {
      solver.train(60, 12, 8, 3, 0, 0, 0, 0, 0, 0.0, 0);
    } catch (const std::exception& e) {
      threw = true;
      std::cerr << "T1 threw: " << e.what() << "\n";
    }
    CHECK(!threw, "T1 non-adaptive train does not throw");
    CHECK(last_data >= 0 && std::isfinite(last_data), "T1 loss_data finite");
  }

  // ── T2/T3/T4 shared setup: 2 self-consistent obs, fresh tiny net ──
  TwoPhaseReservoir resA = make_res();
  auto obs = make_obs(resA);
  {
    // sanity on obs magnitudes (natural scales, all fields present across rows)
    CHECK(obs.size() == 2, "T2 setup has 2 obs");
    CHECK(obs[0].rate_oil && *obs[0].rate_oil > 0, "T2 prod oil positive");
    CHECK(obs[1].rate_gas && *obs[1].rate_gas > 0, "T2 inj gas positive");
  }

  TwoPhaseReservoir res2 = make_res();
  TwoPhasePINNSolver solver({3,16,16},{16,8,1},{16,8,1}, res2, 0.001);
  solver.set_t_max(100.0);
  solver.set_seed(1234);
  solver.set_num_threads(1);
  solver.set_idw_enabled(false);
  solver.set_adaptive_collocation(0.90, 0.008);
  solver.set_history_data(obs);
  solver.set_lambda_data(1.0);

  // T4a through the IMPLEMENTATION (no mirror): BHP-only obs set so the init
  // prediction is exactly +10% above observed (obs = pred/1.1). Since the
  // scale is |obs|, the normalized error is exactly 0.1 -> loss must be 0.01.
  // Raw squared error would report (0.1*obs)^2 ~ 1.6e5 instead.
  {
    TwoPhaseReservoir res = make_res();
    TwoPhasePINNSolver s({3,16,16},{16,8,1},{16,8,1}, res, 0.001);
    s.set_t_max(100.0);
    s.set_seed(1234);
    s.set_num_threads(1);
    s.set_idw_enabled(false);
    auto [p0, s0] = s.predict(0.5, 0.5, 50.0);
    (void)s0;
    Real bhp_pred = p0 * res.p_i();
    HistoryObservation o; o.well_id = "T4"; o.t = 50; o.x = 0.5; o.y = 0.5;
    o.bhp_psi = bhp_pred / 1.1;
    s.set_history_data(std::vector<HistoryObservation>{o});
    std::cout << "info: T4a pred=" << bhp_pred << " obs=" << *o.bhp_psi << "\n";
    CHECK(std::abs(*o.bhp_psi) > 100.0, "T4a obs above bhp floor (clean 10% regime)");
    Real cb0 = -1;
    s.set_epoch_callback([&](int, Real, Real, Real, Real, Real, Real, Real, Real, Real data, Real) {
      if (cb0 < 0) cb0 = data;
    });
    s.train(60, 12, 8, 1, 0, 0, 0, 0, 0, 0.0, 0);
    std::cout << "info: T4a epoch-0 loss for exact +10% bhp err = " << cb0 << "\n";
    CHECK(std::abs(cb0 - 0.01) < 1e-9, "T4a +10% bhp error gives loss 0.01 (normalized)");
  }

  // T4b on the mirror (pinned to impl by T2): oil/gas +10% terms are 0.01 at
  // realistic scales, while raw squares would differ by >100x.
  {
    auto term10 = [](Real obs_v, Real floor) {
      Real scale = std::max(std::abs(obs_v), 1.0);
      if (scale < floor) scale = floor;
      Real normed = std::pow(0.10 * obs_v / scale, 2);
      Real raw = std::pow(0.10 * obs_v, 2);
      return std::pair<Real,Real>(normed, raw);
    };
    for (Real ov : {850.0, 70000.0}) { // STB/day, CSV-like and self-consistent-like
      auto [n, r] = term10(ov, 10.0);
      CHECK(std::abs(n - 0.01) < 1e-12, "T4b oil +10% term is 0.01");
      (void)r;
    }
    for (Real ov : {120.0, 50000.0}) { // Mscf/day
      auto [n, r] = term10(ov, 10.0);
      CHECK(std::abs(n - 0.01) < 1e-12, "T4b gas +10% term is 0.01");
      (void)r;
    }
    {
      auto [n, r] = term10(3920.0, 100.0); // psi
      CHECK(std::abs(n - 0.01) < 1e-12, "T4b bhp +10% term is 0.01");
      (void)r;
    }
    // counterfactual: raw squares at natural scales are wildly unbalanced
    Real raw_o = std::pow(0.10 * 850.0, 2);
    Real raw_g = std::pow(0.10 * 50000.0, 2);
    Real raw_b = std::pow(0.10 * 3920.0, 2);
    Real mx = std::max({raw_o, raw_g, raw_b}), mn = std::min({raw_o, raw_g, raw_b});
    std::cout << "info: raw-square max/min = " << mx / mn << " (normalized = 1.0)\n";
    CHECK(mx / mn > 100.0, "T4b raw squares would be unbalanced (why we normalize)");
  }

  Real mirror_init = mirror_total(solver, res2, obs);
  std::vector<Real> curve;
  solver.set_epoch_callback([&](int, Real, Real, Real, Real, Real, Real, Real, Real, Real data, Real) {
    curve.push_back(data);
  });
  solver.train(100, 20, 10, 40, 0, 0, 0, 0, 0, 0.0, 0);

  // ── T2: drift pin (epoch-0 callback == mirror at init weights) ──
  {
    // callback epoch 0 was computed on init weights, same as mirror_init
    // (both pre-step). Require exact agreement.
    Real denom = std::max<Real>(1e-12, std::abs(curve.front()));
    Real drift = std::abs(curve.front() - mirror_init) / denom;
    std::cout << "info: drift=" << drift << " cb0=" << curve.front()
              << " mirror=" << mirror_init << "\n";
    CHECK(drift < 1e-9, "T2 mirror matches train-reported loss_data");
  }

  // ── T3: convergence + restore keeps the fit ──
  {
    Real init = curve.front(), fin = curve.back();
    Real mn = init;
    for (Real v : curve) mn = std::min(mn, v);
    std::cout << "info: loss_data init=" << init << " final=" << fin
              << " min=" << mn << "\n";
    CHECK(std::isfinite(fin) && fin < init * 0.5, "T3 loss_data decreases data-only");
    Real restored = mirror_total(solver, res2, obs);
    std::cout << "info: restored=" << restored << "\n";
    CHECK(std::isfinite(restored) && restored <= init, "T3 restored model keeps data fit");
    CHECK(restored <= 3.0 * mn + 1e-12, "T3 restore near best-data epoch");
  }

  // ── T5: shut-in reference-scale guard ──────────────────────────────
  // Same well "P" with 3 flowing oil obs (max 70000 sets the reference) and
  // 1 shut-in obs (rate_oil=0). Hard IC is ON so init oil predictions are
  // ~100k STB/day (large absolute misprediction at the shut-in, reproducing
  // the diagnosed ~68k-off regime: measured below as ~104k off, old term ~1e8).
  // New-scale shut-in term must be comparable to flowing terms (same order),
  // not 1e7 vs 0.01. Drift pin proves the implementation uses the new scale.
  {
    TwoPhaseReservoir res5 = make_res();
    TwoPhasePINNSolver s5({3,16,16},{16,8,1},{16,8,1}, res5, 0.001);
    s5.set_t_max(100.0);
    s5.set_seed(1234);
    s5.set_num_threads(1);
    s5.set_idw_enabled(false);
    s5.set_hard_ic(true);
    s5.set_adaptive_collocation(0.90, 0.008);
    s5.set_lambda_data(1.0);

    std::vector<HistoryObservation> obs5;
    {
      HistoryObservation o; o.well_id = "P"; o.t = 40; o.x = 0.95; o.y = 0.95;
      o.rate_oil = 65000.0; obs5.push_back(o);
    }
    {
      HistoryObservation o; o.well_id = "P"; o.t = 50; o.x = 0.95; o.y = 0.95;
      o.rate_oil = 70000.0; obs5.push_back(o);
    }
    {
      HistoryObservation o; o.well_id = "P"; o.t = 60; o.x = 0.95; o.y = 0.95;
      o.rate_oil = 68000.0; obs5.push_back(o);
    }
    {
      HistoryObservation o; o.well_id = "P"; o.t = 70; o.x = 0.95; o.y = 0.95;
      o.rate_oil = 0.0; obs5.push_back(o); // shut-in: observed zero (not blank)
    }

    // Reference maps exactly as the implementation builds them.
    std::unordered_map<std::string,Real> ref_oil5;
    for (auto& o : obs5) {
      if (o.rate_oil && *o.rate_oil != 0.0) {
        Real a = std::abs(*o.rate_oil);
        auto it = ref_oil5.find(o.well_id);
        if (it == ref_oil5.end() || a > it->second) ref_oil5[o.well_id] = a;
      }
    }
    CHECK(ref_oil5["P"] == 70000.0, "T5 ref scale is well-P max 70000");

    auto sc_oil_new = [&](Real obs_v, const std::string& wid) -> Real {
      if (obs_v != 0.0) {
        Real s = std::max(std::abs(obs_v), 1.0);
        if (s < 10.0) s = 10.0;
        return s;
      }
      Real s = 10.0;
      auto it = ref_oil5.find(wid);
      if (it != ref_oil5.end() && it->second > 0.0) {
        s = it->second;
        if (s < 10.0) s = 10.0;
      }
      return s;
    };

    // Per-obs new-scale terms at init weights (via live predictions).
    std::vector<Real> terms_new;
    std::vector<Real> preds;
    for (auto& o : obs5) {
      auto [p_nd, Sg] = s5.predict(o.x, o.y, o.t);
      auto [qo, qg, bhp] = mirror_pred(res5, p_nd, Sg);
      (void)qg; (void)bhp;
      preds.push_back(qo);
      Real sc = sc_oil_new(*o.rate_oil, o.well_id);
      Real e = (qo - *o.rate_oil) / sc;
      terms_new.push_back(e*e);
    }
    Real mirror_new_total = 0;
    for (Real v : terms_new) mirror_new_total += v;
    // Old-scale shut-in term for the counterfactual.
    Real old_shutin = 0;
    {
      Real qo = preds.back();
      Real e = (qo - 0.0) / 10.0;
      old_shutin = e*e;
    }
    std::cout << "info: T5 preds qo=[";
    for (size_t i = 0; i < preds.size(); ++i) {
      if (i) std::cout << ",";
      std::cout << preds[i];
    }
    std::cout << "]\n";
    std::cout << "info: T5 new-scale terms=[";
    for (size_t i = 0; i < terms_new.size(); ++i) {
      if (i) std::cout << ",";
      std::cout << terms_new[i];
    }
    std::cout << "] total=" << mirror_new_total << "\n";
    std::cout << "info: T5 shut-in abs err=" << std::abs(preds.back() - 0.0)
              << " old-scale term=" << old_shutin
              << " new-scale term=" << terms_new.back() << "\n";

    s5.set_history_data(obs5);
    Real cb0_5 = -1;
    s5.set_epoch_callback([&](int, Real, Real, Real, Real, Real, Real, Real, Real, Real data, Real) {
      if (cb0_5 < 0) cb0_5 = data;
    });
    bool threw5 = false;
    try {
      s5.train(60, 12, 8, 1, 0, 0, 0, 0, 0, 0.0, 0);
    } catch (const std::exception& e) {
      threw5 = true;
      std::cerr << "T5 threw: " << e.what() << "\n";
    }
    CHECK(!threw5, "T5 train with shut-in does not throw");
    {
      Real denom = std::max<Real>(1e-12, std::abs(cb0_5));
      Real drift5 = std::abs(cb0_5 - mirror_new_total) / denom;
      std::cout << "info: T5 drift=" << drift5 << " cb0=" << cb0_5
                << " mirror_new=" << mirror_new_total << "\n";
      CHECK(drift5 < 1e-9, "T5 impl matches new-scale mirror (drift pin)");
    }
    {
      // Comparability: shut-in term within same order as flowing terms.
      Real mx = *std::max_element(terms_new.begin(), terms_new.end());
      Real mn = *std::min_element(terms_new.begin(), terms_new.end());
      std::cout << "info: T5 max/min new-scale terms ratio=" << mx/mn << "\n";
      CHECK(mx/mn < 20.0, "T5 shut-in term comparable to flowing terms (max/min<20)");
      Real avg_flow = (terms_new[0]+terms_new[1]+terms_new[2])/3.0;
      std::cout << "info: T5 old/new shut-in ratio=" << old_shutin/terms_new.back()
                << " old/avg_flow=" << old_shutin/avg_flow << "\n";
      CHECK(old_shutin/avg_flow > 1000.0, "T5 old scale would have dominated (>1000x)");
      CHECK(old_shutin/terms_new.back() > 1e4, "T5 fix reduces shut-in term (>1e4x)");
      // Absolute 68k-regime check: synthetic 68k error at ref 70k.
      Real synth_old = std::pow(68000.0/10.0, 2);
      Real synth_new = std::pow(68000.0/70000.0, 2);
      std::cout << "info: T5 synthetic 68k err old=" << synth_old << " new=" << synth_new << "\n";
      CHECK(std::abs(synth_old - 4.624e7)/4.624e7 < 0.01, "T5 synthetic old 68k term ~4.6e7");
      CHECK(synth_new < 2.0 && synth_new > 0.1, "T5 synthetic new 68k term O(1)");
    }
  }

  // ── T5b: gradient-balance table (no new imbalance either way) ────────
  // Fixed ~10% relative error per field; shut-in "10%" means pred = 0.1*ref.
  // Reports |dL/dp|, |dL/dSg| via the same pd=1e-6 finite difference the
  // implementation uses. Shut-in grads must be same order as flowing (not
  // near-zero so the net still learns shut-ins, not huge so no dominance).
  {
    TwoPhaseReservoir resB = make_res();
    auto loss_at = [&](Real p, Real Sg, Real obs_v, Real scale) -> Real {
      auto [qo, qg, bhp] = mirror_pred(resB, p, Sg);
      (void)qg; (void)bhp;
      Real e = (qo - obs_v) / scale;
      return e*e;
    };
    auto gloss_at = [&](Real p, Real Sg, Real obs_v, Real scale) -> Real {
      auto [qo, qg, bhp] = mirror_pred(resB, p, Sg);
      (void)qo; (void)bhp;
      Real e = (qg - obs_v) / scale;
      return e*e;
    };
    auto grad2 = [&](auto fn, Real p, Real Sg) -> std::pair<Real,Real> {
      Real pd = 1e-6;
      Real b = fn(p, Sg);
      Real gp = (fn(p+pd, Sg) - b) / pd;
      Real gs = (fn(p, Sg+pd) - b) / pd;
      return {std::abs(gp), std::abs(gs)};
    };
    // Operating points from measured Peaceman table (p=1.01529):
    //   Sg=0.10 -> qo=75976, qg=44307 ; Sg=0.50 -> qo=5981
    //   p=0.75,Sg=0.10 -> qg=29470 (low-pressure point for gas 10%-of-ref)
    Real pA = 1.01529, sgA = 0.10;   // oil flowing + gas flowing base
    Real pC = 1.01529, sgC = 0.50;   // oil shut-in base (qo~6k = 8.5% of 70k)
    Real pD = 0.75,    sgD = 0.10;   // gas shut-in base (qg~29k ~ 9.8% of 300k)
    Real pB = 0.9166667, sgB = 0.10; // bhp: p_dim=4400 = +10% over 4000
    auto [qoA, qgA, bhpA] = mirror_pred(resB, pA, sgA);
    auto [qoC, qgC, bhpC] = mirror_pred(resB, pC, sgC);
    auto [qoD, qgD, bhpD] = mirror_pred(resB, pD, sgD);
    (void)qgC; (void)bhpC; (void)qoD; (void)bhpD; (void)qoA; (void)bhpA;
    // Flowing oil 10%-ish: obs=70000, pred 75976 (8.5% high)
    Real obs_of = 70000.0, sc_of = 70000.0;
    auto fn_of = [&](Real p, Real s){ return loss_at(p, s, obs_of, sc_of); };
    auto [gof_p, gof_s] = grad2(fn_of, pA, sgA);
    Real lof = fn_of(pA, sgA);
    // Shut-in oil 10%-of-ref-ish: obs=0, ref=70000, pred 5981 (8.5% of ref)
    Real ref_o = 70000.0;
    auto fn_os = [&](Real p, Real s){ return loss_at(p, s, 0.0, ref_o); };
    auto [gos_p, gos_s] = grad2(fn_os, pC, sgC);
    Real los = fn_os(pC, sgC);
    // Flowing gas 10%-ish: obs=40000, pred 44307 (10.8% high)
    Real obs_gf = 40000.0, sc_gf = 40000.0;
    auto fn_gf = [&](Real p, Real s){ return gloss_at(p, s, obs_gf, sc_gf); };
    auto [ggf_p, ggf_s] = grad2(fn_gf, pA, sgA);
    Real lgf = fn_gf(pA, sgA);
    // Shut-in gas: obs=0, ref=300000, pred 29470 (9.8% of ref)
    Real ref_g = 300000.0;
    auto fn_gs = [&](Real p, Real s){ return gloss_at(p, s, 0.0, ref_g); };
    auto [ggs_p, ggs_s] = grad2(fn_gs, pD, sgD);
    Real lgs = fn_gs(pD, sgD);
    // Flowing BHP 10%: obs=4000, pred 4400
    auto fn_b = [&](Real p, Real s){
      auto [qo, qg, bhp] = mirror_pred(resB, p, s);
      (void)qo; (void)qg;
      Real e = (bhp - 4000.0) / 4000.0;
      return e*e;
    };
    auto [gb_p, gb_s] = grad2(fn_b, pB, sgB);
    Real lb = fn_b(pB, sgB);
    std::cout << "info: T5b grad table (|dL/dp|,|dL/dSg|) at ~10% rel err:\n";
    std::cout << "info:   oil flowing  obs=70000 pred=" << qoA << " loss=" << lof
              << " dLdp=" << gof_p << " dLdS=" << gof_s << "\n";
    std::cout << "info:   oil shut-in  obs=0 ref=70000 pred=" << qoC << " loss=" << los
              << " dLdp=" << gos_p << " dLdS=" << gos_s << "\n";
    std::cout << "info:   gas flowing  obs=40000 pred=" << qgA << " loss=" << lgf
              << " dLdp=" << ggf_p << " dLdS=" << ggf_s << "\n";
    std::cout << "info:   gas shut-in  obs=0 ref=300000 pred=" << qgD << " loss=" << lgs
              << " dLdp=" << ggs_p << " dLdS=" << ggs_s << "\n";
    {
      auto [qoB, qgB, bhpBval] = mirror_pred(resB, pB, sgB);
      (void)qoB; (void)qgB;
      std::cout << "info:   bhp flowing  obs=4000 pred=" << bhpBval << " loss=" << lb
                << " dLdp=" << gb_p << " dLdS=" << gb_s << "\n";
    }
    CHECK(std::abs(lof - 0.01) < 0.01, "T5b oil flowing loss ~0.01 at ~10% err");
    CHECK(std::abs(los - 0.01) < 0.01, "T5b oil shut-in loss ~0.01 at ~10%-of-ref");
    CHECK(std::abs(lgf - 0.01) < 0.02, "T5b gas flowing loss ~0.01 at ~10% err");
    CHECK(std::abs(lgs - 0.01) < 0.02, "T5b gas shut-in loss ~0.01 at ~10%-of-ref");
    {
      Real r_p = std::max(gof_p, gos_p) / std::max(1e-30, std::min(gof_p, gos_p));
      Real r_s = std::max(gof_s, gos_s) / std::max(1e-30, std::min(gof_s, gos_s));
      std::cout << "info: T5b oil shut-in/flowing grad ratios dLdp=" << r_p << " dLdS=" << r_s << "\n";
      CHECK(r_p < 100.0, "T5b oil dL/dp balanced within 100x");
      CHECK(r_s < 100.0, "T5b oil dL/dSg balanced within 100x");
      CHECK(gos_p > 1e-7 && gos_s > 1e-9, "T5b shut-in grads non-negligible (net still learns)");
    }
    {
      Real r_p = std::max(ggf_p, ggs_p) / std::max(1e-30, std::min(ggf_p, ggs_p));
      Real r_s = std::max(ggf_s, ggs_s) / std::max(1e-30, std::min(ggf_s, ggs_s));
      std::cout << "info: T5b gas shut-in/flowing grad ratios dLdp=" << r_p << " dLdS=" << r_s << "\n";
      CHECK(r_p < 1000.0, "T5b gas dL/dp balanced within 1000x");
      CHECK(r_s < 1000.0, "T5b gas dL/dSg balanced within 1000x");
      CHECK(ggs_p > 1e-9 && ggs_s > 1e-9, "T5b gas shut-in grads non-negligible");
    }
    // Old-scale counterfactual: same shut-in preds with scale=10 would be huge.
    {
      Real old_os = std::pow(qoC/10.0, 2);
      Real old_gs = std::pow(qgD/10.0, 2);
      std::cout << "info: T5b old-scale shut-in losses oil=" << old_os << " gas=" << old_gs << "\n";
      CHECK(old_os/los > 1e4, "T5b old oil shut-in scale would dominate");
      CHECK(old_gs/lgs > 1e4, "T5b old gas shut-in scale would dominate");
    }
  }

  // ── T6: all-zero history for a well (degenerate, no non-zero ref) ───
  // Well "Z" is shut in for its entire recorded history: the per-well max
  // lookup finds nothing, so the scale must fall back to the fixed floor
  // (10 for rates) — never exactly 0 — and training stays finite.
  {
    TwoPhaseReservoir res6 = make_res();
    TwoPhasePINNSolver s6({3,16,16},{16,8,1},{16,8,1}, res6, 0.001);
    s6.set_t_max(100.0);
    s6.set_seed(1234);
    s6.set_num_threads(1);
    s6.set_idw_enabled(false);
    s6.set_lambda_data(1.0);
    std::vector<HistoryObservation> obs6;
    {
      HistoryObservation o; o.well_id = "Z"; o.t = 40; o.x = 0.5; o.y = 0.5;
      o.rate_oil = 0.0; o.rate_gas = 0.0; obs6.push_back(o);
    }
    {
      HistoryObservation o; o.well_id = "Z"; o.t = 50; o.x = 0.5; o.y = 0.5;
      o.rate_oil = 0.0; obs6.push_back(o);
    }
    // Mirror with fallback scale 10 (no ref available).
    Real mirror6 = 0;
    for (auto& o : obs6) {
      auto [p_nd, Sg] = s6.predict(o.x, o.y, o.t);
      auto [qo, qg, bhp] = mirror_pred(res6, p_nd, Sg);
      (void)bhp;
      if (o.rate_oil) { Real e = (qo - *o.rate_oil) / 10.0; mirror6 += e*e; }
      if (o.rate_gas) { Real e = (qg - *o.rate_gas) / 10.0; mirror6 += e*e; }
    }
    s6.set_history_data(obs6);
    Real cb0_6 = -1;
    bool threw6 = false;
    s6.set_epoch_callback([&](int, Real, Real, Real, Real, Real, Real, Real, Real, Real data, Real) {
      if (cb0_6 < 0) cb0_6 = data;
    });
    try {
      s6.train(60, 12, 8, 1, 0, 0, 0, 0, 0, 0.0, 0);
    } catch (const std::exception& e) {
      threw6 = true;
      std::cerr << "T6 threw: " << e.what() << "\n";
    }
    CHECK(!threw6, "T6 all-zero-history train does not throw");
    std::cout << "info: T6 cb0=" << cb0_6 << " mirror_fallback=" << mirror6 << "\n";
    CHECK(std::isfinite(cb0_6), "T6 loss finite (scale never 0)");
    {
      Real denom = std::max<Real>(1e-12, std::abs(cb0_6));
      Real drift6 = std::abs(cb0_6 - mirror6) / denom;
      std::cout << "info: T6 drift=" << drift6 << "\n";
      CHECK(drift6 < 1e-9, "T6 fallback scale matches impl (drift pin)");
    }
    CHECK(cb0_6 > 0, "T6 fallback loss positive (shut-in still trains)");
  }

  if (failures == 0) std::cout << "All data_loss tests passed.\n";
  else std::cerr << failures << " test(s) FAILED.\n";
  return failures;
}
