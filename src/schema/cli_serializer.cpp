#include "haql/schema/cli_serializer.h"
#include <algorithm>
#include <cmath>
#include <sstream>

namespace haql {

std::pair<Real, Real> grid_to_normalized(const Grid& grid, size_t i, size_t j) {
  Real nx = static_cast<Real>(grid.nx);
  Real ny = static_cast<Real>(grid.ny);
  if (nx <= 0 || ny <= 0) return {0.05, 0.05};
  Real x = (static_cast<Real>(i) - 0.5) / nx;
  Real y = (static_cast<Real>(j) - 0.5) / ny;
  if (x < 0) { x = 0; } if (x > 1) { x = 1; }
  if (y < 0) { y = 0; } if (y > 1) { y = 1; }
  return {x,y};
}

SerializeResult to_haql_cli(const ReservoirModel& model) {
  SerializeResult res;
  auto &args = res.args;
  auto &warnings = res.warnings;
  auto &unmapped = res.unmapped;

  // permeability
  if (auto perm = model.mean_perm()) {
    args.push_back("--perm");
    args.push_back(std::to_string(*perm));
    if (model.rock_properties.permx.size()>1) {
      Real mean = *perm;
      Real var = 0;
      for (auto v: model.rock_properties.permx) var = std::max(var, std::abs(v-mean));
      if (var > 1e-6 && var/mean > 0.01) {
        warnings.push_back("heterogeneous PERMX (max deviation " + std::to_string(var) + " md from mean " + std::to_string(mean) + " md) averaged to scalar --perm; haql-rs CLI does not support heterogeneous maps via flags (use --perm-map CSV for full map)");
      }
    }
    if (!model.rock_properties.permy.empty()) {
      if (auto pmy = model.rock_properties.mean_permy()) {
        if (std::abs(*pmy - *perm)/ *perm > 0.05) {
          unmapped.push_back("anisotropic permeability: PERMY mean " + std::to_string(*pmy) + " md differs from PERMX " + std::to_string(*perm) + " md; haql-rs --perm is isotropic and will use PERMX mean only");
        }
      }
    }
    if (!model.rock_properties.permz.empty()) {
      Real sum=0; for (auto v: model.rock_properties.permz) sum+=v;
      Real mz = sum / static_cast<Real>(model.rock_properties.permz.size());
      if (std::abs(mz - *perm)/ *perm > 0.05) {
        unmapped.push_back("vertical permeability PERMZ mean " + std::to_string(mz) + " md differs from horizontal; haql-rs currently assumes isotropic and ignores PERMZ");
      }
    }
  } else {
    warnings.push_back("no permeability (PERMX) present; haql-rs will default --perm to 215 md");
    unmapped.push_back("PERMX not found");
  }

  if (auto phi = model.mean_poro()) {
    args.push_back("--phi");
    args.push_back(std::to_string(*phi));
    if (model.rock_properties.poro.size()>1) {
      Real mean=*phi;
      Real var=0;
      for (auto v: model.rock_properties.poro) var = std::max(var, std::abs(v-mean));
      if (var>1e-9 && var/mean > 0.01) {
        warnings.push_back("heterogeneous PORO (max deviation " + std::to_string(var) + " from mean " + std::to_string(mean) + ") averaged to scalar --phi");
      }
    }
  } else {
    warnings.push_back("no porosity (PORO) present; haql-rs will default --phi to 0.242");
  }

  if (auto pi = model.datum_pressure()) {
    args.push_back("--pi");
    args.push_back(std::to_string(*pi));
    if (model.initial_conditions.equil.size()>1) {
      unmapped.push_back("multiple EQUIL regions (" + std::to_string(model.initial_conditions.equil.size()) + ") present; haql-rs only supports single datum pressure via --pi, using first region (" + std::to_string(*pi) + " psi) and ignoring " + std::to_string(model.initial_conditions.equil.size()-1) + " additional regions");
    }
    if (!model.initial_conditions.equil.empty()) {
      const auto& e = model.initial_conditions.equil[0];
      if (e.goc_depth!=0 && e.goc_depth != e.datum_depth) {
        unmapped.push_back("GOC depth " + std::to_string(e.goc_depth) + " ft present in EQUIL but haql-rs single-phase/two-phase model does not use gas-oil contact explicitly");
      }
      if (e.owc_depth!=0 && std::abs(e.owc_depth - e.datum_depth) > 1.0) {
        warnings.push_back("OWC depth " + std::to_string(e.owc_depth) + " ft differs from datum depth " + std::to_string(e.datum_depth) + " ft; haql-rs does not model contacts via --pi, contact will be ignored");
      }
    }
  } else {
    warnings.push_back("no EQUIL datum pressure found; haql-rs will default --pi to 4800 psi");
    unmapped.push_back("EQUIL not found — cannot set --pi");
  }

  // wells -> injector/producer
  if (model.wells.empty()) {
    warnings.push_back("no wells defined (WELSPECS/COMPDAT); haql-rs will use default injector at (0.05,0.05) and producer at (0.95,0.95)");
    unmapped.push_back("wells absent");
  } else {
    std::vector<const Well*> injectors, producers;
    for (auto &w: model.wells) {
      if (w.well_type==WellType::Injector || w.phase==WellPhase::Water) injectors.push_back(&w);
      else if (w.well_type==WellType::Producer || w.phase==WellPhase::Oil || w.phase==WellPhase::Gas) producers.push_back(&w);
    }
    std::optional<Well> inj_opt, prod_opt;
    if (injectors.empty() && producers.empty() && model.wells.size()>=2) {
      inj_opt = model.wells[0];
      prod_opt = model.wells[1];
    } else {
      if (!injectors.empty()) inj_opt = *injectors[0];
      if (!producers.empty()) prod_opt = *producers[0];
      if (!inj_opt && !model.wells.empty()) inj_opt = model.wells[0];
      if (!prod_opt && model.wells.size()>1) prod_opt = model.wells[1];
    }

    std::optional<Real> inj_rate, prod_rate, inj_bhp, prod_bhp;
    for (auto &step: model.schedule) {
      for (auto &ctrl: step.controls) {
        bool is_inj_well = inj_opt && ctrl.well_name==inj_opt->name;
        bool is_prod_well = prod_opt && ctrl.well_name==prod_opt->name;
        if (ctrl.injector_type) {
          if (ctrl.control==ControlType::Rate && ctrl.rate) inj_rate = ctrl.rate;
          if (ctrl.bhp) inj_bhp = ctrl.bhp;
        } else if (is_inj_well && !ctrl.injector_type) {
          if (ctrl.control==ControlType::Rate && ctrl.rate && !inj_rate) inj_rate = ctrl.rate;
          if (ctrl.bhp && !inj_bhp) inj_bhp = ctrl.bhp;
        }
        if (is_prod_well || (ctrl.injector_type==std::nullopt && !is_inj_well)) {
          if (ctrl.control==ControlType::Rate && ctrl.rate) prod_rate = ctrl.rate;
          if (ctrl.bhp) prod_bhp = ctrl.bhp;
        } else if (!ctrl.injector_type && !prod_rate && ctrl.control==ControlType::Rate) {
          prod_rate = ctrl.rate;
        }
      }
    }

    if (inj_rate) { args.push_back("--inj"); args.push_back(std::to_string(*inj_rate)); }
    else if (inj_bhp) {
      unmapped.push_back("injector '" + (inj_opt?inj_opt->name:"?") + "' is BHP-controlled (BHP " + std::to_string(*inj_bhp) + " psi) but haql-rs --inj expects rate; BHP control not mapped — rate will default to 10000 STB/day");
      warnings.push_back("injector BHP control unmapped");
    } else {
      warnings.push_back("no injector rate found in WCONINJE/schedule; haql-rs will default --inj to 10000");
      if (inj_opt) unmapped.push_back("WCONINJE rate not found or not RATE-controlled");
    }

    if (prod_rate) { args.push_back("--prod"); args.push_back(std::to_string(*prod_rate)); }
    else if (prod_bhp) {
      unmapped.push_back("producer '" + (prod_opt?prod_opt->name:"?") + "' is BHP-controlled (BHP " + std::to_string(*prod_bhp) + " psi) but haql-rs --prod expects rate; BHP control not mapped — will default to 20000 STB/day");
      warnings.push_back("producer BHP control unmapped");
    } else {
      warnings.push_back("no producer rate found in WCONPROD/schedule; haql-rs will default --prod to 20000");
      if (prod_opt) unmapped.push_back("WCONPROD rate not found or not ORAT-controlled");
    }

    if (inj_opt) {
      auto [x,y] = grid_to_normalized(model.grid, inj_opt->head_i, inj_opt->head_j);
      args.push_back("--x-inj"); args.push_back(std::to_string(x));
      args.push_back("--y-inj"); args.push_back(std::to_string(y));
      if (model.wells.size()>2) {
        std::string others;
        for (size_t i=2;i<model.wells.size();++i) { if (i>2) others+=", "; others+=model.wells[i].name; }
        unmapped.push_back("model has " + std::to_string(model.wells.size()) + " wells but haql-rs only supports 2 (single injector/producer); using injector '" + inj_opt->name + "' at (" + std::to_string(inj_opt->head_i) + "," + std::to_string(inj_opt->head_j) + ") and ignoring " + std::to_string(model.wells.size()-2) + " other wells: " + others);
      }
    }
    if (prod_opt) {
      auto [x,y] = grid_to_normalized(model.grid, prod_opt->head_i, prod_opt->head_j);
      args.push_back("--x-prod"); args.push_back(std::to_string(x));
      args.push_back("--y-prod"); args.push_back(std::to_string(y));
    }
    for (auto &w: model.wells) {
      if (w.completions.size()>1) {
        unmapped.push_back("well '" + w.name + "' has " + std::to_string(w.completions.size()) + " completions (COMPDAT K1-K2 intervals) but haql-rs assumes fully-penetrating vertical well; only head location used");
        break;
      }
    }
  }

  Real total_time=0;
  for (auto &s: model.schedule) total_time+=s.duration_days;
  if (total_time>0) {
    args.push_back("--tmax");
    args.push_back(std::to_string(total_time));
    if (model.schedule.size()>1) {
      bool time_varying=false;
      if (!model.schedule.empty()) {
        auto &first = model.schedule[0].controls;
        for (size_t i=1;i<model.schedule.size();++i) {
          auto &cur = model.schedule[i].controls;
          if (cur.size()!=first.size()) { time_varying=true; break; }
          for (size_t k=0;k<first.size() && k<cur.size();++k) {
            if (first[k].rate != cur[k].rate || first[k].bhp != cur[k].bhp || first[k].control != cur[k].control) { time_varying=true; break; }
          }
          if (time_varying) break;
        }
      }
      if (time_varying) {
        unmapped.push_back("time-varying schedule with " + std::to_string(model.schedule.size()) + " TSTEP steps and changing controls; haql-rs only supports constant rates via --inj/--prod and single --tmax, time variation will be collapsed to total time " + std::to_string(total_time) + " days with first-step rates");
      } else {
        warnings.push_back("multiple TSTEP steps (" + std::to_string(model.schedule.size()) + ") with constant controls; collapsed to --tmax " + std::to_string(total_time) + " days (haql-rs does not model stepwise time discretization via CLI)");
      }
    }
  } else {
    warnings.push_back("no TSTEP durations found or total time is 0; haql-rs will default --tmax to 150 days");
    if (!model.schedule.empty()) unmapped.push_back("schedule present but TSTEP missing or zero — cannot determine --tmax accurately");
  }

  if (!model.fluid_properties.pvto.empty() || !model.fluid_properties.pvdg.empty() || !model.fluid_properties.swof.empty()) {
    unmapped.push_back("fluid properties (PVTO/PVDG/SWOF) present but haql-rs currently only supports preset --pvt spe1|punq; arbitrary PVT/relperm tables not mapped — run will use default SPE1 tables unless --pvt punq selected manually");
  }
  if (model.fluid_properties.density) unmapped.push_back("DENSITY present but not mapped to haql-rs flags");

  if (model.grid.is_corner_point) {
    unmapped.push_back("corner-point grid (COORD/ZCORN) detected but haql-schema and haql-rs currently only support cartesian grids with DX/DY/DZ/TOPS; grid geometry will not be represented");
  }
  if (model.grid.nx==0||model.grid.ny==0||model.grid.nz==0) warnings.push_back("grid dimensions incomplete");
  else {
    if (model.grid.nz>1) unmapped.push_back("3D grid NZ=" + std::to_string(model.grid.nz) + " present but haql-rs is 2D areal (single layer); vertical discretization with DZ will be collapsed");
  }

  if (model.observed_data) unmapped.push_back("observed_data present but serializer to haql CLI does not yet emit --history-data; use separate data agent");

  return res;
}

} // namespace haql
