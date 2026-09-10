//! Serializer: ReservoirModel → haql-rs CLI args

use crate::schema::*;

/// Result of serialization to haql CLI
#[derive(Debug, Clone)]
pub struct SerializeResult {
    /// CLI args as flat list: ["--perm","215","--phi","0.242",...]
    pub args: Vec<String>,
    /// Warnings about averaging or defaults
    pub warnings: Vec<String>,
    /// Descriptions of data that could not be mapped to haql-rs flags
    pub unmapped: Vec<String>,
}

/// Convenience alias
pub type HaqlCliArgs = SerializeResult;

/// Serialize model to haql-rs CLI args.
///
/// Where model has no equivalent in haql-rs flag set, emits clear messages in `unmapped`/`warnings` rather than silently dropping.
pub fn to_haql_cli(model: &ReservoirModel) -> SerializeResult {
    let mut args: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut unmapped: Vec<String> = Vec::new();

    // ---- permeability ----
    if let Some(perm) = model.mean_perm() {
        args.push("--perm".to_string());
        args.push(format!("{}", perm));
        // heterogeneity warning
        if model.rock_properties.permx.len() > 1 {
            let mean = perm;
            let var = model
                .rock_properties
                .permx
                .iter()
                .map(|v| (v - mean).abs())
                .fold(0.0_f64, |a, b| a.max(b));
            if var > 1e-6 && var / mean > 0.01 {
                warnings.push(format!(
                    "heterogeneous PERMX (max deviation {:.2} md from mean {:.2} md) averaged to scalar --perm; haql-rs CLI does not support heterogeneous maps via flags (use --perm-map CSV for full map)",
                    var, mean
                ));
            }
        }
        if model.rock_properties.permy.len() > 1 {
            // check anisotropy
            if let Some(pmy) = model.rock_properties.mean_permy() {
                if (pmy - perm).abs() / perm > 0.05 {
                    unmapped.push(format!(
                        "anisotropic permeability: PERMY mean {:.2} md differs from PERMX {:.2} md; haql-rs --perm is isotropic and will use PERMX mean only",
                        pmy, perm
                    ));
                }
            }
        }
        if model.rock_properties.permz.len() > 1 {
            if let Some(mz) = model.rock_properties.permz.iter().sum::<f64>().map(|s| s / model.rock_properties.permz.len() as f64) {
                if (mz - perm).abs() / perm > 0.05 {
                    unmapped.push(format!(
                        "vertical permeability PERMZ mean {:.2} md differs from horizontal; haql-rs currently assumes isotropic and ignores PERMZ",
                        mz
                    ));
                }
            }
        }
    } else {
        warnings.push("no permeability (PERMX) present; haql-rs will default --perm to 215 md".to_string());
        unmapped.push("PERMX not found".to_string());
    }

    // ---- porosity ----
    if let Some(phi) = model.mean_poro() {
        args.push("--phi".to_string());
        args.push(format!("{}", phi));
        if model.rock_properties.poro.len() > 1 {
            let mean = phi;
            let var = model
                .rock_properties
                .poro
                .iter()
                .map(|v| (v - mean).abs())
                .fold(0.0_f64, |a, b| a.max(b));
            if var > 1e-9 && var / mean > 0.01 {
                warnings.push(format!(
                    "heterogeneous PORO (max deviation {:.4} from mean {:.4}) averaged to scalar --phi",
                    var, mean
                ));
            }
        }
    } else {
        warnings.push("no porosity (PORO) present; haql-rs will default --phi to 0.242".to_string());
    }

    // ---- initial pressure pi ----
    if let Some(pi) = model.datum_pressure() {
        args.push("--pi".to_string());
        args.push(format!("{}", pi));
        if model.initial_conditions.equil.len() > 1 {
            unmapped.push(format!(
                "multiple EQUIL regions ({}) present; haql-rs only supports single datum pressure via --pi, using first region ({:.1} psi) and ignoring {} additional regions",
                model.initial_conditions.equil.len(),
                pi,
                model.initial_conditions.equil.len() - 1
            ));
        }
        // check for contacts that are ignored
        let e = &model.initial_conditions.equil[0];
        if e.goc_depth != 0.0 && e.goc_depth != e.datum_depth {
            unmapped.push(format!(
                "GOC depth {:.1} ft present in EQUIL but haql-rs single-phase/two-phase model does not use gas-oil contact explicitly",
                e.goc_depth
            ));
        }
        if e.owc_depth != 0.0 && (e.owc_depth - e.datum_depth).abs() > 1.0 {
            warnings.push(format!(
                "OWC depth {:.1} ft differs from datum depth {:.1} ft; haql-rs does not model contacts via --pi, contact will be ignored",
                e.owc_depth, e.datum_depth
            ));
        }
    } else {
        warnings.push("no EQUIL datum pressure found; haql-rs will default --pi to 4800 psi".to_string());
        unmapped.push("EQUIL not found — cannot set --pi".to_string());
    }

    // ---- wells -> injector/producer rates and locations ----
    if model.wells.is_empty() {
        warnings.push("no wells defined (WELSPECS/COMPDAT); haql-rs will use default injector at (0.05,0.05) and producer at (0.95,0.95)".to_string());
        unmapped.push("wells absent".to_string());
    } else {
        // Identify injector and producer wells
        let injectors: Vec<&Well> = model
            .wells
            .iter()
            .filter(|w| w.well_type == WellType::Injector || w.phase == WellPhase::Water)
            .collect();
        let producers: Vec<&Well> = model
            .wells
            .iter()
            .filter(|w| w.well_type == WellType::Producer || w.phase == WellPhase::Oil || w.phase == WellPhase::Gas)
            .collect();

        // fallback: if no type, use first as inj, second as prod if at least 2
        let (inj_well_opt, prod_well_opt) = if injectors.is_empty() && producers.is_empty() && model.wells.len() >= 2 {
            (Some(model.wells[0].clone()), Some(model.wells[1].clone()))
        } else {
            let inj = injectors.first().map(|w| (*w).clone());
            let prod = producers.first().map(|w| (*w).clone());
            // if still None, pick by order
            let inj2 = if inj.is_none() && !model.wells.is_empty() {
                Some(model.wells[0].clone())
            } else { inj };
            let prod2 = if prod.is_none() && model.wells.len() > 1 {
                Some(model.wells[1].clone())
            } else { prod };
            (inj2, prod2)
        };

        // Determine rates from schedule
        let mut inj_rate: Option<f64> = None;
        let mut prod_rate: Option<f64> = None;
        // Also collect BHPs if rate not found
        let mut inj_bhp: Option<f64> = None;
        let mut prod_bhp: Option<f64> = None;

        // Search schedule controls for injector/producer matching names
        for step in &model.schedule {
            for ctrl in &step.controls {
                let well_name = &ctrl.well_name;
                // Identify if this control corresponds to injector well
                let is_inj_well = inj_well_opt.as_ref().map(|w| &w.name == well_name).unwrap_or(false);
                let is_prod_well = prod_well_opt.as_ref().map(|w| &w.name == well_name).unwrap_or(false);
                // Fallback: injector_type indicates inj
                if ctrl.injector_type.is_some() {
                    if ctrl.control == ControlType::Rate {
                        if let Some(r) = ctrl.rate { inj_rate = Some(r); }
                    }
                    if let Some(b) = ctrl.bhp { inj_bhp = Some(b); }
                } else if is_inj_well && ctrl.injector_type.is_none() {
                    // Might be inj well without injector_type due to stub
                    if ctrl.control == ControlType::Rate { inj_rate = inj_rate.or(ctrl.rate); }
                    if let Some(b) = ctrl.bhp { inj_bhp = inj_bhp.or(Some(b)); }
                }
                if is_prod_well || (ctrl.injector_type.is_none() && !is_inj_well) {
                    // producer
                    if ctrl.control == ControlType::Rate {
                        if let Some(r) = ctrl.rate { prod_rate = Some(r); }
                    }
                    if let Some(b) = ctrl.bhp { prod_bhp = Some(b); }
                } else if ctrl.injector_type.is_none() {
                    // generic prod
                    if prod_rate.is_none() && ctrl.control == ControlType::Rate {
                        prod_rate = ctrl.rate;
                    }
                }
            }
        }

        // Fallback: if schedule empty but we have wells, try to use well-level rate? Not stored, so none.

        if let Some(r) = inj_rate {
            args.push("--inj".to_string());
            args.push(format!("{}", r));
        } else if let Some(b) = inj_bhp {
            unmapped.push(format!("injector '{}' is BHP-controlled (BHP {:.1} psi) but haql-rs --inj expects rate; BHP control not mapped — rate will default to 10000 STB/day", inj_well_opt.as_ref().map(|w| w.name.as_str()).unwrap_or("?"), b));
            warnings.push("injector BHP control unmapped".to_string());
        } else {
            warnings.push("no injector rate found in WCONINJE/schedule; haql-rs will default --inj to 10000".to_string());
            if inj_well_opt.is_some() {
                unmapped.push("WCONINJE rate not found or not RATE-controlled".to_string());
            }
        }

        if let Some(r) = prod_rate {
            args.push("--prod".to_string());
            args.push(format!("{}", r));
        } else if let Some(b) = prod_bhp {
            unmapped.push(format!("producer '{}' is BHP-controlled (BHP {:.1} psi) but haql-rs --prod expects rate; BHP control not mapped — will default to 20000 STB/day", prod_well_opt.as_ref().map(|w| w.name.as_str()).unwrap_or("?"), b));
            warnings.push("producer BHP control unmapped".to_string());
        } else {
            warnings.push("no producer rate found in WCONPROD/schedule; haql-rs will default --prod to 20000".to_string());
            if prod_well_opt.is_some() {
                unmapped.push("WCONPROD rate not found or not ORAT-controlled".to_string());
            }
        }

        // Well locations
        if let Some(inj) = inj_well_opt {
            let (x, y) = grid_to_normalized(&model.grid, inj.head_i, inj.head_j);
            args.push("--x-inj".to_string());
            args.push(format!("{}", x));
            args.push("--y-inj".to_string());
            args.push(format!("{}", y));
            if model.wells.len() > 2 {
                unmapped.push(format!("model has {} wells but haql-rs only supports 2 (single injector/producer); using injector '{}' at ({},{}) and ignoring {} other wells: {}", model.wells.len(), inj.name, inj.head_i, inj.head_j, model.wells.len()-2, model.wells.iter().skip(2).map(|w| w.name.clone()).collect::<Vec<_>>().join(", ")));
            }
        }
        if let Some(prod) = prod_well_opt {
            let (x, y) = grid_to_normalized(&model.grid, prod.head_i, prod.head_j);
            args.push("--x-prod".to_string());
            args.push(format!("{}", x));
            args.push("--y-prod".to_string());
            args.push(format!("{}", y));
        }

        // Extra wells warning already above
        if model.wells.len() > 2 {
            // already pushed unmapped for injector, but also general
        }

        // Completions: haql-rs does not model per-layer completions (assumes full penetration)
        for w in &model.wells {
            if w.completions.len() > 1 {
                unmapped.push(format!("well '{}' has {} completions (COMPDAT K1-K2 intervals) but haql-rs assumes fully-penetrating vertical well; only head location used", w.name, w.completions.len()));
                break;
            }
            if w.completions.iter().any(|c| c.k1 != c.k2 && w.completions.len()==1) {
                // single completion that spans multiple layers? already captured
            }
        }
    }

    // ---- TSTEP / schedule -> tmax ----
    let total_time: f64 = model.schedule.iter().map(|s| s.duration_days).sum();
    // Also consider tstep_durations if schedule empty but we have schedule from parser merged; total_time already includes.
    // If total_time ==0 but we had schedule steps without duration, need fallback
    if total_time > 0.0 {
        args.push("--tmax".to_string());
        args.push(format!("{}", total_time));
        if model.schedule.len() > 1 {
            // Check time-varying
            let first_controls = &model.schedule[0].controls;
            let mut time_varying = false;
            for step in model.schedule.iter().skip(1) {
                if step.controls.len() != first_controls.len() {
                    time_varying = true;
                    break;
                }
                for (a, b) in first_controls.iter().zip(step.controls.iter()) {
                    if a.rate != b.rate || a.bhp != b.bhp || a.control != b.control {
                        time_varying = true;
                        break;
                    }
                }
                if time_varying { break; }
            }
            if time_varying {
                unmapped.push(format!("time-varying schedule with {} TSTEP steps and changing controls; haql-rs only supports constant rates via --inj/--prod and single --tmax, time variation will be collapsed to total time {:.1} days with first-step rates", model.schedule.len(), total_time));
            } else if model.schedule.len() > 1 {
                warnings.push(format!("multiple TSTEP steps ({}) with constant controls; collapsed to --tmax {:.1} days (haql-rs does not model stepwise time discretization via CLI)", model.schedule.len(), total_time));
            }
        }
    } else {
        warnings.push("no TSTEP durations found or total time is 0; haql-rs will default --tmax to 150 days".to_string());
        if !model.schedule.is_empty() {
            unmapped.push("schedule present but TSTEP missing or zero — cannot determine --tmax accurately".to_string());
        }
    }

    // ---- Fluid properties unmapped ----
    if !model.fluid_properties.pvto.is_empty() || !model.fluid_properties.pvdg.is_empty() || !model.fluid_properties.swof.is_empty() {
        unmapped.push("fluid properties (PVTO/PVDG/SWOF) present but haql-rs currently only supports preset --pvt spe1|punq; arbitrary PVT/relperm tables not mapped — run will use default SPE1 tables unless --pvt punq selected manually".to_string());
    }
    if model.fluid_properties.density.is_some() {
        unmapped.push("DENSITY present but not mapped to haql-rs flags".to_string());
    }

    // ---- Grid ----
    if model.grid.is_corner_point {
        unmapped.push("corner-point grid (COORD/ZCORN) detected but haql-schema and haql-rs currently only support cartesian grids with DX/DY/DZ/TOPS; grid geometry will not be represented".to_string());
    }
    if model.grid.nx == 0 || model.grid.ny == 0 || model.grid.nz == 0 {
        warnings.push("grid dimensions incomplete".to_string());
    } else {
        // Log grid size for info, but not as arg (haql-rs uses normalized [0,1] domain and L=10000 ft internally, not nx/nz)
        if model.grid.nz > 1 {
            unmapped.push(format!("3D grid NZ={} present but haql-rs is 2D areal (single layer); vertical discretization with DZ will be collapsed", model.grid.nz));
        }
    }

    // ---- Observed data ----
    if model.observed_data.is_some() {
        unmapped.push("observed_data present but serializer to haql CLI does not yet emit --history-data; use separate data agent".to_string());
    }

    SerializeResult { args, warnings, unmapped }
}

fn grid_to_normalized(grid: &Grid, i: usize, j: usize) -> (f64, f64) {
    // i,j are 1-indexed per ECLIPSE. Convert to [0,1] via cell-center: (i-0.5)/nx
    let nx = grid.nx as f64;
    let ny = grid.ny as f64;
    if nx <= 0.0 || ny <= 0.0 {
        return (0.05, 0.05);
    }
    let x = (i as f64 - 0.5) / nx;
    let y = (j as f64 - 0.5) / ny;
    // clamp
    let x = x.clamp(0.0, 1.0);
    let y = y.clamp(0.0, 1.0);
    (x, y)
}
