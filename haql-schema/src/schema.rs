//! Canonical reservoir model schema
//! All numeric fields are in **FIELD units** (psi, ft, md, bbl/day, STB, scf, cp, lb/ft3)
//! unless otherwise noted. Parsers must normalize to FIELD at the boundary.

use std::fmt;

// ---------------------------------------------------------------------------
// Units and date
// ---------------------------------------------------------------------------

/// Unit system. Internal canonical is always FIELD (to match haql-rs CLI).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnitSystem {
    Field,
    Metric,
}

impl fmt::Display for UnitSystem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            UnitSystem::Field => write!(f, "FIELD"),
            UnitSystem::Metric => write!(f, "METRIC"),
        }
    }
}

/// Simple calendar date (no timezone). Used for START keyword.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Date {
    pub day: u32,
    pub month: u32, // 1=JAN .. 12=DEC
    pub year: i32,
}

impl fmt::Display for Date {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:02}-{:02}-{:04}", self.day, self.month, self.year)
    }
}

impl Date {
    pub fn new(day: u32, month: u32, year: i32) -> Self {
        Self { day, month, year }
    }
    pub fn from_eclipse(day: u32, month_str: &str, year: i32) -> Option<Self> {
        let m = match month_str.to_ascii_uppercase().as_str() {
            "JAN" => 1,
            "FEB" => 2,
            "MAR" => 3,
            "APR" => 4,
            "MAY" => 5,
            "JUN" | "JUNE" => 6,
            "JUL" | "JULY" => 7,
            "AUG" => 8,
            "SEP" | "SEPT" => 9,
            "OCT" => 10,
            "NOV" => 11,
            "DEC" => 12,
            _ => return None,
        };
        Some(Self { day, month: m, year })
    }
}

// ---------------------------------------------------------------------------
// Metadata
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Metadata {
    /// Title from TITLE keyword (or empty)
    pub title: String,
    /// Start date from START keyword
    pub start_date: Option<Date>,
    /// Source format tag, e.g. "ECLIPSE"
    pub source_format: String,
    /// Canonical internal units — always FIELD after successful parse
    pub units: UnitSystem,
    /// Original units declared in source file
    pub original_units: UnitSystem,
}

impl Default for Metadata {
    fn default() -> Self {
        Self {
            title: String::new(),
            start_date: None,
            source_format: "ECLIPSE".to_string(),
            units: UnitSystem::Field,
            original_units: UnitSystem::Field,
        }
    }
}

// ---------------------------------------------------------------------------
// Grid
// ---------------------------------------------------------------------------

/// Cartesian grid geometry. All lengths in FIELD ft.
#[derive(Debug, Clone)]
pub struct Grid {
    /// Dimensions nx, ny, nz from DIMENS
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    /// Cell size in x per cell (length nx*ny*nz) in ft
    pub dx: Vec<f64>,
    /// Cell size in y per cell in ft
    pub dy: Vec<f64>,
    /// Cell thickness in ft
    pub dz: Vec<f64>,
    /// Top depth per column (nx*ny) in ft, if provided via TOPS
    pub tops: Option<Vec<f64>>,
    /// True if corner-point grid was detected (unsupported in this pass)
    pub is_corner_point: bool,
}

impl Grid {
    pub fn num_cells(&self) -> usize {
        self.nx * self.ny * self.nz
    }
    pub fn num_columns(&self) -> usize {
        self.nx * self.ny
    }
}

impl Default for Grid {
    fn default() -> Self {
        Self {
            nx: 0,
            ny: 0,
            nz: 0,
            dx: Vec::new(),
            dy: Vec::new(),
            dz: Vec::new(),
            tops: None,
            is_corner_point: false,
        }
    }
}

// ---------------------------------------------------------------------------
// Rock
// ---------------------------------------------------------------------------

/// Rock properties per cell. Perm in md, poro fraction 0-1. All vectors length nx*ny*nz when fully specified.
#[derive(Debug, Clone, Default)]
pub struct RockProperties {
    pub permx: Vec<f64>, // md
    pub permy: Vec<f64>, // md
    pub permz: Vec<f64>, // md
    pub poro: Vec<f64>,  // fraction
}

impl RockProperties {
    pub fn mean_permx(&self) -> Option<f64> {
        if self.permx.is_empty() { None } else { Some(self.permx.iter().sum::<f64>() / self.permx.len() as f64) }
    }
    pub fn mean_permy(&self) -> Option<f64> {
        if self.permy.is_empty() { None } else { Some(self.permy.iter().sum::<f64>() / self.permy.len() as f64) }
    }
    pub fn mean_poro(&self) -> Option<f64> {
        if self.poro.is_empty() { None } else { Some(self.poro.iter().sum::<f64>() / self.poro.len() as f64) }
    }
}

// ---------------------------------------------------------------------------
// Fluids
// ---------------------------------------------------------------------------

/// One PVTO row: pressure (psia), oil FVF (RB/STB), viscosity (cp) at a given Rs or as free table
#[derive(Debug, Clone)]
pub struct PvtoRow {
    pub pressure: f64, // psia FIELD
    pub bo: f64,       // RB/STB
    pub viscosity: f64, // cp
}

/// PVTO table group: Rs at bubble point + subsequent undersaturated rows
#[derive(Debug, Clone)]
pub struct PvtoTable {
    /// Solution GOR at bubble point (scf/STB FIELD)
    pub rs: f64,
    pub rows: Vec<PvtoRow>,
}

/// Gas PVT row from PVDG: pressure, Bg, viscosity
#[derive(Debug, Clone)]
pub struct PvdgRow {
    pub pressure: f64, // psia
    pub bg: f64,       // RB/scf or RB/Mscf depending on deck; stored as RB/scf
    pub viscosity: f64, // cp
}

/// SWOF row: water saturation, krw, krow, pcow
#[derive(Debug, Clone)]
pub struct SwofRow {
    pub sw: f64,
    pub krw: f64,
    pub krow: f64,
    pub pcow: f64, // psi
}

/// Density record from DENSITY keyword (FIELD lb/ft3 converted)
#[derive(Debug, Clone)]
pub struct Density {
    pub oil: f64,
    pub water: f64,
    pub gas: f64,
}

#[derive(Debug, Clone, Default)]
pub struct FluidProperties {
    /// PVTO tables (at least one if PVTO present)
    pub pvto: Vec<PvtoTable>,
    /// Generic flattened PVT points (alternative representation, if parsed from simpler fixtures)
    pub pvt_table: Vec<PvtPoint>,
    /// Gas PVT
    pub pvdg: Vec<PvdgRow>,
    /// Water-oil relperm (SWOF)
    pub swof: Vec<SwofRow>,
    /// Alternative relperm tables (kept for completeness but not used in this pass)
    pub swfn: Vec<SwofRow>,
    /// Oil density etc
    pub density: Option<Density>,
    /// Bubble point pressure if inferable (psia)
    pub bubble_point: Option<f64>,
}

/// Simplified PVT point for haql internal use (FIELD psi, RB/STB, scf/STB, cp)
#[derive(Debug, Clone)]
pub struct PvtPoint {
    pub pressure: f64,
    pub bo: f64,
    pub bg: f64,
    pub rs: f64,
    pub muo: f64,
    pub mug: f64,
}

// ---------------------------------------------------------------------------
// Initial conditions
// ---------------------------------------------------------------------------

/// EQUIL record
#[derive(Debug, Clone)]
pub struct Equil {
    /// Datum depth (ft TVD)
    pub datum_depth: f64,
    /// Datum pressure at datum depth (psia)
    pub datum_pressure: f64,
    /// Water-oil contact depth (ft)
    pub owc_depth: f64,
    /// Pcow at WOC (psi)
    pub owc_pcow: f64,
    /// Gas-oil contact depth (ft)
    pub goc_depth: f64,
    /// Pcog at GOC (psi)
    pub goc_pcog: f64,
    /// RSVD / RVVD flag or init Rs (?) - stored as provided
    pub rsvd: f64,
    pub rvvd: f64,
    pub accuracy: i32,
}

#[derive(Debug, Clone, Default)]
pub struct InitialConditions {
    pub equil: Vec<Equil>,
}

// ---------------------------------------------------------------------------
// Wells
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WellType {
    Injector,
    Producer,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WellPhase {
    Oil,
    Water,
    Gas,
    Liquid,
    Unknown,
}

impl WellPhase {
    pub fn from_str(s: &str) -> Self {
        match s.to_ascii_uppercase().as_str() {
            "OIL" => WellPhase::Oil,
            "WATER" => WellPhase::Water,
            "GAS" => WellPhase::Gas,
            "LIQ" | "LIQUID" => WellPhase::Liquid,
            _ => WellPhase::Unknown,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Completion {
    pub i: usize, // 1-indexed as in ECLIPSE
    pub j: usize,
    pub k1: usize,
    pub k2: usize,
    pub status: String, // OPEN/SHUT/AUTO
    pub transmissibility: Option<f64>,
    pub wellbore_diameter: Option<f64>,
    pub effective_kh: Option<f64>,
    pub skin: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct Well {
    pub name: String,
    pub group: String,
    pub head_i: usize, // 1-indexed
    pub head_j: usize,
    pub datum_depth: f64, // ft
    pub phase: WellPhase,
    pub well_type: WellType, // will be refined from WCON* if not in WELSPECS
    pub completions: Vec<Completion>,
    /// Reference depth for BHP (ft) if given
    pub bhp_depth: Option<f64>,
}

// ---------------------------------------------------------------------------
// Schedule
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ControlType {
    Rate,
    Bhp,
    Thp,
    Unknown,
}

#[derive(Debug, Clone)]
pub struct WellControl {
    pub well_name: String,
    /// For injectors: WATER/GAS/OIL etc.
    pub injector_type: Option<String>,
    pub status: String, // OPEN/SHUT/STOP
    pub control: ControlType,
    /// Surface rate (FIELD STB/day for oil/water, Mscf/day or scf/day for gas — stored as STB/day equivalent)
    pub rate: Option<f64>,
    /// Reservoir volume rate
    pub reservoir_rate: Option<f64>,
    /// BHP target (psia)
    pub bhp: Option<f64>,
    /// THP target (psia)
    pub thp: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct ScheduleStep {
    /// Cumulative time? Or duration? We store duration in days for this step
    pub duration_days: f64,
    /// Controls active at this step (one per well)
    pub controls: Vec<WellControl>,
    /// Step index (0-based)
    pub index: usize,
}

// ---------------------------------------------------------------------------
// Observed data (optional production history)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Observation {
    pub well_id: String,
    pub t: f64, // days
    pub x: f64, // normalized [0,1]
    pub y: f64,
    pub rate_oil: Option<f64>,
    pub rate_gas: Option<f64>,
    pub bhp_psi: Option<f64>,
}

// ---------------------------------------------------------------------------
// Top-level model
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ReservoirModel {
    pub metadata: Metadata,
    pub grid: Grid,
    pub rock_properties: RockProperties,
    pub fluid_properties: FluidProperties,
    pub initial_conditions: InitialConditions,
    pub wells: Vec<Well>,
    pub schedule: Vec<ScheduleStep>,
    pub observed_data: Option<Vec<Observation>>,
}

impl ReservoirModel {
    /// Mean permeability (FIELD md) across available permx, fallback to permy
    pub fn mean_perm(&self) -> Option<f64> {
        self.rock_properties.mean_permx().or_else(|| self.rock_properties.mean_permy())
    }
    pub fn mean_poro(&self) -> Option<f64> {
        self.rock_properties.mean_poro()
    }
    /// Datum pressure from first EQUIL if present (psia FIELD)
    pub fn datum_pressure(&self) -> Option<f64> {
        self.initial_conditions.equil.first().map(|e| e.datum_pressure)
    }
    /// Total simulation time (days) as sum of TSTEP durations
    pub fn total_time(&self) -> f64 {
        self.schedule.iter().map(|s| s.duration_days).sum()
    }
}
