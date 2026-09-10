//! haql-schema — canonical reservoir model schema
//! Zero-dep library that defines one in-memory model, parses ECLIPSE .DATA into it (FIELD units),
//! and serializes it to haql-rs CLI args.

pub mod schema;
pub mod parsers;
pub mod serializers;

pub use schema::{
    Date, Density, Equil, FluidProperties, Grid, InitialConditions, Metadata, Observation,
    PvtoRow, PvtoTable, PvdgRow, ReservoirModel, RockProperties, SwofRow, UnitSystem, Well,
    Completion, WellControl, WellPhase, WellType, ScheduleStep, ControlType,
};
pub use parsers::{parse_eclipse_file, parse_eclipse_str, ParseError, ParseResult};
pub use serializers::{to_haql_cli, HaqlCliArgs, SerializeResult};

/// Re-export version
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
