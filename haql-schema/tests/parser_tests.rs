use haql_schema::{parse_eclipse_str, UnitSystem};
use std::fs;

fn fixture(path: &str) -> String {
    fs::read_to_string(path).expect("fixture not found")
}

#[test]
fn parse_minimal_valid() {
    let content = fixture("tests/fixtures/minimal.DATA");
    let res = parse_eclipse_str(&content).expect("minimal file should parse");
    let m = res.model;

    assert_eq!(m.metadata.title, "MINIMAL TEST");
    assert_eq!(m.metadata.original_units, UnitSystem::Field);
    assert_eq!(m.metadata.units, UnitSystem::Field);
    assert_eq!(m.grid.nx, 10);
    assert_eq!(m.grid.ny, 10);
    assert_eq!(m.grid.nz, 1);
    assert_eq!(m.grid.dx.len(), 100);
    assert_eq!(m.grid.dy.len(), 100);
    assert_eq!(m.grid.dz.len(), 100);
    // first DX should be 100 ft
    assert!((m.grid.dx[0] - 100.0).abs() < 1e-6);
    assert!((m.rock_properties.permx[0] - 215.0).abs() < 1e-6);
    assert!((m.rock_properties.poro[0] - 0.242).abs() < 1e-6);
    assert_eq!(m.wells.len(), 2);
    assert_eq!(m.schedule.len(), 3); // 3 TSTEPs
    assert!((m.total_time() - 60.0).abs() < 1e-6);
    // no warnings for minimal?
    // PVTO and PVDG present but not considered unsupported, so warnings may be empty or contain fluid warnings
}

#[test]
fn parse_metric_conversion_to_field() {
    let content = fixture("tests/fixtures/metric.DATA");
    let res = parse_eclipse_str(&content).expect("metric file should parse");
    let m = res.model;

    assert_eq!(m.metadata.original_units, UnitSystem::Metric);
    assert_eq!(m.metadata.units, UnitSystem::Field, "internal must be FIELD");

    // DX: 30.48 m -> 100 ft
    assert!((m.grid.dx[0] - 100.0).abs() < 1e-2, "DX conversion failed: got {}", m.grid.dx[0]);
    assert!((m.grid.dy[0] - 100.0).abs() < 1e-2);
    assert!((m.grid.dz[0] - 10.0).abs() < 1e-2);

    // EQUIL datum pressure 275.79 bar -> ~4000 psi
    let pi = m.datum_pressure().expect("pi");
    assert!((pi - 4000.0).abs() < 5.0, "datum pressure conversion failed: got {} expected 4000", pi);

    // PVTO pressure 20.6843 bar -> 300 psi
    let pvto_p0 = m.fluid_properties.pvto[0].rows[0].pressure;
    assert!((pvto_p0 - 300.0).abs() < 2.0, "PVTO pressure conversion failed: got {}", pvto_p0);

    // Rate 1590 sm3/day -> ~10000 STB/day
    // Find inj rate in schedule
    let inj_rate = m.schedule.iter()
        .flat_map(|s| s.controls.iter())
        .find(|c| c.injector_type.is_some())
        .and_then(|c| c.rate)
        .expect("inj rate not found");
    assert!((inj_rate - 10000.0).abs() < 50.0, "rate conversion failed: got {} expected 10000", inj_rate);

    let prod_rate = m.schedule.iter()
        .flat_map(|s| s.controls.iter())
        .find(|c| c.injector_type.is_none() && c.control == haql_schema::ControlType::Rate)
        .and_then(|c| c.rate)
        .expect("prod rate not found");
    assert!((prod_rate - 20000.0).abs() < 100.0, "prod rate conversion failed: got {} expected 20000", prod_rate);

    // Datum depth 304.8 m -> 1000 ft
    assert!((m.initial_conditions.equil[0].datum_depth - 1000.0).abs() < 1.0);
}

#[test]
fn unsupported_keyword_warns_not_crash() {
    let content = fixture("tests/fixtures/unsupported.DATA");
    let res = parse_eclipse_str(&content).expect("unsupported file should still parse");
    assert!(!res.warnings.is_empty(), "should have warnings for unsupported keywords");
    let w = res.warnings.join("\n").to_ascii_lowercase();
    // must mention the unsupported keyword names
    assert!(w.contains("aquct") || w.contains("multx") || w.contains("edit"), "warnings should name unsupported keywords, got: {:?}", res.warnings);
    // model should still have core data
    assert_eq!(res.model.grid.nx, 5);
    assert_eq!(res.model.wells.len(), 2);
}

#[test]
fn malformed_truncated_error() {
    let content = fixture("tests/fixtures/malformed.DATA");
    let err = parse_eclipse_str(&content).expect_err("malformed file should error");
    let msg = err.to_string().to_ascii_lowercase();
    assert!(
        msg.contains("missing") || msg.contains("truncated") || msg.contains("terminator") || msg.contains("expected"),
        "error message should be clear and mention missing terminator, got: {}",
        err
    );
    // must not panic, error is returned
}

#[test]
fn missing_dimens_error() {
    let content = r#"
TITLE 'NO DIMENS' /
FIELD
DX 100*100 /
"#;
    let err = parse_eclipse_str(content).expect_err("missing DIMENS should error");
    assert!(err.to_string().contains("DIMENS"));
}

#[test]
fn repeat_syntax_expansion() {
    let content = r#"
TITLE 'REPEAT' /
FIELD
DIMENS 2 2 1 /
DX 4*50 /
DY 4*60 /
DZ 4*10 /
PERMX 4*100 /
PORO 4*0.2 /
PVTO 300 1.1 0.8 /
 /
SWOF 0 0 1 0 / 1 1 0 0 / /
EQUIL 1000 3000 1500 0 1000 0 1 0 0 /
WELSPECS 'INJ' 'G1' 1 1 1000 'WATER' / 'PROD' 'G1' 2 2 1000 'OIL' / /
COMPDAT 'INJ' 1 1 1 1 'OPEN' 0 100 / 'PROD' 2 2 1 1 'OPEN' 0 100 / /
WCONINJE 'INJ' 'WATER' 'OPEN' 'RATE' 1000 / /
WCONPROD 'PROD' 'OPEN' 'ORAT' 2000 / /
TSTEP 10 /
"#;
    let res = parse_eclipse_str(content).expect("repeat syntax should parse");
    assert_eq!(res.model.grid.dx.len(), 4);
    assert!((res.model.grid.dx[0] - 50.0).abs() < 1e-6);
    assert!((res.model.grid.dx[3] - 50.0).abs() < 1e-6);
    assert!((res.model.rock_properties.permx[2] - 100.0).abs() < 1e-6);
}
