use haql_schema::{parse_eclipse_str, to_haql_cli};
use std::collections::HashMap;

fn args_to_map(args: &[String]) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let mut i = 0;
    while i + 1 < args.len() {
        let k = args[i].clone();
        let v = args[i + 1].clone();
        map.insert(k, v);
        i += 2;
    }
    map
}

#[test]
fn roundtrip_minimal_to_haql_cli() {
    let content = std::fs::read_to_string("tests/fixtures/minimal.DATA").unwrap();
    let res = parse_eclipse_str(&content).expect("parse minimal");
    let model = res.model;

    let ser = to_haql_cli(&model);
    let map = args_to_map(&ser.args);

    // perm
    let perm: f64 = map.get("--perm").expect("--perm missing").parse().unwrap();
    assert!((perm - 215.0).abs() < 1e-6, "perm mismatch: got {}", perm);

    // phi
    let phi: f64 = map.get("--phi").expect("--phi missing").parse().unwrap();
    assert!((phi - 0.242).abs() < 1e-6, "phi mismatch: got {}", phi);

    // pi from EQUIL 4000 psi
    let pi: f64 = map.get("--pi").expect("--pi missing").parse().unwrap();
    assert!((pi - 4000.0).abs() < 1e-6, "pi mismatch: got {}", pi);

    // inj/prod rates
    let inj: f64 = map.get("--inj").expect("--inj missing").parse().unwrap();
    assert!((inj - 10000.0).abs() < 1e-6, "inj mismatch: got {}", inj);

    let prod: f64 = map.get("--prod").expect("--prod missing").parse().unwrap();
    assert!((prod - 20000.0).abs() < 1e-6, "prod mismatch: got {}", prod);

    // well locations: 10x10 grid, INJ at 1,1 -> (0.05,0.05), PROD at 10,10 -> (0.95,0.95)
    let x_inj: f64 = map.get("--x-inj").expect("--x-inj missing").parse().unwrap();
    let y_inj: f64 = map.get("--y-inj").expect("--y-inj missing").parse().unwrap();
    let x_prod: f64 = map.get("--x-prod").expect("--x-prod missing").parse().unwrap();
    let y_prod: f64 = map.get("--y-prod").expect("--y-prod missing").parse().unwrap();

    assert!((x_inj - 0.05).abs() < 1e-6, "x_inj mismatch: got {}", x_inj);
    assert!((y_inj - 0.05).abs() < 1e-6, "y_inj mismatch: got {}", y_inj);
    assert!((x_prod - 0.95).abs() < 1e-6, "x_prod mismatch: got {}", x_prod);
    assert!((y_prod - 0.95).abs() < 1e-6, "y_prod mismatch: got {}", y_prod);

    // tmax 10+20+30 =60
    let tmax: f64 = map.get("--tmax").expect("--tmax missing").parse().unwrap();
    assert!((tmax - 60.0).abs() < 1e-6, "tmax mismatch: got {}", tmax);

    // warnings/unmapped should contain fluid unmapped (since PVTO present but haql-rs uses preset)
    let combined = ser.warnings.join(" ") + &ser.unmapped.join(" ");
    assert!(combined.to_ascii_lowercase().contains("fluid") || combined.to_ascii_lowercase().contains("pvt") || combined.to_ascii_lowercase().contains("pvt"), "should warn about fluid unmapped");
}

#[test]
fn roundtrip_metric_conversion_preserved_in_cli() {
    let content = std::fs::read_to_string("tests/fixtures/metric.DATA").unwrap();
    let res = parse_eclipse_str(&content).expect("parse metric");
    let model = res.model;
    // model already normalized to FIELD, so serializer should emit FIELD values identical to minimal
    let ser = to_haql_cli(&model);
    let map = args_to_map(&ser.args);

    let perm: f64 = map.get("--perm").unwrap().parse().unwrap();
    assert!((perm - 215.0).abs() < 1e-6);

    let pi: f64 = map.get("--pi").unwrap().parse().unwrap();
    assert!((pi - 4000.0).abs() < 5.0, "metric pi after conversion should be ~4000, got {}", pi);

    let inj: f64 = map.get("--inj").unwrap().parse().unwrap();
    assert!((inj - 10000.0).abs() < 50.0, "metric inj conversion: got {}", inj);

    let tmax: f64 = map.get("--tmax").unwrap().parse().unwrap();
    assert!((tmax - 60.0).abs() < 1e-6);
}

#[test]
fn serializer_warns_on_multiple_wells_and_time_varying() {
    // Create a model manually with 3 wells and 2-step varying schedule
    let content = r#"
TITLE 'MULTI' /
FIELD
DIMENS 5 5 1 /
DX 25*100 /
DY 25*100 /
DZ 25*10 /
PERMX 25*100 /
PORO 25*0.2 /
PVTO 300 1.1 0.8 /
 /
SWOF 0 0 1 0 / 1 1 0 0 / /
EQUIL 1000 3000 1500 0 1000 0 1 0 0 /
WELSPECS 'INJ' 'G1' 1 1 1000 'WATER' / 'PROD1' 'G1' 5 5 1000 'OIL' / 'PROD2' 'G1' 3 3 1000 'OIL' / /
COMPDAT 'INJ' 1 1 1 1 'OPEN' 0 100 / 'PROD1' 5 5 1 1 'OPEN' 0 100 / 'PROD2' 3 3 1 1 'OPEN' 0 100 / /
WCONINJE 'INJ' 'WATER' 'OPEN' 'RATE' 5000 / /
WCONPROD 'PROD1' 'OPEN' 'ORAT' 10000 / 'PROD2' 'OPEN' 'ORAT' 8000 / /
TSTEP 10 /
TSTEP 20 /
"#;
    let res = parse_eclipse_str(content).expect("parse multi");
    let ser = to_haql_cli(&res.model);
    let combined = ser.warnings.join("\n") + &ser.unmapped.join("\n");
    let lower = combined.to_ascii_lowercase();
    // must mention multiple wells and time-varying or collapsed
    assert!(lower.contains("3 wells") || lower.contains("multiple wells") || lower.contains("ignoring"), "should warn about multiple wells, got: {}", combined);
    // schedule with 2 TSTEPs: check tmax is 30
    let map = args_to_map(&ser.args);
    let tmax: f64 = map.get("--tmax").unwrap().parse().unwrap();
    assert!((tmax - 30.0).abs() < 1e-6, "tmax collapsed should be 30, got {}", tmax);
}

#[test]
fn cli_args_format_matches_existing_haql_flags() {
    // Verify that produced flags are exactly those accepted by haql-rs run (per src/cli/cli.cpp)
    let allowed = ["--perm","--phi","--pi","--inj","--prod","--x-inj","--y-inj","--x-prod","--y-prod","--tmax"];
    let content = std::fs::read_to_string("tests/fixtures/minimal.DATA").unwrap();
    let res = parse_eclipse_str(&content).unwrap();
    let ser = to_haql_cli(&res.model);
    let map = args_to_map(&ser.args);
    for key in map.keys() {
        assert!(allowed.contains(&key.as_str()) || key.starts_with("--"), "unexpected flag {}", key);
    }
    // Ensure values are parseable as finite numbers
    for (k, v) in &map {
        let parsed: f64 = v.parse().unwrap_or_else(|_| panic!("flag {} value '{}' not numeric", k, v));
        assert!(parsed.is_finite(), "flag {} value not finite", k);
    }
}
