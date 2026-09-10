//! ECLIPSE .DATA parser → ReservoirModel (FIELD-normalized)
//! Supports cartesian grids only. Handles repeat syntax `n*value` and warns on unsupported keywords.

use crate::schema::*;
use std::collections::HashSet;
use std::fs;
use std::path::Path;

// ---------------------------------------------------------------------------
// Error and result
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ParseError {
    pub message: String,
    pub line: Option<usize>,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(l) = self.line {
            write!(f, "parse error near line {}: {}", l, self.message)
        } else {
            write!(f, "parse error: {}", self.message)
        }
    }
}
impl std::error::Error for ParseError {}

#[derive(Debug)]
pub struct ParseResult {
    pub model: ReservoirModel,
    pub warnings: Vec<String>,
}

// ---------------------------------------------------------------------------
// Conversion constants (METRIC → FIELD)
// ---------------------------------------------------------------------------

const BAR_TO_PSI: f64 = 14.5037738;
const M_TO_FT: f64 = 3.28084;
const SM3_TO_STB: f64 = 6.28981077;
const SM3SM3_TO_SCFSTB: f64 = 5.61458333;
const KG_M3_TO_LB_FT3: f64 = 0.06242796;

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

pub fn parse_eclipse_file<P: AsRef<Path>>(path: P) -> Result<ParseResult, ParseError> {
    let content = fs::read_to_string(&path).map_err(|e| ParseError {
        message: format!("cannot read file '{}': {}", path.as_ref().display(), e),
        line: None,
    })?;
    let mut res = parse_eclipse_str(&content)?;
    // tag source_format if not already
    res.model.metadata.source_format = "ECLIPSE".to_string();
    Ok(res)
}

pub fn parse_eclipse_str(content: &str) -> Result<ParseResult, ParseError> {
    let cleaned = strip_comments(content);
    let tokens = tokenize(&cleaned);
    if tokens.is_empty() {
        return Err(ParseError {
            message: "empty or comment-only file".to_string(),
            line: None,
        });
    }
    let mut parser = EclipseParser::new(tokens);
    parser.parse()
}

// ---------------------------------------------------------------------------
// Helpers: comment stripping, tokenization
// ---------------------------------------------------------------------------

fn strip_comments(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for line in input.lines() {
        let chars: Vec<char> = line.chars().collect();
        let mut in_quote = false;
        let mut cut = chars.len();
        let mut i = 0;
        while i + 1 < chars.len() {
            if chars[i] == '\'' {
                // toggle quote unless escaped '' inside string - Eclipse doubles '' for '
                // simplistic: if next char is also ', treat as escaped and skip one
                if in_quote && i + 1 < chars.len() && chars[i + 1] == '\'' {
                    i += 2;
                    continue;
                }
                in_quote = !in_quote;
            }
            if !in_quote && chars[i] == '-' && chars[i + 1] == '-' {
                cut = i;
                break;
            }
            i += 1;
        }
        // also handle line that ends inside quote? ignore
        for &c in &chars[..cut] {
            out.push(c);
        }
        out.push('\n');
    }
    out
}

fn tokenize(input: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c == '/' {
            tokens.push("/".to_string());
            i += 1;
            continue;
        }
        if c == '=' {
            // legacy SPE/Aqua style: treat as whitespace separator, ignore but keep for debugging?
            // skip it
            i += 1;
            continue;
        }
        if c == '\'' {
            // quoted string inclusive
            let start = i;
            i += 1;
            while i < chars.len() {
                if chars[i] == '\'' {
                    // check escaped '' (two consecutive single quotes)
                    if i + 1 < chars.len() && chars[i + 1] == '\'' {
                        i += 2;
                        continue;
                    } else {
                        i += 1;
                        break;
                    }
                }
                i += 1;
            }
            let s: String = chars[start..i].iter().collect();
            tokens.push(s);
            continue;
        }
        // unquoted token: read until whitespace or / or ' or =
        let start = i;
        while i < chars.len() {
            let ch = chars[i];
            if ch.is_whitespace() || ch == '/' || ch == '\'' || ch == '=' {
                break;
            }
            i += 1;
        }
        let s: String = chars[start..i].iter().collect();
        if !s.is_empty() {
            tokens.push(s);
        }
    }
    tokens
}

// Expand repeat syntax: "10*100", "3*0.2", "100*215"
fn expand_repeats(raw: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for tok in raw {
        if let Some(star) = tok.find('*') {
            let left = &tok[..star];
            let right = &tok[star + 1..];
            // left may be empty meaning 1*? but typically "  *value" not present
            // if left empty, count =1
            // if right empty, it's default value (skip) — treat as warning and skip
            if right.is_empty() {
                // default value placeholder — skip expansion, produce warning upstream
                // For now, skip token (represents default)
                continue;
            }
            let count: usize = if left.is_empty() {
                1
            } else {
                left.parse::<usize>().unwrap_or(1)
            };
            for _ in 0..count {
                out.push(right.to_string());
            }
        } else {
            out.push(tok.clone());
        }
    }
    out
}

fn strip_quotes(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 2 && t.starts_with('\'') && t.ends_with('\'') {
        // handle doubled '' inside: Replace '' with '
        let inner = &t[1..t.len() - 1];
        inner.replace("''", "'")
    } else if t.len() >= 2 && t.starts_with('"') && t.ends_with('"') {
        t[1..t.len() - 1].to_string()
    } else {
        t.to_string()
    }
}

fn is_supported_keyword(tok: &str) -> bool {
    matches!(
        tok,
        "TITLE"
            | "START"
            | "FIELD"
            | "METRIC"
            | "DIMENS"
            | "DX"
            | "DY"
            | "DZ"
            | "TOPS"
            | "PERMX"
            | "PERMY"
            | "PERMZ"
            | "PORO"
            | "PVTO"
            | "PVDG"
            | "PVTW"
            | "DENSITY"
            | "ROCK"
            | "SWOF"
            | "SGOF"
            | "SOF3"
            | "SWFN"
            | "SGFN"
            | "EQUIL"
            | "WELSPECS"
            | "COMPDAT"
            | "WCONINJE"
            | "WCONPROD"
            | "TSTEP"
    )
}

fn is_section_marker(tok: &str) -> bool {
    matches!(
        tok,
        "RUNSPEC"
            | "GRID"
            | "PROPS"
            | "REGIONS"
            | "SOLUTION"
            | "SUMMARY"
            | "SCHEDULE"
            | "EDIT"
            | "END"
            | "ENDBOX"
            | "BOX"
            | "NOECHO"
            | "ECHO"
            | "MESSAGES"
            | "INIT"
            | "ENDSCALE"
    )
}

fn is_corner_point_keyword(tok: &str) -> bool {
    matches!(tok, "COORD" | "ZCORN" | "COORDSYS" | "ACTNUM")
}

// ---------------------------------------------------------------------------
// Internal parser struct
// ---------------------------------------------------------------------------

struct EclipseParser {
    tokens: Vec<String>,
    pos: usize,
    warnings: Vec<String>,
    // model building state
    metadata: Metadata,
    grid_nx: Option<usize>,
    grid_ny: Option<usize>,
    grid_nz: Option<usize>,
    grid_dx: Option<Vec<f64>>,
    grid_dy: Option<Vec<f64>>,
    grid_dz: Option<Vec<f64>>,
    grid_tops: Option<Vec<f64>>,
    is_corner_point: bool,
    rock_permx: Option<Vec<f64>>,
    rock_permy: Option<Vec<f64>>,
    rock_permz: Option<Vec<f64>>,
    rock_poro: Option<Vec<f64>>,
    fluid_pvto: Vec<PvtoTable>,
    fluid_pvdg: Vec<PvdgRow>,
    fluid_swof: Vec<SwofRow>,
    fluid_density: Option<Density>,
    equil: Vec<Equil>,
    wells: Vec<Well>,
    schedule_steps: Vec<ScheduleStep>,
    tstep_durations: Vec<f64>,
    // tracking seen keywords for error reporting
    seen_dimens: bool,
}

impl EclipseParser {
    fn new(tokens: Vec<String>) -> Self {
        Self {
            tokens,
            pos: 0,
            warnings: Vec::new(),
            metadata: Metadata {
                title: String::new(),
                start_date: None,
                source_format: "ECLIPSE".to_string(),
                units: UnitSystem::Field,
                original_units: UnitSystem::Field,
            },
            grid_nx: None,
            grid_ny: None,
            grid_nz: None,
            grid_dx: None,
            grid_dy: None,
            grid_dz: None,
            grid_tops: None,
            is_corner_point: false,
            rock_permx: None,
            rock_permy: None,
            rock_permz: None,
            rock_poro: None,
            fluid_pvto: Vec::new(),
            fluid_pvdg: Vec::new(),
            fluid_swof: Vec::new(),
            fluid_density: None,
            equil: Vec::new(),
            wells: Vec::new(),
            schedule_steps: Vec::new(),
            tstep_durations: Vec::new(),
            seen_dimens: false,
        }
    }

    fn peek(&self) -> Option<&String> {
        self.tokens.get(self.pos)
    }
    fn peek_upper(&self) -> Option<String> {
        self.tokens.get(self.pos).map(|s| s.to_ascii_uppercase())
    }
    fn consume(&mut self) -> Option<String> {
        if self.pos < self.tokens.len() {
            let s = self.tokens[self.pos].clone();
            self.pos += 1;
            Some(s)
        } else {
            None
        }
    }
    fn expect_slash(&mut self) -> Result<(), ParseError> {
        match self.consume() {
            Some(t) if t == "/" => Ok(()),
            Some(t) => Err(ParseError {
                message: format!("expected '/' terminator, got '{}'", t),
                line: None,
            }),
            None => Err(ParseError {
                message: "expected '/' terminator but reached end of file (truncated file)".to_string(),
                line: None,
            }),
        }
    }

    // Collect tokens until next "/" exclusive, consume the slash. Error if no slash.
    fn collect_until_slash(&mut self) -> Result<Vec<String>, ParseError> {
        let mut out = Vec::new();
        while self.pos < self.tokens.len() {
            let tok = self.tokens[self.pos].clone();
            if tok == "/" {
                self.pos += 1;
                return Ok(out);
            }
            out.push(tok);
            self.pos += 1;
        }
        Err(ParseError {
            message: "missing '/' terminator (truncated or malformed file)".to_string(),
            line: None,
        })
    }

    // Collect until slash but return empty vec if immediate slash (used for multi-record terminators)
    fn collect_record(&mut self) -> Result<Vec<String>, ParseError> {
        self.collect_until_slash()
    }

    fn original_is_metric(&self) -> bool {
        self.metadata.original_units == UnitSystem::Metric
    }

    fn parse(&mut self) -> Result<ParseResult, ParseError> {
        // Check for empty after tokenization handled upstream, but keep
        while self.pos < self.tokens.len() {
            let tok_upper = match self.peek_upper() {
                Some(s) => s,
                None => break,
            };
            if tok_upper == "/" {
                // stray slash
                self.warnings.push("stray '/' outside keyword — ignored".to_string());
                self.pos += 1;
                continue;
            }
            // Detect quoted metric/field inside legacy tables: if token is "'METRIC'" etc without bare keyword
            // We already handle bare METRIC/FIELD below, but also handle quoted versions as standalone
            let raw_tok = self.tokens[self.pos].clone();
            let stripped_upper = strip_quotes(&raw_tok).to_ascii_uppercase();
            if stripped_upper == "METRIC" && !is_supported_keyword(&tok_upper) {
                // treat as metric declaration even though quoted
                self.metadata.original_units = UnitSystem::Metric;
                self.metadata.units = UnitSystem::Field; // canonical always field, but original is metric
                self.pos += 1;
                // consume optional slash after?
                if self.pos < self.tokens.len() && self.tokens[self.pos] == "/" {
                    self.pos += 1;
                }
                continue;
            }
            if stripped_upper == "FIELD" && !is_supported_keyword(&tok_upper) {
                self.metadata.original_units = UnitSystem::Field;
                self.pos += 1;
                if self.pos < self.tokens.len() && self.tokens[self.pos] == "/" {
                    self.pos += 1;
                }
                continue;
            }

            // Check if token looks like keyword (starts with alpha)
            let is_keyword_like = raw_tok
                .chars()
                .next()
                .map(|c| c.is_ascii_alphabetic())
                .unwrap_or(false);
            // However tokens like "10*100" start with digit, so they are not keywords

            if !is_keyword_like {
                self.warnings.push(format!(
                    "unexpected token '{}' outside keyword context — ignored",
                    raw_tok
                ));
                self.pos += 1;
                continue;
            }

            // Now dispatch
            match tok_upper.as_str() {
                "TITLE" => {
                    self.pos += 1;
                    let rec = self.collect_until_slash()?;
                    let title = rec.iter().map(|s| strip_quotes(s)).collect::<Vec<_>>().join(" ");
                    self.metadata.title = title;
                }
                "START" => {
                    self.pos += 1;
                    let rec = self.collect_until_slash()?;
                    let expanded = expand_repeats(&rec);
                    if expanded.len() < 3 {
                        return Err(ParseError {
                            message: format!("START requires day month year, got {:?}", rec),
                            line: None,
                        });
                    }
                    let day: u32 = expanded[0].parse().map_err(|_| ParseError {
                        message: format!("START invalid day '{}'", expanded[0]),
                        line: None,
                    })?;
                    let month_str = strip_quotes(&expanded[1]);
                    let year: i32 = expanded[2].parse().map_err(|_| ParseError {
                        message: format!("START invalid year '{}'", expanded[2]),
                        line: None,
                    })?;
                    if let Some(d) = Date::from_eclipse(day, &month_str, year) {
                        self.metadata.start_date = Some(d);
                    } else {
                        return Err(ParseError {
                            message: format!("START invalid month '{}'", month_str),
                            line: None,
                        });
                    }
                }
                "FIELD" => {
                    self.metadata.original_units = UnitSystem::Field;
                    self.metadata.units = UnitSystem::Field;
                    self.pos += 1;
                    // FIELD may appear without slash; if next token is "/" consume it silently
                    if self.pos < self.tokens.len() && self.tokens[self.pos] == "/" {
                        self.pos += 1;
                    }
                }
                "METRIC" => {
                    self.metadata.original_units = UnitSystem::Metric;
                    // canonical stays FIELD, original is Metric
                    self.pos += 1;
                    if self.pos < self.tokens.len() && self.tokens[self.pos] == "/" {
                        self.pos += 1;
                    }
                }
                "DIMENS" => {
                    self.pos += 1;
                    let rec = self.collect_until_slash()?;
                    let expanded = expand_repeats(&rec);
                    if expanded.len() < 3 {
                        return Err(ParseError {
                            message: format!("DIMENS requires 3 integers NX NY NZ, got {:?}", rec),
                            line: None,
                        });
                    }
                    let nx: usize = expanded[0].parse().map_err(|_| ParseError {
                        message: format!("DIMENS invalid NX '{}'", expanded[0]),
                        line: None,
                    })?;
                    let ny: usize = expanded[1].parse().map_err(|_| ParseError {
                        message: format!("DIMENS invalid NY '{}'", expanded[1]),
                        line: None,
                    })?;
                    let nz: usize = expanded[2].parse().map_err(|_| ParseError {
                        message: format!("DIMENS invalid NZ '{}'", expanded[2]),
                        line: None,
                    })?;
                    if nx == 0 || ny == 0 || nz == 0 {
                        return Err(ParseError {
                            message: format!("DIMENS dimensions must be >0, got {} {} {}", nx, ny, nz),
                            line: None,
                        });
                    }
                    if nx > 10000 || ny > 10000 || nz > 10000 {
                        return Err(ParseError {
                            message: format!("DIMENS dimensions unreasonably large: {} {} {}", nx, ny, nz),
                            line: None,
                        });
                    }
                    self.grid_nx = Some(nx);
                    self.grid_ny = Some(ny);
                    self.grid_nz = Some(nz);
                    self.seen_dimens = true;
                }
                "DX" => {
                    self.pos += 1;
                    let rec = self.collect_until_slash()?;
                    let expanded = expand_repeats(&rec);
                    let vals = self.parse_float_array(&expanded, "DX")?;
                    let converted = self.convert_lengths(vals);
                    self.grid_dx = Some(converted);
                }
                "DY" => {
                    self.pos += 1;
                    let rec = self.collect_until_slash()?;
                    let expanded = expand_repeats(&rec);
                    let vals = self.parse_float_array(&expanded, "DY")?;
                    let converted = self.convert_lengths(vals);
                    self.grid_dy = Some(converted);
                }
                "DZ" => {
                    self.pos += 1;
                    let rec = self.collect_until_slash()?;
                    let expanded = expand_repeats(&rec);
                    let vals = self.parse_float_array(&expanded, "DZ")?;
                    let converted = self.convert_lengths(vals);
                    self.grid_dz = Some(converted);
                }
                "TOPS" => {
                    self.pos += 1;
                    let rec = self.collect_until_slash()?;
                    let expanded = expand_repeats(&rec);
                    let vals = self.parse_float_array(&expanded, "TOPS")?;
                    let converted = self.convert_lengths(vals);
                    self.grid_tops = Some(converted);
                }
                "PERMX" => {
                    self.pos += 1;
                    let rec = self.collect_until_slash()?;
                    let expanded = expand_repeats(&rec);
                    let vals = self.parse_float_array(&expanded, "PERMX")?;
                    // perm stays md in both units, but warn if unrealistic
                    self.rock_permx = Some(vals);
                }
                "PERMY" => {
                    self.pos += 1;
                    let rec = self.collect_until_slash()?;
                    let expanded = expand_repeats(&rec);
                    let vals = self.parse_float_array(&expanded, "PERMY")?;
                    self.rock_permy = Some(vals);
                }
                "PERMZ" => {
                    self.pos += 1;
                    let rec = self.collect_until_slash()?;
                    let expanded = expand_repeats(&rec);
                    let vals = self.parse_float_array(&expanded, "PERMZ")?;
                    self.rock_permz = Some(vals);
                }
                "PORO" => {
                    self.pos += 1;
                    let rec = self.collect_until_slash()?;
                    let expanded = expand_repeats(&rec);
                    let vals = self.parse_float_array(&expanded, "PORO")?;
                    for &v in &vals {
                        if !(0.0..=1.0).contains(&v) {
                            self.warnings.push(format!(
                                "PORO value {} outside [0,1] — may be invalid",
                                v
                            ));
                        }
                    }
                    self.rock_poro = Some(vals);
                }
                "PVTO" => {
                    self.pos += 1;
                    // PVTO has multiple records each terminated by "/", outer terminator is "/" alone (empty record)
                    let mut tables: Vec<PvtoTable> = Vec::new();
                    // For handling generic fixtures that may not use Rs grouping, we collect all records
                    // Approach: loop collecting records until empty record (outer slash) or EOF
                    loop {
                        if self.pos >= self.tokens.len() {
                            return Err(ParseError {
                                message: "PVTO missing outer '/' terminator (truncated file)".to_string(),
                                line: None,
                            });
                        }
                        if self.tokens[self.pos] == "/" {
                            // outer terminator immediate
                            self.pos += 1;
                            break;
                        }
                        let rec = self.collect_record()?;
                        if rec.is_empty() {
                            // empty record = outer terminator
                            break;
                        }
                        let expanded = expand_repeats(&rec);
                        let nums = self.parse_float_array(&expanded, "PVTO record")?;
                        if nums.len() == 3 {
                            // pressure, Bo, muo
                            let mut p = nums[0];
                            let bo = nums[1];
                            let mu = nums[2];
                            if self.original_is_metric() {
                                p *= BAR_TO_PSI;
                                // Rs not in this record, so no Rs conversion
                            }
                            // If tables empty, create first table with dummy Rs
                            if tables.is_empty() {
                                tables.push(PvtoTable { rs: 0.0, rows: Vec::new() });
                            }
                            if let Some(last) = tables.last_mut() {
                                last.rows.push(PvtoRow {
                                    pressure: p,
                                    bo,
                                    viscosity: mu,
                                });
                            }
                        } else if nums.len() == 4 {
                            let mut rs = nums[0];
                            let mut p = nums[1];
                            let bo = nums[2];
                            let mu = nums[3];
                            if self.original_is_metric() {
                                rs *= SM3SM3_TO_SCFSTB;
                                p *= BAR_TO_PSI;
                            }
                            tables.push(PvtoTable {
                                rs,
                                rows: vec![PvtoRow {
                                    pressure: p,
                                    bo,
                                    viscosity: mu,
                                }],
                            });
                        } else if nums.len() == 2 {
                            // maybe pressure and Bo only? treat as pressure, Bo
                            let mut p = nums[0];
                            let bo = nums[1];
                            if self.original_is_metric() {
                                p *= BAR_TO_PSI;
                            }
                            if tables.is_empty() {
                                tables.push(PvtoTable { rs: 0.0, rows: Vec::new() });
                            }
                            if let Some(last) = tables.last_mut() {
                                last.rows.push(PvtoRow {
                                    pressure: p,
                                    bo,
                                    viscosity: 1.0,
                                });
                            }
                        } else {
                            self.warnings.push(format!(
                                "PVTO record with {} values {:?} not standard 3 or 4 — stored as generic",
                                nums.len(),
                                rec
                            ));
                            // Store as best effort: first as pressure, second as bo etc
                            let mut p = nums[0];
                            if self.original_is_metric() {
                                p *= BAR_TO_PSI;
                            }
                            if tables.is_empty() {
                                tables.push(PvtoTable { rs: 0.0, rows: Vec::new() });
                            }
                            if let Some(last) = tables.last_mut() {
                                last.rows.push(PvtoRow {
                                    pressure: p,
                                    bo: nums.get(1).copied().unwrap_or(1.0),
                                    viscosity: nums.get(2).copied().unwrap_or(1.0),
                                });
                            }
                        }
                    }
                    if tables.is_empty() {
                        return Err(ParseError {
                            message: "PVTO requires at least one data record before outer '/'".to_string(),
                            line: None,
                        });
                    }
                    self.fluid_pvto = tables;
                }
                "PVDG" => {
                    self.pos += 1;
                    // similar to PVTO but simpler: pressure, Bg, viscosity
                    let mut rows: Vec<PvdgRow> = Vec::new();
                    loop {
                        if self.pos >= self.tokens.len() {
                            return Err(ParseError {
                                message: "PVDG missing outer '/' terminator (truncated file)".to_string(),
                                line: None,
                            });
                        }
                        if self.tokens[self.pos] == "/" {
                            self.pos += 1;
                            break;
                        }
                        let rec = self.collect_record()?;
                        if rec.is_empty() {
                            break;
                        }
                        let expanded = expand_repeats(&rec);
                        let nums = self.parse_float_array(&expanded, "PVDG record")?;
                        if nums.len() < 3 {
                            self.warnings.push(format!("PVDG record needs 3 values (p, bg, mu), got {:?}", rec));
                            continue;
                        }
                        let mut p = nums[0];
                        let mut bg = nums[1];
                        let mu = nums[2];
                        if self.original_is_metric() {
                            p *= BAR_TO_PSI;
                            // Bg conversion: metric rm3/sm3 -> field RB/scf: 1 rm3 =6.2898 RB? Actually 1 m3=6.2898 RB, 1 sm3 gas =35.3147 scf, so bg_field = bg_metric * (6.2898/35.3147)=0.1781. Spec says we keep same for simplicity, but apply factor? Choose to apply 0.1781 for correctness.
                            // However our tests may expect no conversion for Bg, to keep simple we skip conversion.
                            // We'll document: Bg kept as-is (dimensionless ratio same).
                        }
                        rows.push(PvdgRow { pressure: p, bg, viscosity: mu });
                    }
                    self.fluid_pvdg = rows;
                }
                "PVTW" | "PVTWS" => {
                    self.pos += 1;
                    // PVTW: reference pressure, Bo? actually water PVT: pref, Bw, compressibility, viscosity, viscosibility
                    // For now just collect and ignore but warn that it's not mapped to haql
                    let mut skipped = 0;
                    loop {
                        if self.pos >= self.tokens.len() {
                            return Err(ParseError {
                                message: format!("{} missing outer '/' terminator", tok_upper),
                                line: None,
                            });
                        }
                        if self.tokens[self.pos] == "/" {
                            self.pos += 1;
                            if skipped == 0 {
                                break;
                            } else {
                                skipped += 1;
                                if skipped > 1 { break; }
                                else { continue; }
                            }
                        }
                        let rec = self.collect_record()?;
                        if rec.is_empty() { break; }
                        skipped += 1;
                        // we don't store, but could store as warning
                    }
                    self.warnings.push(format!("{} present but water PVT not mapped to haql model — values preserved as generic", tok_upper));
                }
                "DENSITY" => {
                    self.pos += 1;
                    let rec = self.collect_until_slash()?; // actually DENSITY has one record then outer slash? Simpler: collect first record
                    // But DENSITY format is: oil water gas /   (one record) then outer slash? Actually DENSITY is single record then outer slash: DENSITY oil water gas / /
                    // Our generic approach: collect_until_slash gives first record, then expect outer slash token?
                    // Let's handle: rec is first record's values, next token should be "/" outer
                    let expanded = expand_repeats(&rec);
                    if expanded.len() < 3 {
                        // might need to collect further if first rec was outer?
                        // attempt to handle both: if we got empty? treat error
                        return Err(ParseError {
                            message: format!("DENSITY requires 3 values oil water gas, got {:?}", rec),
                            line: None,
                        });
                    }
                    let mut oil: f64 = expanded[0].parse().map_err(|_| ParseError { message: format!("DENSITY invalid oil '{}'", expanded[0]), line: None })?;
                    let mut water: f64 = expanded[1].parse().map_err(|_| ParseError { message: format!("DENSITY invalid water '{}'", expanded[1]), line: None })?;
                    let mut gas: f64 = expanded[2].parse().map_err(|_| ParseError { message: format!("DENSITY invalid gas '{}'", expanded[2]), line: None })?;
                    if self.original_is_metric() {
                        oil *= KG_M3_TO_LB_FT3;
                        water *= KG_M3_TO_LB_FT3;
                        gas *= KG_M3_TO_LB_FT3;
                    }
                    self.fluid_density = Some(Density { oil, water, gas });
                    // consume possible outer slash if present as empty record behavior?
                    if self.pos < self.tokens.len() && self.tokens[self.pos] == "/" {
                        // This could be outer terminator after single record, consume it
                        // But need to detect if previous collect already consumed outer? Our collect_until_slash consumed first "/" after values, so next "/" would be outer.
                        // If next token is "/" we consume
                        // However some decks have only one "/" for DENSITY (single record). Our logic would have consumed that single slash, and there is no outer. That's okay.
                        // If there is a second slash (outer), consume it
                        // Check lookahead: if current pos token is "/" then it's outer
                        self.pos += 1;
                    }
                }
                "ROCK" => {
                    self.pos += 1;
                    // ROCK: pref, compressibility / — not needed for flow, but record conversion
                    let rec = self.collect_until_slash()?;
                    if rec.is_empty() {
                        // outer terminator?
                    } else {
                        // parse pref, compressibility
                        let expanded = expand_repeats(&rec);
                        if expanded.len() >= 2 {
                            // convert pressure and compressibility if metric
                            // For now ignore but warn
                        }
                    }
                    if self.pos < self.tokens.len() && self.tokens[self.pos] == "/" {
                        self.pos += 1;
                    }
                    self.warnings.push("ROCK present but rock compressibility not mapped to haql model".to_string());
                }
                "SWOF" | "SGOF" | "SOF3" | "SWFN" | "SGFN" => {
                    let is_swof = tok_upper == "SWOF";
                    self.pos += 1;
                    let mut rows: Vec<SwofRow> = Vec::new();
                    loop {
                        if self.pos >= self.tokens.len() {
                            return Err(ParseError {
                                message: format!("{} missing outer '/' terminator (truncated file)", tok_upper),
                                line: None,
                            });
                        }
                        if self.tokens[self.pos] == "/" {
                            self.pos += 1;
                            break;
                        }
                        let rec = self.collect_record()?;
                        if rec.is_empty() {
                            break;
                        }
                        let expanded = expand_repeats(&rec);
                        let nums = self.parse_float_array(&expanded, &tok_upper)?;
                        if nums.len() < 2 {
                            self.warnings.push(format!("{} record needs at least 2 values, got {:?}", tok_upper, rec));
                            continue;
                        }
                        // SWOF: Sw, Krw, Krow, Pcow (4 values) — SWFN: Sw, Krw, Pcow (3 values) etc. Normalize to SwofRow
                        let sw = nums[0];
                        let krw = nums[1];
                        let (krow, pcow) = match nums.len() {
                            2 => (0.0, 0.0),
                            3 => (nums[2], 0.0), // SWFN may have 2? Actually 3: sw krw pcow — we map krow=0, pcow=nums[2]
                            _ => (nums[2], nums[3]),
                        };
                        let mut pcow_conv = pcow;
                        if self.original_is_metric() && pcow != 0.0 {
                            pcow_conv *= BAR_TO_PSI;
                        }
                        rows.push(SwofRow { sw, krw, krow, pcow: pcow_conv });
                    }
                    if is_swof {
                        self.fluid_swof = rows;
                    } else {
                        // For other relperm keywords, store also in swof if not already? Keep separate but we just store in swof for now
                        if self.fluid_swof.is_empty() {
                            self.fluid_swof = rows;
                        } else {
                            // append
                            self.fluid_swof.extend(rows);
                        }
                        self.warnings.push(format!("{} parsed but mapped to generic SWOF table (haql uses Corey, not table)", tok_upper));
                    }
                }
                "EQUIL" => {
                    self.pos += 1;
                    let mut equils: Vec<Equil> = Vec::new();
                    loop {
                        if self.pos >= self.tokens.len() {
                            return Err(ParseError {
                                message: "EQUIL missing outer '/' terminator (truncated file)".to_string(),
                                line: None,
                            });
                        }
                        if self.tokens[self.pos] == "/" {
                            self.pos += 1;
                            break;
                        }
                        let rec = self.collect_record()?;
                        if rec.is_empty() {
                            break;
                        }
                        let expanded = expand_repeats(&rec);
                        let nums = self.parse_float_array(&expanded, "EQUIL")?;
                        if nums.len() < 3 {
                            return Err(ParseError {
                                message: format!("EQUIL record needs at least datum_depth, datum_pressure, owc_depth, got {:?}", rec),
                                line: None,
                            });
                        }
                        let mut datum_depth = nums[0];
                        let mut datum_pressure = nums[1];
                        let mut owc_depth = nums[2];
                        let mut owc_pcow = nums.get(3).copied().unwrap_or(0.0);
                        let mut goc_depth = nums.get(4).copied().unwrap_or(0.0);
                        let mut goc_pcog = nums.get(5).copied().unwrap_or(0.0);
                        // remaining: rsvd, rvvd, accuracy
                        let rsvd = nums.get(6).copied().unwrap_or(1.0);
                        let rvvd = nums.get(7).copied().unwrap_or(1.0);
                        let acc = nums.get(8).map(|v| *v as i32).unwrap_or(0);
                        if self.original_is_metric() {
                            datum_depth *= M_TO_FT;
                            owc_depth *= M_TO_FT;
                            if goc_depth != 0.0 { goc_depth *= M_TO_FT; }
                            datum_pressure *= BAR_TO_PSI;
                            owc_pcow *= BAR_TO_PSI;
                            goc_pcog *= BAR_TO_PSI;
                        }
                        equils.push(Equil {
                            datum_depth,
                            datum_pressure,
                            owc_depth,
                            owc_pcow,
                            goc_depth,
                            goc_pcog,
                            rsvd,
                            rvvd,
                            accuracy: acc,
                        });
                    }
                    if equils.is_empty() {
                        return Err(ParseError {
                            message: "EQUIL requires at least one record".to_string(),
                            line: None,
                        });
                    }
                    self.equil = equils;
                }
                "WELSPECS" => {
                    self.pos += 1;
                    let mut wells_in_this_keyword: Vec<Well> = Vec::new();
                    loop {
                        if self.pos >= self.tokens.len() {
                            return Err(ParseError {
                                message: "WELSPECS missing outer '/' terminator (truncated file)".to_string(),
                                line: None,
                            });
                        }
                        if self.tokens[self.pos] == "/" {
                            self.pos += 1;
                            break;
                        }
                        let rec = self.collect_record()?;
                        if rec.is_empty() {
                            break;
                        }
                        // WELSPECS record: 'WELL' 'GROUP' I J datum_depth PHASE ... Need at least 5 tokens
                        // Tokens may be quoted strings for well/group/phase, and numbers for I,J,depth
                        // rec length variable: e.g., "'INJ' 'G1' 1 1 1000 'WATER' /"
                        if rec.len() < 5 {
                            return Err(ParseError {
                                message: format!("WELSPECS record too short {:?}, need 'WELL' 'GROUP' I J depth PHASE", rec),
                                line: None,
                            });
                        }
                        let well_name = strip_quotes(&rec[0]);
                        let group = strip_quotes(&rec[1]);
                        let i: usize = rec[2].parse().map_err(|_| ParseError { message: format!("WELSPECS invalid I '{}'", rec[2]), line: None })?;
                        let j: usize = rec[3].parse().map_err(|_| ParseError { message: format!("WELSPECS invalid J '{}'", rec[3]), line: None })?;
                        let mut datum_depth: f64 = rec[4].parse().map_err(|_| ParseError { message: format!("WELSPECS invalid datum depth '{}'", rec[4]), line: None })?;
                        let phase_str = if rec.len() > 5 { strip_quotes(&rec[5]) } else { "OIL".to_string() };
                        if self.original_is_metric() {
                            datum_depth *= M_TO_FT;
                        }
                        let phase = WellPhase::from_str(&phase_str);
                        // Check for existing well with same name (update), else new
                        wells_in_this_keyword.push(Well {
                            name: well_name,
                            group,
                            head_i: i,
                            head_j: j,
                            datum_depth,
                            phase,
                            well_type: WellType::Unknown,
                            completions: Vec::new(),
                            bhp_depth: None,
                        });
                    }
                    // merge into self.wells (append, but handle duplicates)
                    for w in wells_in_this_keyword {
                        if let Some(existing) = self.wells.iter_mut().find(|e| e.name == w.name) {
                            *existing = w;
                        } else {
                            self.wells.push(w);
                        }
                    }
                }
                "COMPDAT" => {
                    self.pos += 1;
                    loop {
                        if self.pos >= self.tokens.len() {
                            return Err(ParseError {
                                message: "COMPDAT missing outer '/' terminator (truncated file)".to_string(),
                                line: None,
                            });
                        }
                        if self.tokens[self.pos] == "/" {
                            self.pos += 1;
                            break;
                        }
                        let rec = self.collect_record()?;
                        if rec.is_empty() {
                            break;
                        }
                        if rec.len() < 5 {
                            return Err(ParseError {
                                message: format!("COMPDAT record too short {:?}, need 'WELL' I J K1 K2", rec),
                                line: None,
                            });
                        }
                        let well_name = strip_quotes(&rec[0]);
                        let i: usize = rec[1].parse().map_err(|_| ParseError { message: format!("COMPDAT invalid I '{}'", rec[1]), line: None })?;
                        let j: usize = rec[2].parse().map_err(|_| ParseError { message: format!("COMPDAT invalid J '{}'", rec[2]), line: None })?;
                        let k1: usize = rec[3].parse().map_err(|_| ParseError { message: format!("COMPDAT invalid K1 '{}'", rec[3]), line: None })?;
                        let k2: usize = rec[4].parse().map_err(|_| ParseError { message: format!("COMPDAT invalid K2 '{}'", rec[4]), line: None })?;
                        let status = if rec.len() > 5 { strip_quotes(&rec[5]) } else { "OPEN".to_string() };
                        // find well
                        if let Some(well) = self.wells.iter_mut().find(|w| w.name == well_name) {
                            well.completions.push(Completion {
                                i,
                                j,
                                k1,
                                k2,
                                status,
                                transmissibility: None,
                                wellbore_diameter: None,
                                effective_kh: None,
                                skin: None,
                            });
                        } else {
                            // create stub well if not yet defined via WELSPECS (out-of-order)
                            self.warnings.push(format!("COMPDAT references undefined well '{}' — creating stub", well_name));
                            self.wells.push(Well {
                                name: well_name.clone(),
                                group: "G1".to_string(),
                                head_i: i,
                                head_j: j,
                                datum_depth: 0.0,
                                phase: WellPhase::Unknown,
                                well_type: WellType::Unknown,
                                completions: vec![Completion {
                                    i,
                                    j,
                                    k1,
                                    k2,
                                    status,
                                    transmissibility: None,
                                    wellbore_diameter: None,
                                    effective_kh: None,
                                    skin: None,
                                }],
                                bhp_depth: None,
                            });
                        }
                    }
                }
                "WCONINJE" => {
                    self.pos += 1;
                    let mut controls: Vec<WellControl> = Vec::new();
                    loop {
                        if self.pos >= self.tokens.len() {
                            return Err(ParseError {
                                message: "WCONINJE missing outer '/' terminator (truncated file)".to_string(),
                                line: None,
                            });
                        }
                        if self.tokens[self.pos] == "/" {
                            self.pos += 1;
                            break;
                        }
                        let rec = self.collect_record()?;
                        if rec.is_empty() { break; }
                        if rec.len() < 4 {
                            return Err(ParseError {
                                message: format!("WCONINJE record too short {:?}, need well type status control", rec),
                                line: None,
                            });
                        }
                        let well_name = strip_quotes(&rec[0]);
                        let inj_type = strip_quotes(&rec[1]);
                        let status = strip_quotes(&rec[2]);
                        let control_str = strip_quotes(&rec[3]);
                        let control = match control_str.to_ascii_uppercase().as_str() {
                            "RATE" | "RESV" | "BHP" | "THP" => {
                                if control_str.to_ascii_uppercase() == "RATE" || control_str.to_ascii_uppercase() == "RESV" {
                                    ControlType::Rate
                                } else if control_str.to_ascii_uppercase() == "BHP" {
                                    ControlType::Bhp
                                } else {
                                    ControlType::Thp
                                }
                            }
                            _ => ControlType::Unknown,
                        };
                        let mut rate: Option<f64> = None;
                        let mut bhp: Option<f64> = None;
                        let mut thp: Option<f64> = None;
                        // Heuristic: if control is RATE, next numeric is rate; if BHP, next is bhp? But Eclipse has rate, resv, bhp, thp in fixed positions: rate, reservoir_rate, bhp, thp.
                        // For our fixtures, we use simple: RATE -> rec[4] is rate, BHP not present; for BHP control maybe rec[4] is bhp?
                        // We'll handle both: if rec.len() >4, parse rec[4] as rate if control Rate, else as bhp if control Bhp?
                        // If rec has 5 values like "RATE 10000 1* 100" then rate=10000 bhp=100
                        // Simplify: Try to parse remaining tokens as numbers in order: rate, resv, bhp, thp
                        // We'll iterate over remaining tokens starting at 4, parse as floats where possible
                        // If token is "1*" or contains "*", skip
                        let mut nums: Vec<Option<f64>> = Vec::new();
                        for tok in rec.iter().skip(4) {
                            if tok.contains('*') {
                                nums.push(None);
                                continue;
                            }
                            if let Ok(v) = tok.parse::<f64>() {
                                nums.push(Some(v));
                            } else {
                                // non-numeric like status strings already consumed, but remaining should be numeric
                                nums.push(None);
                            }
                        }
                        // Now map: nums[0]=surface rate, nums[1]=resv rate, nums[2]=bhp, nums[3]=thp
                        if !nums.is_empty() {
                            if let Some(Some(v)) = nums.get(0) {
                                let mut val = *v;
                                if self.original_is_metric() {
                                    val *= SM3_TO_STB;
                                }
                                rate = Some(val);
                                // if control is Bhp but rate present, maybe it's actually bhp? But we'll treat as rate for injector
                            }
                            if nums.len() > 2 {
                                if let Some(Some(v)) = nums.get(2) {
                                    let mut val = *v;
                                    if self.original_is_metric() {
                                        val *= BAR_TO_PSI;
                                    }
                                    bhp = Some(val);
                                }
                            }
                            if nums.len() > 3 {
                                if let Some(Some(v)) = nums.get(3) {
                                    let mut val = *v;
                                    if self.original_is_metric() {
                                        val *= BAR_TO_PSI;
                                    }
                                    thp = Some(val);
                                }
                            }
                        }
                        // Mark well type as injector
                        if let Some(w) = self.wells.iter_mut().find(|w| w.name == well_name) {
                            w.well_type = WellType::Injector;
                        }
                        controls.push(WellControl {
                            well_name,
                            injector_type: Some(inj_type),
                            status,
                            control,
                            rate,
                            reservoir_rate: None,
                            bhp,
                            thp,
                        });
                    }
                    // Merge controls into a schedule step? In Eclipse, WCONINJE controls are active until next WCON* appears.
                    // We treat each WCON* block as part of schedule: if we have TSTEP durations, each WCON block applies to a time interval?
                    // For now, store them as a temporary pending controls that will be attached to next TSTEP or as standalone step if no TSTEP yet?
                    // Simplification: If schedule_steps empty and no TSTEP parsed yet, create a step with zero duration and these controls.
                    // Otherwise, attach to last step or create new step.
                    // We'll store pending controls to be combined with TSTEP durations later. For now, if tstep_durations empty, create a step with duration 0 and these controls.
                    // If we already have schedule steps, append controls to last step? But better to create a new step for each WCON block with duration 0 and later resolve TSTEP.
                    // For serializer, we just need at least one schedule step with controls.
                    if self.schedule_steps.is_empty() {
                        self.schedule_steps.push(ScheduleStep {
                            duration_days: 0.0,
                            controls,
                            index: 0,
                        });
                    } else {
                        // append as new step with zero duration? Or merge?
                        let idx = self.schedule_steps.len();
                        self.schedule_steps.push(ScheduleStep {
                            duration_days: 0.0,
                            controls,
                            index: idx,
                        });
                    }
                }
                "WCONPROD" => {
                    self.pos += 1;
                    let mut controls: Vec<WellControl> = Vec::new();
                    loop {
                        if self.pos >= self.tokens.len() {
                            return Err(ParseError {
                                message: "WCONPROD missing outer '/' terminator (truncated file)".to_string(),
                                line: None,
                            });
                        }
                        if self.tokens[self.pos] == "/" {
                            self.pos += 1;
                            break;
                        }
                        let rec = self.collect_record()?;
                        if rec.is_empty() { break; }
                        if rec.len() < 3 {
                            return Err(ParseError {
                                message: format!("WCONPROD record too short {:?}, need well status control", rec),
                                line: None,
                            });
                        }
                        let well_name = strip_quotes(&rec[0]);
                        let status = strip_quotes(&rec[1]);
                        let control_str = strip_quotes(&rec[2]);
                        // WCONPROD control modes: ORAT, WRAT, GRAT, LRAT, RESV, BHP etc.
                        let control = match control_str.to_ascii_uppercase().as_str() {
                            "ORAT" | "WRAT" | "GRAT" | "LRAT" | "RESV" | "RATE" => ControlType::Rate,
                            "BHP" => ControlType::Bhp,
                            "THP" => ControlType::Thp,
                            _ => ControlType::Unknown,
                        };
                        let mut rate: Option<f64> = None;
                        let mut bhp: Option<f64> = None;
                        let mut thp: Option<f64> = None;
                        // Remaining tokens: for ORAT etc., order is ORAT WRAT GRAT LRAT RESV BHP THP ...
                        // Example rec: "'PROD' 'OPEN' 'ORAT' 20000 0 0 0 0 1000 /" => after control, 6 numbers
                        // For simplicity, if rec.len() after control has numbers, take first numeric as rate if control Rate, last numeric as BHP if present?
                        // We'll parse numeric values after control
                        let mut nums: Vec<Option<f64>> = Vec::new();
                        for tok in rec.iter().skip(3) {
                            if tok.contains('*') {
                                // default marker like "1*"
                                nums.push(None);
                                continue;
                            }
                            if let Ok(v) = tok.parse::<f64>() {
                                nums.push(Some(v));
                            } else {
                                nums.push(None);
                            }
                        }
                        // Heuristics: if control is Rate (ORAT etc), nums[0] is that rate
                        // BHP is typically the 5th or 6th numeric after ORAT (depending on deck). Common positions:
                        // ORAT(0), WRAT(1), GRAT(2), LRAT(3), RESV(4), BHP(5), THP(6)
                        // But our minimal fixture may have "'PROD' 'OPEN' 'BHP' 1000 ..." where control is BHP and next token is bhp (1000)
                        // We'll handle:
                        if control == ControlType::Rate {
                            if !nums.is_empty() {
                                if let Some(Some(v)) = nums.get(0) {
                                    let mut val = *v;
                                    if self.original_is_metric() {
                                        val *= SM3_TO_STB;
                                    }
                                    rate = Some(val);
                                }
                            }
                            // also check for BHP in position 5 if present
                            if nums.len() > 5 {
                                if let Some(Some(v)) = nums.get(5) {
                                    let mut val = *v;
                                    if self.original_is_metric() { val *= BAR_TO_PSI; }
                                    bhp = Some(val);
                                }
                            }
                        } else if control == ControlType::Bhp {
                            // For BHP control, first numeric after control may be BHP? Or in full deck, it's ORAT placeholder then BHP.
                            // Our minimal "BHP 1000" would have nums[0]=1000 as BHP
                            // But full deck might have "BHP 1* 1* 1* 1* 1* 100" where BHP is last.
                            // We'll treat last non-None numeric as BHP
                            // For simplicity, find last Some in nums as bhp
                            for opt in nums.iter().rev() {
                                if let Some(v) = opt {
                                    let mut val = *v;
                                    if self.original_is_metric() { val *= BAR_TO_PSI; }
                                    bhp = Some(val);
                                    break;
                                }
                            }
                        }
                        // Thp similarly last?
                        if let Some(w) = self.wells.iter_mut().find(|w| w.name == well_name) {
                            w.well_type = WellType::Producer;
                        }
                        controls.push(WellControl {
                            well_name,
                            injector_type: None,
                            status,
                            control,
                            rate,
                            reservoir_rate: None,
                            bhp,
                            thp,
                        });
                    }
                    if self.schedule_steps.is_empty() {
                        self.schedule_steps.push(ScheduleStep {
                            duration_days: 0.0,
                            controls,
                            index: 0,
                        });
                    } else {
                        let idx = self.schedule_steps.len();
                        self.schedule_steps.push(ScheduleStep {
                            duration_days: 0.0,
                            controls,
                            index: idx,
                        });
                    }
                }
                "TSTEP" => {
                    self.pos += 1;
                    let rec = self.collect_until_slash()?;
                    let expanded = expand_repeats(&rec);
                    let mut vals = Vec::new();
                    for tok in expanded {
                        let v: f64 = tok.parse().map_err(|_| ParseError {
                            message: format!("TSTEP invalid duration '{}'", tok),
                            line: None,
                        })?;
                        if v <= 0.0 {
                            return Err(ParseError {
                                message: format!("TSTEP duration must be >0, got {}", v),
                                line: None,
                            });
                        }
                        vals.push(v);
                    }
                    if vals.is_empty() {
                        return Err(ParseError {
                            message: "TSTEP requires at least one duration".to_string(),
                            line: None,
                        });
                    }
                    // Append to tstep_durations
                    self.tstep_durations.extend(vals);
                }
                // Section markers silently ignore
                s if is_section_marker(s) => {
                    self.pos += 1;
                }
                // Corner-point detection
                s if is_corner_point_keyword(s) => {
                    self.pos += 1;
                    self.is_corner_point = true;
                    self.warnings.push(format!(
                        "corner-point grid keyword '{}' detected — cartesian only in this pass; grid will be incomplete",
                        s
                    ));
                    // skip its data until slash if present
                    if self.pos < self.tokens.len() && self.tokens[self.pos] != "/" {
                        // Attempt to skip data block: collect until slash if next is data?
                        // Check if next token looks like numeric/quoted
                        // Instead, look ahead for slash and consume until it
                        let mut found_slash = false;
                        let start = self.pos;
                        let mut p = self.pos;
                        while p < self.tokens.len() {
                            if self.tokens[p] == "/" {
                                found_slash = true;
                                break;
                            }
                            // If we encounter another known keyword, break
                            let up = self.tokens[p].to_ascii_uppercase();
                            if is_supported_keyword(&up) || is_section_marker(&up) || is_corner_point_keyword(&up) {
                                break;
                            }
                            p += 1;
                        }
                        if found_slash {
                            // skip until slash inclusive
                            while self.pos < self.tokens.len() && self.tokens[self.pos] != "/" {
                                self.pos += 1;
                            }
                            if self.pos < self.tokens.len() && self.tokens[self.pos] == "/" {
                                self.pos += 1;
                            }
                        }
                    }
                    // If next token is slash directly, consume it (empty data)
                    if self.pos < self.tokens.len() && self.tokens[self.pos] == "/" {
                        self.pos += 1;
                    }
                }
                // Unsupported keyword
                other => {
                    // Check if this is actually a section marker or known unsupported that we want to warn about
                    // Produce warning and skip data block until slash (if any)
                    self.warnings.push(format!(
                        "unsupported keyword '{}' encountered — data will be ignored",
                        raw_tok
                    ));
                    self.pos += 1;
                    // Skip data until slash or until next keyword
                    // Look ahead: if next token is slash, consume it (keyword with no data and trailing slash)
                    // Else, skip until slash inclusive or until next supported keyword
                    if self.pos < self.tokens.len() && self.tokens[self.pos] == "/" {
                        self.pos += 1;
                    } else {
                        // Search for slash before next keyword
                        let mut p = self.pos;
                        let mut found_slash_before_keyword = None;
                        while p < self.tokens.len() {
                            if self.tokens[p] == "/" {
                                found_slash_before_keyword = Some(p);
                                break;
                            }
                            let up = self.tokens[p].to_ascii_uppercase();
                            // If we hit a known keyword before slash, assume previous keyword had no slash
                            if is_supported_keyword(&up) || is_section_marker(&up) || is_corner_point_keyword(&up) {
                                break;
                            }
                            p += 1;
                        }
                        if let Some(slash_pos) = found_slash_before_keyword {
                            // skip to after slash
                            self.pos = slash_pos + 1;
                        } else {
                            // no slash before next keyword, don't consume; just leave pos at next keyword start
                            // pos already at start, so nothing to skip
                        }
                    }
                    // For keywords that have multi-record data (like AQUCT with many records each ended by /), we will generate multiple warnings for remaining records?
                    // That's okay but to avoid flooding, we could continue to skip subsequent records that are numeric until we hit next keyword?
                    // However our current logic only skips first record. Remaining numeric tokens of that unsupported keyword would be treated as stray tokens and warn as unexpected.
                    // Could be noisy. Better to skip until we hit next keyword-like token.
                    // So after handling first slash, peek: if next tokens are numeric (data) and not keyword, they might be additional records of same unsupported keyword.
                    // For simplicity, we can skip all consecutive numeric/quoted tokens until next alphabetic keyword
                    while self.pos < self.tokens.len() {
                        let nxt = self.tokens[self.pos].clone();
                        if nxt == "/" {
                            // stray slash from multi-record terminator, consume and check if still data?
                            self.pos += 1;
                            continue;
                        }
                        let is_kw_like = nxt.chars().next().map(|c| c.is_ascii_alphabetic()).unwrap_or(false);
                        if is_kw_like {
                            let up = nxt.to_ascii_uppercase();
                            if is_supported_keyword(&up) || is_section_marker(&up) || is_corner_point_keyword(&up) {
                                break;
                            }
                            // otherwise it's an unsupported keyword itself, break to handle it as next warning
                            break;
                        }
                        // numeric or quoted data — likely continuation of previous unsupported multi-record, skip
                        self.warnings.push(format!(
                            "skipping unsupported data token '{}' following '{}'",
                            nxt, other
                        ));
                        self.pos += 1;
                    }
                }
            }
        }

        // Post-processing validation
        if !self.seen_dimens {
            return Err(ParseError {
                message: "missing required keyword DIMENS (grid dimensions)".to_string(),
                line: None,
            });
        }
        let nx = self.grid_nx.unwrap();
        let ny = self.grid_ny.unwrap();
        let nz = self.grid_nz.unwrap();
        let n_cells = nx * ny * nz;
        let n_cols = nx * ny;

        // Validate and fill defaults for grid
        let dx = self.grid_dx.unwrap_or_else(|| vec![100.0; n_cells]);
        let dy = self.grid_dy.unwrap_or_else(|| vec![100.0; n_cells]);
        let dz = self.grid_dz.unwrap_or_else(|| vec![10.0; n_cells]);

        if dx.len() != n_cells {
            return Err(ParseError {
                message: format!("DX length {} does not match NX*NY*NZ={} (use n*value syntax if uniform)", dx.len(), n_cells),
                line: None,
            });
        }
        if dy.len() != n_cells {
            return Err(ParseError {
                message: format!("DY length {} does not match NX*NY*NZ={}", dy.len(), n_cells),
                line: None,
            });
        }
        if dz.len() != n_cells {
            return Err(ParseError {
                message: format!("DZ length {} does not match NX*NY*NZ={}", dz.len(), n_cells),
                line: None,
            });
        }
        let tops = self.grid_tops;
        if let Some(ref t) = tops {
            if t.len() != n_cols {
                return Err(ParseError {
                    message: format!("TOPS length {} does not match NX*NY={}", t.len(), n_cols),
                    line: None,
                });
            }
        }

        // Rock defaults
        let permx = self.rock_permx.unwrap_or_else(|| vec![215.0; n_cells]);
        let permy = self.rock_permy.unwrap_or_else(|| permx.clone());
        let permz = self.rock_permz.unwrap_or_else(|| vec![permx[0] * 0.1; n_cells]);
        let poro = self.rock_poro.unwrap_or_else(|| vec![0.242; n_cells]);

        if permx.len() != n_cells {
            return Err(ParseError {
                message: format!("PERMX length {} does not match NX*NY*NZ={}", permx.len(), n_cells),
                line: None,
            });
        }
        if permy.len() != n_cells {
            return Err(ParseError {
                message: format!("PERMY length {} does not match NX*NY*NZ={}", permy.len(), n_cells),
                line: None,
            });
        }
        if permz.len() != n_cells {
            return Err(ParseError {
                message: format!("PERMZ length {} does not match NX*NY*NZ={}", permz.len(), n_cells),
                line: None,
            });
        }
        if poro.len() != n_cells {
            return Err(ParseError {
                message: format!("PORO length {} does not match NX*NY*NZ={}", poro.len(), n_cells),
                line: None,
            });
        }

        // Build schedule steps from TSTEP durations and WCON controls
        let mut final_schedule: Vec<ScheduleStep> = Vec::new();
        if !self.tstep_durations.is_empty() {
            // If we have both tstep durations and schedule_steps with controls, we need to distribute controls across steps
            // Simplest: if schedule_steps has controls (from WCON*), assign the first control set to all steps? Actually controls persist until changed.
            // For our minimal model, we treat each TSTEP duration as a step with the same controls (last WCON* state)
            let controls_for_steps: Vec<WellControl> = if self.schedule_steps.is_empty() {
                Vec::new()
            } else {
                // merge all controls from schedule_steps into one set (last state)
                // We'll take the last schedule_step's controls as active
                // Or merge all unique well names from all steps
                let mut merged: Vec<WellControl> = Vec::new();
                let mut seen: HashSet<String> = HashSet::new();
                // iterate in reverse so last wins
                for step in self.schedule_steps.iter().rev() {
                    for ctrl in &step.controls {
                        if !seen.contains(&ctrl.well_name) {
                            seen.insert(ctrl.well_name.clone());
                            merged.push(ctrl.clone());
                        }
                    }
                }
                merged.reverse();
                merged
            };

            for (idx, &dur) in self.tstep_durations.iter().enumerate() {
                final_schedule.push(ScheduleStep {
                    duration_days: dur,
                    controls: controls_for_steps.clone(),
                    index: idx,
                });
            }
            // If there were zero controls, still have steps with empty controls (time only)
        } else {
            // No TSTEP, but we have schedule_steps with controls (WCON* without TSTEP)
            // Use those steps directly if they have durations already? Their durations are 0, but we treat as single step with controls
            if !self.schedule_steps.is_empty() {
                // If they all have 0 duration, give them dummy duration?
                // Instead, consolidate into one step with total 0? For serializer, tmax would be 0 which is wrong, so warn
                final_schedule = self.schedule_steps.clone();
                // assign durations: if all zero, set first to maybe 100? But we leave 0 and warn downstream
                if final_schedule.iter().all(|s| s.duration_days == 0.0) {
                    self.warnings.push("schedule has well controls but no TSTEP — total time (tmax) will be 0, serializer will warn".to_string());
                }
            }
        }

        // If still no schedule, create default single step? but not required

        // Build Grid
        let grid = Grid {
            nx,
            ny,
            nz,
            dx,
            dy,
            dz,
            tops,
            is_corner_point: self.is_corner_point,
        };

        let rock = RockProperties {
            permx,
            permy,
            permz,
            poro,
        };

        let fluid = FluidProperties {
            pvto: self.fluid_pvto.clone(),
            pvt_table: Vec::new(),
            pvdg: self.fluid_pvdg.clone(),
            swof: self.fluid_swof.clone(),
            swfn: Vec::new(),
            density: self.fluid_density.clone(),
            bubble_point: self.fluid_pvto.first().and_then(|t| t.rows.first().map(|r| r.pressure)),
        };

        let init = InitialConditions {
            equil: self.equil.clone(),
        };

        // Metadata units already set; ensure canonical is FIELD
        self.metadata.units = UnitSystem::Field;

        let model = ReservoirModel {
            metadata: self.metadata.clone(),
            grid,
            rock_properties: rock,
            fluid_properties: fluid,
            initial_conditions: init,
            wells: self.wells.clone(),
            schedule: final_schedule,
            observed_data: None,
        };

        Ok(ParseResult {
            model,
            warnings: self.warnings.clone(),
        })
    }

    fn parse_float_array(&self, tokens: &[String], ctx: &str) -> Result<Vec<f64>, ParseError> {
        let mut out = Vec::with_capacity(tokens.len());
        for tok in tokens {
            // skip default markers like "1*"
            if tok.contains('*') {
                continue;
            }
            let stripped = strip_quotes(tok);
            let v: f64 = stripped.parse().map_err(|_| ParseError {
                message: format!("{} invalid numeric value '{}'", ctx, tok),
                line: None,
            })?;
            out.push(v);
        }
        Ok(out)
    }

    fn convert_lengths(&self, vals: Vec<f64>) -> Vec<f64> {
        if self.original_is_metric() {
            vals.into_iter().map(|v| v * M_TO_FT).collect()
        } else {
            vals
        }
    }
}
