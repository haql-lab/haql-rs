# haql (حقل) Ecosystem

حقل = *field* (as in oil field)

The haql ecosystem is a suite of **oil & gas reservoir engineering and data intelligence tools** centered around a zero-dependency C++20 physics-informed neural network (PINN) reservoir simulator. It spans C++ simulation engines, Python petrotechnical libraries, web dashboards, CLI tools, and data intelligence platforms — ~20 projects across 3 languages.

---

## Tier 1: Core Reservoir Simulation (C++20)

### haql (core)
`~/Desktop/haql/` — C++20

Zero-dependency physics-informed neural network engine for single-phase and two-phase (black-oil) reservoir flow simulation. Tape-based reverse-mode autograd (no ML framework). Branched MLP (shared trunk + pressure/saturation heads, tanh). Adam optimizer. ~17K parameters, 6.4 MB static binary.

**CLI** (`haql-rs`): `run`, `predict`, `status`, `validate`

**Verified against**: FDM 51×51 IMPES reference at t=100 days (injector 4801 psi, producer 3840 psi, Sg=8.6%).

**Source layout**:
- `src/pinn/` — PINN solver (1D, 2D, 3D, adaptive collocation)
- `src/eos/` — Peng-Robinson 78 EOS (flash, stability, fugacity, phase envelope)
- `src/reservoir/` — Physics (single-phase, two-phase black-oil, Peaceman wells)
- `src/engine/` — Autograd (tape, ops, MLP), Adam optimizer
- `tools/` — Benchmarks (SPE-1, FDM, EOS, adaptive, 3D, heterogeneous, multiwell)
- `demo/` — Streamlit dashboard for interactive results

---

### haql-memory
`~/Desktop/haql-memory/` — C++20 (header-only)

Persistent JSON graph store used as memory/knowledge backend by `haql-assistant` and `haql-copilot`. Provides `JsonWriter`, entity/project management API. CLI: `haql-memory`; benchmark: `benchmark_memory`.

---

### haql-assistant
`~/Desktop/haql-assistant/` — C++20

Reservoir engineering assistant library + CLI (`haql`). Unit conversion (`convert.cpp`), PVT calculations (`pvt.cpp`), well survey computation (`survey.cpp`). Links against `haql-memory`.

---

### haql-insight-cpp
`~/Desktop/haql-insight-cpp/` — C++17

Pipeline data intelligence CLI: data classification (PII/secrets), encrypted AES vault, audit logging, input sanitization, file sandbox, egress monitoring, data redaction, DataFrame engine. Vendors CLI11, nlohmann/json, fmt.

---

## Tier 2: Python Petrotechnical Libraries

All zero-dependency Python libraries.

| Project | Path | Purpose |
|---------|------|---------|
| **haql-pyres** | `~/pyres/` | Single-cell (tank) material balance, aquifer models (Pot, Fetkovich, VEH), CO₂/H₂ storage capacity, fluid properties (black oil, dry gas, brine). Plotly viz. Git repo. |
| **haql-pvt** | `~/Desktop/haql-pvt/` | Black-oil PVT correlations: Standing (1947), Vasquez-Beggs (1980), Beggs-Robinson (1975), Papay (1968), Lee-Gonzalez-Eakin (1966). |
| **haql-units** | `~/Desktop/haql-units/` | O&G unit conversions: bbl, m³, ft, psi, kPa, md, cp, scf, acre, °F/°C. Generic `convert(value, from, to)` API + module-level functions. |
| **haql-coords** | `~/Desktop/haql-coords/` | Well survey calculations: minimum curvature (SPE 8423), dog-leg severity, UTM/LatLon. |
| **haql-forecast** | `~/Desktop/haql-forecast/` | Decline curve analysis: Arps (exp/hyperbolic/harmonic) + Duong, EUR, CLI. |
| **haql-wireline** | `~/Desktop/haql-wireline/` | Petrophysical evaluation: Vsh (Larionov/Clavier/Steiber), porosity (density/sonic/neutron), Sw (Archie/Simandoux/Indonesia/Waxman-Smits), permeability (Timur/Morris-Biggs/Coates), cutoffs. |
| **haql-material-balance** | `~/Desktop/haql-material-balance/` | MBE engine: Havlena-Odeh, Campbell, Roach plots, drive indices, aquifer models, prediction mode. |
| **haql-pipesim** | `~/Desktop/haql-pipesim/` | Multiphase flow: Beggs-Brill (1973), Vogel/straight-line/Forchheimer IPR, VLP curves. |
| **haql-lasio** | `~/Desktop/haql-lasio/` | LAS 2.0 well log parser. |
| **haql-segy** | `~/Desktop/haql-segy/` | SEG-Y seismic reader (IBM float, IEEE float, int). |

---

## Tier 3: Web Dashboards & TUI

### haql-copilot
`~/Desktop/haql-copilot/` — Python (FastAPI + Jinja2)

Well surveillance & what-if simulation dashboard. Calls `haql-rs` binary via subprocess. Endpoints: `POST /train`, `POST /whatif`. Memory client backed by `haql-memory`.

### haql-web
`~/Desktop/haql-web/` — Python (Streamlit)

No-code reservoir simulation UI. Sidebar controls for porosity, permeability, well targets, grid resolution. Pressure/saturation heatmaps via Plotly.

### Haql-insight
`~/Desktop/Haql-insight/` — Python (Textual)

Terminal UI for pipeline data intelligence. DuckDB-backed data analysis, anomaly detection, pattern recognition, forecasting (scikit-learn), secure vault, AI chat routing (Anthropic, OpenAI, Groq, OpenRouter), security modules (sanitizer, classifier, egress, audit, sandbox, redactor). Entry points: `haql` and `haql-insight`.

---

## Tier 4: Optimization

### haql-history-match
`~/Desktop/haql-history-match/` — Python

History matching via PSO (particle swarm) or grid search. Fits porosity, permeability, initial pressure by minimizing PINN loss against observed targets. YAML config driven. Calls `haql-rs` binary.

---

## Tier 5: Knowledge Base

### haql-rag
`~/Desktop/haql/rag/`

8 markdown knowledge base documents for RAG-enhanced AI assistant:
1. Petrophysics
2. Reservoir Geology
3. Seismic Interpretation
4. Well Logging
5. Geomechanics
6. PVT & Fluid Properties
7. Enhanced Oil Recovery (EOR)
8. Basin & Petroleum Systems

---

## Architecture Overview

```
haql (core C++ PINN engine)
  ├── haql-rs          CLI binary (run/predict/status/validate)
  ├── haql-memory      Header-only C++ graph store
  ├── haql-assistant   C++ reservoir engineering lib + CLI
  ├── haql-insight-cpp C++ data intelligence CLI
  ├── haql-demo        Streamlit dashboard (in core repo)
  ├── haql-rag         Knowledge base (8 markdown docs)
  └── haql-examples    SPE-1 config

Python petrotechnical libraries (zero/low dependency):
  ├── haql-pyres        Tank models, CO2/H2 storage
  ├── haql-pvt          PVT correlations
  ├── haql-units        Unit conversion
  ├── haql-coords       Well surveys / coordinates
  ├── haql-forecast     Decline curve analysis
  ├── haql-wireline     Petrophysical evaluation
  ├── haql-material-balance  MBE solver
  ├── haql-pipesim      Multiphase flow
  ├── haql-lasio        LAS file reader
  └── haql-segy         SEG-Y seismic reader

Web/TUI applications:
  ├── haql-copilot      FastAPI well surveillance dashboard
  ├── haql-web          Streamlit no-code simulator
  └── Haql-insight      Textual TUI data intelligence

Optimization:
  └── haql-history-match  PSO/grid search history matching
```

~20 projects, 3 languages (C++20/17, Python), 2 web frameworks (FastAPI, Streamlit), 1 TUI framework (Textual), all built for the oil & gas reservoir engineering domain.