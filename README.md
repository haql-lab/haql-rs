# haql-rs (حقل) — AI Reservoir Simulation

**haql-rs** (Arabic *haql*, "field", as in oil field) is a fast, self-contained AI engine for oil & gas reservoir simulation. It models single-phase flow, two-phase black-oil, and three-phase waterflood scenarios in a single small binary — no ML frameworks, no Python, no GPU required.

> **Topics:** reservoir simulation · reservoir engineering · physics-informed neural networks · PINN · black-oil model · SPE-1 · waterflood surveillance · history matching · production optimization · petroleum engineering software · machine learning for subsurface · SciML

## Why haql-rs

- **Validated accuracy** — matches industry-standard finite-difference reference results on SPE benchmarks (single-phase RMSE 0.8%; two-phase well pressures and gas saturation on target at 100 days)
- **Zero-dependency install** — one static binary, one CPU thread, runs fully offline
- **Interactive + scriptable** — chat-driven TUI for exploration, plain CLI flags for batch runs and CSV output
- **Field-ready I/O** — ECLIPSE deck import, CSV export, configurable wells, rock, and fluid properties

## Install

**One-liner (Linux x86_64, macOS):**
```bash
curl -sSL https://raw.githubusercontent.com/No1MLEngineer/haql-releases/master/install.sh | sh
# installs to ~/.local/bin/haql-rs, verifies SHA256, checks PATH
```

**From source:**
```bash
git clone https://github.com/No1MLEngineer/haql-rs.git
cd haql-rs
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

## Quickstart

```bash
haql-rs                          # interactive assistant (start here)
haql-rs run -e 50 -n 800 -q      # train and evaluate, quiet mode
haql-rs predict --x 0.5 --y 0.5 --t 100 --dim   # pressure at a point, psi
haql-rs validate -q              # run validation benchmarks
haql-rs status                   # version and license status
```

## Commands

| Command | Description |
|---------|-------------|
| `haql-rs` (no args) | Interactive AI assistant |
| `haql-rs run` | Train and evaluate the reservoir model |
| `haql-rs predict` | Predict pressure/saturation at a single point |
| `haql-rs validate` | Run validation benchmarks |
| `haql-rs status` | Version, features, license |
| `haql-rs chat` | AI assistant session (needs `HAQL_API_KEY`) |
| `haql-rs license` | Manage your license key |

Run options include training length, grid density, rock/fluid properties, well rates and positions, PVT selection, ECLIPSE input, and CSV output — see `haql-rs run --help` for the full list.

## Performance

- Validated against 51×51 finite-difference reference grids
- Typical runs: seconds per epoch on a single CPU thread; no GPU needed
- Release builds required for performance (`-DCMAKE_BUILD_TYPE=Release`)

Release integrity: `SHASUMS256.txt` ships with every GitHub Release and is verified automatically by `install.sh`.

## Licensing

| Phase | License | Audience |
|-------|---------|----------|
| Research | GPL v3 | Academia, open-source |
| Commercial | Proprietary | Operators, consultants |

Simulation runs fully offline. Online features (`chat`) require an API key. Licensing is HWID-bound and verified offline.

## Keywords

reservoir simulation, reservoir engineering, physics-informed neural networks, PINN, black-oil model, SPE-1, waterflood surveillance, history matching, well test analysis, production optimization, porous media flow, PVT analysis, relative permeability, surrogate modeling, petroleum engineering software, oil and gas software, machine learning for subsurface, scientific machine learning, C++ simulation
