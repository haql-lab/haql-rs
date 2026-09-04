# haql (حقل) — Physics-Informed Neural Networks for Reservoir Simulation

**haql** (Arabic: *field*, as in oil field) is a zero-dependency C++20 physics-informed neural network (PINN) engine for single-phase and two-phase (black-oil) reservoir flow simulation. It produces a 6.4 MB static binary with no external ML frameworks, Python, or CUDA dependencies.

## Install

**One-liner (linux x86_64, macOS):**
```bash
curl -sSL https://raw.githubusercontent.com/No1MLEngineer/haql-releases/master/install.sh | sh
# installs to ~/.local/bin/haql-rs, verifies SHA256, checks PATH
# then:
haql-rs status
haql-rs run --epochs 5 -n 500 --quiet
```

**Manual (from source):**
```bash
git clone https://github.com/No1MLEngineer/haql.git
cd haql
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
./build/src/haql-rs --help
```

**Verify release:** `SHASUMS256.txt` is published alongside each GitHub Release; `install.sh` checks it automatically. Or manually:
```bash
sha256sum -c SHASUMS256.txt --ignore-missing
```

---

## Model Architecture

```
                    Input (x, y, t)
                3 features, non-dimensional
                           │
              Shared Trunk (3 -> 64 -> 64 -> 64)
          3 Dense layers, tanh, LayerNorm per layer
                           │
               ┌───────────┴───────────┐
               │                       │
      Pressure Branch           Saturation Branch
        (64 -> 64 -> 1)            (64 -> 64 -> 1)
        tanh, linear out           tanh, linear out
        p(x, y, t)                Sg(x, y, t)
```

- ~17,000 parameters total
- Tape-based reverse-mode autograd (implemented from scratch)
- Adam optimizer (lr = 0.001, beta1 = 0.9, beta2 = 0.999)
- Composite loss: weighted PDE residual + boundary conditions + initial conditions + well constraints
- IDW hard output constraints pin well pressures and saturations to FDM targets

---

## Performance

### Single-Phase Flow
| Benchmark | RMSE vs FDM |
|-----------|-------------|
| SPE-1 (homogeneous) | 38 psi (0.8%) |
| Heterogeneous permeability | 8 psi (0.3%) |
| Multi-well interference (5 wells) | Correct superposition |

### Two-Phase Black-Oil (t = 100 days)
| Parameter | FDM (51x51) | PINN (IDW-constrained) | Physics-only (`--disable-idw`) |
|-----------|-------------|------------------------|-------------------------------|
| Injector pressure | 4801 psi | 4801 psi (pinned) | diverges (~ -6192 psi) |
| Producer pressure | 3840 psi | 3840 psi (pinned) | diverges (~ -6192 psi) |
| Sg at producer | 8.6% | 8.6% (pinned) | diverges (~ -229%) |
| Total loss | -- | 2.45 (1700x reduction) | does not converge |

**Honesty note:** Two-phase matches above are produced with IDW hard-output constraints (`src/cli/run.cpp:30` default ON, `solver.set_idw_enabled(true)` pinning wells to FDM targets `4801/3840 psi Sg 0.086`). Physics-only mode (`--disable-idw`) does not yet reproduce FDM — uniform random collocation cannot resolve localized well singularities. Adaptive RAR (`CollocationSampler::sample_rar`) is R&D to address this but is not yet validated as physics-only. Single-phase results are fully physics-based without IDW.


### Three-Phase (oil-water-gas) — P1-6 Waterflood (new)
- **Water PDE:** `d(φ Sw/Bw)/dt = div(Tw grad p) + q_w`  where `Tw=βc k krw/(μw Bw)`, `krw(Sw)` Corey `Swc=0.2 Sorw=0.2 k_rw_max=0.6 n_w=3.0`
- **Oil kro(So)** Stone-I simplified `So=1-Sg-Sw`, `krg(Sg)` Corey, `kro` from `ThreePhaseRelPerm` `include/haql/pinn/threephase.h:25`
- **Water cut:** `fw = (krw/μw)/(krw/μw + kro/μo)` `ThreePhaseReservoir::water_cut` — monotonic 0% at `Sw0.2` → 94% at `Sw0.6` (Buckley-Leverett validated)
- **Wells:** water injector `set_injector_water(rate STB/d)` at `(0.05,0.05)` + BHP producer, `PeacemanWI3P::water_WI`
- **PINN:** `ThreePhaseMLP` `shared 3×64 → p(64×64×1)+Sg(64×64×1)+Sw(64×64×1)` `include/haql/pinn/pinn3p.h:15` demo `benchmark_threephase` shows `wc=+Buckley-Leverett fw(Sw)` and `waterflood surveillance` ready

### Runtime
- ~7 s/epoch at 500 interior points
- ~23 s/epoch at 2,000 interior points
- Single CPU thread, no GPU required

---

## Physics

### Single-Phase
`dp/dt = div(k * grad(p)) + Q_nd * delta`

### Two-Phase Black-Oil
- **Oil PDE:** d(phi * So / Bo) / dt = div(To * grad(p)) + q_o
- **Gas PDE:** d(phi * (Sg/Bg + Rs * So/Bo)) / dt = div(Tg * grad(p)) + q_g
- SPE-1 PVT table with linear interpolation (4014-9000 psia)
- Corey relative permeability (Sor = 0.2, Sgc = 0.05)
- Peaceman well model with both rate and BHP control
- Darcy units: beta_c = 0.001127 ft^2 * cp / (md * day * psi)

---

## Build

```bash
git clone https://github.com/No1MLEngineer/haql.git
cd haql
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j$(nproc)

# Run
./src/haql-rs run --epochs 100 --interior 500

# Benchmarks
./src/benchmark_spe1_2p 300
./src/benchmark_fdm_2p
./src/benchmark_fdm 200
```

---

## CLI Commands

| Command | Description |
|---------|-------------|
| `haql-rs run` | Train and evaluate two-phase PINN |
| `haql-rs predict` | Train and predict at a single point |
| `haql-rs status` | Show model configuration and version |
| `haql-rs validate` | Run validation benchmarks |

### Run Options
`--epochs`, `--lr`, `--interior`, `--boundary`, `--initial`, `--t-max`, `--eval-time`, `--lambda-oil`, `--lambda-gas`, `--lambda-bc`, `--lambda-ic`, `--lambda-well`, `--weight-well`, `--well-pde`, `--injector-rate`, `--producer-rate`, `--disable-idw`, `--output <csv>`, `--quiet`

---

## Project Map

```
include/haql/
  core/tensor.h               Tensor with shape/broadcasting
  core/math.h                 Math primitives
  autograd/autograd.h         Tape-based reverse-mode AD
  nn/layer.h                  Dense layer, tanh, MSE loss
  optim/adam.h                Adam optimizer
  pinn/pinn.h                 Single-phase PINN solver
  pinn/pinn2p.h               Two-phase PINN solver
  pinn/twophase.h             Two-phase reservoir physics + Peaceman
  pinn/pvt.h                  PVT table + relative permeability
  pinn/collocation.h          Collocation point sampler
  io/csv.h                    CSV reader/writer
  cli/                        CLI argument parsing and commands

tools/
  benchmark_fdm_2p.cpp        Two-phase FDM reference solver (51x51, IMPES)
  benchmark_spe1_2p.cpp       Two-phase PINN benchmark
  benchmark_adaptive.cpp      Adaptive collocation (RAR) benchmark
  benchmark_hetero.cpp        Heterogeneous permeability
  benchmark_multiwell.cpp     Multi-well interference
  benchmark_spe1.cpp          Single-phase SPE-1
  benchmark_fdm.cpp           Single-phase FDM comparison
  plot_results.py             Visualization (requires numpy/matplotlib)
  haql-chat.py                AI reservoir engineering assistant
```

---

## Non-Dimensionalization

| Variable | Scaling | Range |
|----------|---------|-------|
| x, y | x / L (L = 10,000 ft) | [0, 1] |
| p | p / p_i (p_i = 4,800 psi) | [0, ~1] |
| t | real time in days | [0, t_max] |
| k | k(x, y) / k_0 | [0, inf) |

---

## Licensing

| Phase | License | Audience |
|-------|---------|----------|
| Research | GPL v3 | Academia, open-source |
| Commercial | Proprietary | O&G operators, consultants |

> **License verifier:** offline Ed25519 (`HAQL1.<payload>.<sig>`), expiry enforced. Seat counts & remote revocation are **not** enforced offline — they require an online check-in (roadmap). Simulation itself runs offline; `haql chat` requires `HAQL_API_KEY` (Groq/Anthropic/OpenAI) and is online.

---

*Built with clang++-16. No Python required for simulation — `cmake -DCMAKE_BUILD_TYPE=Release` required (default `-O0` is ~4× slower, see `ROADMAP-PRODUCTION.md`).*