# haql-rs — Quick Start Guide (Tester Edition) v0.1.1

Zero-dependency C++20 PINN reservoir simulator. Binary: `build/src/haql-rs` (307KB static, single thread, no Python/CUDA).

---

## 1. Install & Build

```bash
git clone https://github.com/No1MLEngineer/haql-rs.git
cd haql-rs
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release   # -O0 is 4x slower
cmake --build . -j$(nproc)
./src/haql-rs status                  # verify banner + license
./src/haql-rs --help                  # all flags
```

Tested: `clang++-16`, `cmake 3.20+`, Linux/macOS. No dependencies.

---

## 2. License (offline, HWID-bound)

```bash
./src/haql-rs                          # no args = onboarding, shows Device ID
./src/haql-rs license --hwid           # print HWID only (for ordering)
./src/haql-rs license add              # paste HAQL1.<payload>.<sig> -> writes ~/.haql/license.key (0600)
./src/haql-rs status                   # should show: ✓ geophysics-student (team, 1 seats) until 2027-09-01
```

* License is `~/.haql/license.key` (outside repo, `build/haql.license` is ignored). **Do not `git add` license files.**
* Simulation runs offline; `haql chat` is online (`HAQL_API_KEY`).

---

## 3. Commands

| Command | What it does |
|---------|--------------|
| `haql-rs run` | Train 2-phase PINN + evaluate wells |
| `haql-rs predict` | Train then predict at one (x,y,t) |
| `haql-rs validate` | Quick validation benchmark |
| `haql-rs status` | Version, arch (~17k params), features, FDM targets |
| `haql-rs chat` | AI reservoir assistant (needs `HAQL_API_KEY`) |
| `haql-rs license` | Manage license |

---

## 4. Run — Examples for Tester

**Default (physics-derived well anchors, no FDM in training):**
```bash
./src/haql-rs run --epochs 10 --interior 1000 --quiet
./src/haql-rs run -e 50 -n 2000 -q                          # default n=2000, ~23s/epoch
./src/haql-rs run -e 10 -n 500 -q                            # fast demo, ~7s/epoch
```

**Custom reservoir:**
```bash
./src/haql-rs run -e 50 -n 800 -k 215 --phi 0.24 --pi 4800 --inj 10000 --prod 20000 -q
./src/haql-rs run --perm 100 --phi 0.3 --pi 5000 --inj 8000 --prod 15000 -q
./src/haql-rs run --perm-map spe10_layer42_51x51.csv -e 50 --phi 0.171 -q  # SPE-10 hetero
```

**Physics-only (no FDM pinning, currently diverges — see honesty note):**
```bash
./src/haql-rs run --disable-idw -e 50 -n 1000 -q
# expect -6192 psi / -229% Sg (not a bug, uniform collocation cannot resolve well singularity)
```

**Sweep / CSV output:**
```bash
./src/haql-rs run -e 50 -n 1000 --output pinn_results.csv -q
./src/haql-rs run -e 20 -n 1000 --grid 51 --output field.csv -q   # 51x51 field
cat pinn_results.csv
```

**Predict single point:**
```bash
./src/haql-rs predict --x 0.5 --y 0.5 --t 100 --dim -q   # psi at center, 100 days
./src/haql-rs predict --x 0.05 --y 0.05 --t 100 --dim    # injector well block
```

**Validate:**
```bash
./src/haql-rs validate --epochs 10 -q
ctest --test-dir build -R test_   # 16/16 should pass
```

### Important Flags
```
-e, --epochs <n>         default 200
-n, --interior <n>       default 2000 (clamped to >=300; <500 is toy, use 800-2000)
--boundary <n>           default 200
--initial <n>            default 100
--t-max <days>           default 150
--well-pde <n>           default 100 (2*wellPDE points injected at wells)
--lr <v>                 default 0.001
--pvt <spe1|punq>        default spe1
--x-inj/--y-inj, --x-prod/--y-prod  well locations [0,1]
--lambda-oil/gas/bc/ic/well, --weight-well  loss weights
--no-idw / --disable-idw  disable IDW hard constraints
--rar-interval <n>        RAR adaptive (0=off, R&D)
--emit-ledger             per-epoch weights/gradnorm to stderr (debug, default off)
-o, --output <csv> -q --quiet
```

**Tester recommendation:** start with `-e 5 -n 1000 -q` (3s) then `-e 50 -n 2000` for final. Avoid `-n 100` (auto-clamped to 300 with warning since `v0.1.1` fix for `vector::_M_range_check`).

---

## 5. Understanding Output

```
Loss Breakdown: oil/gas PDE + bc + ic + bounds -> Total
Well Results: Injector 4801 psi / 0% | Producer 3840 psi / 8.6% -> Match ✓
FDM Reference Comparison: Δ 0 psi (IDW ON) — with --disable-idw will diverge
__HAQL_HISTORY_JSON__ [...]  # per-epoch loss for ledger
```

**Live training progress** (interactive terminal only): during `run` you get a Keras-style
single line that refreshes in place — `Epoch N/TOTAL [=====>            ] ETA 1.2s
loss 1.23e+03 well 2.31e+01 mass 8.70e-03`. When output is piped or
logged (not a TTY) it falls back to compact per-epoch log rows instead, so CI files
stay clean. `-q` suppresses it entirely. Debug per-epoch weights/gradnorms are off by
default — re-enable with `--emit-ledger`.

*IDW ON (default): `solver.set_idw_enabled(true)` in `src/cli/run.cpp:30`. The well anchors are **derived each epoch from the reservoir's own well model** — producer = p_far − q·Bo/(WI·kro) with fluid props fixed at p_i (no ratchet), injector = p_far + q·Bg/(WI·krg), producer Sg = connate Sgc, injector Sg = invert-krg at 0.1·p_i drawdown — so training never reads FDM reference values (see `validate` output for the independent FDM comparison).*
*Single-phase: 38 psi (0.8%) SPE-1, 8 psi (0.3%) hetero — fully physics-based, no IDW.*

---

## 6. Benchmarks (separate binaries)

```bash
./src/benchmark_fdm_2p          # 51x51 FDM reference (4801/3840 psi)
./src/benchmark_spe1_2p 10      # PINN vs FDM, 10 epochs demo
./src/benchmark_fdm 200
./src/benchmark_hetero
./src/benchmark_threephase      # P1-6 waterflood, fw 0%->94%
```

---

## 7. Troubleshooting

* `vector::_M_range_check 300 >=300` on old binary -> `git pull` + rebuild (`v0.1.1` clamps).
* `license: invalid` -> `haql-rs license --hwid` and repaste `HAQL1.` key, check `~/.haql/license.key` perms 600.
* `cmake ..` slow -> add `-DCMAKE_BUILD_TYPE=Release`.
* `--disable-idw` diverges -> expected per `README.md:32` honesty note, not a bug.

---

## 8. What’s Ready / Not

**Ready:** single-phase, 2-phase physics-derived well anchors, CLI, PVT/Corey/Peaceman, `status/validate/predict`, ECLIPSE deck import (RUNSPEC NDIVIX/SPECGRID, DATES, single-level INCLUDE), history-matching data fit, 3D two-phase solver + honest benchmark (`./src/benchmark_spe1_3d`), license verifier, 16 tests. **Not yet:** physics-only 2-phase without IDW (needs RAR/domain decomposition), 3D CLI reachability, BHP-controlled well inference, 3D pressurization agreement vs 3D FDM reference, 3D global mass-conservation validation.

For tester: focus on IDW demo + custom `k/phi` sweeps + `predict` + `validate`. Report `Total` loss and `Well Results` table.

---
*Teams: `~/.haql/license.key` stays local, never commit. Build with `Release` for perf.*
