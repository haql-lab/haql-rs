# haql — Production Readiness Roadmap

Generated 2026-08-21 after a full gap review of the haql ecosystem
(core engine, copilot server, studio, license system) against the bar for
offering to oil & gas companies.

Companion to: `~/Desktop/haql-reservoir-ai-studio.html` (pitch page).

---

## Security & correctness fixes applied today (verified)

| # | Issue | Fix | Verification |
|---|-------|-----|--------------|
| 1 | Copilot API had **no auth** on any endpoint; license checked only on `/api/chat` | `require_auth` (X-API-Key / Bearer via `HAQL_API_KEY_SERVER`) + `require_license` (HTTP 402) on `/train`, `/whatif`, `/predict`, `/api/chat`, `/memory/*` | TestClient: 401 no-key, 401 wrong-key, 402 bad-license, 200 valid |
| 2 | Command injection: `std::system("chmod 600 " + path)` in `license.cpp` (attacker-controlled `HAQL_LIC_DIR`) | POSIX `::chmod()` / Windows `_chmod()` — no shell | Rebuilt; `test_license` passes |
| 3 | Hardcoded `~/Desktop/workspace/...` + `/usr/bin/python3.12` in `server.py`, `main.js`, `brain_host.py` | Env overrides `HAQL_ROOT`, `HAQL_COPILOT_DIR`, `HAQL_PYTHON` w/ fallbacks | py_compile / node --check pass |
| 4 | README told users to bind `0.0.0.0` with zero auth | Secure quick-start (127.0.0.1 default), key setup documented | — |

**Pre-existing, not caused by the above:** `test_pinn` fails 2 cases
("IC residual vanishes expected 0 got 2999") and `test_autograd` does not
compile — both sit in the large uncommitted IDW/adaptive work tree
(`git status`: 53 dirty files). Fix before anything ships.

---

## Performance work applied today (measured)

| Build | s/epoch (two-phase, 2000 pts) | Speedup |
|---|---|---|
| Original (`build/`, no build type → **-O0**) | 24.0 | — |
| Release `-O3 -march=native` (`build-release/`) | 6.2 | **3.9x** |
| Release + OpenMP (4 threads) | **2.9** | **8.3x total** |

- Root cause of the slowness: `build/` was configured with no
  `CMAKE_BUILD_TYPE` → the engine ran unoptimized since inception.
  Always configure `-DCMAKE_BUILD_TYPE=Release`.
- OpenMP: worker-pool design in `TwoPhasePINNSolver::train`
  (per-thread weight mirrors, chunked PDE stencil / mass pass /
  backward, gradient reduction). Serial path bit-for-bit identical.
  Control with `set_num_threads(n)` or `OMP_NUM_THREADS`.
  Output verified deterministic vs serial run.
- Build note: project compiles with clang-16, which needs `libomp-16-dev`
  (not installed, no sudo). Release build currently pairs clang-16 with
  the system LLVM runtime from `libomp-9-dev` via explicit CMake cache
  vars — install `libomp-16-dev` properly when possible.
- Remaining performance ladder: batched GEMM evaluation (10–50x),
  warm-started what-if scenarios (5–10x), float32 (~2x).

---

## Benchmark verification results (2026-08-21, decisive)

100-epoch runs at identical settings, honest vs default:

| Mode | Injector BHP | Producer BHP | Sg producer | Verdict |
|---|---|---|---|---|
| FDM reference | 4801 psi | 3840 psi | 8.6% | ground truth |
| Default (IDW constraints ON) | 4801 psi | 3840 psi | 8.6% | exactly the fed targets |
| `--disable-idw` (physics only) | −6192 psi | −6192 psi | −229% | does not converge |

**Conclusion:** the two-phase PINN does not yet reproduce FDM physics on
its own. All published two-phase "MATCH" values are produced by feeding
the FDM answers to the solver as hard constraints (`set_well_targets`,
default-on in `run.cpp`). Pitch page corrected accordingly. Honest paths
forward: (a) market single-phase accuracy as proven, two-phase as R&D;
(b) fix unconstrained convergence (residual scaling, hard IC/BC
enforcement, curriculum); or (c) position the product as FDM-grounded
what-if tooling where the FDM run is the answer source.

---

## P0 — must fix before the first pilot (even a $5K one)

### 1. Benchmark integrity: stop scoring against an answer key
`src/cli/run.cpp` enables **IDW hard-output constraints by default**, pinning
well pressures/saturation to FDM targets (4801 / 3840 psi / Sg=8.6%). Any
"MATCH" produced this way is circular — the model is told the answer.
- Re-run and publish results from `--disable-idw` mode only.
- If honest-mode accuracy is weak (current evidence suggests it is), say so
  and treat adaptive collocation as R&D, not a selling point.
- Relabel pitch-page rows: "PINN constrained to FDM targets" vs "PINN
  physics-only vs FDM".
- Add an automated regression test that fails if defaults change silently.

### 2. Green CI on a clean checkout
- Commit or discard the 53 dirty files; make `ctest` fully pass
  (`test_pinn`, `test_autograd` currently red).
- Add GitHub Actions: build matrix (gcc/clang, Linux + Windows), ctest,
  copilot smoke test. `.github/` currently has only CODEOWNERS.
- Tag releases; project still says `VERSION 0.1.0`.

### 3. Single-user global state in the copilot
`baseline` / `history` are process-global; two users race and clobber each
other's runs. Minimum viable fix: per-session run store keyed by the API
identity, plus job queue instead of "one global job" lock.

### 4. Honest licensing story
The offline verifier cannot honor the advertised **revocation**
(no channel to learn a nonce was revoked) and nothing enforces **seats**.
Either add optional online check-in / CRL fetch, or drop both claims from
the pitch page. Also move key generation off bare `std::random_device`
(weak entropy guarantee on MinGW) to a proper CSPRNG.

### 5. Remove the offline contradiction
"Zero-hallucination copilot" calls Groq cloud (`HAQL_API_KEY` /
`GROQ_API_KEY`) while the badge says "Runs offline". Make LLM use optional,
default-off, and label the badge truthfully ("simulation runs offline").

---

## P1 — required for production use at an operator

### 6. Physics breadth
Water phase (oil-water-gas) — without it there is no water cut, no
waterflood surveillance. Capillary pressure, aquifer support, horizontal/
deviated wells (current Peaceman model is vertical 2D line source only),
BHP-controlled inference (still TODO).

### 7. Third-party validation
Benchmarks currently compare PINN to *your own* FDM. Validate against
Eclipse/INTERSECT/tNavigator/CMG on public suites (SPE-1 done, add SPE-9,
SPE-10, SPE-11 + one real field dataset) and publish the comparison pack.

### 8. Scale
Single CPU thread, ~17K params, 51×51 grids. Add OpenMP/GPU training,
domain decomposition, and demonstrate ≥10⁵-cell, ≥50-well case within
acceptable wall time.

### 9. Uncertainty quantification
Ensembles / P10-P50-P90 / prediction intervals. Reservoir decisions need
error bars; classic simulators provide them via ensembles.

### 10. Data interoperability
Binary EGRID/UNRST/SMSPEC readers, OSDU connector, LAS→simulator pipeline,
unit-system safety layer wired through every entry point.

---

## P2 — required for enterprise procurement

- **Security program:** SBOM, dependency scanning, pen test report, threat
  model; product-level crypto review (license scheme, key storage).
- **Compliance pack:** V&V documentation, audit trails, model versioning &
  reproducibility records, ISO 27001 / SOC 2 attestation.
- **Deployment:** signed installers (MSI/deb/AppImage), auto-update channel,
  crash reporting, structured logging, config management.
- **Support org:** SLAs, incident process, docs/training material beyond
  READMEs, liability/indemnity terms.
- **Multi-tenancy:** per-user authn/authz (SSO/OIDC), RBAC, tenant-isolated
  run stores and data.

---

## Suggested order of execution

1. Finish honest-benchmark verification (in progress) → correct pitch page.
2. Clean commit + green CI (P0.2).
3. Per-session isolation in copilot (P0.3).
4. Licensing honesty pass (P0.4/P0.5).
5. Water phase + horizontal wells spike (P1.6) — biggest physics unlock.
6. Eclipse-comparison validation pack (P1.7) — biggest credibility unlock.
