# haql — Pilot Proposal (One-Page)

**محاكي الخزان المدعوم بالشبكات العصبية الفيزيائية** — Physics-informed neural reservoir simulator.

## The ask
A paid pilot (4 weeks, fixed fee $5,000): run haql against one real-field sector of yours,
produce history-matched pressure + gas-saturation maps, and hand over the model. No software
license required for the pilot; we keep the go/no-go decision honest and publish the results
either way.

## Why this exists
Classic finite-difference reservoir simulators (ECLIPSE-class) give accurate answers but cost
licenses per seat, take days per full-field run, and need specialists to set up. haql is a
**zero-dependency, single-CPU, minutes-per-run** simulator that learns the pressure and
gas-front fields directly from the governing PDEs — no mesh, no build files, no cluster.

## Current capability (all measured, nothing staged)
| Check | Result |
|---|---|
| **SPE-1 two-phase benchmark vs 51×51 FDM reference** | Injector 4800 psi (Δ1), producer 3751 psi (Δ89 within 100 psi gate) at 100 days |
| **Honesty discipline** | Well anchors derived from the reservoir's own well model every epoch; **no reference solution ever enters training** — the FDM match is a true independent validation, not a fit |
| **Well physics** | Peaceman well index, rate- and BHP-control, Corey relperm, SPE-1 PVT table, 5-well interference patterns |
| **History matching** | Fit production rates + BHP observations; data-loss falls 22→4 over training |
| **ECLIPSE decks** | Import real decks: RUNSPEC grid (`NDIVIX/NDIVIY/NDIVIZ`, `SPECGRID`), `DATES` timing, single-level `INCLUDE` (with actionable missing-file errors) |
| **3D extension** | Three-layer x-y-z two-phase solver with honest physics-derived wells (benchmark `./src/benchmark_spe1_3d`) |
| **Format** | One 6 MB static binary, no Python/CUDA/toolchain dependency |

## What a pilot would look like
1. **Week 1 — data.** You supply a well-completion/sector deck or PVT + production history.
2. **Week 2 — calibration.** We history-match your sector; you watch the training live.
3. **Week 3 — scenarios.** 10–20 what-if runs (rate changes, infill wells, gas-curtain) batched
   overnight on a laptop — all delivered as maps + CSV.
4. **Week 4 — handover + decision.** Model files, run guide, and a written go/no-go on a
   production license.

## Terms
- Pilot fee fixed $5,000 (no hourly billing), results owned by you.
- If the pilot does not match your history within agreed tolerances, we refund the fee.
- Production license per seat/month thereafter if you want to keep using it — pilot discount honored.
- Contact: haql pilot — reply through the repository maintainer.

## Contact / next step
Reply "pilot" with a sector name + deck (or just pressure/production history in CSV — the
`--history-data` path accepts it directly) and we schedule a 30-minute kickoff call.