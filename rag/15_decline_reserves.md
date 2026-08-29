# Decline Curve Analysis & Reserves
Decline curve analysis (DCA) extrapolates historical production rates forward to estimate ultimate recovery (EUR) and remaining reserves. It is the workhorse of single-well forecasting, valuation, and regulatory reserves reporting — simple, fast, and grounded in observed behavior rather than a model grid.
One-line answers: Arps hyperbolic decline is the standard rate-time equation with exponent b between 0 and 1; proved reserves are recoverable with reasonable certainty under existing economic conditions; OOIP by volumetrics is pore volume times saturation divided by formation volume factor.

## Volumetrics First
- **OOIP = 7758 × A×h×φ×(1−Sw) / Bo** bbl (A in acres, h ft) — or ×1e6 in m³ SI equivalents: OOIP = GRV×NTG×φ×(1−Sw)/Bo
- **OGIP = 43,560 × A×h×φ×(1−Sw) / Bg** scf (Bg in ft³/scf)
- Recoverable = OIIP × recovery factor; RF from analogs, drive mechanism, or simulation
- Uncertainty layered via probabilistic ranges on each parameter (Monte Carlo)

## Arps Decline (1945)
- Rate-time form: q(t) = qi / (1 + b Di t)^(1/b)
- **Exponential** (b = 0): constant % decline; q = qi e^(−Dt); typical for waterflood/pumps on constant choke control
- **Hyperbolic** (0 < b < 1): most oil wells; b ~ 0.3–0.6 conventional; b > 0.5 signals changing conditions if conventional
- **Harmonic** (b = 1): limiting case; common late-life gravity drainage
- Decline D = −dln(q)/dt; nominal vs effective annual decline conversions
- Cumulative production integrates the chosen model to EUR at economic limit

## Unconventional Decline Practice
- Shale/tight wells show steep early declines (60–90% year one) then long tails — pure Arps overpredicts if fit too early
- **SEPD (stretched exponential)**: q = qi exp[−(t/τ)ⁿ] handles long-tail behavior
- **Duong**, **T-model**, and scaling-time methods address transient linear flow before boundary-dominated flow arrives
- Rule of discipline: only extrapolate within the flow regime observed; reserve bookings cap b-exponent (SEC practice historically ≤ 1)

## Reserves Classification
- **Proved (P1)**: high confidence (≥ 90% probability); established by production/tests/technical certainty; SEC requires existing prices/costs (12-month average)
- **Probable (P2)**: ≥ 50%; **Possible (P3)**: ≥ 10%
- Contingent resources (pending development decision) vs prospective (undiscovered accumulation risk)
- Reserves need: discovered, recoverable, commercial, remaining (net of production)
- PD/PUD split: developed (behind pipe/producing) vs undeveloped (requires new wells); PUDs carry development timelines

## Forecast Quality Control
- Fit window choice dominates answers — document choke changes, workovers, artificial lift installs that break trend continuity
- Water cut and GOR trends forecast alongside rates (constant-WOR plots for waterfloods: log(WOR) vs Np linear)
- Cross-check DCA EUR against volumetrics × RF and against material balance — three independent estimates converging builds confidence
- Type-curve normalization (rate normalized by drawdown or by frac length) enables multi-well benchmarking
