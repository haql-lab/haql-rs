# Well Test Analysis
Well test analysis (pressure transient analysis, PTA) reads pressure behavior at a well over time to estimate permeability-thickness kh, skin S, average reservoir pressure, and boundary distances — properties logs cannot measure between wells. The fundamental tool is the diffusivity equation solved for radial flow.
One-line answers: a Horner plot extrapolates buildup pressure to initial reservoir pressure; radius of investigation grows with the square root of time times k/φμct; wellbore storage masks early data as a unit-slope log-log line.

## The Diffusivity Equation
- Governing equation: ∂²P/∂r² + (1/r)∂P/∂r = (φμct/k) ∂P/∂t
- Line-source solution (constant rate, infinite acting): ΔP = 141.2 qBμ/(kh) × [−½Ei(−r²/(4ηt))] field units; η = k/(φμct) hydraulic diffusivity
- At the sandface r = rw the exponential-integral solution simplifies to the familiar log form with skin added

## Flow Regimes & Diagnostics
- **Wellbore storage (afterflow)**: earliest regime; log-log derivative follows a unit slope; duration shortened by downhole shut-in
- **Wellbore unloading / transition**
- **Infinite-acting radial flow (IARF)**: derivative flattens to a constant — the flat line used to compute kh and skin
- **Boundary effects**: derivative rises to double slope for a single no-flow boundary; drops for constant-pressure support; half-slope = linear flow (fracture), quarter-slope = bilinear flow
- Log-log diagnostic plot (ΔP and t×ΔP' vs t) is the standard first look; derivative shapes identify the regime before any model match

## Drawdown & Buildup Tests
- **Drawdown**: produce at constant rate from rest; analyzes depletion onset, storage, IARF, boundaries
- **Pressure buildup (PBU)**: shut in after producing; superposition gives **Horner time** (tp+Δt)/Δt
- **Horner plot**: Pws vs log(Horner time); straight-line slope m = 162.6 qBμ/(kh) field units; intercept at infinite shut-in = P* ≈ Pi for undepleted reservoirs
- **MDH plot** (Pws vs log Δt) valid when production time tp >> shut-in time
- Skin from buildup: S = 1.151[(Pi - P1hr)/m − log(k/φμct rw²) + 3.23]
- Average reservoir pressure via MBH method or Dietz shape factor once boundaries are felt

## Key Quantities
- **Radius of investigation** rinv = 0.029√(k t/(φ μ ct)) ft with t in hours (field units)
- Slope m in psi/cycle; kh = 162.6 qBμ/m
- Wellbore storage coefficient C = Vwb cw for liquid-filled wellbore; apparent from unit-slope line: C = qBΔt/24ΔP
- **Type-curve matching** (Gringarten, Bourdet derivatives): fit early storage + IARF + heterogeneity models when straight lines are absent
- Deconvolution recovers constant-rate response from variable-rate data

## Special Tests
- **DST (drill-stem test)**: open-hole temporary completion; inflow + buildups while drilling; watch for supercharging effects
- **Interference test**: observation-well gauge response to producer pulsing → interwell kh and storativity (connectivity evidence)
- **Pulse test**: repeated rate pulses; time lag + amplitude give directional permeability trends
- **Falloff test**: injection wells, analogous to buildup; used for disposal compliance and fracture closure
- **PLT/RAT**: production logging splits zonal contribution along the completion
- Multi-rate tests separate non-Darcy D term from mechanical skin in gas wells (plot apparent skin vs rate)
