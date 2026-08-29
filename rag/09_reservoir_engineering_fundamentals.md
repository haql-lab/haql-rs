# Reservoir Engineering Fundamentals
Reservoir engineering is the discipline that applies fluid mechanics, thermodynamics, and geology to estimate hydrocarbons in place and to recover them economically. Its core toolkit is Darcy flow in porous media, material balance, well performance analysis, and reservoir simulation.
One-line answers: productivity index is barrels per day per psi of drawdown; skin is dimensionless extra pressure drop at the wellbore; mobility is permeability divided by viscosity; the productivity index of a damaged well falls because skin adds rate-independent pressure loss near the sandface.

## Darcy's Law & Flow Regimes
- **Darcy's law**: q = -kA/μ × dP/dx — flux proportional to pressure gradient (valid for laminar flow, Re < ~1-10 in porous media)
- Units: with q in bbl/day, k in mD, A in ft², ΔP in psi, μ in cp, L in ft: q = 0.001127 × kAΔP/(μL) field-units constant
- **Steady state**: ∂P/∂t = 0 everywhere; constant pressure boundary; pressure profile does not change with time
- **Transient flow**: early-time behavior after a rate change; pressure disturbance expands outward; used in well testing
- **Pseudosteady state (PSS)**: drainage boundary reached; entire reservoir depletes uniformly; dP/dt constant everywhere
- Flow regime recognition matters: steady state assumes recharge, transient assumes finite investigation, PSS assumes closed boundary

## Radial Flow & Productivity Index
- Radial inflow equation (steady state): q = 2πkh×(Pe - Pw)/(μB×ln(re/rw)) in SI; field units q = 7.08×10⁻³ kh(Pe-Pw)/(μB ln(re/rw))
- **Productivity index PI = q/(Pavg - Pwf)** in bbl/day/psi
- Higher kh, lower μ, smaller ln(re/rw) → higher PI
- Oilfield PI typically 0.1–10+ bbl/day/psi depending on kh and oil viscosity
- **Specific productivity index** J = PI/h per foot of completion
- ln(re/rw) is weakly sensitive: doubling rw raises ln term only slightly; kh and skin dominate
- For gas wells use pseudo-pressure m(P) instead of pressure because gas properties vary strongly with P

## Skin Factor
- **Skin S**: dimensionless additional (or reduced) pressure drop localized at the wellbore
- Positive skin = damage (drilling solids, mud filtrate invasion, perforation inefficiency); typical damaged range +1 to +20
- Negative skin = stimulation (acidizing, hydraulic fracture); frac'd wells can reach -3 to -6 effective radial skin
- Total apparent drawdown: ΔP_total includes ΔP_skin = 141.2×qBμS/(kh) field units
- **Effective wellbore radius**: rw' = rw×e^(-S) — equivalent open-hole radius delivering same PI
- Composite skin components: mechanical damage, partial penetration, perforation, turbulence (rate-dependent for gas)
- Hawkins formula: S = (k/ks - 1)×ln(rs/rw) for an altered zone of permeability ks out to radius rs

## Multiphase Flow Concepts
- Each phase flows in its own effective permeability: total velocity = sum of phase Darcy velocities
- **Fractional flow curve** fw(Sw): fraction of total liquid stream that is water; fw = 1/[1 + (ko/kw)(μw/μo)] for horizontal flow ignoring gravity/capillarity
- **Mobility λ = k_eff/μ**; **mobility ratio M = λ_displacing/λ_displaced**
- Favorable M ≤ 1 (displacing phase not more mobile) gives good sweep; unfavorable M >> 1 causes fingering and early breakthrough
- **Buckley-Leverett displacement**: frontal advance xf²(t) = (q t)/(A φ) × dfw/dSw at the shock front
- **Welge equation**: average Sw behind front relates to fractional-flow slope at the front
- Water breakthrough happens at shock-front saturation; post-breakthrough WOR rises as fw increases
- Gravity/capillary terms modify fw for tilted or thin reservoirs (viscous-gravity ratio)

## Non-Darcy & Special Effects
- **Klinkenberg effect**: gas measured permeability kg = k∞(1 + b/Pmean) — higher at low pressure; core gas perms corrected to equivalent liquid perm
- **Non-Darcy (inertial) flow**: near high-rate gas wells, Forchheimer term βρv² adds rate-dependent skin D·q; rate tests separate D from mechanical S
- Capillary end effect: wetting phase accumulates near the outlet face of cores/producers, distorting relperm endpoints
- Coning & cresting: vertical flow toward perforations driven by drawdown vs gravity balance; characterized by critical rate correlations

## Well & Reservoir Length Scales
- Drainage radius re often taken as half the well spacing (e.g., 40-acre spacing → re ≈ 745 ft)
- Pressure transient radius of investigation rinv ≈ 0.029√(kt/φμct) ft (field units)
- Near-wellbore region (< a few feet) carries most pressure drop in damaged wells — hence stimulation targets it
