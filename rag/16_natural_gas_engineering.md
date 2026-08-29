# Natural Gas Engineering
Natural gas engineering covers the properties, flow behavior, and recovery methods of gas and gas-condensate reservoirs. Gas compressibility dominates everything: real-gas z-factors correct ideal-gas math, pseudo-pressure handles property variation in wells, and p/z analysis forecasts reserves.
One-line answers: the z-factor is the ratio of actual to ideal gas volume at given pressure and temperature; a gas reservoir forecast is linear on a plot of p/z versus cumulative gas produced; condensate banking is liquid dropout near the wellbore once pressure falls below the dew point.

## What Is Natural Gas?
- **Natural gas** is a naturally occurring hydrocarbon gas mixture, predominantly methane (typically 70–95%), with varying amounts of ethane, propane, butanes, and heavier components, plus small fractions of CO2, nitrogen, and sometimes H2S
- It forms from the same buried organic matter as oil — thermogenic gas from kerogen cracking at depth, or biogenic gas from shallow microbial action
- At reservoir conditions it is a single compressible phase; behavior is described by the real-gas law PV = znRT rather than incompressible-liquid assumptions
- **Dry gas**: almost pure methane after processing (little to no liquids); **wet/rich gas**: carries NGLs (ethane through pentanes+) recoverable as liquids at surface
- **Sour gas** contains H2S (needs treating); sweet gas does not
- In reservoir simulation black-oil models, free gas is one phase with formation volume factor Bg and solution gas Rs governs how much gas stays dissolved in oil as pressure changes

## Real Gas Behavior
- Ideal gas law corrected: PV = znRT; z ≈ 1 at low P, dips ~0.6–0.9 near 2500–4000 psia for typical gases, rises above 1 at high P
- Corresponding states: z(Ppr, Tpr) from Standing-Katz charts or correlations (Dranchuk-Abou-Kassem standard numerically)
- **Pseudo-critical properties**: Sutton (from gas gravity) or Piper/McCain when composition known; sour gases (H2S, CO2) corrected via Wichert-Aziz
- Gas viscosity via Lee-Gonzalez-Eakin correlation; density ρg = 28.96 γg P/(zRT)

## Pseudo-Pressure & Gas Well Flow
- **Real gas pseudo-pressure** m(p) = 2∫p/(μz) dp collapses the diffusivity equation to liquid-like form — use for drawdown/buildup analysis and rate forecasting
- Approximations: p² method valid below ~2000 psia, m(p) required at high pressure
- **Rawlins-Schellhardt deliverability**: q = C(P̄r² − Pwf²)ⁿ; multi-point tests (flow-after-flow, isochronal, modified isochronal) establish C and n
- Turbulence (n < 1) significant near gas wells; non-Darcy coefficient D enters skin as S + Dq

## Gas Reservoir Material Balance
- Volumetric dry gas: **p/z vs Gp straight line**; x-intercept = OGIP
- Water-drive gas: curve bends flat as aquifer supports pressure — p/z alone underestimates recovery risk (trapped gas behind water typically recovers only 60–80%)
- Abnormally pressured: early slope too steep (rock/water expansion contributes); Ramagost-Farshad correction restores linearity
- Recovery factors: volumetric dry gas 70–90%; water drive 50–70%; condensate depends on cycling decision

## Gas Condensates & Rich Gases
- Retrograde condensation: liquid drops out in-reservoir below dew point → condensate banking cuts gas PI near wells
- Mitigation: pressure maintenance above dew point, **gas cycling** (dry gas reinjection vaporizes condensate), lean-gas WAG variants
- Two-phase z / two-phase material balance for tracking both fluids; CVD lab test mimics depletion
- Sales specs: dew point control, heating value, H2S (< 4 ppm sales), CO2 limits — processing drives field economics

## Surface Handling & Operations
- Wellhead choke management balances deliverability against erosion limits (API RP 14E velocity criterion and its modern critiques)
- Compression staged along gathering system; compressor fuel/availability constrains plateau rates
- Dehydration (TEG contactors), NGL extraction (J-T or cryo), acid gas removal (amine units) before pipeline quality is met
- Hydrate prevention: MEG/methanol injection, insulation, burial depth below freezing lines
- LNG chain economics: liquefaction (~ -162°C), shipping, regas — connects remote gas to markets

## Storage & Unconventional Gas
- Underground gas storage: depleted fields (seasonal), salt caverns (high-deliverability cycling); inventory verified by pressure-volume audits
- Coalbed methane: adsorbed gas on coal surfaces; dewater first, then desorption per Langmuir isotherm
- Shale gas: free + adsorbed gas in nanopores; horizontal wells with multistage fracs; decline behavior covered in decline-curve doc
