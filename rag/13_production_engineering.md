# Production Engineering
Production engineering connects the reservoir to surface: designing completions, artificial lift, and flow systems so wells deliver their potential reliably. The unifying tool is nodal analysis — matching what the reservoir can supply (IPR) with what the tubing system can carry (VLP).
One-line answers: nodal analysis is the intersection of inflow performance and vertical-lift-performance curves; gas lift injects gas to lighten the fluid column; an ESP is a downhole multistage centrifugal pump for high-rate wells.

## Inflow Performance (IPR)
- **Productivity index PI = q/(P̄ − Pwf)** linear IPR valid above bubble point
- Below bubble point, use **Vogel's equation**: q/qmax = 1 − 0.2(pwf/p̄) − 0.8(pwf/p̄)² for solution-gas drive oil
- Composite IPR for partial two-phase; Jones-Blount-Glaze quadratic accounts for non-Darcy/turbulence
- Future IPR scales with (P̄future/P̄now) ratios applied to qmax
- Gas well deliverability (empirical): q = C(P̄r² − Pwf²)ⁿ with n between 0.5 (turbulent) and 1 (laminar)

## Vertical Lift Performance (VLP)
- Tubing pressure traverse: sum of hydrostatic head, friction, acceleration terms from sandface to surface
- Flow regimes in wells: bubbly → slug → churn → annular (gas fraction increasing)
- VLP curves computed by multiphase-flow correlations (Hagedorn-Brown, Beggs-Brill, Ansari, OLGA-style mechanistic models); correlation choice can shift answers materially — calibrate against well tests
- Minimum rate on the J-curve (unstable region below it) defines liquid-loading onset in gas wells

## Nodal Analysis Workflow
1. Build IPR at node depth (sandface or wellhead)
2. Build VLP for the completion/tubing string and choke/WHP constraint
3. Intersection = operating point (rate + pressure)
4. Sensitivities: change water cut, GOR, tubing size, lift method, skin → new operating points guide interventions
- Used to size tubing, choose lift method, evaluate stimulation benefit, find choke settings

## Artificial Lift Methods
- **Gas lift**: inject gas down annulus through valves to reduce gradient; ideal for high GOR/sandy/deviated wells; flexible rates; needs compression and gas supply
- **ESP (electric submersible pump)**: multistage centrifugal, high volume (up to 60k+ bfpd), good for low-GOR high-watercut; sensitive to free gas, sand, scale; VSD extends range
- **Rod pump (beam pump)**: positive displacement sucker-rod jack; the global workhorse for low-medium rates; watch rod fatigue, pumping-off, paraffin
- **Plunger lift**: free piston cycling liquid in gas wells — cheap deliquification
- **PCP (progressive cavity)**: viscous/heavy oil, sandy wells; elastomer stator limits temperature
- **Jet/hydraulic pumps**: no moving parts downhole; power-fluid based; useful remote/deep wells
- Selection matrix weighs rate, depth, GOR, solids, deviation, power availability, opex

## Well Surveillance & Optimization
- Well tests (monthly/quarterly), permanent gauges, SCADA trend monitoring
- WOR/GOR trending, water-cut jump diagnosis (coning vs channel vs completion leak)
- Production logging (PLT) for zonal allocation; temperature surveys spot injection profiles and leaks
- De-bottlenecking: choke management, backpressure optimization across gathering networks
- Digital twins & ML anomaly detection increasingly automate surveillance (2020s standard practice)

## Flow Assurance Basics
- **Hydrates**: ice-like gas-water solids forming at low T/high P — prevented by methanol/MEG injection, insulation, heating
- **Wax (paraffin)**: deposits as crude cools below WAT — managed by pigging, heat, chemical inhibitors
- Asphaltenes precipitate on pressure/composition changes — dispersants, blending control
- Scale (CaCO3, BaSO4) from brine mixing/incompatibility — inhibitor squeezes
- Corrosion: CO2 sweet, H2S sour cracking risks — material selection, inhibitors, coupons monitoring
