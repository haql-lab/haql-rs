# Material Balance & Drive Mechanisms
Material balance (MBAL) treats the reservoir as a tank: what was produced plus what remains equals what was originally in place, with aquifer and gas-cap influx accounted for. It estimates OOIP/OGIP and identifies the dominant drive mechanism from production-pressure history alone — no grid needed.
One-line answers: the Havlena-Odeh plot is a straight-line diagnostic of underground withdrawal versus expansion terms; gas reservoirs deplete linearly on a p/z versus cumulative-production plot; water drive maintains pressure at the cost of higher water cut late in life.

## Drive Mechanisms
- **Volumetric depletion (solution-gas drive)**: no external support; pressure falls fast; oil recovery typically 10–25%; GOR rises after bubble point
- **Gas-cap drive**: cap expansion pushes oil down; recovery 25–40% with good coning control
- **Water drive**: active aquifer replaces voidage; recovery 35–75% depending on sweep; pressure nearly maintained, WOR grows
- **Compaction drive**: pore collapse above normal stress (e.g., chalk, shallow unconsolidated); can add significantly (Ekofisk)
- **Gravity drainage**: thick steep dips, high-perm rocks; slow but high ultimate recovery (Fahud, East Texas)
- Recovery factor ranges: light oil solution drive ~15%, good waterdrive ~40–60%

## Oil Material Balance — Havlena-Odeh
- General equation: F = N[Eo + mEg + Ef,w] + We×(water influx term)
  - F = underground withdrawal = Np[Bo + (Rp − Rs)Bg] + Wp Bw
  - Eo = (Bo − Boi) + (Rsi − Rs)Bg oil+gas expansion; Eg = Boi(Bg/Bgi − 1) gas-cap; Ef,w = rock+water compaction
- Plot F vs E-terms: straight line through origin → slope = N (OOIP); curvature indicates aquifer influx or wrong m
- **Campbell plot**, **Cole plot** (F/Wp vs Np) alternatives to reveal water influx signature

## Aquifer Influx Models
- **Schilthuis steady state**: We = C×∫(Pi−P)dt for constant boundary pressure
- **van Everdingen-Hurst**: exact diffusivity solution with dimensionless influx constants; unsteady state
- **Fetkovich**: finite aquifer, pseudo-steady productivity index; We = PI×(initial boundary P − current)×Δt style superposition — practical favorite
- Carter-Tracy: approximate VEH without superposition tables
- Diagnosing strength: ratio of water influx to voidage replacement; weak edge drive vs strong bottom drive changes development plans materially

## Gas Reservoir Material Balance
- Volumetric dry-gas: **p/z = pi/zi × (1 − Gp/G)** — straight line; intercept gives OGIP G
- Plot p/z vs Gp; deviation downward = water influx; upward = compaction or condensate effects
- Abnormally pressured geopressured gas: early p/z curve bends; use Ramagost-Farshad or hammerlindl corrections (rock compressibility + water expansion)
- Condensate reservoirs track two-phase p/z (material balance on moles, not volumes)

## Recovery & Energy Diagnostics
- Drive indices sum to 1: IDD (depletion) + IDC (gas cap) + IDW (water) + IDE (expansion) fractions of total energy
- Voidage replacement ratio VRR = injected volume/produced volume (target ≈ 1 for pressure maintenance)
- Instantaneous GOR behavior distinguishes drive: rising GOR = solution gas; flat = water/gas-cap support
- MBAL assumptions: equilibrium (single average pressure), valid before strong compartmentalization; combine with simulation when gradients matter
