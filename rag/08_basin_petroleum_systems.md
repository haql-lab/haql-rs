# Basin Analysis & Petroleum Systems
Basin analysis and petroleum systems studies study how hydrocarbons form and accumulate: source rocks, thermal maturity, migration pathways, seals, and traps, integrated to assess exploration risk and plays.


## Basin Classification

### Tectonic Settings
- **Extensional basins (passive margins)**: rifting → subsidence
  - Examples: North Sea, Gulf of Mexico, Campos Basin
  - Thermal subsidence after rifting (McKenzie model)
  - Syn-rift: fault blocks, rotated horsts, wedges
  - Post-rift: sag-phase, regional seal development
- **Compressional basins (foreland)**: flexural subsidence from orogen loading
  - Examples: Alberta Basin, Middle East (Zagros), Appalachian Basin
  - Foredeep: deep, proximal to thrust belt
  - Forebulge: gentle uplift, unconformities
- **Strike-slip basins**: pull-apart, transtensional
  - Examples: Los Angeles Basin, Dead Sea
  - High subsidence rates, thick sediment fill
- **Interior (cratonic) basins**: broad, gentle subsidence
  - Examples: Williston, Michigan, Illinois, Paris Basin
  - Long-lived thermal subsidence, low relief
- **Salt basins**: diapirism-driven (North Sea diapirs, Gulf of Mexico minibasins)

### Subsidence Analysis
- **Backstripping**: remove sediment load, decompact, correct for paleobathymetry
  - Tectonic subsidence: S = H·(ρm - ρs)/(ρm - ρw) + ΔSL·ρm/(ρm - ρw) (Airy isostasy)
- **Decompaction**: φ = φ₀·exp(-C·z) (Athy's law)
- **Maturity modeling**: subsidence curve + heat flow → Ro, TTI
- **Thermal history**: rift-stage high heat flow (60-80 mW/m²), post-rift decay to 40-60 mW/m²

## Source Rocks

### Kerogen Types
| Type | Organic Matter | H/C | O/C | Product | Environment |
|------|---------------|-----|-----|---------|-------------|
| I | Algal/lacustrine | >1.5 | <0.1 | Oil-prone | Lake |
| II | Marine planktonic | 1.2-1.5 | 0.1-0.2 | Oil + gas | Marine shelf |
| II-S | High-sulfur (>1% S) | 1.2-1.5 | 0.1 | Oil (low T) | Carbonate-evaporite |
| III | Terrestrial (woody) | 0.7-1.0 | 0.2-0.3 | Gas-prone | Deltaic/coastal |
| IV | Inert (reworked) | <0.5 | >0.3 | None | Oxic environment |

### Source Rock Evaluation
- **TOC (Total Organic Carbon)**: >0.5% minimum, >2% good, >8% excellent
- **Rock-Eval pyrolysis**:
  - S₁: free HC (mg HC/g rock)
  - S₂: remaining generative potential (pyrolysis yield)
  - S₃: CO₂ from kerogen cracking
  - HI = S₂/TOC × 100 (hydrogen index)
  - OI = S₃/TOC × 100 (oxygen index)
  - Tmax: temperature of peak S₂ (maturity indicator)
  - PI = S₁/(S₁+S₂) (production index)
- **Vitrinite reflectance (Ro)**: %Ro = maturity standard
  - 0.5-0.7%: early oil window
  - 0.7-1.0%: peak oil
  - 1.0-1.3%: late oil / wet gas
  - 1.3-3.0%: dry gas
  - >3.0%: overmature

### Depositional Environments
- **Anoxic conditions**: preservation requires O₂-deficient bottom water
  - Black shales: high TOC, laminated, no bioturbation
  - Oceanic Anoxic Events (OAE): Cretaceous OAEs 1 & 2
  - Upwelling zones: high productivity (e.g., Benguela, Oman)
- **Marine source rocks**: Kimmeridge Clay (North Sea), Bazhenov (W Siberia)
- **Lacustrine source rocks**: organic-rich lake deposits — excellent Type I kerogen
  - Examples: Green River, Lagoa Feia (Brazil), Bohai Bay (China)

## Maturation & Generation

### Thermal Maturity
- **Lopatin (TTI)**: Time-Temperature Index
  - TTI = Σ(Δt)·2^((T-105)/10)
  - Oil window: TTI 15-160, Gas window: TTI 160-1500
- **Arrhenius kinetics**: k = A·exp(-Ea/RT)
  - Burnham & Braun (1990): distributed activation energies
  - Activation energies: 47-55 kcal/mol for Type II kerogen
- **Transformation ratio**: TR = 1 - exp(-∫k·dt)
- **Maturity mapping**: trends in Ro, Tmax, HI decrease, biomarker ratios

### Migration
- **Primary migration (expulsion)**:
  - From kerogen into adjacent permeable rock
  - Oil saturation > critical saturation (~10-20%) for flow
  - Overpressure-driven (compaction overpressure + hydrocarbon generation)
- **Secondary migration**:
  - Through carrier beds, faults, fractures
  - Buoyancy-driven upward migration
  - Capillary pressure: hydrocarbons follow highest permeability pathways
- **Timing**: critical that migration post-dates trap formation

## Traps & Seals

### Trap Types
- **Structural traps**: anticline, fault, reverse drag (rollover), salt-related
- **Stratigraphic traps**: pinchout, onlap, truncation, carbonate build-up
- **Combination traps**: structural-diagenetic, unconformity-related
- **Hydrodynamic traps**: tilted oil-water contact due to groundwater flow

### Seal Analysis
- **Cap rock**: low-permeability barrier (shale, evaporite, tight carbonate)
  - Evaporite seals: anhydrite/halite provide perfect seal (Pc > 1500 psi)
  - Shale seals: membrane seal vs hydraulic seal
- **Seal capacity**: height of hydrocarbon column seal can hold
  - hs = Pc/((ρw-ρhc)·g) — determined by largest pore throat in seal
- **Fault seal**: SGR clay smear → fault-rock permeability
- **Top seal vs lateral seal**: lateral seal at fault, stratigraphic pinchout

## Basin Modeling Workflow

1. **Structural evolution**: horizon geometries, fault timing, erosion events
2. **Heat flow modeling**: rift model or constant heat flow
3. **Burial history**: decompacted thickness vs time
4. **Maturity modeling**: TTI or kinetics → Ro over geological time
5. **Generation timing**: HC generation relative to trap formation
6. **Migration pathways**: carrier-bed mapping, charge access
7. **Risk assessment**: source presence → migration → reservoir → seal → timing

## Petroleum System Events Chart

- **Essential elements**
  - Source rock (deposition age)
  - Reservoir rock (deposition age, diagenesis)
  - Seal rock (deposition age)
  - Overburden rock (burial history)
- **Processes**
  - Trap formation (timing)
  - Generation-migration-accumulation (timing)
  - Preservation (no spillage, leakage, biodegradation)
- **Critical moment**: time of HC generation and migration

## Unconventional Systems

- **Shale gas**: self-contained source + reservoir + seal
  - US basins: Marcellus, Barnett, Haynesville, Eagle Ford
  - Key: TOC >2%, Ro >1.4%, clay <40%
- **Shale oil**: Bakken, Permian (Wolfcamp), Vaca Muerta
  - Requires: sufficient brittleness (quartz/carbonate >40%), natural fractures
- **Tight oil**: low-permeability matrix, hydraulic fracturing essential
  - DPR (Decline curve) analysis heavy reliance
- **CBM**: adsorbed methane in coal matrix, dewatering required before methane desorption
  - Langmuir isotherm: V = VL·P/(PL+P)
  - Critical desorption pressure: pressure at which gas starts releasing

## Basin-Scale Risk Assessment

- **Play chance**: geological probability of viable petroleum system
- **Prospect risk**: chance of commercial accumulation in specific trap
- **COS (Chance of Success)**: product of independent risks:
  - P(charge) × P(reservoir) × P(trap) × P(seal) × P(iming)
- **Volume estimation**: GRV × Net/Gross × φ × (1-Sw) × Bo⁻¹ × RF
