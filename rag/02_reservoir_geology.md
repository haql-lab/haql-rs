# Reservoir Geology
Reservoir geology is the description and mapping of subsurface rock bodies that store and transmit hydrocarbons — their depositional environments, facies, structure, and heterogeneity — to build static reservoir models for simulation and field development.


## Depositional Systems

### Clastic Reservoirs (Sandstone)
- **Fluvial**: channel sands (point bars, braided channels), overbank crevasse splays
  - Geometry: sinuous/ribbon-shaped, high connectivity
  - Porosity: 15-35%, Permeability: 100-5000 mD
- **Deltaic**: distributary channels, mouth bars, delta-front sands
  - Geometry: lobate, progradational stacking
  - Porosity: 10-30%, Permeability: 10-1000 mD
- **Shoreface**: beach ridges, subtidal bars, offshore transition
  - Geometry: sheet-like, coarsening-upward
  - Porosity: 10-25%, Permeability: 50-500 mD
- **Turbidite/Deepwater**: submarine fans, channel-levee systems, lobes
  - Geometry: sheet/complex, high net-to-gross in axial channels
  - Porosity: 5-25%, Permeability: 1-500 mD
- **Aeolian**: dune cross-bedding, interdune flats
  - Geometry: wide sheets, excellent sorting
  - Porosity: 15-30%, Permeability: 100-2000 mD

### Carbonate Reservoirs
- **Reefal**: coral/algal framework, high initial porosity, often vuggy
- **Platform**: carbonate ramp, shoals (ooid grainstones), lagoonal mudstones
- **Peritidal**: tidal flats, microbial mats (stromatolites)
- **Carbonate diagenesis** is critical:
  - **Dolomitization**: CaMg(CO₃)₂ — can enhance or occlude porosity (+12% volume reduction → porosity gain)
  - **Dissolution**: creates vugs, molds, channels (karst)
  - **Cementation**: calcite/quartz overgrowths occlude porosity
  - **Micritization**: grain alteration reduces porosity
- **Fractured carbonates**: most hydrocarbon in Middle East, matrix low perm but fractures provide flow
- Porosity ranges widely: 3-40%, often dual-porosity (matrix + fractures/vugs)

### Unconventional Reservoirs
- **Shale gas/oil**: organic-rich mudstone, nano-Darcy permeability
  - Key parameters: TOC >2%, Ro (vitrinite reflectance) 0.8-1.5% for oil window, >1.5% for gas
  - Total porosity 4-10%, but most is organic-matter-hosted nano-pores
  - Requires hydraulic fracturing for economic production
- **Tight gas sands**: permeability <0.1 mD
  - Pore throats <1 µm, high capillary entry pressures
- **Coalbed methane (CBM)**: adsorbed gas on coal matrix, cleat system provides permeability
- **Gas hydrates**: methane clathrates in permafrost/deep marine sediments

## Structural Geology

### Folding
- **Anticline**: arch-shaped, potential hydrocarbon trap
- **Syncline**: trough-shaped
- **Structural traps**: anticlines, fault-bounded closures, salt domes
- **Four-way closure**: anticlinal trap with dip closure in all directions
- **Three-way closure**: fault-dependent trap (fault seals one side)

### Faulting
- **Normal faults**: extensional, dip 50-70°, common in rifts and passive margins
- **Reverse/Thrust faults**: compressional, dip <45° (thrust), common in fold-belts
- **Strike-slip faults**: lateral movement, near-vertical (e.g., San Andreas)
- **Fault seal analysis**:
  - Shale Gouge Ratio (SGR): SGR = Σ(Vsh·Δz)/throw — SGR >20% may seal
  - Clay Smear Potential (CSP): CSP = Σ(clay thickness²)/distance
  - Cataclasis: grain crushing in high-porosity sands creates low-perm fault rock
- **Juxtaposition**: sand vs shale across fault determines cross-fault flow

### Fractures
- **Open fractures**: increase permeability (critical in carbonates, basement)
- **Mineralized/sealed fractures**: reduce porosity, act as barriers
- **Fracture intensity**: P32 = fracture area/rock volume
- **DFN (Discrete Fracture Network)**: stochastic modeling of fracture sets
- **Critically stressed fractures**: those close to failure, most conductive

## Sequence Stratigraphy

### Concepts
- **Base-level cycles**: relative sea-level changes control depositional patterns
- **Systems tracts**:
  - **LST (Lowstand Systems Tract)**: basin-floor fans, incised valleys
  - **TST (Transgressive Systems Tract)**: retrogradational stacking, marine shales
  - **HST (Highstand Systems Tract)**: progradational stacking, deltaic
- **Maximum Flooding Surface (MFS)**: deepest water, condensed section, good source rock
- **Sequence boundary**: unconformity, subaerial exposure, incised valleys
- **Parasequences**: shallowing-upward cycles bounded by flooding surfaces
- **Stacking patterns**: progradational (coarsening-up), retrogradational (fining-up), aggradational

### Application
- Predict sand distribution between wells
- Identify stratigraphic traps (pinchouts, truncation, onlap)
- Correlate reservoir zones regionally
- Constrain geomodels with depositional trends

## Basin Modeling

- **Burial history reconstruction**: decompaction, subsidence analysis
- **Thermal maturity modeling**: vitrinite reflectance (%Ro), Tmax from Rock-Eval
  - Oil window: Ro 0.5-1.3%, Gas window: Ro >1.3%
- **Generation kinetics**: Arrhenius-based (Tissot, Burnham)
  - TTI (Time-Temperature Index): Waples method
  - Transformation ratio: TR = fraction of kerogen converted to HC
- **Migration pathways**: buoyancy-driven, capillary pressure, carrier beds
- **Petroleum system elements**:
  1. Source rock: TOC >2%, type II kerogen (oil-prone)
  2. Reservoir: porosity + permeability
  3. Seal: low-permeability cap rock (evaporite, shale)
  4. Trap: structural, stratigraphic, or combination
  5. Timing: generation must post-date trap formation
  - Migration: primary (expulsion from source) + secondary (through carrier beds)

## Reservoir Heterogeneity

- **Dykstra-Parsons coefficient V**: V = (k₅₀ - k₈₄)/k₅₀ — measures permeability variation
  - V <0.3: homogeneous, >0.7: very heterogeneous
- **Lorenz coefficient L**: from flow-capacity/storage-capacity (F-C) diagram
- **Correlation length**: variogram range — how far a property correlates spatially
- **Hierarchical scales**:
  - Gigascopic: basin-scale (>100 km)
  - Megascopic: field-scale (1-100 km)
  - Macroscopic: grid-block (1-100 m)
  - Mesoscopic: core/plug (cm-m)
  - Microscopic: pore-scale (µm-mm)
- **Naturally Fractured Reservoirs**: dual-porosity models (Warren-Root, Kazemi)
- **Flow Units**: zones of consistent hydraulic properties, FZI (Flow Zone Indicator):
  - RQI = 0.0314√(k/φ), FZI = RQI/φz, φz = φ/(1-φ)
