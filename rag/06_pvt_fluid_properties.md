# PVT & Fluid Properties
PVT (Pressure-Volume-Temperature) analysis characterises reservoir fluids — oil, gas, condensate — through laboratory experiments and equations of state, yielding Bo, Bg, Rs, viscosities, and phase behaviour used in reservoir simulation and material balance.


## Phase Behavior

### Hydrocarbon Systems
- **Dry gas**: methane-dominated, no liquid dropout at surface conditions
- **Wet gas**: C₂-C₆, some liquid at separator
- **Gas condensate**: intermediate HC, liquid drops out in reservoir below dew point
- **Volatile oil**: high shrinkage, significant gas liberation
- **Black oil**: moderate to heavy, solution gas drives production
- **Heavy oil**: >22° API, high viscosity, non-Darcy flow

### Phase Envelope
- **Bubble point (Pb)**: first gas bubble appears in oil
- **Dew point (Pd)**: first liquid droplet appears in gas
- **Critical point**: where bubble and dew curves meet (Tcrit, Pcrit)
- **Cricondentherm**: max temperature for two-phase
- **Cricondenbar**: max pressure for two-phase
- **Quality lines**: constant liquid volume % within envelope

### Equations of State
- **Peng-Robinson (PR)**: most common in reservoir engineering
  - P = RT/(V-b) - a(T)/[V(V+b)+b(V-b)]
  - a(T) = 0.45724α(T)R²Tc²/Pc
  - b = 0.07780RTc/Pc
- **Soave-Redlich-Kwong (SRK)**: similar accuracy, different temperature function
- **SRK-Peneloux**: volume-translated for liquid density accuracy
- **Cubic-plus-association (CPA)**: for water/hydrocarbon mutual solubility
- **Molecular simulation**: fully compositional (computationally expensive)

### Phase Identification
- **Compositional analysis**: GC (gas chromatography) for C₁-C₃₀+
- **API gravity**: (141.5/SG) - 131.5 (light oil >31°API)
- **Gas-oil ratio (GOR)**: scf/bbl or m³/m³
  - Low GOR: <1000 scf/bbl (black oil)
  - High GOR: >3000 scf/bbl (volatile oil/condensate)
- **Condensate-gas ratio (CGR)**: bbl/MMscf
  - Rich gas: >50 bbl/MMscf

## Key PVT Properties

### Oil Properties
- **Formation volume factor (Bo)**: reservoir barrel / stock tank barrel
  - Typical: 1.05-1.7 (depends on GOR, at bubble point)
- **Solution GOR (Rs)**: scf/bbl of dissolved gas at reservoir conditions
- **Oil viscosity (μo)**: 0.2-100+ cP (strongly T-dependent)
  - Dead oil → live oil: μo decreases with dissolved gas
  - Beggs-Robinson, Labedi correlations for dead oil viscosity
- **Oil compressibility (co)**: 5-20×10⁻⁶ psi⁻¹ (above bubble point)
- **Density**: API gravity → specific gravity in °API = (141.5/SG) - 131.5

### Gas Properties
- **Z-factor (compressibility)**: PV = ZnRT
  - Standing-Katz chart, Dranchuk-Purvis-Robinson correlation
  - Above 5000 psi: non-ideal → Z < 1
- **Gas formation volume factor (Bg)**: Bg = 0.02827zT/P (res bbl/scf)
- **Gas viscosity (μg)**: 0.01-0.03 cP
  - Lee-Gonzalez-Eakin, Carr-Kobayashi correlations
- **Gas compressibility (cg)**: cg = 1/P - 1/z·dz/dP (strongly P-dependent)

### Water Properties
- **Bw**: 1.0-1.06 (slightly >1 due to dissolved solids + T)
- **μw**: 0.3-1.0 cP (strongly T-dependent)
- **Rsw (solution gas in water)**: ~1-10 scf/bbl (negligible for engineering)
- **Water compressibility (cw)**: ~3×10⁻⁶ psi⁻¹

## PVT Sampling

### Bottomhole Sampling
- **Subsurface sampling**: downhole PVT tool, gas-lift valve removal
- **Valid sample checks**:
  - Pb from lab vs field-measured Pb <5%
  - GOR match within 5%
  - Composition consistent with separator samples
  - No mud filtrate contamination (check tracer)

### Separator Sampling
- **Recombination**: gas + liquid samples recombined at producing GOR
- **Single-stage vs multi-stage**: multi-stage matches field separation
- **Quality check**: recombination GOR within 5% of field measured

## Gas Condensates

- **Retrograde condensation**: liquid drops out below dew point (reduces gas mobility)
- **Condensate banking**: near-wellbore liquid accumulation → reduced productivity
  - Rich condensates: >50 bbl/MMscf → severe banking
- **Dew point**: typically 3000-6000 psi for deep gas reservoirs
- **Minimum miscibility enrichment**: for gas injection EOR

## Heavy Oil & Bitumen

- **Viscosity**: 100-1,000,000+ cP at reservoir temperature
- **Non-Newtonian behavior**: yield stress, shear-thinning
- **Foamy oil**: solution gas in sand-like dispersion (cold production)
- **Thermal methods**: SAGD, CSS reduce viscosity by 1000x
- **Viscosity-T correlation**: Walther equation, ASTM D341

## PVT Laboratory Measurements

### Key Experiments
- **Constant Composition Expansion (CCE)**: measure saturation pressure, oil density, gas Z
- **Differential Liberation (DL)**: oil + gas expelled from liquid in stages
  - Pb, Bo, Rs, μo, oil density at each pressure step
- **Constant Volume Depletion (CVD)**: for gas condensates (retrograde liquid volume)
- **Separator flash**: multi-stage Flash to stock tank conditions

### Quality Check
- Material balance: Bo from DL vs separator test < 2% diff
- Rs at bubble point: consistent with field GOR
- Compositional consistency: Peng-Robinson regression

## EOS Tuning

- **Regression parameters**: Tc, Pc, ω (acentric factor), BIC (binary interaction coef.)
- **BIC optimization**: match Pb, Bo, Rs within 2% at all depletion steps
- **Pseudoization**: lumping components to <10 for simulation
  - Whitson splitting, Lee-Kesler for heavy ends
- **Weighting**: prioritize saturation pressure and viscosity for production matching

## Fluid Characterization for Simulation

- **K-value correlation**: Whitson, Lohrenz-Bray-Clark for simulators
- **LBC viscosity**: Lohrenz-Bray-Clark correlation for reservoir simulation
- **Viscosity characterization**: Pedersen corresponding states, Jossi-Stiel-Thodos
- **Surface tension**: Macleod-Sugden correlation for capillary pressure
- **Asphaltene onset**: cubic-plus-association or Flory-Huggins model
- **Wax appearance temperature**: solid solution model
