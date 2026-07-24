# Petrophysics

## Fundamental Properties

### Porosity (φ)
- Fraction of bulk rock volume occupied by pores
- Total porosity: all pore space (connected + isolated)
- Effective porosity: only interconnected pores (relevant for flow)
- Primary porosity: original depositional porosity (intergranular in sandstones, interparticle/intercrystalline in carbonates)
- Secondary porosity: post-depositional (dissolution, fracturing, dolomitization)
- Typical ranges: sandstone 5-35%, carbonate 5-25%, shale <10%
- **Archie (1942)**: foundational relationships between resistivity, porosity, and saturation

### Permeability (k)
- Measure of a rock's ability to transmit fluids (Darcies or mD)
- **Darcy's Law**: Q = (kAΔP)/(μL) — relates flow rate Q to pressure gradient
- Absolute permeability: single-phase fluid, 100% saturation
- Effective permeability: permeability to one fluid in presence of another (ko, kg, kw)
- Relative permeability: kr = keff/kabs (functions of saturation, 0 to 1)
- **Kozeny-Carman**: k = (φ³)/(5S²(1-φ)²) where S = specific surface area
- **Corey model**: krw = krw⁰(Sw*)ⁿ, kro = kro⁰(1-Sw*)ᵐ (common in reservoir simulators)
- Typical: sandstone 10-1000 mD, carbonate 0.1-100 mD, shale <0.1 mD

### Fluid Saturation (S)
- Fraction of pore volume occupied by a given fluid
- So (oil), Sg (gas), Sw (water) — sum to 1
- **Connate water saturation (Swc)**: irreducible water bound to grain surfaces
- **Residual oil saturation (Sor)**: trapped oil after waterflooding
- **Critical gas saturation (Sgc)**: minimum gas saturation for mobility
- Archie's equation: Swⁿ = (aRw)/(φᵐRt)

## Formation Resistivity
- **Archie's equation**: Sw = (aRw/φᵐRt)^(1/n)
  - a = tortuosity factor (0.6-1.0)
  - m = cementation exponent (1.7-3.0)
  - n = saturation exponent (1.8-2.5)
  - Rw = formation water resistivity
  - Rt = true formation resistivity (from logs)
- **Waxman-Smits model**: accounts for clay conductivity in shaly sands

## Capillary Pressure
- Pc = Po - Pw = 2σcosθ/r (Young-Laplace)
- Determines fluid distribution above free water level
- **Leverett J-function**: J(Sw) = Pc√(φ/k)/(σcosθ) — scales capillary data across rock types
- Drainage (non-wetting displaces wetting) vs imbibition (wetting displaces non-wetting)
- Hysteresis: different Pc curves for drainage vs imbibition

## Wettability
- Tendency of one fluid to adhere to rock surface
- **Amott-Harvey index**: I = (ΔSdrain - ΔSimb)/(ΔStotal) — ranges from -1 (oil-wet) to +1 (water-wet)
- **Contact angle θ**: θ<90° = water-wet, 90°<θ<180° = oil-wet
- Mixed-wettability: most reservoirs (fines water-wet, large pores oil-wet)
- Affects relative permeability, capillary pressure, and residual oil saturation

## Well Log Analysis

### Log Types
- **Gamma Ray (GR)**: natural radioactivity (shale indicator)
- **Resistivity (deep/late)**: Rt — hydrocarbon saturation indicator
- **Neutron porosity (NPHI)**: hydrogen index → porosity (affected by gas → low reading)
- **Density (RHOB)**: bulk density → porosity via ρb = φρf + (1-φ)ρma
- **Sonic (DT)**: acoustic travel time → porosity via Wyllie time-average: φ = (Δt - Δtma)/(Δtf - Δtma)
- **NMR (CMR/MREX)**: direct pore-size distribution, permeability estimation (Timur-Coates: k = aφ⁴(T2lm)²)

### Quick-Look Interpretation
- Sandstone: low GR, high resistivity (hydrocarbon), cross-over NPHI/Density
- Shale: high GR, low resistivity
- Carbonate: low GR, variable porosity, fracture indicators (borehole image logs)
- Gas effect: NPHI reads low, Density reads low, DT reads high ("gas crossover")

## Rock Physics

### Elastic Properties
- **Bulk modulus K**: resistance to volume change (K = -V dP/dV)
- **Shear modulus G**: resistance to shape change (G = τ/γ)
- **Young's modulus E**: axial stress/strain (E = 9KG/(3K+G))
- **Poisson's ratio ν**: lateral/axial strain ratio (ν = (3K-2G)/(6K+2G))
- **Gassmann fluid substitution**: calculate velocity changes when pore fluid changes
  - Ksat = Kdry + (1 - Kdry/Kma)² / (φ/Kfl + (1-φ)/Kma - Kdry/Kma²)
- **Vp/Vs ratio**: ~1.7-2.0 for water-saturated, lower for gas sands (~1.4-1.6)

### AVO (Amplitude vs Offset)
- **Class I**: high impedance sand, amplitude decreases with offset
- **Class II**: near-zero impedance contrast, amplitude goes from negative to positive
- **Class III**: low impedance (gas sand), amplitude increases with offset (bright spot)
- **Class IV**: low impedance, hard overlying rock, amplitude decreases with offset
- Zoeppritz equations: exact reflection/transmission coefficients
- Aki-Richards: linearized approximation (used in inversion)

## Special Core Analysis (SCAL)
- Steady-state vs unsteady-state relative permeability
- Centrifuge capillary pressure
- NMR T2 relaxation for pore-size distribution
- CT scanning for 3D pore network visualization
- Digital rock physics: µCT images → pore-network modeling → permeability prediction
