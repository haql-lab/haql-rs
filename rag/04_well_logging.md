# Well Logging
Well logging records continuous physical measurements along a borehole — resistivity, porosity, density, neutron, sonic, NMR, and image logs — used to identify pay zones, compute saturation, and correlate formations between wells.


## Logging Tools & Physics

### Resistivity Logs
- **Laterolog (LLD, LLS)**: focused DC resistivity, conductive mud, high resistivity formations
  - Deep (LLD): Rₜ, unaffected by invasion
  - Shallow (LLS): Rₓₒ, invaded zone
- **Induction (ILM, ILD)**: AC resistivity, oil-based mud, low resistivity
  - Standard: deep (ILD), medium (ILM)
- **Micro-resistivity (MSFL/MCFL)**: button-electrode, thin-bed resolution
- **Array tools**: HRAI (High-Resolution Array Induction), provides Rt profile vs radial depth
- **Application**: hydrocarbon detection, Sw calculation via Archie, saline vs fresh water

### Porosity Logs
- **Density (RHOB)**: γ-ray Compton scattering → electron density → bulk density
  - Porosity: φD = (ρma - ρb)/(ρma - ρf)
  - Matrix values: sandstone 2.65, limestone 2.71, dolomite 2.87 g/cc
  - Limitation: rugose hole, barite mud
- **Neutron (NPHI)**: neutron moderation by hydrogen → porosity
  - Matrix effect: limestone-equivalent porosity units
  - Limitation: gas (low NPHI), shale (high NPHI)
- **Sonic (DT)**: compressional wave travel time → porosity via Wyllie, Raymer-Hunt
  - Δtma: sandstone 55.5, limestone 47.5, dolomite 43.5 µs/ft
  - Limitation: secondary porosity (gives matrix-only)
- **Cross-plot**: φD vs φN — lithology indicator (sandstone, limestone, dolomite)

### Nuclear Magnetic Resonance (NMR)
- **T₂ relaxation time distribution**: pore-size proxy
  - Clay-bound water: T₂ < 3ms (immobile)
  - Capillary-bound: 3ms < T₂ < 33ms
  - Free fluid: T₂ > 33ms
- **Permeability estimates**:
  - Schlumberger-Doll Research (SDR): k = aφ⁴T₂lm²
  - Timur-Coates: k = (φ/C)⁴(FFI/BVI)²
- **BVI (Bulk Volume Irreducible)**: bound fluid volume
- **FFI (Free Fluid Index)**: producible fluid
- **CBW (Clay-Bound Water)**: requires short echo spacing
- **Applications**: permeability prediction, pore-size distribution, hydrocarbon typing (oil vs gas via T₂ shift), wettability index

### Image Logs
- **FMI (Formation MicroImager)**: high-resolution resistivity image (pad-based)
  - 2.5 mm vertical resolution
  - Applications: fractures (open vs filled), bedding, texture, stress indicators (breakouts, drilling-induced fractures)
- **OBMI (Oil-Base MicroImager)**: for oil-based mud
- **UBI (Ultrasonic Borehole Imager)**: radial imaging, good in rugose holes
- **Applications**: structural dip, fracture characterization, thin-bed analysis, net-pay

### Sonic Logs
- **Compressional (DTc/DTC)**: Δt = 1/Vp
- **Shear (DTs/DTS)**: Δts = 1/Vs — requires monopole or dipole source
- **Dipole sonic**: cross-dipole for anisotropy measurement (stress-induced, fracture)
- **Stoneley wave**: permeability indicator (attenuation in permeable zones)
- **Mechanical properties**: Young's modulus, Poisson's ratio, Biot constant from Vp, Vs, ρ
- **Applications**: geomechanics, sanding prediction, hydraulic fracturing, AVO modeling

## Log Interpretation

### Shale Volume (Vsh)
- **Gamma Ray index**: IGR = (GR - GRclean)/(GRshale - GRclean)
  - Older rocks: Vsh = IGR
  - Tertiary: Vsh = 0.33(2²·IGR - 1) (Larionov)
- **Density-Neutron separation**: wide separation = shale
- **Resistivity-density**: high RT in shales

### Porosity
- **Density-neutron cross-plot**: φN-ρb → porosity + lithology
- **Density-neutron average**: φAN = (φD² + φN²)/2 (for limestone)
- **Total vs effective**: φtotal = φeffective + φclay·Vsh
- **Dual-mineral model**: requires two porosity logs + lithology assumption

### Water Saturation
- **Archie**: Sw = (aRw/φᵐRt)^(1/n)
- **Simandoux**: Sw = (aRw/φᵐ)/(Rt + Vsh·Rsh) — shaly sand
- **Indonesia**: Sw = [(1/√Rt) / (Vsh^(1-0.5Vsh)/√Rsh + φᵐ/√(aRw))]^(2/n)
- **Dual-water**: clay-bound water + free water — physically-based
- **J-function**: Pc-derived water saturation profiles

### Permeability
- **Coates/Timur**: k = (250φ³)/Swi²
- **NMR**: Coates or SDR equation
- **Core-calibrated**: multilinear regression on logs
- **Machine learning**: random forest/CNN from multi-log
- **Flow Zone Indicator (FZI)**: RQI/φz

### Net Pay
- Cutoffs (reservoir-specific):
  - Vsh < 40-50%
  - φ > 8-12%
  - Sw < 50-60%
  - Sw × φ × (1-Vsh) > 0.03 (movable hydrocarbon)
- **Permeability cutoff**: >0.1 mD (conventional), no cutoff in unconventional

## Advanced Log Interpretation

### Lithology Interpretation
- **M-N cross-plot**: ρb/φN/Δt → mineralogy
- **MID (Matrix Identification)**: apparent matrix density vs apparent matrix transit time
- **Elemental capture spectroscopy (ECS)**: Si, Ca, Fe, S, Al, Ti → mineralogy in weight %

### Saturation-Height Functions
- **Leverett J-function**: J(Sw) = Pc·√(k/φ)/(σcosθ)
- **Lambda method**: λ = σcosθ/√(k/φ) — scales capillary pressure
- **Pc-based saturation**: Sw = F(Pc = ρw - ρh)(z - FWL)
- **Multi-resolution**: capillary pressure from MICP/NMR

### Thin-Bed Analysis
- **Thomas-Stieber**: laminated vs dispersed vs structural shale in sand-shale sequences
- **Static/dynamic image logs**: laminae-scale resistivity
- **High-definition induction**: 1-inch vertical resolution

## Cased-Hole Logging

- **Pulsed neutron**: Sigma (capture cross-section), C/O ratio for saturation behind casing
- **RST (Reservoir Saturation Tool)**: time-lapse monitoring (waterflood, EOR)
- **CBL/VDL**: cement bond evaluation
- **Production logging (PLT)**: flow profile (spinner, holdup, density)
- **Radial profiling**: through-casing resistivity (casing correction)

## Formation Testing

- **Wireline formation test (MDT/RFT)**: pressure measurement, fluid sampling
- **Mini-DST**: drawdown/buildup, permeability from probe
- **Pre-test**: quick pressure measurement (~15cc)
- **Fluid identification**: optical fluid analyzer (color, fluorescence, gas-oil ratio)
- **Gradient analysis**: ρ = gradient/0.433, contacts (OWC, GOC) from pressure-depth plot
- **Permeability estimation**: spherical flow regime, spherical permeability kₛ
