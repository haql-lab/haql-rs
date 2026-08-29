# Units & Field Conventions
Oilfield practice mixes unit systems daily — barrels and cubic meters, psi and bar, scf and m³. This reference collects the conversions and definitions that keep engineering calculations consistent, especially when moving between field units (US) and SI/metric conventions.
One-line answers: one stock tank barrel equals 0.158987 cubic meters; 1 psi equals 0.0689476 bar; API gravity converts to specific gravity as SG = 141.5/(API + 131.5); GOR is standard-volume gas per stock-tank-volume oil.

## Volume Conversions
- **1 bbl (stock tank barrel) = 0.158987 m³ = 42 US gal = 5.615 ft³ = 159.0 L**
- 1 m³ = 6.28981 bbl
- 1 ft³ = 0.0283168 m³; gas volumes: 1 m³(atm conditions) ≈ 35.315 ft³
- Standard conditions differ: field scf at 60°F/14.7 psia; normal m³(Nm³) at 0°C/1 atm — 1 Sm³(15°C) ≈ 37.33 scf; always confirm which "standard" a contract uses

## Pressure Conversions
- **1 psi = 6.89476 kPa = 0.0689476 bar = 0.070307 kg/cm² = 6894.76 Pa**
- 1 bar = 14.5038 psi; 1 MPa = 145.038 psi; 1 atm = 14.696 psi = 1.01325 bar
- Gradients: fresh water 0.433 psi/ft = 9.8 kPa/m; seawater ~0.452 psi/ft; typical overburden ~1.0 psi/ft = 22.6 kPa/m

## Permeability & Viscosity
- 1 Darcy = 1000 mD = 9.86923×10⁻¹⁶ m² (≈ 10⁻¹² m² for mental math)
- Viscosity: 1 cp = 1 mPa·s; water at reservoir T ≈ 0.3–1 cp; dead heavy oil 100–10,000+ cp
- Compressibility: 1 microsip = 10⁻⁶ psi⁻¹; typical oil ct 5–25 microsips

## Oil Quality & Composition Definitions
- **API gravity**: °API = 141.5/SG(60°F) − 131.5; light >31.1°API, medium 22.3–31.1°, heavy <22.3°, extra-heavy <10° (bitumen sinks in water)
- **GOR**: gas-oil ratio in scf/STB or Sm³/m³; volatile oils 1500–3200+, black oil 100–1750, dead oil ~0
- **CGR**: condensate-gas ratio in STB/MMscf; rich condensate >50, lean <10
- **WOR** water-oil ratio, **WCT** water cut = WOR/(1+WOR)×100%
- BS&W: basic sediment and water — pipeline sales spec commonly ≤ 0.5%

## Rate Conversions
- 1 bbl/day = 0.158987 m³/day = 6.28981 L/hour... practically: 1000 bbl/day = 159 m³/day = 58,000 m³/year approx (365-day)
- Gas: 1 MMscf/day ≈ 28,317 Nm³/day ≈ 1.055 TJ/yr energy-ish scale depending on heating value (~1000 Btu/scf baseline)
- Bo (oil FVF): 1.0–1.2 rb/stb black oils below 3000 psia; Bg: ~0.005 rb/scf at 5000 psia scales inversely with p/z

## Field Conventions & Abbreviations
- Depths: TVD true vertical vs MD measured depth; subsea depths referenced to MSL (TVDSS)
- Time: reservoir simulation in days; contracts monthly; decline curves annual effective declines D_e = 1 − e^(−D_nominal)
- Common abbreviations: OOIP/OGIP original in place; Np/Gp/Wp cumulative produced; WI working interest; NRI net revenue interest; PVT pressure-volume-temperature; SCAL special core analysis; DST drill-stem test; ESP electric submersible pump; ICV inflow control valve
- Reporting: SEC reserves use 12-month average first-day-of-month prices; annual reports state basis explicitly

## haql Studio Unit Conventions
- Well rates entered in chat are bbl/day by default; m³/day and m³ accepted with automatic ×6.28981 conversion to barrels
- Pressures reported in psia; saturations in percent; training times in seconds
- The simulator internally uses consistent field-style units matching the FDM reference solver (rates bbl/day, pressures psi, permeability md)
