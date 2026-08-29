# Geomechanics
Geomechanics studies the mechanical behaviour of rocks under stress: pore pressure, fracture pressure, rock strength, and in-situ stress, applied to wellbore stability, hydraulic fracturing design, and sanding prediction.


## Stress Fundamentals

### In-Situ Stress State
- **Vertical stress (Sv)**: σv = ∫ρ(z)·g·dz (overburden)
  - Typical gradient: ~1 psi/ft (22.6 kPa/m)
- **Maximum horizontal stress (SHmax)**: σH > σh (usually)
  - Magnitude from: mini-frac, borehole breakout analysis, core tests
- **Minimum horizontal stress (Shmin)**: σh — most important for hydraulic fracturing
  - Direct measurement: DFIT (Diagnostic Fracture Injection Test), XLOT
- **Pore pressure (Pp)**: hydrostatic ~0.45 psi/ft, abnormal up to 0.9 psi/ft
- **Effective stress**: σ' = σ - αPp (Terzaghi/Biot)
  - Biot coefficient α = 1 - Kdry/Kma (0.5-1.0 for most rocks)
- **Stress regimes** (Andersonian classification):
  - Normal: σv > σH > σh (extensional)
  - Strike-slip: σH > σv > σh
  - Reverse/Thrust: σH > σh > σv (compressional)

### Stress from Wellbore Data
- **Breakouts**: compressive shear failure in SHmin direction → indicates SHmax orientation
- **Drilling-induced tensile fractures**: axial fractures in SHmax direction
- **Leak-off test (LOT)**: determines Shmin magnitude (~1.5-2× LOT = Shmin)
- **Extended LOT (XLOT)**: multiple cycles to determine Shmin, tensile strength, closure pressure

## Rock Mechanics

### Elastic Properties
- **Young's modulus (E)**: axial stiffness — from sonic + density logs
  - Static (core) vs dynamic (sonic): Estatic ≈ 0.5-0.8×Edynamic
  - Typical hard rock: 30-60 GPa, soft sandstone: 5-20 GPa
- **Poisson's ratio (ν)**: lateral expansion — typically 0.15-0.35
  - High ν → ductile, low ν → brittle (fracability indicator)
- **Bulk modulus (K)**: volumetric stiffness, K = E/(3(1-2ν))
- **Shear modulus (G)**: G = E/(2(1+ν))
- **Dynamic-to-static conversion**: empirical correlations (Eissa, Wang, Nur)

### Strength Properties
- **UCS (Unconfined Compressive Strength)**: from core tests or log correlations
  - UCS (psi) = 10000-50000×φ (sandstones)
  - UCS = 20000-30000×(1-Vsh) (carbonates)
- **Tensile strength**: T₀ ≈ UCS/10-20 (Brazilian test)
- **Cohesion (C)**: shear strength at zero normal stress
- **Friction angle (φ)**: ~30-50° for most rocks
- **Mohr-Coulomb failure criterion**: τ = C + σ'n·tan(φ)
  - 2D: σ₁' = UCS + σ₃'·tan²(45+φ/2)
- **Drucker-Prager**: 3D generalization of Mohr-Coulomb
- **Mogi-Coulomb**: more accurate for polyaxial stress states

### Failure Criteria Applications
- **Wellbore stability**: shear failure (breakout) vs tensile failure (fracture)
  - Mud weight window: Pp < MW < Shmin + T₀
- **Sanding prediction**: drawdown that causes near-wellbore failure
- **Hydraulic fracturing**: tensile failure perpendicular to Shmin
- **Fault reactivation**: slip tendency = τ/σn, dilation tendency = (σ₁-σ₃)/(σ₁+σ₃)

## Poroelasticity

- **Biot theory**: coupled pore-matrix deformation
- **Biot coefficient**: α = 1 - Kdry/Kma (0.5-1.0)
- **Biot modulus**: M = 1/((α-φ)/Kma + φ/Kfl)
- **Drained vs undrained**: drained K = Kdry, undrained Ku = Kdry + α²M
- **Skempton coefficient**: B = ΔPp/Δσc (undrained pore-pressure response)
- **Mandell-Cryer effect**: pore pressure rise during undrained loading
- **Coupled flow-geomechanics**: fixed-stress, fixed-strain, undrained splitting schemes
  - 2025: Element-based FVM coupled simulators for unstructured grids

## Geomechanics in Reservoir Engineering

### Compaction & Subsidence
- **Compaction drive**: reservoir pore volume decreases as pressure depletes
  - Uniaxial compaction coefficient: Cm = (1/M)(ΔVp/Vp)/ΔP
- **Permeability stress-sensitivity**: k/k₀ = exp(-γΔσ') (Yale, Davies)
  - γ = 0.05-0.5 (depends on rock stiffness)
- **Surface subsidence**: geodetic data (InSAR) for calibration
  - Ekofisk: >8m subsidence, platform jacking

### Hydraulic Fracturing
- **Fracture propagation**: PKN (long, low height), KGD (short, high), radial
- **Fracture toughness (KIC)**: resistance to crack propagation
- **Net pressure**: Pnet = Pfracture - Shmin
- **Complex fractures**: induced stress shadow, multiple fractures, DFN interaction
- **SRV (Stimulated Reservoir Volume)**: seismicity-derived, microseismic monitoring
- **2025 trend**: coupled 3DpEDFM + virtual element method for non-conforming fracture-matrix grids

### Fault Reactivation
- **Slip tendency**: Ts = τ/σn — fault loading proximity to failure
- **Dilation tendency**: Td = (σ₁-σ₃)/(σ₁+σ₃) — fault opening tendency
- **Reservoir-induced seismicity**: pore pressure changes trigger slip on critically stressed faults
  - ΔPp required: ΔPp > (μσn - τ)/μ (simple model)
- **Caprock integrity**: fault-seal stability during injection (CO₂, gas storage)

## Wellbore Stability

- **Shear failure (breakout)**: when wellbore stress exceeds rock strength
  - Mud weight too low → breakouts
  - Breakout width → SHmax magnitude constraint
- **Tensile failure (fracture)**: when effective stress exceeds tensile strength
  - Mud weight too high → lost circulation
- **Stable window**: Pp + ΔP_kinetic < MW < Shmin + T₀
- **Time-dependent failure**: shale swelling, creep (salt)
- **Log-based prediction**: sonic (dynamic moduli → UCS, friction angle)

## Heat & Geothermal

- **Thermal stress**: σT = EαTΔT/(1-ν)
  - Cold water injection → thermal fractures (reduced Shmin)
- **SAGD (steam-assisted gravity drainage)**: thermal dilation reduces effective stress
- **Geothermal**: EGS (Enhanced Geothermal Systems) — hydraulic stimulation of hot dry rock
- **Thermal conductivity λ**: 2-4 W/m·K (rock), affects wellbore heat transfer

## Measurement Methods

- **Mini-frac/DFIT**: pump shut-in → closure stress (direct Shmin)
- **Step-rate test**: injection above parting pressure
- **Core analysis**: triaxial tests (E, ν, C, φ), Brazilian test (tension)
- **Acoustic emission**: Kaiser effect — stress memory in core
- **DSCA (Differential Strain Curve Analysis)**: microcrack closure → stress magnitude
- **Anelastic strain recovery (ASR)**: core relaxation → stress orientation
- **Drilling-induced fractures**: image log analysis for stress state
- **Microseismic monitoring**: event locations → fracture geometry, SRV

## 2026 Developments

- **Full-waveform inversion + geomechanics**: coupled inversion for stress from seismic
- **AI plasticity models**: neural networks trained on lab data for Mohr-Coulomb/Drucker-Prager
- **Digital twin**: real-time wellbore stability from drilling parameters
- **Multi-physics**: EM + seismic + geomechanics inversion for integrated reservoir characterization
