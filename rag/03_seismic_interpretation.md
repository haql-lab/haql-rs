# Seismic Interpretation
Seismic interpretation converts reflected seismic waves into geological models: mapping horizons, faults, and structures, and estimating rock and fluid properties (AVO, inversion, attributes) to identify drilling targets and reservoir compartments.


## Fundamentals

### Wave Propagation
- **P-wave (compression)**: primary, particle motion parallel to propagation direction
- **S-wave (shear)**: secondary, particle motion perpendicular, does not travel through fluids
- **Acoustic impedance**: Z = ρV (density × velocity)
- **Reflection coefficient**: R = (Z₂-Z₁)/(Z₂+Z₁)
- **Normal incidence**: R = (ρ₂V₂-ρ₁V₁)/(ρ₂V₂+ρ₁V₁)
- **Tuning thickness**: ~λ/4 — thin beds below λ/4 produce tuning effects (brightening)

### Seismic Resolution
- **Vertical resolution**: λ/4 (Ricker criterion), λ/8 achievable with deconvolution
  - Typical: 20-50 Hz → λ = 40-100 m → vertical resolution ≈ 10-25 m in shallow clastics
- **Lateral resolution**: Fresnel zone radius r = V√(t/2f)
  - Migration collapses Fresnel zone to ~λ/2
- **Rayleigh criterion**: two reflectors resolved if separation > λ/4
- **Seismic data bandwidth**: determines what can be resolved (broadband = better resolution)

## Processing

### Key Steps
- **Deconvolution**: compress wavelet, remove multiples, improve resolution
  - Spiking: whiten spectrum, maximize bandwidth
  - Predictive: short/long-period multiple attenuation
- **Velocity analysis**: NMO correction, stacking velocity field
- **Migration**: move dipping reflections to correct position, collapse diffractions
  - Post-stack time (PSTM): fast, adequate for simple geology
  - Pre-stack depth (PSDM): required for complex velocity (salt, thrust belts)
  - Reverse-time (RTM): handles turning waves, steep dips (most accurate)
  - Kirchhoff, Beam, Wave-equation: various migration algorithms
- **CMP stacking**: enhance SNR by √N fold

### Noise
- **Coherent noise**: multiples, ground roll, refractions (predictable)
- **Random noise**: ambient, wind, cable (reduced by stacking)
- **Multiple attenuation**: SRME, Radon transform, predictive deconvolution
- **Surface wave attenuation**: f-k filtering, dispersion-based methods

## Structural Interpretation

- **Horizon tracking**: pick consistent reflection events (peaks, troughs, zero-crossings)
- **Fault interpretation**: discontinuity in reflections, drag zones, terminations
- **Time-to-depth conversion**: V₀ + k·z, layer-cake, velocity modeling
  - Check-shot/VSP: direct time-depth relationship
  - Interval velocities from stacking analysis + well ties
- **Depth conversion error sources**: velocity anisotropy, lateral velocity variations
- **3D visualization**: opacity rendering, co-rendering (e.g., amplitude + coherence)
- **Auto-tracking**: seed-based, surface-based, volume-based horizon extraction

## Seismic Attributes

### Post-Stack Attributes
- **Instantaneous attributes** (complex trace analysis):
  - Envelope (reflection strength): amplitude independent of phase
  - Instantaneous phase: continuity indicator (independent of amplitude)
  - Instantaneous frequency: gas indicator (low-frequency shadow), thin-bed indicator
- **Coherence**: measures trace-to-trace similarity
  - Eigenstructure coherence: most robust (uses eigen-decomposition of covariance matrix)
  - Sobel-filter similarity: edge-detection
  - Applications: fault/fracture mapping, channel edges
- **Curvature**: most positive/negative, strike/dip, Gaussian
  - Structural curvature: identifies folding, flexure
  - Most positive curvature: fracture-prone zones
- **Chimney/Lineament detection**: neural-network-based gas migration pathways

### Pre-Stack Attributes (AVO)
- **Intercept (A)**: normal-incidence reflectivity ≈ (ΔVp/Vp + Δρ/ρ)/2
- **Gradient (B)**: AVO slope ≈ ΔVp/(2Vp) - (Vs/Vp)²(Δρ/ρ + 2ΔVs/Vs)
- **Fluid factor**: ΔF = A + B/1.8 (≈0 for brine sand, negative for gas sand)
- **Lambda-rho (λρ)**: fluid indicator (low for gas)
- **Mu-rho (μρ)**: rock matrix indicator
- **Extended Elastic Impedance (EEI)**: optimized impedance for fluid/lithology discrimination

## Seismic Inversion

### Post-Stack
- **Acoustic Impedance inversion (AI)**: integrate seismic to relative impedance
  - Recursive: AIⱼ = AI₁Π₍ᵢ₌₂₎ⁿ[(1+Rᵢ)/(1-Rᵢ)]
  - Constrained sparse-spike (CSSI): assumes reflectivity is sparse
  - Colored inversion: simple operator derived from well impedance spectrum
  - Model-based: iteratively update impedance model to match seismic

### Pre-Stack (AVO Inversion)
- **Simultaneous inversion**: P-impedance, S-impedance, density from angle stacks
  - Near (0-15°): relate to P-impedance
  - Mid (15-30°): relate to both P- and S-impedance
  - Far (30-45°): sensitive to density (noisier)
- **Elastic impedance (EI)**: angle-dependent Connolly transform
- **Rock physics transform**: Zp, Zs, ρ → φ, Sw, Vsh

### AI/ML Inversion (Recent Advances)
- **Deep neural networks**: seismic → reservoir properties directly
- **Physics-informed neural networks (PINNs)**: incorporate Zoeppritz/Rock physics as network constraints
- **Generative models**: Variational Autoencoders for uncertainty quantification
- 2025 trend: Seismic waveform-constrained AI inversion achieves 0.5m vertical resolution

## Well-Seismic Tie

- **Synthetic seismogram**: convolution of reflectivity series with wavelet
- **Wavelet extraction**: statistical (from seismic) or deterministic (from well logs)
- **Time-depth relationship**: VSP/check-shot → drift correction
- **Correlation**: stretch/squeeze log to match seismic
- **QC metrics**: correlation coefficient >0.7 acceptable, >0.8 good
- **Residual time-shift**: small corrections from mis-ties at well markers

## Modern Workflows

- **Machine Learning for Interpretation**:
  - U-Net/FCN for fault segmentation (3D volumes)
  - CNN for facies classification from seismic
  - Autoencoders for denoising and reconstruction
  - Self-supervised learning for horizon tracking
  - Transformers for long-range spatial relationships
- **Cloud-based processing**: AWS/Azure seismic processing, scalable FWI
- **FWI (Full Waveform Inversion)**: iterative update of velocity model from full waveforms
  - 2025: becomes standard for velocity model building
  - Cyclic: start with low frequencies, progressively include higher
