# Reservoir Simulation
Reservoir simulation numerically solves fluid flow equations on a discretized reservoir model to predict pressures, saturations, and production under development scenarios. Simulators are the industry's decision engine for well placement, rates, recovery forecasts, and history matching.
One-line answers: IMPES solves pressure implicitly and saturations explicitly; a PINN is a neural network trained to satisfy the physics equations rather than only data; history matching adjusts model properties until simulated production matches observed production.

## Governing Equations
- Mass conservation per component + Darcy flux constitutive law + PVT closure = the black-oil system
- Black-oil model: two hydrocarbon pseudocomponents (stock-tank oil, surface gas) with dissolved gas Rs; three phases (oil, gas, water)
- Compositional models track N components with an EOS flash each step (used for gas condensates, CO2 EOR)
- Thermal models add an energy balance equation (steam injection, SAGD)
- Well terms enter as source/sink terms via well models — typically **Peaceman's well index**: WI = 2πkh/(ln(re/rw) + S), q = WI×λ×(Pwf − Pblock)

## Numerical Methods
- **Finite difference (FDM)**: block-centered grids, transmissibilities between neighbors — industry workhorse
- **IMPES**: IMplicit Pressure Explicit Saturation — solve one pressure equation per step, then update saturations explicitly; fast but timestep-limited by CFL condition (small timesteps near wells/high k)
- **Fully implicit**: solve pressure and saturation simultaneously (Newton iterations); robust large timesteps at higher cost per step
- Adaptive implicit: implicit near wells/transients, explicit elsewhere
- **Numerical dispersion**: truncation error smears fronts proportional to Δx and Δt; mitigated by finer grids or higher-order schemes
- Convergence controls: Newton iteration count, material balance error, max saturation/chord change per step

## Grids & Upscaling
- Cartesian block-centered, corner-point (fault conformance), radial-cylindrical (single-well studies), unstructured PEBI/Voronoi
- Local grid refinement (LGR) around wells/fractures; dual porosity / dual permeability for fractured reservoirs (Warren-Root)
- Geocells (millions) → simulation cells (10⁴–10⁶): upscaling of permeability must preserve flow behavior; flux-based methods preferred over simple averaging
- Layering: petrophysical layers vs flow-based zonation

## Time Integration & Stability
- Explicit schemes stable only if Δt < CFL limit ~ φμctΔx²/(k λmax)
- Implicit schemes unconditionally stable but diffusion-like smearing grows with Δt
- Typical field-model steps: daily–monthly depending on control mode changes and convergence

## History Matching & Forecasting
- Objective: minimize mismatch to observed rates/pressures by adjusting permeability multipliers, fault transmissibilities, aquifer strength, relative permeability endpoints, PVT
- Manual (engineer-driven) vs assisted (gradient/ensemble methods); ensemble Kalman and ES-MDA popular for uncertainty quantification
- Always forecast multiple realizations (P10/P50/P90) — a single matched model hides non-uniqueness

## Physics-Informed Neural Networks (PINNs)
- A PINN embeds the PDE residual into the training loss: L = L_data + L_PDE + L_BC + L_IC — the network learns solutions that obey physics, not just fit points
- Automatic differentiation computes ∂P/∂t, ∇·(k∇P) exactly w.r.t. network inputs (collocation points in space-time)
- Strengths: mesh-free, inverse problems (learn k fields from sparse data), continuous surrogates
- Challenges: localized sources (wells) need collocation refinement or hard constraints; stiff multiphase systems slow convergence
- Hybrid practice: use a fast FDM reference to constrain well-block targets, then train the PINN against them — combines physics fidelity with neural flexibility

## The haql Simulator (this studio)
- **haql** is a zero-dependency C++20 physics-informed reservoir simulator: tape-based reverse-mode autograd engine, no ML framework
- Network: branched MLP — shared trunk 3×64 tanh layers feeding a pressure head and a saturation head (~17K parameters), trained by Adam (lr 0.001)
- Two-phase black-oil core: oil and gas mass-balance PDEs with SPE-1-style PVT tables (Bo, Bg, Rs, viscosities interpolated linearly), Corey relative permeabilities (Sor 0.2, Sgc 0.05), Peaceman well model with rate or BHP control
- Scenario workflow: a 51×51 IMPES finite-difference reference solver computes well targets for each rate combination; the PINN is then hard-constrained (inverse-distance-weighted well outputs) to match that scenario — this grounds every chat answer in FDM physics
- Baseline benchmark: injector ≈ 4801 psi, producer ≈ 3840 psi, producer gas saturation ≈ 8.6% at t = 100 days
- Every number the assistant quotes comes from the run ledger (~/.haql/runs.jsonl) written after each simulation; cached answers are reused only when the reservoir configuration fingerprint matches exactly
