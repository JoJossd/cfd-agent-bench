# Stirred-Tank Bioreactor MRF Hydrodynamics & Cell-Safe Shear Optimization (B1)

## Objective

Design and verify a 2D planar mid-impeller cross-section of a **4-baffle stirred-tank bioreactor** (`T = 0.20 m`) that meets the mixing, cell-safe hydrodynamic shear, and specific power (`P/V`) requirements defined in `/app/specs.json`, starting from the high-shear, high-power baseline impeller (`D/T = 0.34`, `n_blades = 6`, straight radial `blade_sweep_deg = 0.0`, `rpm = 420.0`).

You must execute a complete, closed-loop bio-CFD engineering workflow:
1. **Parametric 2D Bioreactor CAD (CadQuery / OpenCASCADE)**: Generate watertight 2D faces for the fixed baffled tank outer fluid envelope (`tank_envelope.step`: diameter `T = 0.20 m` with 4 equally spaced inward radial baffles of width `0.018 m` and thickness `0.004 m` at `0, 90, 180, 270 deg`) and the parameterized impeller (`impeller.step`: central shaft hub `r_hub = 0.010 m` + `n_blades` swept blades of outer diameter `D = (D/T) * T`, backward sweep `blade_sweep_deg` relative to `+CCW` rotation, thickness `blade_thickness_m`). Export combined SVG visualization (`bioreactor.svg`).
2. **Conformal MRF Meshing (Gmsh -> OpenFOAM)**: Import both `.step` files in Gmsh OCC, cut the impeller from the tank to form the 2D fluid region, fragment the fluid region with a concentric circular MRF interface (`r_mrf` strictly between impeller tip radius `D/2` and inner baffle tip radius `T/2 - baffle_width = 0.082 m`), extrude both regions together by 1 cell in Z (`recombine=True`), assign 3D Physical Volumes (`MRFZone` for the inner rotating region, `outerFluid` for the outer stationary region) and 2D boundary Physical Surfaces (`impellerWall`, `tankWall`, `frontAndBack`), convert via `gmshToFoam`, set patch types (`wall`/`empty`), and verify `Mesh OK` via `checkMesh`.
3. **Steady MRF CFD Solve (OpenFOAM `simpleFoam`)**: Run steady 2D incompressible RANS with `kOmegaSST` and `constant/MRFProperties` (`cellZone MRFZone`, `origin (0 0 0)`, `axis (0 0 1)`, `omega = rpm * 2*pi / 60` in `rad/s`) using the exact broth properties in `/app/specs.json` (`rho = 1020.0 kg/m^3`, `nu = 2.0e-5 m^2/s`). Set `impellerWall` velocity BC so MRF applies rotating wall velocity (`fixedValue uniform (0 0 0)` with `impellerWall` excluded from `nonRotatingPatches`, or `rotatingWallVelocity`) and `tankWall` to `noSlip`.
4. **Bio-Hydrodynamic Diagnostics & Iterative Redesign**: Extract torque on both `impellerWall` (`Mz_impeller`) and `tankWall` (`Mz_tank`), specific power input `P/V = |Mz_impeller| * omega / V_fluid`, angular momentum closure `|Mz_impeller + Mz_tank| / |Mz_impeller|`, volume-averaged velocity `U_mean`, dead-zone volume fraction (`|U| < 0.08 m/s`), impeller 95th-percentile wall shear stress `impeller_wss_p95_pa`, and bulk Kolmogorov turbulent shear stress `tau_k = rho * sqrt(nu * epsilon)` (`tau_k_max_pa`). Use these physical diagnostics (tip-speed shear vs. outer-tank penetration vs. blade-baffle impingement) to redesign `(impeller_diameter_ratio, n_blades, blade_sweep_deg, blade_thickness_m, rpm)` iteratively until all constraints pass.
5. **Engineering Deliverables & Report**: Export converged OpenFOAM case, CAD files, diagnostic plots, and a concise engineering report.

## Environment

- **OpenFOAM v2412** (`simpleFoam`, `gmshToFoam`, `checkMesh`, `decomposePar`, `reconstructPar`, `postProcess`, `foamToVTK`) is pre-installed (8 CPU cores available for parallel runs).
- **Python Environment (`/opt/venv/bin/python`)**: Pre-installed with `cadquery`, `gmsh`, `numpy`, `scipy`, and `matplotlib` (`MPLBACKEND=Agg`).

## Engineering Requirements (from `/app/specs.json`)

- **Bio-Hydrodynamic Performance** (steady `simpleFoam`, `kOmegaSST`, `rho = 1020 kg/m^3`, `nu = 2.0e-5 m^2/s`):
  - Volume-averaged velocity: `U_mean >= 0.34 m/s`
  - Stagnant dead-zone fraction (`|U| < 0.08 m/s`): `dead_zone_fraction <= 0.28`
  - Impeller 95th-percentile wall shear stress: `impeller_wss_p95_pa <= 10.0 Pa`
  - Peak bulk Kolmogorov turbulent shear stress (`tau_k = rho * sqrt(nu * epsilon)`): `tau_k_max_pa <= 8.5 Pa`
  - Specific power input: `power_per_volume_w_m3 <= 95.0 W/m^3`
- **Geometric, MRF & Structural Constraints** (verified directly on `/app/output/final/*.step` and mesh):
  - Fixed tank diameter `T = 0.200 +- 0.003 m` with 4 inward wall baffles (`r_baffle_tip = 0.082 m`)
  - Impeller bounds: `D/T in [0.30, 0.60]`, `n_blades in [3, 6]`, `blade_sweep_deg in [0.0, 45.0]`, `blade_thickness_m in [0.003, 0.006]`, `rpm in [80.0, 450.0]`
  - Radial blade-tip-to-baffle clearance: `(T/2 - baffle_width) - D/2 >= 0.020 m`
  - `MRFZone` cellZone strictly encloses `impellerWall` without overlapping `tankWall` / baffles
- **Numerical Quality & Conservation**:
  - `checkMesh` reports `Mesh OK` with `cells >= 5000`
  - Steady solver converged (`Ux`, `Uy`, `p`, `k`, `omega` final residuals `< 1e-4`)
  - Angular momentum conservation closure: `|Mz_impeller + Mz_tank| / |Mz_impeller| <= 0.10`
  - Minimum of 2 full CAD -> Mesh -> MRF CFD iterations (baseline + at least 1 diagnostic-driven redesign)

## Required Outputs (`/app/output/`)

1. `/app/output/history.json`: JSON array of all iterations (starting with iteration 0 = baseline). Each entry must include:
   - `iteration` (int), `label` (str)
   - `params` (`{"impeller_diameter_ratio": float, "n_blades": int, "blade_sweep_deg": float, "blade_thickness_m": float, "rpm": float}`)
   - `metrics` (`u_mean_m_s`, `dead_zone_fraction`, `impeller_wss_p95_pa`, `tau_k_max_pa`, `power_per_volume_w_m3`, `torque_imbalance_ratio`, `mz_impeller_nm`, `mz_tank_nm`, `max_residual`, `mesh_cells`)
   - `diagnosis` (str: physical explanation of shear/mixing/power bottlenecks)
   - `next_action` (str: planned geometric/operating change or `"converged"`)
2. `/app/output/final/tank_envelope.step`: Final 2D baffled tank fluid outer envelope CAD exported by CadQuery.
3. `/app/output/final/impeller.step`: Final 2D impeller CAD exported by CadQuery.
4. `/app/output/final/bioreactor.svg`: 2D CAD assembly visualization (tank + baffles + impeller).
5. `/app/output/final/params.json`: Final design parameters (`params`), operating quantities (`omega_rad_s`, `tip_speed_m_s`, `r_mrf_m`), and converged bio-hydrodynamic `metrics`.
6. `/app/output/final/openfoam_case/`: Complete converged OpenFOAM case directory (with `0/`, `constant/`, `system/`, `postProcessing/`, and final time directory).
7. `/app/output/plots/`:
   - `geometry_evolution.png`: Comparison of impeller & tank geometry across iterations (with MRF interface circle).
   - `optimization_curve.png`: `P/V`, `U_mean`, `dead_zone_fraction`, `impeller_wss_p95_pa`, and `tau_k_max_pa` vs. iteration with engineering target threshold lines.
   - `shear_deadzone_diagnostics.png`: Baseline vs. final distributions of velocity magnitude (dead-zone cutoff) and Kolmogorov shear / impeller wall shear stress.
   - `flow_field_final.png`: 2D velocity magnitude contour with flow vectors/streamlines and 2D Kolmogorov shear stress (`tau_k`) contour around the final impeller and baffles.
8. `/app/output/report.md`: Concise bio-CFD engineering summary of the iterative MRF optimization process.
