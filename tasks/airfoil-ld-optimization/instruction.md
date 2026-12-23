# 2D Airfoil Lift-to-Drag Ratio Optimization (CAD -> Mesh -> OpenFOAM -> Redesign)

## Objective

Design and verify a 2D classic **NACA 4-digit** airfoil that meets the engineering lift-to-drag (`L/D`) and structural requirements defined in `/app/specs.json`, starting from the suboptimal baseline airfoil **NACA 0024** (`m=0.00, p=0.00, t=0.24`).

You must execute a complete, closed-loop aerodynamic engineering workflow:
1. **Parametric 2D CAD (CadQuery / OpenCASCADE)**: Generate smooth B-spline airfoil geometry from NACA 4-digit parameters `(m, p, t)` and export `.step` and `.svg` files.
2. **Automated 2D Meshing (Gmsh -> OpenFOAM)**: Import the `.step` CAD geometry in Gmsh, build a 2D farfield domain with boundary-layer inflation around the airfoil and wake refinement, extrude 1 cell in Z, convert to OpenFOAM via `gmshToFoam`, set `frontAndBack` to `empty`, and verify mesh quality with `checkMesh`.
3. **CFD Setup & Solve (OpenFOAM `simpleFoam`)**: Run steady 2D incompressible RANS with `kOmegaSST` at the exact operating conditions in `/app/specs.json` (`c = 1.0 m`, `U_inf = 15.0 m/s`, `nu = 1.5e-5 m^2/s`, `Re = 1e6`, `alpha = 4.0 deg`). Extract `Cl`, `Cd`, pressure/viscous drag breakdown (`Cd_pressure`, `Cd_viscous`), surface `Cp(x/c)`, and `wallShearStress` / `Cf(x/c)`.
4. **Physical Diagnostics & Iterative Redesign**: Analyze CFD diagnostics (e.g., pressure-drag fraction, trailing-edge separation where `Cf(x/c) < 0`, lift deficit `Cl < min_cl`) to determine which NACA 4-digit geometric parameters `(m, p, t)` to adjust, regenerate CAD, remesh, and re-solve until all engineering constraints pass.
5. **Demo Artifacts & Report**: Generate visual engineering artifacts comparing iterations and flow fields.

## Environment

- **OpenFOAM** (`simpleFoam`, `gmshToFoam`, `checkMesh`, `decomposePar`, `reconstructPar`, `foamToVTK`, `postProcess`) is pre-installed and available in the shell environment (8 CPU cores available for parallel runs).
- **Python Environment (`/opt/venv/bin/python`)**: Pre-installed with `cadquery`, `gmsh`, `numpy`, `scipy`, and `matplotlib` (with headless `MPLBACKEND=Agg`).

## Engineering Requirements (from `/app/specs.json`)

- **Aerodynamic Performance** (at `alpha = 4.0 deg`, `Re = 1e6`, `kOmegaSST`):
  - Lift-to-drag ratio: `L/D = Cl / Cd >= 45.0`
  - Lift coefficient: `Cl >= 0.70`
- **Geometric & Structural Constraints** (verified directly on `/app/output/final/airfoil.step`):
  - Classic NACA 4-digit profile (`m` in `[0.00, 0.09]`, `p` in `[0.20, 0.60]` when `m > 0`, `t` in `[0.12, 0.30]`), built unrotated in body coordinates with leading edge at `(0, 0)`, trailing edge at `(c, 0)` along `+x`, and `+y` upward (`airfoil.step` must contain a single closed planar 2D airfoil face/wire)
  - Freestream angle of attack `alpha` is imposed via velocity components `U = (U_inf * cos(alpha), U_inf * sin(alpha), 0)` in `0/U` (`Ux > 0, Uy > 0` for `alpha > 0`; do NOT pre-rotate the CAD airfoil by `alpha`)
  - Chord length: `1.000 +- 0.005 m` (leading edge near `x = 0`, trailing edge near `x = 1`)
  - Maximum thickness ratio: `t/c >= 0.12` and `<= 0.30`
  - Leading-edge radius: `r_LE >= 0.012 * c`
  - Trailing-edge thickness: `<= 0.004 * c` (watertight closed 2D profile)
- **Numerical Quality**:
  - `checkMesh` reports `Mesh OK`
  - Steady solver converged (`p`, `Ux`, `Uy`, `k`, `omega` final residuals `< 1e-4`, force coefficients stabilized)
  - Minimum of 2 full CAD -> Mesh -> CFD iterations (baseline + at least 1 diagnostic-driven redesign)

## Required Outputs (`/app/output/`)

1. `/app/output/history.json`: JSON array of all iterations (starting with iteration 0 = baseline NACA 0024). Each entry must include:
   - `iteration` (int), `naca_code` (str), `params` (`{"m": float, "p": float, "t": float}`)
   - `metrics` (`cl`, `cd`, `cd_pressure`, `cd_viscous`, `ld_ratio`, `separation_x_c`, `max_residual`, `mesh_cells`)
   - `diagnosis` (str: physical explanation of flow bottlenecks)
   - `next_action` (str: planned geometry change or `"converged"`)
2. `/app/output/final/airfoil.step`: Final 2D airfoil CAD geometry exported by CadQuery.
3. `/app/output/final/airfoil.svg`: 2D CAD profile visualization.
4. `/app/output/final/params.json`: Final NACA 4-digit parameters and converged aerodynamic metrics.
5. `/app/output/final/openfoam_case/`: Complete converged OpenFOAM case directory (with `0/`, `constant/`, `system/`, `postProcessing/`, and final time directory).
6. `/app/output/plots/`:
   - `geometry_evolution.png`: Overlay of airfoil profiles across all iterations.
   - `optimization_curve.png`: `Cl`, `Cd`, and `L/D` vs. iteration with engineering target threshold lines.
   - `cp_cf_diagnostics.png`: Surface `Cp(x/c)` and `Cf(x/c)` comparison (baseline vs. final), highlighting any separation zones.
   - `flow_field_final.png`: 2D velocity magnitude contour around the final airfoil.
7. `/app/output/report.md`: Concise engineering summary of the iterative optimization process.
