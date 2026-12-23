# L2: CST Multi-Point Flying-Wing Airfoil Optimization (Spar Box + Pitching-Moment Reflex)

## Objective

Design and verify a 2D **CST (Class-Shape Transformation, degree 3, 8 parameters)** tailless flying-wing airfoil starting from the thick symmetric baseline in `/app/specs.json` (`au = [0.34, 0.34, 0.34, 0.34]`, `al = [-0.34, -0.34, -0.34, -0.34]`).

Unlike single-point NACA 4-digit optimization, a flying-wing airfoil must simultaneously satisfy conflicting aerodynamic and structural requirements across **two operating points** (`cruise` and `climb`), while carrying an internal rectangular wing spar box and maintaining low nose-down pitching moment (requiring trailing-edge S-reflex shaping).

## Engineering Requirements (see `/app/specs.json`)

- **Flow Conditions**: 2D steady incompressible RANS (`simpleFoam`, `kOmegaSST`, `c = 1.0 m`, `U_inf = 15.0 m/s`, `nu = 1.5e-5 m^2/s`, `Re = 1e6`). Keep the airfoil unrotated on `[0, c]` along `+x` (`+y` upward) and impose angle of attack `alpha` via freestream velocity `U = (U_inf * cos(alpha), U_inf * sin(alpha), 0)` in `0/U` (`Ux > 0, Uy > 0` for `alpha > 0`).
- **Point 1 — Cruise (`alpha = 4.0 deg`)**:
  - `L/D >= 38.0`
  - `Cl >= 0.55`
  - Low pitching moment about quarter-chord (`CofR = (0.25, 0, 0)`): `abs(CmPitch) <= 0.045`
- **Point 2 — Climb (`alpha = 10.0 deg`)**:
  - `Cl >= 1.05` (no premature leading-edge stall)
  - `L/D >= 25.0`
- **Geometric & Structural Constraints** (verified directly on `/app/output/final/airfoil.step`):
  - **Standard Degree-3 CST Parameterization**: For normalized chordwise coordinate `x_hat = x / c in [0, 1]`, class function `C(x_hat) = sqrt(x_hat) * (1 - x_hat)` and Bernstein shape function `S(x_hat) = sum_{i=0..3} a_i * comb(3, i) * x_hat^i * (1 - x_hat)^(3 - i)` define upper/lower surfaces `y_u(x) = c * C(x_hat) * S_u(x_hat)` (using `au`) and `y_l(x) = c * C(x_hat) * S_l(x_hat)` (using `al`), with leading edge at `(0, 0)` and trailing edge at `(c, 0)`
  - Watertight closed 2D CST profile (`airfoil.step` contains a single outer closed 2D face/wire only), chord `1.000 +- 0.005 m`
  - **Internal Rectangular Spar Box**: must fully enclose an axis-aligned rectangle spanning `x/c in [0.20, 0.45]` with vertical height `>= 0.105 * c` (i.e., `min_x(y_upper) - max_x(y_lower) >= 0.105 * c` over `[0.20, 0.45]`; this is a geometric containment check — do NOT cut or embed the spar-box wire inside `airfoil.step`)
  - Max thickness `t/c in [0.12, 0.28]`, leading-edge radius `r_LE >= 0.012 * c`
- **Numerical Quality**:
  - `checkMesh` reports `Mesh OK`
  - Both operating points converged (`residuals < 1e-4`), minimum 2 diagnostic-driven CST iterations

## Required Outputs (`/app/output/`)

1. `/app/output/history.json`: List of iterations (`iteration`, `cst_params` with `au`/`al`, `cruise` metrics including `cl`, `cd`, `cm_pitch`, `ld_ratio`, `separation_x_c`, `climb` metrics including `cl`, `cd`, `ld_ratio`, `separation_x_c`, `spar_box_height`, `diagnosis`, `next_action`).
2. `/app/output/final/airfoil.step` & `/app/output/final/airfoil.svg`: Final CST CAD exported via CadQuery.
3. `/app/output/final/params.json`: Final CST weights and converged cruise/climb metrics.
4. `/app/output/final/openfoam_cruise/` and `/app/output/final/openfoam_climb/`: Complete converged OpenFOAM cases for both operating points.
5. `/app/output/plots/`:
   - `geometry_and_spar.png`: CST geometry evolution with the required `[0.20, 0.45] x 0.105` rectangular spar box overlaid.
   - `multipoint_trajectory.png`: Iteration vs cruise `L/D`, `abs(CmPitch)`, and climb `Cl` with target lines.
   - `cp_cf_diagnostics.png`: Cruise & climb `Cp(x/c)` and `Cf(x/c)` diagnostics (baseline vs final).
   - `flow_field_comparison.png`: Final 2D velocity magnitude contours side-by-side for cruise (`4 deg`) and climb (`10 deg`).
6. `/app/output/report.md`: Concise multi-point engineering summary.
