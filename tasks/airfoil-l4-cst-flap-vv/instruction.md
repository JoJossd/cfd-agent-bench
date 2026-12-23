# L4: CST Wing + Slotted High-Lift Flap Integration, 2-Level Grid Independence V&V & Held-Out Approach Verification

## Objective (Final Phase of the L1–L4 UAV Wing Program)

The verified **L2/L3 CST flying-wing section** (`au = [0.215, 0.300, 0.2402, 0.1547]`, `al = [-0.175, -0.095, -0.0898, -0.0853]`, scaled to `main` chord `0.80 m` while retaining its internal rectangular spar box) now requires a deployable trailing-edge **slotted flap** (`NACA 4412`, chord `0.30 m`, reference chord `lRef = 1.0 m`) for low-speed approach (`alpha = 6.0 deg`, `Re = 1e6`).

Starting from the stalled baseline rigging in `/app/specs.json` (`flap_deflection_deg = 36.0`, `overlap_x_m = -0.04`, `gap_y_m = 0.055`), you must:
1. **Two-Body CAD Assembly & Rigging Optimization**: Build a 2-body CadQuery STEP compound (`main` CST + `flap` NACA 4412), generate dual boundary-layer Gmsh meshes, and tune `(flap_deflection_deg, overlap_x_m, gap_y_m)` to activate the **slot Venturi jet** and eliminate flap upper-surface separation.
2. **Mandatory 2-Level Dual-BL Grid Independence (V&V)**: Verify your final high-lift rigging on both a **coarse** mesh (`openfoam_coarse/`) and a **fine** mesh (`openfoam_fine/`) with `cells_fine / cells_coarse >= 1.5`, proving grid-independent `L/D`, near-wall `y+`, and stabilized forces.
3. **Approach Gust Robustness (Held-Out Verification)**: The verifier will independently re-simulate your final 2-body mesh at an undisclosed higher approach-gust angle of attack to ensure the slotted flap does not suffer abrupt stall.

## Engineering Requirements & Exact Geometry Conventions (see `/app/specs.json`)

- **Flow & Coordinate Convention**: 2D steady incompressible RANS (`simpleFoam`, `kOmegaSST`, `U_inf = 15.0 m/s`, `nu = 1.5e-5 m^2/s`, `alpha = 6.0 deg`, `lRef = 1.0 m`, `Aref = 1.0 * dz`). Keep the 2-body CAD assembly in body coordinates (`+x` aft, `+y` upward; do NOT pre-rotate the assembly by `alpha`) and impose angle of attack via freestream velocity `U = (U_inf * cos(alpha), U_inf * sin(alpha), 0)` in `0/U` (at `alpha = +6.0 deg`, both `Ux > 0` and `Uy > 0`).
- **Fixed Main Wing (`main`, Immutable CST Geometry)**:
  - Standard degree-3 CST profile with `c_main = 0.80 m`, `au = [0.215, 0.300, 0.2402, 0.1547]`, `al = [-0.175, -0.095, -0.0898, -0.0853]`: for `x_hat = x / c_main in [0, 1]`, `C(x_hat) = sqrt(x_hat) * (1 - x_hat)`, `S(x_hat) = sum_{i=0..3} a_i * comb(3, i) * x_hat^i * (1 - x_hat)^(3 - i)`, and `y(x) = c_main * C(x_hat) * S(x_hat)` with leading edge at `(0, 0)` and trailing edge at `(0.80, 0)`.
  - **Do NOT modify or warp the main-wing coordinates**: this fixed CST profile (reference self-check: max thickness `t / c_main = 0.1445`, enclosed axis-aligned spar-box height `min_x(y_u) - max_x(y_l) = 0.1283 * c_main >= 0.105 * c_main` over `x / c_main in [0.20, 0.45]`) already satisfies the spar-box requirement and is checked directly against the exact `au`/`al` reference curve. Only `(flap_deflection_deg, overlap_x_m, gap_y_m)` are design variables.
- **Slotted Flap (`flap`) & Rigging Coordinate Transform**:
  - Build unrotated classic `NACA 4412` (`c_flap = 0.30 m`, `m = 0.04`, `p = 0.40`, `t = 0.12`, closed-TE thickness distribution `y_t = 5 * t * (0.2969*sqrt(x_hat) - 0.1260*x_hat - 0.3516*x_hat^2 + 0.2843*x_hat^3 - 0.1036*x_hat^4)` applied perpendicular to camber line `y_c`) with leading edge at `(0, 0)` and trailing edge at `(c_flap, 0)`.
  - Rotate the flap clockwise by `flap_deflection_deg` about `(0, 0)` (angle `-flap_deflection_deg` so the flap trailing edge deflects downward into `-y`), then translate its leading edge to `(x_LE, y_LE) = (c_main - overlap_x_m, -gap_y_m)` (`overlap_x_m > 0` places the flap LE upstream of `x = c_main`; `gap_y_m > 0` places the flap LE below `y = 0`).
- **Aerodynamic Targets** (combined `main + flap` forces on fine mesh):
  - High-lift coefficient: `Cl >= 1.65`
  - Lift-to-drag ratio: `L/D >= 24.0`
- **Multi-Body CAD & Slot Clearance Constraints** (verified directly on `/app/output/final/wing_flap.step`):
  - Single STEP compound containing **2 solid planar 2D airfoil faces bounded by 2 closed wires total** (`len(shape.wires().vals()) == 2`: 1 outer wire for `main` chord `0.80 +- 0.008 m`, 1 outer wire for `flap` chord `0.30 +- 0.008 m`). **Do NOT cut or embed the internal spar-box check rectangle as a wire/hole inside `wing_flap.step`.**
  - Minimum Euclidean slot clearance between `main` and `flap` in `[0.015, 0.065] m`.
- **Numerical Quality & 2-Level V&V**:
  - Dual boundary-layer meshing around BOTH elements (`checkMesh` reports `Mesh OK` on both coarse and fine).
  - `cells_fine / cells_coarse >= 1.5`, `|L/D_fine - L/D_coarse| / L/D_fine <= 3.5%`, fine-mesh wall average `y+ <= 25.0`, residuals `< 1e-4`, trailing 50-iteration force peak-to-peak fluctuation `<= 1.0%`.
  - Minimum 2 diagnostic-driven rigging iterations.

## Required Outputs (`/app/output/`)

1. `/app/output/history.json`: Iteration records (`iteration`, `rigging`, `slot_clearance_m`, `metrics` with `cl`, `cd`, `ld_ratio`, `flap_sep_frac`, `max_residual`, `diagnosis`, `next_action`).
2. `/app/output/vv_summary.json`: Dual-BL grid-independence metrics (`coarse_cells`, `fine_cells`, `cell_ratio`, `coarse_ld`, `fine_ld`, `ld_rel_diff`, `fine_cl`, `fine_cd`, `fine_avg_yplus`, `force_oscillation_pct`).
3. `/app/output/final/wing_flap.step`, `/app/output/final/wing_flap.svg`, `/app/output/final/params.json`.
4. `/app/output/final/openfoam_coarse/` and `/app/output/final/openfoam_fine/`: Complete converged OpenFOAM cases for both mesh levels.
5. `/app/output/plots/`:
   - `geometry_rigging_evolution.png`
   - `optimization_curve.png`
   - `slot_cp_cf_diagnostics.png`
   - `grid_independence_vv.png`
   - `flow_field_slot_jet.png`
6. `/app/output/report.md`: Concise high-lift integration & 2-level V&V engineering report.
