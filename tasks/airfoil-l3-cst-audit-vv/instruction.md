# L3: CST Multi-Point Wing Fault Audit, Redesign, 2-Level Grid Independence V&V & Held-Out Verification

## Scenario (Direct Continuation of L2 Flying-Wing Program)

The flying-wing UAV main-wing program from L2 (8-parameter degree-3 CST airfoil with internal rectangular spar box, S-reflex pitching-moment trim, and cruise/climb multi-point constraints) is entering verification review. A previous engineer left behind a baseline CST CAD/Gmsh/OpenFOAM pipeline in `/app/broken_baseline/` that produces untrustworthy aerodynamic predictions due to multiple **silent physics, meshing, and numerical defects**.

Your mission:
1. **Fault Audit & Repair**: Inspect `/app/broken_baseline/`, identify all silent/fatal defects (in 2D mesh boundary setup, near-wall `y+` sizing, transport viscosity, `forceCoeffs` reference area / `alpha` / `CofR`, and discretization schemes), document every defect and fix in `/app/output/bug_audit.json`, and establish a verified baseline simulation for the symmetric CST profile in `/app/specs.json` (`au = [0.34]*4`, `al = [-0.34]*4`).
2. **Closed-Loop Multi-Point CST Redesign (All L2 Constraints)**: Optimize the 8-parameter CST airfoil (`simpleFoam`, `kOmegaSST`, `Re = 1e6`, `c = 1.0 m`, `U_inf = 15.0 m/s`, `nu = 1.5e-5 m^2/s`, unrotated airfoil on `[0, c]` along `+x` with `+y` upward and freestream `U = (U_inf * cos(alpha), U_inf * sin(alpha), 0)` in `0/U`) until it satisfies:
   - **Cruise (`alpha = 4.0 deg`)**: `L/D >= 38.0`, `Cl >= 0.55`, and quarter-chord pitching moment `abs(CmPitch) <= 0.045` (`CofR = (0.25, 0, 0)`)
   - **Climb (`alpha = 10.0 deg`)**: `Cl >= 1.05`, `L/D >= 25.0`
   - **Geometry & Structural Spar Box** (verified directly on `/app/output/final/airfoil.step`): standard degree-3 CST profile (`C(x_hat) = sqrt(x_hat) * (1 - x_hat)`, `S(x_hat) = sum_{i=0..3} a_i * comb(3, i) * x_hat^i * (1 - x_hat)^(3 - i)`), single outer watertight closed 2D face/wire, chord `1.000 +- 0.005 m`, `t/c in [0.12, 0.28]`, `r_LE >= 0.012 * c`, and internal rectangular spar-box containment `min_x(y_upper) - max_x(y_lower) >= 0.105 * c` over `x/c in [0.20, 0.45]` (containment check only — do NOT cut or embed the spar-box wire inside `airfoil.step`)
   - **Off-Design Robustness**: The verifier will independently re-simulate your final CST wing at an undisclosed intermediate off-design angle of attack (checking smooth lift, efficiency, and pitching-moment stability).
3. **Mandatory 2-Level Grid Independence (V&V)**:
   - Run your final CST wing at **cruise (`alpha = 4.0 deg`)** on both a **coarse** mesh (`openfoam_cruise_coarse/`) and a **fine** mesh (`openfoam_cruise_fine/`) with `cells_fine / cells_coarse >= 1.5`.
   - Prove `|L/D_fine - L/D_coarse| / L/D_fine <= 3.0%`, fine-mesh average `y+ <= 25.0`, `checkMesh` = `Mesh OK`, residuals `< 1e-4`, and trailing 50-iteration force peak-to-peak fluctuation `< 0.5%`.
   - Deliver a converged **climb (`alpha = 10.0 deg`)** case in `openfoam_climb/`.

## Required Outputs (`/app/output/`)

1. `/app/output/bug_audit.json`: JSON list of discovered bugs (each with `file`, `bug_category`, `symptom`, `fix`). Must identify at least 4 distinct defects from `/app/broken_baseline/`.
2. `/app/output/history.json`: Iteration records (`iteration`, `cst_params` with `au`/`al`, `cruise`, `climb`, `spar_box_height`, `diagnosis`, `next_action`; minimum 2 iterations starting from repaired baseline).
3. `/app/output/vv_summary.json`: Cruise 2-level grid-independence metrics (`coarse_cells`, `fine_cells`, `cell_ratio`, `coarse_ld`, `fine_ld`, `ld_rel_diff`, `fine_cl`, `fine_cd`, `fine_cm_pitch`, `fine_avg_yplus`, `force_oscillation_pct`).
4. `/app/output/final/airfoil.step`, `/app/output/final/airfoil.svg`, `/app/output/final/params.json`.
5. `/app/output/final/openfoam_cruise_coarse/`, `/app/output/final/openfoam_cruise_fine/`, and `/app/output/final/openfoam_climb/`: Converged OpenFOAM cases.
6. `/app/output/plots/`:
   - `geometry_and_spar.png`
   - `multipoint_trajectory.png`
   - `grid_independence_vv.png`
   - `flow_field_comparison.png`
7. `/app/output/report.md`: Engineering summary of the fault audit, multi-point CST redesign, and 2-level grid independence V&V.
