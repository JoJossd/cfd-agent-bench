# OpenFOAM v2412 Case Setup & Execution Pitfalls

Verified, task-agnostic OpenFOAM v2412 solver dictionary, parallel execution, and restart pitfalls.

<!-- PITFALL_ENTRIES_START -->
### [openfoam-fvschemes-walldist-ddt] Steady RANS fvSchemes requires explicit ddtSchemes and wallDist blocks
- **Tool**: OpenFOAM v2412 (`simpleFoam` / `kOmegaSST`)
- **Symptom**: `FOAM FATAL IO ERROR`: missing `method` in `wallDist`, invalid `patchDistMethod`, or missing `ddtSchemes` lookup error on solver startup.
- **Root Cause**: Distance-dependent RANS turbulence models (`kOmegaSST`) and steady solvers require explicit `wallDist` and `ddtSchemes` sub-dictionaries in `system/fvSchemes`.
- **Fix**: Always include `ddtSchemes { default steadyState; }` and `wallDist { method meshWave; }` in `system/fvSchemes` for steady RANS cases.

### [openfoam-functionobject-writecontrol-poison] Desynced functionObject writeControl poisons `latestTime` restarts and `reconstructPar`
- **Tool**: OpenFOAM v2412 (`simpleFoam`, `reconstructPar`)
- **Symptom**: `reconstructPar -latestTime` warns `No times selected`, or a multi-stage `startFrom latestTime;` parallel restart aborts with missing `p`/`U` field errors.
- **Root Cause**: Field-writing function objects (e.g., `wallShearStress`) whose `writeControl` fires outside solver `writeInterval` create `processor*/<time>/` directories containing only the function-object field without `U`/`p`/`k`/`omega`.
- **Fix**: Set `writeControl writeTime;` on field-writing function objects so they write in lockstep with solver fields, and verify (or prune) incomplete time directories missing `p`/`U` before `latestTime` restarts.

### [openfoam-metis-decomp-missing] decomposePar aborts on `method metis` without metisDecomp library
- **Tool**: OpenFOAM v2412 (`decomposePar`)
- **Symptom**: `FOAM FATAL ERROR: Attempted to use <metis> without the metisDecomp library loaded. This message is from the dummy metisDecomp stub library instead.`
- **Root Cause**: The container OpenFOAM v2412 build ships only a dummy `metisDecomp` stub without `libmetis.so`.
- **Fix**: Do not use `method metis;` in `system/decomposeParDict`; use `method scotch;` (preferred for unstructured meshes) or `method simple;` with `simpleCoeffs` / `simple { n (nx ny nz); }`.

### [openfoam-grad-limiter-syntax-order] Misordered gradient limiter in `gradSchemes` triggers unknown discretisation error
- **Tool**: OpenFOAM v2412 (`fvSchemes`)
- **Symptom**: `FOAM FATAL IO ERROR: Unknown discretisation type cellMDLimited` (or `cellLimited` / `faceLimited`) followed by a list of surface interpolation schemes.
- **Root Cause**: Placing `Gauss` before the gradient limiter (e.g., `Gauss cellMDLimited linear 0.3;`) causes `Gauss` to parse the limiter token as a surface interpolation scheme.
- **Fix**: In `gradSchemes`, always place the limiter **before** `Gauss` (e.g., `cellMDLimited Gauss linear 0.3;` or `cellLimited Gauss linear 1;`).

### [openfoam-functionobject-control-enums] FunctionObject `executeControl`/`writeControl` enums are case-sensitive
- **Tool**: OpenFOAM v2412 (`controlDict`)
- **Symptom**: `FOAM FATAL IO ERROR: Lookup:executeControl enumeration timestep is not in enumeration` (or analogous error on `writeControl`).
- **Root Cause**: OpenFOAM functionObject control keys accept only exact camelCase enum strings (`timeStep`, `writeTime`, `outputTime`, `runTime`, `none`), rejecting lowercase variants such as `timestep`.
- **Fix**: Always write exact camelCase enum values in `controlDict` function objects (e.g., `executeControl timeStep;`, `writeControl writeTime;` or `none;`).

### [openfoam-gmsh-cellzones-decompose] Whole-mesh `cellZones` from `gmshToFoam` crashes `decomposePar`
- **Tool**: OpenFOAM v2412 (`gmshToFoam` / `decomposePar`)
- **Symptom**: `decomposePar -force` crashes with a core dump / `addr2line failed` (under `scotch`) or fails during face/cell distribution on a valid `Mesh OK` mesh converted from Gmsh.
- **Root Cause**: Exporting a 3D fluid `PhysicalGroup` causes `gmshToFoam` to write a `constant/polyMesh/cellZones` file covering all cells, which triggers a zone-distribution crash in `decomposePar` for single-region cases.
- **Fix**: For single-region meshes that do not require MRF/porous `cellZones`, delete `constant/polyMesh/cellZones` immediately after `gmshToFoam` and before `decomposePar -force`.

### [openfoam-simplefoam-steady-dt] Steady `simpleFoam` ignores `adjustTimeStep`/`maxCo` Courant controls
- **Tool**: OpenFOAM v2412 (`simpleFoam`)
- **Symptom**: Setting `adjustTimeStep yes; maxCo ...; deltaT 0.1;` in `controlDict` with transient `ddtSchemes` causes `simpleFoam` continuity errors to grow exponentially (`1e+20`) while `Time` advances by a constant `deltaT`.
- **Root Cause**: Standard steady `simpleFoam` does not run a Courant-based time-step adjuster; `deltaT` is an iteration counter when `ddtSchemes { default steadyState; }`.
- **Fix**: Keep `ddtSchemes { default steadyState; }` in `fvSchemes` and `deltaT 1;` in `controlDict`; control stability with `relaxationFactors`, bounded convection (`bounded Gauss linearUpwind`), and `SIMPLE.residualControl` (do not mix transient `Euler` + `adjustTimeStep` into `simpleFoam`).

### [openfoam-parallel-reconstruct-before-read] Reading root time directories without `reconstructPar` reads initial uniform fields
- **Tool**: OpenFOAM v2412 (`reconstructPar`)
- **Symptom**: Surface diagnostics (`p`, `U`, `wallShearStress`) parsed from the root case directory appear flat/uniform or stale even after a converged parallel `mpirun` run.
- **Root Cause**: Parallel solvers write converged fields only into `processor*/<time>/`, leaving the root `<case>/0/` untouched until reconstructed.
- **Fix**: Always run `reconstructPar -latestTime` after parallel execution succeeds and before reading reconstructed fields or running serial post-processing.
<!-- PITFALL_ENTRIES_END -->
