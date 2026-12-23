# OpenFOAM v2412 Forces & Post-Processing Pitfalls

Verified, task-agnostic OpenFOAM v2412 `forces`, `forceCoeffs`, `wallShearStress`, and `foamToVTK` pitfalls.

<!-- PITFALL_ENTRIES_START -->
### [openfoam-forces-requires-e1-e3] v2412 forces function object requires CofR or full origin/e1/e3 coordinate axes
- **Tool**: OpenFOAM v2412
- **Symptom**: `FOAM FATAL IO ERROR`: missing `origin` or `coordinateRotations::axes::read` failure when activating a `forces` function object without `CofR` or explicit rotation axes.
- **Root Cause**: In OpenFOAM v2412, when `CofR` is omitted in a `forces` dictionary, the parser falls back to a local coordinate system (`coordinateRotations::axes`), which requires `origin`, `e1`, and `e3` vector entries.
- **Fix**: Either supply `CofR (x y z);` directly, or provide `origin (0 0 0);`, `e1 (1 0 0);`, and `e3 (0 0 1);` together in the `forces` function object block.

### [openfoam-forcecoeffs-split-and-rho] v2412 forceCoeffs uses `rho` (not `rhoName`), and `Cd(f)`/`Cd(r)` are NOT pressure/viscous splits
- **Tool**: OpenFOAM v2412 (`forceCoeffs` / `forces`)
- **Symptom**: `rhoName rhoInf;` causes `FOAM FATAL ERROR` in `forces::initialise()`; treating `Cd(f)`/`Cd(r)` in `coefficient.dat` as pressure/viscous drag yields wildly inconsistent or opposite-signed drag splits.
- **Root Cause**: v2412 renamed the density selector key to `rho rhoInf;`, and `Cd(f)`/`Cd(r)` in `forceCoeffs` represent front/rear moment-based splits rather than pressure vs. viscous contributions.
- **Fix**: Use `rho rhoInf; rhoInf <val>;` in `forces`/`forceCoeffs`. To obtain pressure vs. viscous force splits, add a `type forces;` function object and read the `pressure` and `viscous` vector columns from `postProcessing/<name>/<time>/force.dat`.

### [openfoam-wallshearstress-sign-and-execution] wallShearStress fails in standalone postProcess and uses opposite sign convention
- **Tool**: OpenFOAM v2412 (`wallShearStress`)
- **Symptom**: Running `postProcess -func wallShearStress` aborts with `FOAM FATAL ERROR: Unable to find turbulence model in the database`; using `wallShearStress` directly as fluid-on-wall shear gives an inverted sign (e.g., negative viscous drag or false flow-reversal diagnostics).
- **Root Cause**: `wallShearStress` requires an instantiated solver turbulence model, and OpenFOAM defines it as traction exerted *by the wall on the fluid* (opposing the local near-wall flow direction).
- **Fix**: Include `wallShearStress` in `system/controlDict` `functions {}` during the solver run (or run `<solver> -postProcess -func wallShearStress`), and negate `-wallShearStress` when computing fluid-on-wall shear stress or viscous force.

### [openfoam-foamtovtk-patches-flag] foamToVTK uses `-patches` (plural), not `-patch`
- **Tool**: OpenFOAM v2412 (`foamToVTK`)
- **Symptom**: `foamToVTK -latestTime -patch "<name>"` exits with `Invalid option: -patch`.
- **Root Cause**: OpenFOAM v2412 `foamToVTK` accepts only the plural `-patches` list option.
- **Fix**: Pass `-patches '(<patchName>)'` (or parse `constant/polyMesh` and time-step field files directly).

### [openfoam-polymesh-cells-missing] OpenFOAM `polyMesh` has no `cells` file; NEVER hand-reconstruct cell centers from `owner`/`neighbour`
- **Tool**: OpenFOAM v2412 (`polyMesh`) + PyVista (`POpenFOAMReader`)
- **Symptom**: `FileNotFoundError` when attempting to open `constant/polyMesh/cells`, OR scrambled/blotchy flow-field plots when hand-written `owner`/`neighbour` centroid code mis-indexes faces (e.g., offsetting `neighbour` by `n_internal` silently pulls random `frontAndBack` boundary faces into cell centers).
- **Root Cause**: OpenFOAM stores face-to-cell topology implicitly via `owner` and `neighbour` (both indexing internal faces `0 .. n_internal - 1`), and hand-written parsers frequently introduce silent face-index or Z-filter alignment bugs.
- **Fix**: Never hand-parse `polyMesh` or legacy ASCII VTK files. Use pre-installed `pyvista.POpenFOAMReader` on an empty `<case>/case.foam` marker (`internal = reader.read()["internalMesh"]`, then `internal.cell_centers().points` and `internal.cell_data["U"]`), or run `postProcess -func writeCellCentres -latestTime` so OpenFOAM writes exact cell centers `C`. For plotting, interpolate cell centers onto a regular grid (`scipy.interpolate.griddata`) and use `pcolormesh` (or `tricontourf` only on unique point-interpolated vertices, never duplicated cell vertices with cell-constant values).
<!-- PITFALL_ENTRIES_END -->
