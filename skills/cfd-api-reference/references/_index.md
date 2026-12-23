# CFD Toolchain Reference Index

Read this index first, then open only the domain file(s) relevant to the stage you are working on or debugging. All entries are verified, task-agnostic toolchain contracts for this container.

## CAD & Geometry
- [cadquery-2.8.md](cadquery-2.8.md) — STEP unit scaling between CadQuery 2.8 and Gmsh, and `importStep()` `Workplane` vs. `Shape` accessor contracts.

## Meshing (Gmsh -> OpenFOAM)
- [gmsh-4.15.md](gmsh-4.15.md) — Background size field overrides, `Distance`/`Threshold` scalar `InField` and Python API signatures (incl. `getElements`/`getNodes` counting and `occ.getMass` for curve length), 2D `BoundaryLayer` post-cut curve tags, `Thickness` vs `NbLayers`/`BetaLaw` & tangential sizing, `recombine=True`, `dz` extrusion thickness, and `gmshToFoam` `defaultFaces` validation.

## OpenFOAM v2412 Case Setup & Execution
- [openfoam-v2412-case.md](openfoam-v2412-case.md) — Mandatory `fvSchemes` blocks (`ddtSchemes`, `wallDist`) & `gradSchemes` limiter word order (`cellMDLimited Gauss linear`), steady `simpleFoam` `deltaT 1` (no transient `adjustTimeStep`), `writeControl writeTime` restart safety, `decomposePar` (`scotch`/`simple`, no `metis`, drop single-region `gmshToFoam` `cellZones`), `reconstructPar -latestTime` before reading fields, and case-sensitive `executeControl`/`writeControl` enums (`timeStep`, `writeTime`).

## OpenFOAM v2412 Forces & Post-Processing
- [openfoam-v2412-post.md](openfoam-v2412-post.md) — `forces` `CofR` vs. `origin`/`e1`/`e3`, `forceCoeffs` `rho` key & `Cd(f)`/`Cd(r)` meaning, `wallShearStress` runtime execution & sign convention, `foamToVTK -patches`, and `pyvista.POpenFOAMReader` / `writeCellCentres` (avoiding hand-rolled `polyMesh` parsers).

## Container Python Environment
- [container-python.md](container-python.md) — NumPy 2.x API removals (`np.trapezoid` replacing `np.trapz`).
