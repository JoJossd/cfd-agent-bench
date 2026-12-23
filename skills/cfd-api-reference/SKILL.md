---
name: cfd-api-reference
description: Exact API syntax reference and general toolchain contracts for CadQuery 2.8 (OpenCASCADE), Gmsh 4.15 OCC 2D meshing, and OpenFOAM v2412 (ESI) inside this container, plus documentation lookup rules.
---

# CFD Toolchain API Reference (Container Exact Versions)

Use this reference to avoid version/API mismatches across 2D CAD -> Gmsh -> OpenFOAM workflows. Whenever an API or dictionary key is uncertain, verify it via `python -c "import inspect, ..."` or the offline `cfd_docs` MCP (`search_docs` -> `read_doc`).

## 1. CadQuery 2.8 (OpenCASCADE / OCCT)

- **Build 2D closed spline wire (multi-edge pattern preserves exact corner/tip vertices in Gmsh)**:
  ```python
  import cadquery as cq
  e1 = cq.Edge.makeSpline([cq.Vector(float(x), float(y), 0.0) for x, y in curve1_pts])
  e2 = cq.Edge.makeSpline([cq.Vector(float(x), float(y), 0.0) for x, y in curve2_pts])
  wire = cq.Wire.assembleEdges([e1, e2])
  face = cq.Face.makeFromWires(wire)
  cq.exporters.export(face, "geometry.step")
  cq.exporters.export(cq.Workplane("XY").add(face), "geometry.svg")
  ```
- **Multi-body 2D STEP assembly**: `compound = cq.Compound.makeCompound([face1, face2])` -> `cq.exporters.export(compound, "assembly.step")`.
- **STEP unit contract (CadQuery <-> Gmsh)**:
  - Keep default export/import units (`cq.exporters.export(shape, path)` without `unit="M"`). CadQuery writes raw numeric coordinates with default `MM` metadata, which matches `cq.importers.importStep` and `gmsh.model.occ.importShapes` 1:1. Overriding `unit="M"` without matching Gmsh `Geometry.OCCTargetUnit` scales imported geometry by 1000x.
- **Inspecting STEP geometry**:
  - `shape = cq.importers.importStep("geometry.step")`
  - `wire = shape.wires().vals()[0]`
  - `wire.IsClosed()` (bool), `wire.Length()` (float)
  - `pt = wire.positionAt(u)` takes **normalized** parameter `u` in `[0.0, 1.0]` and returns `cq.Vector` with `.x`, `.y`, `.z` (do NOT mix with raw OCCT curve parameters or `gp_Pnt.X()`).
  - Note: `Wire`/`Edge` do **not** have `.discretize()` or `.makeSpline()`. Use `cq.Edge.makeSpline(...)` and `wire.positionAt(u)`.

## 2. Gmsh 4.15 Python API (OCC Kernel -> OpenFOAM 2D)

- **Stay in the OCC kernel when importing `.step`**:
  ```python
  gmsh.initialize()
  imported = gmsh.model.occ.importShapes("geometry.step")
  gmsh.model.occ.synchronize()
  dom = gmsh.model.occ.addRectangle(xmin, ymin, 0.0, xmax - xmin, ymax - ymin)
  cut_out, _ = gmsh.model.occ.cut([(2, dom)], [e for e in imported if e[0] == 2])
  gmsh.model.occ.synchronize()
  fluid_surf = cut_out[0][1]
  ```
- **2D `BoundaryLayer` field (for wall-bounded flows / sharp corners)**:
  - Use `gmsh.model.mesh.field.setNumbers` (plural!) for list options (`CurvesList`, `FanPointsList`, `FanPointsSizesList`):
    ```python
    bl = gmsh.model.mesh.field.add("BoundaryLayer")
    gmsh.model.mesh.field.setNumbers(bl, "CurvesList", wall_curves)
    gmsh.model.mesh.field.setNumber(bl, "Size", first_layer_height)
    gmsh.model.mesh.field.setNumber(bl, "Ratio", growth_ratio)
    gmsh.model.mesh.field.setNumber(bl, "Thickness", bl_thickness)
    gmsh.model.mesh.field.setNumber(bl, "Quads", 1)
    # Optional fan at sharp vertices:
    gmsh.model.mesh.field.setNumbers(bl, "FanPointsList", sharp_point_tags)
    gmsh.model.mesh.field.setNumbers(bl, "FanPointsSizesList", [n_fan] * len(sharp_point_tags))
    gmsh.model.mesh.field.setAsBoundaryLayer(bl)
    ```
- **Mesh size fields (`Threshold` vs `Box` in Gmsh 4.15) & field activation**:
  - `Threshold` uses scalar `InField` (via `setNumber`, NOT `setNumbers`), `SizeMin`, `SizeMax`, `DistMin`, `DistMax` (NOT `VIn`/`VOut` or legacy `LcMin`/`LcMax`).
  - `Box` uses `VIn`, `VOut`, `XMin`, `XMax`, `YMin`, `YMax`, `Thickness`.
  - Disable default boundary/point size overrides so background size fields take effect:
    ```python
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 1)
    ```
- **Single-cell Z extrusion for OpenFOAM 2D (NEVER hand-write `.msh` files or custom O-grid/Z-extrusion writers)**:
  - Always use `gmsh.model.occ.extrude(..., numElements=[1], recombine=True)` (NOT `geo.extrude`, `mesh.extrude`, or manual `.msh` writers).
  - Enumerate and classify **every** 2D boundary surface of the extruded volume via `gmsh.model.getBoundary([(3, v) for v in vol_tags], oriented=False)` into named 2D physical groups (zero `defaultFaces` in `gmshToFoam`), add the 3D fluid volume group, then generate 3D mesh and export MSH v2.2 with `gmsh.write`:
    ```python
    ext = gmsh.model.occ.extrude([(2, fluid_surf)], 0.0, 0.0, dz, numElements=[1], recombine=True)
    gmsh.model.occ.synchronize()
    vol_tags = [e[1] for e in ext if e[0] == 3]
    front_back, wall_surfs, outer_surfs = [], [], []
    for dim, stag in gmsh.model.getBoundary([(3, v) for v in vol_tags], oriented=False):
        if dim != 2:
            continue
        xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(2, stag)
        if abs(zmax - zmin) < 1e-6:  # z=0 or z=dz cap face
            front_back.append(stag)
        elif ...:                    # match outer domain bbox (inlet/outlet/farfield)
            outer_surfs.append(stag)
        else:                        # internal solid wall surfaces
            wall_surfs.append(stag)
    gmsh.model.addPhysicalGroup(3, vol_tags, name="fluid")
    gmsh.model.addPhysicalGroup(2, front_back, name="frontAndBack")
    gmsh.model.addPhysicalGroup(2, wall_surfs, name="wall_patch")   # use task patch name(s)
    gmsh.model.addPhysicalGroup(2, outer_surfs, name="outer_patch") # or split inlet/outlet/topBottom
    gmsh.model.mesh.generate(3)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.write("mesh.msh")
    ```

## 3. OpenFOAM v2412 (ESI/OpenCFD)

- **2D Mesh conversion**: Run `gmshToFoam mesh.msh`, verify patch types in `constant/polyMesh/boundary` match your boundary conditions, then run standard `checkMesh` (`Mesh OK` required; do not over-iterate trying to clear secondary `-allGeometry`/`-allTopology` low-weight or determinant warnings on high-aspect-ratio boundary-layer cells once standard `checkMesh` reports `Mesh OK`).
- **Parallel run (8 cores available)**: `decomposePar -force` -> `mpirun -np 8 simpleFoam -parallel` -> `reconstructPar -latestTime` (`OMPI_ALLOW_RUN_AS_ROOT=1` is already configured).
  - Ensure every `0/` field header uses the exact OpenFOAM class (`volScalarField` for `p`/`k`/`omega`/`nut`, `volVectorField` for `U`); otherwise `decomposePar` silently skips decomposing `0/`.
  - Prefer running solver commands synchronously inside your Python driver (`subprocess.run`) rather than backgrounding with `nohup` + `sleep` polling loops.
- **Boundary condition & solver syntax hygiene**:
  - Verify required BC dictionary entries before long parallel runs (e.g., `freestreamVelocity` and `freestreamPressure` require `freestreamValue`; check headers via `cfd_docs` when unsure).
  - Standard v2412 wall-function BC names for two-equation models: `kqRWallFunction` (`0/k`), `omegaWallFunction` (`0/omega`), `nutUSpaldingWallFunction` (`0/nut`), `noSlip` (`0/U`), `zeroGradient` (`0/p`).
  - For steady `simpleFoam` cases, `SIMPLE.residualControl` in `system/fvSolution` provides early-stop control (not applicable to transient solvers):
    ```cpp
    SIMPLE
    {
        nNonOrthogonalCorrectors 1;
        consistent               yes;
        residualControl
        {
            p               1e-5;
            U               1e-5;
            "(k|omega)"     1e-5;
        }
    }
    ```
- **`forceCoeffs` output schema in v2412**:
  - `postProcessing/forceCoeffs/0/coefficient.dat` header in v2412 is:
    `# Time  Cd  Cd(f)  Cd(r)  Cl  Cl(f)  Cl(r)  CmPitch  ...`
    Always parse column indices dynamically from the `# Time` header line (`Cd` is col 1, `Cl` is col 4, `CmPitch` is col 7).
- **`surfaces` cuttingPlane syntax in v2412**:
  - `planeType pointAndNormal;` requires nested `pointAndNormalDict { point (0 0 zMid); normal (0 0 1); }`.
- **Field reading & 2D flow-field visualization (NEVER hand-parse `polyMesh` `owner`/`neighbour`/`faces` or raw legacy VTK)**:
  - `pyvista` (with VTK `POpenFOAMReader`) and `meshio` are pre-installed in `/opt/venv`. Read OpenFOAM volume & patch fields directly via `pyvista.POpenFOAMReader` (or run `postProcess -func writeCellCentres -latestTime` if you only need cell centers `C`):
    ```python
    from pathlib import Path
    import numpy as np
    import pyvista as pv

    foam_marker = Path(case_dir) / "case.foam"
    foam_marker.touch(exist_ok=True)
    reader = pv.POpenFOAMReader(str(foam_marker))
    reader.set_active_time_value(reader.time_values[-1])
    reader.cell_to_point_creation = True
    mb = reader.read()
    internal = mb["internalMesh"]
    cc = np.asarray(internal.cell_centers().points)  # (n_cells, 3)
    U = np.asarray(internal.cell_data["U"])          # (n_cells, 3), exact 1:1 alignment with cc
    ```
  - For 2D flow-field plots, interpolate `(cc[:, 0], cc[:, 1], |U|)` onto a regular grid with `scipy.interpolate.griddata` (masking solid wall interiors) and render with `ax.pcolormesh(..., shading="gouraud")` or high-level `contourf` (>= 48 levels). NEVER pass duplicated cell vertices with piecewise-constant cell values into `ax.tricontourf(x, y, z)` without a clean triangle connectivity array.

## 4. Documentation Lookup & Known Pitfalls

- **Curated pitfalls (read-only wiki)**: Start with `references/_index.md` in this skill directory, then read only the domain file(s) matching the stage you are building or debugging (`cadquery-2.8.md`, `gmsh-4.15.md`, `openfoam-v2412-case.md`, `openfoam-v2412-post.md`, `container-python.md`).
- **Primary docs (offline, instant, exact container versions)**: Use the `cfd_docs` MCP (`search_docs` -> `read_doc`, or CLI `/opt/venv/bin/python /opt/docs/cfd_docs.py search "<keywords>" --lib openfoam|gmsh|cadquery`) to check OpenFOAM v2412 headers (`forceCoeffs.H`, `gmshToFoam.C`, `wallShearStress.H`, `yPlus.H`, wall functions, BCs), the official Gmsh manual (`BoundaryLayer` & sizing fields, OCC extrusion, physical groups), and installed CadQuery 2.8 / Gmsh 4.15 Python API signatures. Always verify OpenFOAM dictionary keys and Gmsh API options here before guessing.
