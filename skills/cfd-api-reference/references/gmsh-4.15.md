# Gmsh 4.15 Meshing & OpenFOAM Export Pitfalls

Verified, task-agnostic Gmsh 4.15 OCC 2D meshing, boundary-layer extrusion, and `gmshToFoam` pitfalls.

<!-- PITFALL_ENTRIES_START -->
### [gmsh-size-field-ignored] Background mesh size fields ignored near geometry curves
- **Tool**: Gmsh 4.15
- **Symptom**: Modifying `Threshold` / `Box` / `Min` background fields has little or no effect on wall or near-body mesh spacing.
- **Root Cause**: Gmsh defaults `Mesh.MeshSizeExtendFromBoundary=1` and `Mesh.MeshSizeFromPoints=1`, overriding background size fields with boundary/point sizes.
- **Fix**: Set `gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)` and `gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)` before calling `gmsh.model.mesh.generate(...)`.

### [gmsh-python-api-signatures] Gmsh 4.15 Python API naming & return-tuple mismatches
- **Tool**: Gmsh 4.15
- **Symptom**: `Unknown option 'CurvesList' in field ... of type 'Threshold'`, silent `"Unknown Field 0"` warnings making a `Threshold` size field inactive, `AttributeError` on `gmsh.model.mesh.getEntities` / `getElementsForType` / `getNumElements` / `getNumNodes` / `setAsBackgroundMetric` or `gmsh.model.getCurveLength` / `gmsh.model.occ.getCurveLength`, or `ValueError: not enough values to unpack` on `getPhysicalGroups(2)`.
- **Root Cause**: Gmsh 4.15 separates geometry (`gmsh.model.*`) from mesh (`gmsh.model.mesh.*`), has no `getNumElements`/`getNumNodes`/`getCurveLength` helpers, requires a `Distance` field passed as a **scalar** (`setNumber`) to `Threshold.InField` (calling `setNumbers` silently leaves `InField = 0`), and returns 2-tuples `(dim, tag)` from `getPhysicalGroups`.
- **Fix**: Chain `Distance` (`setNumbers(..., "CurvesList", ...)`) -> `Threshold` (`setNumber(..., "InField", dist_id)`); call `setAsBackgroundMesh`, `gmsh.model.getEntities(dim)`, `gmsh.model.mesh.getElementsByType`, compute curve length via `gmsh.model.occ.getMass(1, tag)` (or `getBoundingBox`), count elements/nodes via `sum(len(tags) for tags in gmsh.model.mesh.getElements(dim)[1])` and `len(gmsh.model.mesh.getNodes()[0])`, and unpack `dim, tag` from `getPhysicalGroups(dim)` (using `getPhysicalName(dim, tag)` for the name).

### [gmsh-boundarylayer-post-cut-and-recombine] BoundaryLayer field silently produces no inflation or fails on 3D extrusion
- **Tool**: Gmsh 4.15
- **Symptom**: `Unknown option 'SurfacesList'` / `'FacesList'` on `BoundaryLayer`, `Cannot extrude quadrangles without Recombine`, or generated mesh has no near-wall boundary layer despite adding a `BoundaryLayer` field.
- **Root Cause**: In Gmsh 4.15 `BoundaryLayer` is 2D curve-based (`CurvesList` only); OCC boolean ops (`occ.cut`) invalidate pre-cut curve tags, and quad boundary layers (`Quads=1`) require `recombine=True` during `occ.extrude`.
- **Fix**: Query wall curve tags *after* `occ.cut` + `occ.synchronize()`, pass them to `CurvesList`, and extrude with `occ.extrude(..., numElements=[1], recombine=True)`.

### [gmsh-extrude-defaultfaces] gmshToFoam emits defaultFaces or collapses patches into patch0
- **Tool**: Gmsh 4.15 / OpenFOAM v2412 (`gmshToFoam`)
- **Symptom**: `gmshToFoam` leaves a non-zero `defaultFaces` patch in `constant/polyMesh/boundary` or merges patches into `patch0`, leading to BC mismatches or `checkMesh` failures. Note: `gmshToFoam` may transiently log `Found N undefined faces ... adding to default patch defaultFaces` before repatching; validate the final `constant/polyMesh/boundary` file rather than failing on stdout text alone.
- **Root Cause**: One or more 2D boundary faces of the extruded 3D volume were omitted from 2D `PhysicalGroup` definitions, or a hand-written `.msh` file used inconsistent element/patch tags.
- **Fix**: Extrude natively with `gmsh.model.occ.extrude(..., numElements=[1], recombine=True)`, enumerate all boundary faces via `gmsh.model.getBoundary([(3, v) for v in vol_tags], oriented=False)`, assign every face to a named 2D `PhysicalGroup` and the volume to a 3D `PhysicalGroup`, then run `generate(3)` and `gmsh.write(...)` with `Mesh.MshFileVersion = 2.2`.

### [gmsh-2d-extrude-dz-determinant] Ultra-thin 2D Z-extrusion dz triggers checkMesh cell determinant and aspect-ratio warnings
- **Tool**: Gmsh 4.15 / OpenFOAM v2412 (`checkMesh`)
- **Symptom**: `checkMesh -allGeometry` flags low cell determinants (`< 0.001`) or extreme aspect ratios on large outer-domain cells of a 1-cell Z-extruded 2D mesh.
- **Root Cause**: Setting `dz` orders of magnitude smaller than outer-domain in-plane cell sizes produces flattened cells even though the spanwise Z direction is `empty`.
- **Fix**: Choose `dz` comparable to the characteristic geometry length scale (e.g., `0.1`–`1.0 * Lref`) rather than an orders-of-magnitude thinner slab.

### [gmsh-boundarylayer-sizing-and-thickness] BoundaryLayer `NbLayers` ignored without `BetaLaw=1` and overrides manual edge splits
- **Tool**: Gmsh 4.15
- **Symptom**: Setting `NbLayers` on a `BoundaryLayer` field has no effect (layer count still clips at default `Thickness = 0.01`), or splitting wall curves into short segments fails to control tangential spacing near curved/sharp regions.
- **Root Cause**: In Gmsh 4.15, `NbLayers` applies only when `BetaLaw = 1`; in default geometric progression (`BetaLaw = 0`), inflation stops at `Thickness`. Tangential sizing along wall curves is governed by background size fields rather than geometric fragmentation alone.
- **Fix**: For geometric growth (`BetaLaw = 0`), compute `Thickness = Size * (Ratio**N - 1) / (Ratio - 1)` explicitly (or enable `BetaLaw = 1` with `NbLayers` and `Beta`). Drive tangential wall clustering with `Distance` + `Threshold` background fields (and `Mesh.MeshSizeFromCurvature`) instead of repeatedly fragmenting curves.
<!-- PITFALL_ENTRIES_END -->
