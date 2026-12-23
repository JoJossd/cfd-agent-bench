# CadQuery 2.8 Pitfalls & Contracts

Verified, task-agnostic CadQuery 2.8 (OpenCASCADE) toolchain pitfalls.

<!-- PITFALL_ENTRIES_START -->
### [cadquery-step-default-units] STEP export unit override scales geometry by 1000x in Gmsh
- **Tool**: CadQuery 2.8 / Gmsh 4.15
- **Symptom**: Importing a CadQuery-exported STEP file into Gmsh yields coordinates scaled by 1000x, breaking domain boolean cuts and geometry checks.
- **Root Cause**: `cq.exporters.export` writes raw coordinates with default `MM` metadata, matching `cq.importers.importStep` and `gmsh.model.occ.importShapes` 1:1. Passing `unit="M"` causes Gmsh to convert meters to millimeters (1000x).
- **Fix**: Keep default STEP export/import units in both CadQuery and Gmsh unless you explicitly configure matching `Geometry.OCCTargetUnit`.

### [cadquery-importstep-workplane-wrapper] importStep returns Workplane; OCCT-style .Faces()/.Wires() require .vals()[0]
- **Tool**: CadQuery 2.8
- **Symptom**: `AttributeError: 'Workplane' object has no attribute 'Faces'. Did you mean: 'faces'?`
- **Root Cause**: `cq.importers.importStep()` returns a `Workplane` (which exposes lowercase fluent selectors like `.faces()`/`.wires()`), not a raw `Shape`. OCCT-style capitalized accessors (`.Faces()`, `.Wires()`, `.Edges()`) only exist on the underlying `Shape`.
- **Fix**: Either use Workplane selectors (`shape.faces().vals()`, `shape.wires().vals()[0]`) or unwrap via `shape.vals()[0]` before calling `.Faces()`/`.Wires()`.
<!-- PITFALL_ENTRIES_END -->
