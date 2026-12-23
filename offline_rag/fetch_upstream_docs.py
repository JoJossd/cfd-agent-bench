#!/usr/bin/env python3
"""Download pinned official OpenFOAM v2412 headers and Gmsh texinfo manuals into offline_rag/corpus/."""
from __future__ import annotations

import os
import urllib.error
import urllib.request
from pathlib import Path

CORPUS_DIR = Path(__file__).resolve().parent / "corpus"

OF_BASE = "https://gitlab.com/openfoam/core/openfoam/-/raw/OpenFOAM-v2412"

SOURCES: list[tuple[str, str, str]] = [
    # (lib, relative_dest, url)
    ("openfoam", "openfoam/forceCoeffs.H", f"{OF_BASE}/src/functionObjects/forces/forceCoeffs/forceCoeffs.H"),
    ("openfoam", "openfoam/forces.H", f"{OF_BASE}/src/functionObjects/forces/forces/forces.H"),
    ("openfoam", "openfoam/wallShearStress.H", f"{OF_BASE}/src/functionObjects/field/wallShearStress/wallShearStress.H"),
    ("openfoam", "openfoam/yPlus.H", f"{OF_BASE}/src/functionObjects/field/yPlus/yPlus.H"),
    ("openfoam", "openfoam/sampledPlane.H", f"{OF_BASE}/src/sampling/sampledSurface/sampledPlane/sampledPlane.H"),
    ("openfoam", "openfoam/sampledSurfaces.H", f"{OF_BASE}/src/sampling/sampledSurface/sampledSurfaces/sampledSurfaces.H"),
    ("openfoam", "openfoam/gmshToFoam.C", f"{OF_BASE}/applications/utilities/mesh/conversion/gmshToFoam/gmshToFoam.C"),
    ("openfoam", "openfoam/checkMesh.C", f"{OF_BASE}/applications/utilities/mesh/manipulation/checkMesh/checkMesh.C"),
    ("openfoam", "openfoam/simpleFoam.C", f"{OF_BASE}/applications/solvers/incompressible/simpleFoam/simpleFoam.C"),
    ("openfoam", "openfoam/kOmegaSST.H", f"{OF_BASE}/src/TurbulenceModels/turbulenceModels/RAS/kOmegaSST/kOmegaSST.H"),
    ("openfoam", "openfoam/kOmegaSSTBase.H", f"{OF_BASE}/src/TurbulenceModels/turbulenceModels/Base/kOmegaSST/kOmegaSSTBase.H"),
    ("openfoam", "openfoam/nutUSpaldingWallFunction.H", f"{OF_BASE}/src/TurbulenceModels/turbulenceModels/derivedFvPatchFields/wallFunctions/nutWallFunctions/nutUSpaldingWallFunction/nutUSpaldingWallFunctionFvPatchScalarField.H"),
    ("openfoam", "openfoam/omegaWallFunction.H", f"{OF_BASE}/src/TurbulenceModels/turbulenceModels/derivedFvPatchFields/wallFunctions/omegaWallFunctions/omegaWallFunction/omegaWallFunctionFvPatchScalarField.H"),
    ("openfoam", "openfoam/kqRWallFunction.H", f"{OF_BASE}/src/TurbulenceModels/turbulenceModels/derivedFvPatchFields/wallFunctions/kqRWallFunctions/kqRWallFunction/kqRWallFunctionFvPatchField.H"),
    ("openfoam", "openfoam/freestreamVelocity.H", f"{OF_BASE}/src/finiteVolume/fields/fvPatchFields/derived/freestreamVelocity/freestreamVelocityFvPatchVectorField.H"),
    ("openfoam", "openfoam/freestreamPressure.H", f"{OF_BASE}/src/finiteVolume/fields/fvPatchFields/derived/freestreamPressure/freestreamPressureFvPatchScalarField.H"),
    ("openfoam", "openfoam/inletOutlet.H", f"{OF_BASE}/src/finiteVolume/fields/fvPatchFields/derived/inletOutlet/inletOutletFvPatchField.H"),
    ("openfoam", "openfoam/totalPressure.H", f"{OF_BASE}/src/finiteVolume/fields/fvPatchFields/derived/totalPressure/totalPressureFvPatchScalarField.H"),
    ("openfoam", "openfoam/decomposeParDict.H", f"{OF_BASE}/src/parallel/decompose/decompositionMethods/decompositionMethod/decompositionMethod.H"),
    # Gmsh official plain-text manual directly from gmsh.info
    ("gmsh", "gmsh/gmsh_manual.txt", "https://gmsh.info/doc/texinfo/gmsh.txt"),
]


def main() -> None:
    ok, fail = 0, 0
    for lib, rel, url in SOURCES:
        dst = CORPUS_DIR / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "cfd-agent-bench-doc-builder/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            head = data[:200].lstrip().lower()
            if head.startswith(b"<!doctype html") or head.startswith(b"<html"):
                raise ValueError("Received HTML page instead of plain-text/source doc")
            dst.write_bytes(data)
            print(f"OK   [{lib:8s}] {rel:42s} ({len(data):7d} bytes)")
            ok += 1
        except Exception as e:
            print(f"FAIL [{lib:8s}] {rel:42s} -> {e}")
            fail += 1
    print(f"\nDone: {ok} downloaded, {fail} failed.")


if __name__ == "__main__":
    main()
