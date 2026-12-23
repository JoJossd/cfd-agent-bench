#!/opt/venv/bin/python
"""
Oracle closed-loop 2D NACA 4-digit airfoil optimization pipeline:
CadQuery (OpenCASCADE CAD) -> Gmsh (2D boundary-layer mesh) -> OpenFOAM (simpleFoam)
-> Flow-field diagnostics (Cp, Cf, drag split, separation) -> Iterative redesign -> Demo plots.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cadquery as cq
import gmsh
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np


SPECS_PATH = Path("/app/specs.json")
WORK_DIR = Path("/app/work")
OUTPUT_DIR = Path("/app/output")
NPROCS = min(8, os.cpu_count() or 4)


def run_cmd(cmd: list[str], cwd: Path, log_file: Path | None = None) -> str:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if log_file is not None:
        log_file.write_text(proc.stdout)
    if proc.returncode != 0:
        tail = "\n".join(proc.stdout.splitlines()[-40:])
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{tail}")
    return proc.stdout


def format_naca_code(m: float, p: float, t: float) -> str:
    d1 = int(round(m * 100))
    d2 = int(round(p * 10)) if d1 > 0 else 0
    d34 = int(round(t * 100))
    return f"{d1:d}{d2:d}{d34:02d}"


def naca4_coordinates(
    m: float, p: float, t: float, chord: float = 1.0, n_pts: int = 100
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate classic NACA 4-digit upper and lower coordinates with closed trailing edge."""
    beta = np.linspace(0.0, math.pi, n_pts)
    x = 0.5 * (1.0 - np.cos(beta))

    # Classic closed trailing-edge NACA 4-digit thickness (-0.1036)
    yt = 5.0 * t * (
        0.2969 * np.sqrt(np.clip(x, 0.0, 1.0))
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1036 * x**4
    )
    yt[0] = 0.0
    yt[-1] = 0.0

    yc = np.zeros_like(x)
    dyc_dx = np.zeros_like(x)
    if m > 1e-6 and p > 1e-6:
        front = x < p
        back = ~front
        yc[front] = (m / p**2) * (2.0 * p * x[front] - x[front] ** 2)
        dyc_dx[front] = (2.0 * m / p**2) * (p - x[front])
        yc[back] = (m / (1.0 - p) ** 2) * (
            (1.0 - 2.0 * p) + 2.0 * p * x[back] - x[back] ** 2
        )
        dyc_dx[back] = (2.0 * m / (1.0 - p) ** 2) * (p - x[back])

    theta = np.arctan(dyc_dx)
    xu = (x - yt * np.sin(theta)) * chord
    yu = (yc + yt * np.cos(theta)) * chord
    xl = (x + yt * np.sin(theta)) * chord
    yl = (yc - yt * np.cos(theta)) * chord

    xu[0], yu[0] = 0.0, 0.0
    xl[0], yl[0] = 0.0, 0.0
    xu[-1], yu[-1] = chord, 0.0
    xl[-1], yl[-1] = chord, 0.0
    return xu, yu, xl, yl


def generate_cad(
    m: float, p: float, t: float, chord: float, out_dir: Path
) -> tuple[Path, Path, dict[str, np.ndarray]]:
    """Build smooth 2D 2-spline airfoil CAD in CadQuery (OpenCASCADE) and export STEP + SVG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    xu, yu, xl, yl = naca4_coordinates(m, p, t, chord=chord, n_pts=90)

    # Two B-spline edges meeting cleanly at LE (0,0) and TE (chord,0) so Gmsh sees exact TE vertex
    e_upper = cq.Edge.makeSpline([cq.Vector(float(a), float(b), 0.0) for a, b in zip(xu, yu)])
    e_lower = cq.Edge.makeSpline(
        [cq.Vector(float(a), float(b), 0.0) for a, b in zip(xl[::-1], yl[::-1])]
    )
    wire = cq.Wire.assembleEdges([e_upper, e_lower])
    face = cq.Face.makeFromWires(wire)

    step_path = out_dir / "airfoil.step"
    svg_path = out_dir / "airfoil.svg"
    cq.exporters.export(face, str(step_path))
    cq.exporters.export(
        cq.Workplane("XY").add(face),
        str(svg_path),
        opt={"width": 800, "height": 300, "marginLeft": 20, "marginTop": 20, "showAxes": False},
    )
    return step_path, svg_path, {"xu": xu, "yu": yu, "xl": xl, "yl": yl}


def generate_mesh(step_path: Path, msh_path: Path, chord: float = 1.0) -> None:
    """Import CadQuery STEP in Gmsh, build 2D boundary-layer + wake-refined C/box mesh, extrude 1 cell."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.add("airfoil_2d")

        imported = gmsh.model.occ.importShapes(str(step_path))
        gmsh.model.occ.synchronize()
        airfoil_surfs = [e for e in imported if e[0] == 2]
        if not airfoil_surfs:
            raise RuntimeError("No 2D surface imported from STEP file.")

        # Farfield rectangle: 10c upstream, 20c downstream, +/-10c vertical
        xmin, xmax = -10.0 * chord, 20.0 * chord
        ymin, ymax = -10.0 * chord, 10.0 * chord
        domain_tag = gmsh.model.occ.addRectangle(xmin, ymin, 0.0, xmax - xmin, ymax - ymin)

        cut_out, _ = gmsh.model.occ.cut([(2, domain_tag)], airfoil_surfs)
        gmsh.model.occ.synchronize()
        fluid_surf = cut_out[0][1]

        # Identify outer boundary curves vs airfoil curves by bounding box
        outer_curves: dict[str, list[int]] = {"inlet": [], "outlet": [], "top": [], "bottom": []}
        airfoil_curves: list[int] = []
        airfoil_points: set[int] = set()

        for dim, ctag in gmsh.model.getEntities(1):
            bx0, by0, _, bx1, by1, _ = gmsh.model.getBoundingBox(dim, ctag)
            eps = 1e-2
            if abs(bx0 - xmin) < eps and abs(bx1 - xmin) < eps:
                outer_curves["inlet"].append(ctag)
            elif abs(bx0 - xmax) < eps and abs(bx1 - xmax) < eps:
                outer_curves["outlet"].append(ctag)
            elif abs(by0 - ymax) < eps and abs(by1 - ymax) < eps:
                outer_curves["top"].append(ctag)
            elif abs(by0 - ymin) < eps and abs(by1 - ymin) < eps:
                outer_curves["bottom"].append(ctag)
            else:
                airfoil_curves.append(ctag)
                pts = gmsh.model.getBoundary([(1, ctag)], oriented=False)
                for _, ptag in pts:
                    airfoil_points.add(ptag)

        if not airfoil_curves:
            raise RuntimeError("Failed to identify airfoil boundary curves in Gmsh.")

        # Identify trailing-edge point (highest x) for BoundaryLayer fan
        te_pt = None
        te_x = -1e9
        for ptag in airfoil_points:
            px, py, _ = gmsh.model.getValue(0, ptag, [])
            if px > te_x:
                te_x = px
                te_pt = ptag

        # Mesh sizing fields:
        # 1) Fine boundary layer around airfoil (quads, ~15 layers, y+ ~ 10-25 for blended kOmegaSST)
        bl_field = gmsh.model.mesh.field.add("BoundaryLayer")
        gmsh.model.mesh.field.setNumbers(bl_field, "CurvesList", airfoil_curves)
        gmsh.model.mesh.field.setNumber(bl_field, "Size", 3.0e-4 * chord)
        gmsh.model.mesh.field.setNumber(bl_field, "Ratio", 1.20)
        gmsh.model.mesh.field.setNumber(bl_field, "Thickness", 0.025 * chord)
        gmsh.model.mesh.field.setNumber(bl_field, "Quads", 1)
        if te_pt is not None:
            gmsh.model.mesh.field.setNumbers(bl_field, "FanPointsList", [te_pt])
            gmsh.model.mesh.field.setNumbers(bl_field, "FanPointsSizesList", [16])
        gmsh.model.mesh.field.setAsBoundaryLayer(bl_field)

        # 2) Distance + Threshold around airfoil surface
        dist_field = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(dist_field, "CurvesList", airfoil_curves)
        gmsh.model.mesh.field.setNumber(dist_field, "Sampling", 300)

        thresh_field = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(thresh_field, "InField", dist_field)
        gmsh.model.mesh.field.setNumber(thresh_field, "SizeMin", 0.006 * chord)
        gmsh.model.mesh.field.setNumber(thresh_field, "SizeMax", 0.9 * chord)
        gmsh.model.mesh.field.setNumber(thresh_field, "DistMin", 0.03 * chord)
        gmsh.model.mesh.field.setNumber(thresh_field, "DistMax", 8.0 * chord)

        # 3) Wake refinement box downstream of airfoil
        wake_field = gmsh.model.mesh.field.add("Box")
        gmsh.model.mesh.field.setNumber(wake_field, "VIn", 0.03 * chord)
        gmsh.model.mesh.field.setNumber(wake_field, "VOut", 0.9 * chord)
        gmsh.model.mesh.field.setNumber(wake_field, "XMin", -0.2 * chord)
        gmsh.model.mesh.field.setNumber(wake_field, "XMax", 5.0 * chord)
        gmsh.model.mesh.field.setNumber(wake_field, "YMin", -0.5 * chord)
        gmsh.model.mesh.field.setNumber(wake_field, "YMax", 0.9 * chord)
        gmsh.model.mesh.field.setNumber(wake_field, "Thickness", 1.5 * chord)

        min_field = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(min_field, "FieldsList", [thresh_field, wake_field])
        gmsh.model.mesh.field.setAsBackgroundMesh(min_field)

        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 1)
        gmsh.option.setNumber("Mesh.MinimumElementsPerTwoPi", 45)
        gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay
        gmsh.option.setNumber("Mesh.Smoothing", 15)

        # Extrude 2D surface 1 layer in Z for OpenFOAM 2D (must use OCC kernel to match imported STEP)
        dz = 0.1 * chord
        ext = gmsh.model.occ.extrude(
            [(2, fluid_surf)], 0.0, 0.0, dz, numElements=[1], recombine=True
        )
        gmsh.model.occ.synchronize()

        vol_tags = [e[1] for e in ext if e[0] == 3]
        if not vol_tags:
            raise RuntimeError(f"OCC extrude produced no volume: {ext}")

        # Classify all boundary surfaces of the extruded 3D fluid volume by bounding box
        all_surfs = gmsh.model.getBoundary([(3, v) for v in vol_tags], oriented=False)
        front_back_surfs, inlet_surfs, outlet_surfs, airfoil_patch_surfs = [], [], [], []
        eps = 1e-2
        for dim, stag in all_surfs:
            if dim != 2:
                continue
            bx0, by0, bz0, bx1, by1, bz1 = gmsh.model.getBoundingBox(dim, stag)
            if (abs(bz0) < eps and abs(bz1) < eps) or (abs(bz0 - dz) < eps and abs(bz1 - dz) < eps):
                front_back_surfs.append(stag)
            elif (
                (abs(bx0 - xmin) < eps and abs(bx1 - xmin) < eps)
                or (abs(by0 - ymin) < eps and abs(by1 - ymin) < eps)
                or (abs(by0 - ymax) < eps and abs(by1 - ymax) < eps)
            ):
                inlet_surfs.append(stag)
            elif abs(bx0 - xmax) < eps and abs(bx1 - xmax) < eps:
                outlet_surfs.append(stag)
            else:
                airfoil_patch_surfs.append(stag)

        gmsh.model.addPhysicalGroup(3, vol_tags, name="fluid")
        gmsh.model.addPhysicalGroup(2, front_back_surfs, name="frontAndBack")
        gmsh.model.addPhysicalGroup(2, inlet_surfs, name="inlet")
        gmsh.model.addPhysicalGroup(2, outlet_surfs, name="outlet")
        gmsh.model.addPhysicalGroup(2, airfoil_patch_surfs, name="airfoil")

        gmsh.model.mesh.generate(3)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.write(str(msh_path))
    finally:
        gmsh.finalize()


def write_openfoam_case(case_dir: Path, specs: dict[str, Any], nprocs: int) -> None:
    """Create complete OpenFOAM v2412 simpleFoam + kOmegaSST case dictionaries."""
    flow = specs["flow_conditions"]
    u_inf = float(flow["u_inf_m_s"])
    nu = float(flow["nu_m2_s"])
    rho = float(flow["rho_kg_m3"])
    chord = float(flow["chord_m"])
    alpha_rad = math.radians(float(flow["alpha_deg"]))

    ux = u_inf * math.cos(alpha_rad)
    uy = u_inf * math.sin(alpha_rad)
    lift_x, lift_y = -math.sin(alpha_rad), math.cos(alpha_rad)
    drag_x, drag_y = math.cos(alpha_rad), math.sin(alpha_rad)

    # Freestream turbulence for external airfoil (TI ~ 0.1%, nut/nu ~ 0.2)
    tu = 0.001
    k_inf = 1.5 * (u_inf * tu) ** 2
    omega_inf = 5.0 * u_inf / chord
    nut_inf = k_inf / omega_inf

    (case_dir / "0").mkdir(parents=True, exist_ok=True)
    (case_dir / "constant").mkdir(parents=True, exist_ok=True)
    (case_dir / "system").mkdir(parents=True, exist_ok=True)

    header = lambda cls, obj: f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       {cls};
    object      {obj};
}}
"""

    (case_dir / "0" / "U").write_text(
        header("volVectorField", "U")
        + f"""
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform ({ux:.6f} {uy:.6f} 0);

boundaryField
{{
    inlet
    {{
        type            freestreamVelocity;
        freestreamValue uniform ({ux:.6f} {uy:.6f} 0);
        value           uniform ({ux:.6f} {uy:.6f} 0);
    }}
    outlet
    {{
        type            freestreamVelocity;
        freestreamValue uniform ({ux:.6f} {uy:.6f} 0);
        value           uniform ({ux:.6f} {uy:.6f} 0);
    }}
    airfoil
    {{
        type            noSlip;
    }}
    frontAndBack
    {{
        type            empty;
    }}
}}
"""
    )

    (case_dir / "0" / "p").write_text(
        header("volScalarField", "p")
        + """
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;

boundaryField
{
    inlet
    {
        type            freestreamPressure;
        freestreamValue uniform 0;
        value           uniform 0;
    }
    outlet
    {
        type            freestreamPressure;
        freestreamValue uniform 0;
        value           uniform 0;
    }
    airfoil
    {
        type            zeroGradient;
    }
    frontAndBack
    {
        type            empty;
    }
}
"""
    )

    (case_dir / "0" / "k").write_text(
        header("volScalarField", "k")
        + f"""
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform {k_inf:.6e};

boundaryField
{{
    inlet
    {{
        type            inletOutlet;
        inletValue      uniform {k_inf:.6e};
        value           uniform {k_inf:.6e};
    }}
    outlet
    {{
        type            inletOutlet;
        inletValue      uniform {k_inf:.6e};
        value           uniform {k_inf:.6e};
    }}
    airfoil
    {{
        type            kqRWallFunction;
        value           uniform {k_inf:.6e};
    }}
    frontAndBack
    {{
        type            empty;
    }}
}}
"""
    )

    (case_dir / "0" / "omega").write_text(
        header("volScalarField", "omega")
        + f"""
dimensions      [0 0 -1 0 0 0 0];
internalField   uniform {omega_inf:.6e};

boundaryField
{{
    inlet
    {{
        type            inletOutlet;
        inletValue      uniform {omega_inf:.6e};
        value           uniform {omega_inf:.6e};
    }}
    outlet
    {{
        type            inletOutlet;
        inletValue      uniform {omega_inf:.6e};
        value           uniform {omega_inf:.6e};
    }}
    airfoil
    {{
        type            omegaWallFunction;
        value           uniform {omega_inf:.6e};
    }}
    frontAndBack
    {{
        type            empty;
    }}
}}
"""
    )

    (case_dir / "0" / "nut").write_text(
        header("volScalarField", "nut")
        + f"""
dimensions      [0 2 -1 0 0 0 0];
internalField   uniform {nut_inf:.6e};

boundaryField
{{
    inlet
    {{
        type            calculated;
        value           uniform {nut_inf:.6e};
    }}
    outlet
    {{
        type            calculated;
        value           uniform {nut_inf:.6e};
    }}
    airfoil
    {{
        type            nutUSpaldingWallFunction;
        value           uniform 0;
    }}
    frontAndBack
    {{
        type            empty;
    }}
}}
"""
    )

    (case_dir / "constant" / "transportProperties").write_text(
        header("dictionary", "transportProperties")
        + f"""
transportModel  Newtonian;
nu              [0 2 -1 0 0 0 0] {nu:.6e};
"""
    )

    (case_dir / "constant" / "turbulenceProperties").write_text(
        header("dictionary", "turbulenceProperties")
        + """
simulationType  RAS;
RAS
{
    RASModel        kOmegaSST;
    turbulence      on;
    printCoeffs     on;
}
"""
    )

    dz = 0.1 * chord
    aref = chord * dz

    (case_dir / "system" / "controlDict").write_text(
        header("dictionary", "controlDict")
        + f"""
application     simpleFoam;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         2000;
deltaT          1;
writeControl    timeStep;
writeInterval   2000;
purgeWrite      2;
writeFormat     ascii;
writePrecision  8;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;

functions
{{
    forceCoeffs
    {{
        type            forceCoeffs;
        libs            (forces);
        writeControl    timeStep;
        writeInterval   1;
        patches         (airfoil);
        rho             rhoInf;
        rhoInf          {rho};
        liftDir         ({lift_x:.8f} {lift_y:.8f} 0);
        dragDir         ({drag_x:.8f} {drag_y:.8f} 0);
        CofR            ({0.25 * chord:.4f} 0 0);
        pitchAxis       (0 0 1);
        magUInf         {u_inf:.6f};
        lRef            {chord:.6f};
        Aref            {aref:.6f};
    }}

    forces
    {{
        type            forces;
        libs            (forces);
        writeControl    timeStep;
        writeInterval   10;
        patches         (airfoil);
        rho             rhoInf;
        rhoInf          {rho};
        CofR            ({0.25 * chord:.4f} 0 0);
    }}

    wallShearStress
    {{
        type            wallShearStress;
        libs            (fieldFunctionObjects);
        writeControl    writeTime;
        patches         (airfoil);
    }}

    yPlus
    {{
        type            yPlus;
        libs            (fieldFunctionObjects);
        writeControl    writeTime;
    }}

    airfoilSurface
    {{
        type            surfaces;
        libs            (sampling);
        writeControl    writeTime;
        surfaceFormat   raw;
        fields          (p wallShearStress);
        interpolationScheme cell;
        surfaces
        {{
            airfoilPatch
            {{
                type        patch;
                patches     (airfoil);
                triangulate false;
            }}
        }}
    }}

    midPlane
    {{
        type            surfaces;
        libs            (sampling);
        writeControl    writeTime;
        surfaceFormat   raw;
        fields          (U p);
        interpolationScheme cellPoint;
        surfaces
        {{
            zMid
            {{
                type        cuttingPlane;
                planeType   pointAndNormal;
                pointAndNormalDict
                {{
                    point   (0 0 {0.5 * dz:.5f});
                    normal  (0 0 1);
                }}
                interpolate true;
            }}
        }}
    }}
}}
"""
    )

    (case_dir / "system" / "fvSchemes").write_text(
        header("dictionary", "fvSchemes")
        + """
ddtSchemes
{
    default         steadyState;
}
gradSchemes
{
    default         cellLimited Gauss linear 1;
    grad(U)         cellLimited Gauss linear 1;
}
divSchemes
{
    default                         none;
    div(phi,U)                      bounded Gauss linearUpwind grad(U);
    div(phi,k)                      bounded Gauss limitedLinear 1;
    div(phi,omega)                  bounded Gauss limitedLinear 1;
    div((nuEff*dev2(T(grad(U)))))   Gauss linear;
}
laplacianSchemes
{
    default         Gauss linear limited corrected 0.5;
}
interpolationSchemes
{
    default         linear;
}
snGradSchemes
{
    default         limited corrected 0.5;
}
wallDist
{
    method          meshWave;
}
"""
    )

    (case_dir / "system" / "fvSolution").write_text(
        header("dictionary", "fvSolution")
        + """
solvers
{
    p
    {
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       1e-7;
        relTol          0.01;
    }
    "(U|k|omega)"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-8;
        relTol          0.05;
    }
}

SIMPLE
{
    nNonOrthogonalCorrectors 2;
    consistent      yes;
    residualControl
    {
        p               5e-5;
        U               5e-5;
        "(k|omega)"     5e-5;
    }
}

relaxationFactors
{
    fields
    {
        p               0.3;
    }
    equations
    {
        U               0.7;
        k               0.5;
        omega           0.5;
    }
}
"""
    )

    (case_dir / "system" / "decomposeParDict").write_text(
        header("dictionary", "decomposeParDict")
        + f"""
numberOfSubdomains {nprocs};
method          scotch;
"""
    )


def fix_boundary_types(case_dir: Path) -> None:
    """Set frontAndBack -> empty and airfoil -> wall in constant/polyMesh/boundary."""
    bfile = case_dir / "constant" / "polyMesh" / "boundary"
    text = bfile.read_text()

    def replace_patch_type(src: str, patch_name: str, new_type: str) -> str:
        pattern = rf"({patch_name}\s*\{{[^}}]*?type\s+)\w+;"
        out = re.sub(pattern, rf"\g<1>{new_type};", src, flags=re.DOTALL)
        if new_type == "empty":
            out = re.sub(
                rf"({patch_name}\s*\{{[^}}]*?physicalType\s+)\w+;",
                rf"\g<1>empty;",
                out,
                flags=re.DOTALL,
            )
        return out

    text = replace_patch_type(text, "frontAndBack", "empty")
    text = replace_patch_type(text, "airfoil", "wall")
    bfile.write_text(text)


def parse_residuals(log_text: str) -> dict[str, float]:
    residuals: dict[str, float] = {}
    for field in ("Ux", "Uy", "p", "k", "omega"):
        matches = re.findall(
            rf"Solving for {field}, Initial residual = ([0-9.eE+-]+)", log_text
        )
        if matches:
            residuals[field] = float(matches[-1])
    return residuals


def parse_force_coeffs(case_dir: Path) -> tuple[float, float]:
    fc_files = list((case_dir / "postProcessing" / "forceCoeffs").rglob("coefficient*.dat"))
    if not fc_files:
        raise RuntimeError("No forceCoeffs output found.")
    raw_lines = fc_files[0].read_text().splitlines()
    cd_idx, cl_idx = 1, 4
    for ln in raw_lines:
        s = ln.strip()
        if s.startswith("#") and "Time" in s and "Cd" in s and "Cl" in s:
            cols = s.lstrip("#").split()
            cd_idx = cols.index("Cd")
            cl_idx = cols.index("Cl")
            break
    lines = [ln.strip() for ln in raw_lines if ln.strip() and not ln.strip().startswith("#")]
    tail = lines[-20:] if len(lines) >= 20 else lines
    cds = [float(ln.split()[cd_idx]) for ln in tail]
    cls = [float(ln.split()[cl_idx]) for ln in tail]
    return float(np.mean(cls)), float(np.mean(cds))


def parse_drag_breakdown(case_dir: Path, specs: dict[str, Any]) -> tuple[float, float]:
    f_files = list((case_dir / "postProcessing" / "forces").rglob("force*.dat"))
    if not f_files:
        return 0.0, 0.0
    lines = [
        ln.strip()
        for ln in f_files[0].read_text().splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    last = lines[-1]
    nums = [float(v) for v in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", last)]
    # Time, total(3), pressure(3), viscous(3) -> indices: 0=t, 1..3=tot, 4..6=press, 7..9=visc
    if len(nums) < 10:
        return 0.0, 0.0
    fp_x, fp_y = nums[4], nums[5]
    fv_x, fv_y = nums[7], nums[8]

    flow = specs["flow_conditions"]
    u_inf = float(flow["u_inf_m_s"])
    rho = float(flow["rho_kg_m3"])
    chord = float(flow["chord_m"])
    alpha_rad = math.radians(float(flow["alpha_deg"]))
    q_aref = 0.5 * rho * u_inf**2 * (chord * 0.1 * chord)

    drag_p = fp_x * math.cos(alpha_rad) + fp_y * math.sin(alpha_rad)
    drag_v = fv_x * math.cos(alpha_rad) + fv_y * math.sin(alpha_rad)
    return drag_p / q_aref, drag_v / q_aref


def parse_surface_diagnostics(case_dir: Path, specs: dict[str, Any]) -> dict[str, Any]:
    surf_root = case_dir / "postProcessing" / "airfoilSurface"
    time_dirs = sorted(
        [d for d in surf_root.iterdir() if d.is_dir()],
        key=lambda d: float(d.name),
    )
    latest = time_dirs[-1]
    p_file = next(latest.glob("p_*.raw"))
    wss_file = next(latest.glob("wallShearStress_*.raw"))

    p_data = np.loadtxt(p_file, comments="#")
    w_data = np.loadtxt(wss_file, comments="#")

    flow = specs["flow_conditions"]
    u_inf = float(flow["u_inf_m_s"])
    chord = float(flow["chord_m"])
    q_kin = 0.5 * u_inf**2  # kinematic pressure p/rho and kinematic wallShearStress tau/rho

    x_p, y_p, p_val = p_data[:, 0] / chord, p_data[:, 1] / chord, p_data[:, 3]
    cp = p_val / q_kin

    x_w, y_w, wx = w_data[:, 0] / chord, w_data[:, 1] / chord, w_data[:, 3]
    # OpenFOAM wallShearStress is force of fluid on wall or wall on fluid (in v2412: Rwall = -tau_fluid_on_wall -> negative x for attached flow)
    # Check median sign in mid-chord attached region (0.15 < x/c < 0.45) to normalize streamwise Cf > 0 for attached flow
    mid_mask = (x_w > 0.15) & (x_w < 0.45)
    sign_fix = -1.0 if np.median(wx[mid_mask]) < 0 else 1.0
    cf_x = sign_fix * wx / q_kin

    # Split upper vs lower surface by local camber midpoint per x bin
    def split_upper_lower(x_arr: np.ndarray, y_arr: np.ndarray, val: np.ndarray):
        order = np.argsort(x_arr)
        x_s, y_s, v_s = x_arr[order], y_arr[order], val[order]
        # Compute local median y in bins to robustly separate upper & lower for cambered airfoils
        bins = np.linspace(0.0, 1.0, 26)
        ux, uy, uv, lx, ly, lv = [], [], [], [], [], []
        for i in range(len(bins) - 1):
            mask = (x_s >= bins[i]) & (x_s <= bins[i + 1])
            if np.sum(mask) < 2:
                continue
            ymid = 0.5 * (float(np.max(y_s[mask])) + float(np.min(y_s[mask])))
            for xi, yi, vi in zip(x_s[mask], y_s[mask], v_s[mask]):
                if yi >= ymid:
                    ux.append(xi); uy.append(yi); uv.append(vi)
                else:
                    lx.append(xi); ly.append(yi); lv.append(vi)
        return (
            np.array(ux), np.array(uv),
            np.array(lx), np.array(lv),
        )

    cp_ux, cp_u, cp_lx, cp_l = split_upper_lower(x_p, y_p, cp)
    cf_ux, cf_u, cf_lx, cf_l = split_upper_lower(x_w, y_w, cf_x)

    # Detect upper-surface separation (Cf < 0 for x/c > 0.25)
    sep_mask = (cf_ux > 0.25) & (cf_ux < 0.98) & (cf_u < 0.0)
    separation_x_c = float(np.min(cf_ux[sep_mask])) if np.any(sep_mask) else None

    return {
        "cp_ux": cp_ux, "cp_u": cp_u, "cp_lx": cp_lx, "cp_l": cp_l,
        "cf_ux": cf_ux, "cf_u": cf_u, "cf_lx": cf_lx, "cf_l": cf_l,
        "separation_x_c": separation_x_c,
    }


def run_cfd_iteration(
    iteration: int, m: float, p: float, t: float, specs: dict[str, Any]
) -> dict[str, Any]:
    """Execute CAD -> Gmsh -> OpenFOAM -> Diagnostics for one NACA 4-digit candidate."""
    chord = float(specs["flow_conditions"]["chord_m"])
    code = format_naca_code(m, p, t)
    iter_dir = WORK_DIR / f"iter_{iteration:02d}_naca{code}"
    if iter_dir.exists():
        shutil.rmtree(iter_dir)
    cad_dir = iter_dir / "cad"
    case_dir = iter_dir / "openfoam_case"
    case_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Iter {iteration}] NACA {code} (m={m:.3f}, p={p:.2f}, t={t:.3f}): CAD -> Mesh -> CFD")
    step_path, svg_path, coords = generate_cad(m, p, t, chord=chord, out_dir=cad_dir)

    msh_path = iter_dir / "airfoil.msh"
    generate_mesh(step_path, msh_path, chord=chord)

    write_openfoam_case(case_dir, specs, nprocs=NPROCS)
    run_cmd(["gmshToFoam", str(msh_path)], cwd=case_dir, log_file=iter_dir / "gmshToFoam.log")
    fix_boundary_types(case_dir)

    check_out = run_cmd(["checkMesh"], cwd=case_dir, log_file=iter_dir / "checkMesh.log")
    if "Mesh OK" not in check_out:
        raise RuntimeError(f"checkMesh failed for NACA {code}")
    cells_match = re.search(r"cells:\s+(\d+)", check_out)
    mesh_cells = int(cells_match.group(1)) if cells_match else 0

    run_cmd(["decomposePar", "-force"], cwd=case_dir, log_file=iter_dir / "decomposePar.log")
    solve_out = run_cmd(
        ["mpirun", "-np", str(NPROCS), "simpleFoam", "-parallel"],
        cwd=case_dir,
        log_file=iter_dir / "simpleFoam.log",
    )
    run_cmd(["reconstructPar", "-latestTime"], cwd=case_dir, log_file=iter_dir / "reconstructPar.log")

    # Remove processor* directories to keep case clean and compact
    for proc_dir in case_dir.glob("processor*"):
        shutil.rmtree(proc_dir)

    residuals = parse_residuals(solve_out)
    max_res = max(residuals.values()) if residuals else 1.0
    cl, cd = parse_force_coeffs(case_dir)
    cd_p, cd_v = parse_drag_breakdown(case_dir, specs)
    ld_ratio = cl / cd if cd > 0 else 0.0
    surf_diag = parse_surface_diagnostics(case_dir, specs)

    print(
        f"  -> cells={mesh_cells}, Cl={cl:.4f}, Cd={cd:.5f} (Cd_p={cd_p:.5f}, Cd_v={cd_v:.5f}), "
        f"L/D={ld_ratio:.2f}, sep_x/c={surf_diag['separation_x_c']}, max_res={max_res:.2e}"
    )

    return {
        "iteration": iteration,
        "naca_code": code,
        "params": {"m": round(m, 4), "p": round(p, 4), "t": round(t, 4)},
        "metrics": {
            "cl": round(cl, 5),
            "cd": round(cd, 6),
            "cd_pressure": round(cd_p, 6),
            "cd_viscous": round(cd_v, 6),
            "pressure_drag_fraction": round(cd_p / cd, 4) if cd > 0 else 0.0,
            "ld_ratio": round(ld_ratio, 3),
            "separation_x_c": round(surf_diag["separation_x_c"], 4)
            if surf_diag["separation_x_c"] is not None
            else None,
            "max_residual": float(f"{max_res:.3e}"),
            "mesh_cells": mesh_cells,
        },
        "paths": {
            "iter_dir": iter_dir,
            "step": step_path,
            "svg": svg_path,
            "case": case_dir,
        },
        "coords": coords,
        "surf_diag": surf_diag,
    }


def diagnose_and_update(
    result: dict[str, Any], specs: dict[str, Any]
) -> tuple[bool, str, str, tuple[float, float, float]]:
    """Physics-based engineering diagnosis mapping CFD bottlenecks to NACA 4-digit parameter updates."""
    req = specs["engineering_requirements"]
    bounds = specs["parameter_bounds"]
    m = result["params"]["m"]
    p = result["params"]["p"]
    t = result["params"]["t"]
    met = result["metrics"]

    cl = met["cl"]
    ld = met["ld_ratio"]
    pfrac = met["pressure_drag_fraction"]
    sep_x = met["separation_x_c"]
    max_res = met["max_residual"]

    passed = (
        ld >= req["min_ld_ratio"]
        and cl >= req["min_cl"]
        and max_res <= req["max_residual"]
        and result["iteration"] >= req["min_iterations"] - 1
    )
    if passed:
        diag = (
            f"Flow is well-behaved (L/D={ld:.2f} >= {req['min_ld_ratio']}, "
            f"Cl={cl:.3f} >= {req['min_cl']}, pressure-drag share={pfrac*100:.1f}%)."
        )
        return True, diag, "converged", (m, p, t)

    reasons = []
    actions = []
    new_m, new_p, new_t = m, p, t

    # 1. Diagnose thickness / pressure drag / aft separation
    if sep_x is not None:
        reasons.append(
            f"upper-surface boundary-layer separation detected near x/c={sep_x:.2f} (Cf < 0)"
        )
    if pfrac > 0.35 or t > bounds["t_range"][0] + 0.005:
        reasons.append(
            f"excessive thickness (t/c={t:.2f}) drives high form/pressure drag ({pfrac*100:.1f}% of Cd)"
        )
        new_t = max(bounds["t_range"][0], round(t - 0.06, 3))
        actions.append(f"reduce thickness t/c from {t:.2f} to {new_t:.2f}")

    # 2. Diagnose lift / camber utilization
    if cl < req["min_cl"] or (ld < req["min_ld_ratio"] and m < 0.045):
        reasons.append(
            f"insufficient circulation/camber (Cl={cl:.3f}, target >= {req['min_cl']}, L/D={ld:.2f})"
        )
        new_m = min(0.06, round(m + 0.02, 3))
        new_p = 0.40 if new_m > 0 else 0.0
        actions.append(f"increase camber m to {new_m:.2f} at p={new_p:.2f}")
    elif sep_x is not None and m >= 0.05:
        new_m = max(0.02, round(m - 0.01, 3))
        actions.append(f"moderate camber m to {new_m:.2f} to suppress aft separation")
    elif (new_m, new_p, new_t) == (m, p, t):
        # Fine-tune camber slightly if already at min thickness
        new_m = min(0.06, round(m + 0.01, 3))
        new_p = 0.40
        actions.append(f"fine-tune camber m to {new_m:.2f} for higher L/D")

    diagnosis = "; ".join(reasons) if reasons else f"L/D={ld:.2f} below target {req['min_ld_ratio']}."
    next_action = "; ".join(actions)
    return False, diagnosis, next_action, (new_m, new_p, new_t)


def generate_plots(runs: list[dict[str, Any]], specs: dict[str, Any], plots_dir: Path) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    req = specs["engineering_requirements"]

    # 1. Geometry evolution overlay
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150)
    colors = plt.cm.viridis(np.linspace(0.15, 0.9, len(runs)))
    for r, col in zip(runs, colors):
        c = r["coords"]
        lbl = f"Iter {r['iteration']}: NACA {r['naca_code']} (L/D={r['metrics']['ld_ratio']:.1f})"
        ax.plot(c["xu"], c["yu"], color=col, lw=2.0, label=lbl)
        ax.plot(c["xl"], c["yl"], color=col, lw=2.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.20, 0.22)
    ax.set_xlabel("x / c")
    ax.set_ylabel("y / c")
    ax.set_title("NACA 4-Digit Airfoil Geometry Evolution (CadQuery)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "geometry_evolution.png")
    plt.close(fig)

    # 2. Optimization trajectory
    iters = [r["iteration"] for r in runs]
    lds = [r["metrics"]["ld_ratio"] for r in runs]
    cls = [r["metrics"]["cl"] for r in runs]
    cds = [r["metrics"]["cd"] for r in runs]
    labels = [f"NACA {r['naca_code']}" for r in runs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=150)
    ax1.plot(iters, lds, "o-", lw=2.2, color="#1f77b4", label="L/D")
    ax1.axhline(req["min_ld_ratio"], ls="--", color="#d62728", label=f"Target L/D >= {req['min_ld_ratio']}")
    for x, y, lb in zip(iters, lds, labels):
        ax1.annotate(f"{lb}\n({y:.1f})", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax1.set_xticks(iters)
    ax1.set_ylim(0, max(max(lds), req["min_ld_ratio"]) * 1.18)
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Lift-to-Drag Ratio (L/D)")
    ax1.set_title("L/D Optimization Trajectory")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(iters, cls, "s-", lw=2.0, color="#2ca02c", label="Cl")
    ax2.axhline(req["min_cl"], ls="--", color="#2ca02c", alpha=0.6, label=f"Min Cl >= {req['min_cl']}")
    ax2.set_xticks(iters)
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("Lift Coefficient (Cl)", color="#2ca02c")
    ax2.grid(True, alpha=0.3)
    ax2b = ax2.twinx()
    ax2b.plot(iters, cds, "^-", lw=2.0, color="#ff7f0e", label="Cd")
    ax2b.set_ylabel("Drag Coefficient (Cd)", color="#ff7f0e")
    ax2.set_title("Cl & Cd Evolution")
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "optimization_curve.png")
    plt.close(fig)

    # 3. Cp & Cf diagnostics (baseline vs final)
    base, final = runs[0], runs[-1]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)

    bd, fd = base["surf_diag"], final["surf_diag"]
    ax1.plot(bd["cp_ux"], bd["cp_u"], "--", color="#d62728", alpha=0.8, label=f"Baseline NACA {base['naca_code']} (upper)")
    ax1.plot(bd["cp_lx"], bd["cp_l"], ":", color="#d62728", alpha=0.6, label=f"Baseline NACA {base['naca_code']} (lower)")
    ax1.plot(fd["cp_ux"], fd["cp_u"], "-", lw=2.0, color="#1f77b4", label=f"Final NACA {final['naca_code']} (upper)")
    ax1.plot(fd["cp_lx"], fd["cp_l"], "-.", lw=1.6, color="#1f77b4", label=f"Final NACA {final['naca_code']} (lower)")
    ax1.invert_yaxis()
    ax1.set_xlabel("x / c")
    ax1.set_ylabel("Pressure Coefficient Cp")
    ax1.set_title("Surface Pressure Distribution Cp(x/c)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.plot(bd["cf_ux"], bd["cf_u"], "--", lw=1.8, color="#d62728", label=f"Baseline NACA {base['naca_code']} upper Cf")
    ax2.plot(fd["cf_ux"], fd["cf_u"], "-", lw=2.0, color="#1f77b4", label=f"Final NACA {final['naca_code']} upper Cf")
    ax2.axhline(0.0, color="black", lw=1.0, ls="-")
    ax2.fill_between([0, 1], -0.005, 0.0, color="#d62728", alpha=0.08, label="Separation zone (Cf < 0)")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_xlabel("x / c")
    ax2.set_ylabel("Skin Friction Cf_x")
    ax2.set_title("Upper-Surface Wall Shear / Separation Diagnosis")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "cp_cf_diagnostics.png")
    plt.close(fig)

    # 4. Final 2D velocity magnitude flow field from OpenFOAM midPlane slice
    slice_root = final["paths"]["case"] / "postProcessing" / "midPlane"
    time_dirs = sorted([d for d in slice_root.iterdir() if d.is_dir()], key=lambda d: float(d.name))
    u_file = next(time_dirs[-1].glob("U_*.raw"))
    u_data = np.loadtxt(u_file, comments="#")
    x, y = u_data[:, 0], u_data[:, 1]
    umag = np.sqrt(u_data[:, 3] ** 2 + u_data[:, 4] ** 2 + u_data[:, 5] ** 2)

    roi = (x >= -0.6) & (x <= 2.2) & (y >= -0.7) & (y <= 0.8)
    xr, yr, ur = x[roi], y[roi], umag[roi]

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=150)
    triang = mtri.Triangulation(xr, yr)
    # Mask triangles whose centroids lie inside the airfoil polygon
    cx = xr[triang.triangles].mean(axis=1)
    cy = yr[triang.triangles].mean(axis=1)
    fc = final["coords"]
    poly_x = np.concatenate([fc["xu"], fc["xl"][::-1]])
    poly_y = np.concatenate([fc["yu"], fc["yl"][::-1]])
    from matplotlib.path import Path as MplPath
    inside = MplPath(np.column_stack([poly_x, poly_y])).contains_points(np.column_stack([cx, cy]))
    triang.set_mask(inside)

    cf = ax.tricontourf(triang, ur, levels=40, cmap="turbo")
    ax.fill(poly_x, poly_y, color="#222222", zorder=5)
    cbar = fig.colorbar(cf, ax=ax, label="|U| (m/s)")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.5, 2.0)
    ax.set_ylim(-0.6, 0.7)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(
        f"Final Velocity Field — NACA {final['naca_code']} "
        f"(Cl={final['metrics']['cl']:.3f}, Cd={final['metrics']['cd']:.4f}, L/D={final['metrics']['ld_ratio']:.2f})"
    )
    fig.tight_layout()
    fig.savefig(plots_dir / "flow_field_final.png")
    plt.close(fig)


def write_report(history: list[dict[str, Any]], specs: dict[str, Any], report_path: Path) -> None:
    flow = specs["flow_conditions"]
    req = specs["engineering_requirements"]
    lines = [
        "# 2D Airfoil Lift-to-Drag Optimization Report",
        "",
        "## Operating Conditions & Targets",
        f"- Reynolds number: `{flow['reynolds_number']}` (`U_inf = {flow['u_inf_m_s']} m/s`, `nu = {flow['nu_m2_s']} m^2/s`, `c = {flow['chord_m']} m`)",
        f"- Angle of attack: `{flow['alpha_deg']} deg`, Solver: `{flow['solver']}` (`{flow['turbulence_model']}`)",
        f"- Targets: `L/D >= {req['min_ld_ratio']}`, `Cl >= {req['min_cl']}`, `t/c >= {req['min_thickness_ratio']}`, `r_LE >= {req['min_le_radius_ratio']} * c`",
        "",
        "## Iterative Optimization Summary",
        "",
        "| Iter | Airfoil | m | p | t/c | Cl | Cd | Cd_p / Cd | Sep x/c | L/D | Diagnosis / Action |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for h in history:
        pm = h["params"]
        mt = h["metrics"]
        sep_str = f"{mt['separation_x_c']:.2f}" if mt["separation_x_c"] is not None else "None"
        lines.append(
            f"| {h['iteration']} | NACA {h['naca_code']} | {pm['m']:.2f} | {pm['p']:.2f} | {pm['t']:.2f} "
            f"| {mt['cl']:.4f} | {mt['cd']:.5f} | {mt['pressure_drag_fraction']*100:.1f}% "
            f"| {sep_str} | **{mt['ld_ratio']:.2f}** | {h['diagnosis']} -> {h['next_action']} |"
        )
    lines.extend(
        [
            "",
            "## Artifacts",
            "- Final CAD: `final/airfoil.step`, `final/airfoil.svg`",
            "- Final OpenFOAM Case: `final/openfoam_case/`",
            "- Diagnostic Plots: `plots/geometry_evolution.png`, `plots/optimization_curve.png`, `plots/cp_cf_diagnostics.png`, `plots/flow_field_final.png`",
            "",
        ]
    )
    report_path.write_text("\n".join(lines))


def main() -> None:
    specs = json.loads(SPECS_PATH.read_text())
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    base = specs["baseline_naca4"]
    m, p, t = float(base["m"]), float(base["p"]), float(base["t"])

    runs: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    max_iters = 6

    for it in range(max_iters):
        res = run_cfd_iteration(it, m, p, t, specs)
        converged, diagnosis, next_action, (next_m, next_p, next_t) = diagnose_and_update(res, specs)
        runs.append(res)
        history.append(
            {
                "iteration": res["iteration"],
                "naca_code": res["naca_code"],
                "params": res["params"],
                "metrics": res["metrics"],
                "diagnosis": diagnosis,
                "next_action": next_action,
            }
        )
        if converged:
            break
        m, p, t = next_m, next_p, next_t

    final_run = runs[-1]
    final_dir = OUTPUT_DIR / "final"
    final_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(final_run["paths"]["step"], final_dir / "airfoil.step")
    shutil.copy2(final_run["paths"]["svg"], final_dir / "airfoil.svg")
    shutil.copytree(final_run["paths"]["case"], final_dir / "openfoam_case")

    params_payload = {
        "naca_code": final_run["naca_code"],
        "params": final_run["params"],
        "metrics": final_run["metrics"],
    }
    (final_dir / "params.json").write_text(json.dumps(params_payload, indent=2))
    (OUTPUT_DIR / "history.json").write_text(json.dumps(history, indent=2))

    generate_plots(runs, specs, OUTPUT_DIR / "plots")
    write_report(history, specs, OUTPUT_DIR / "report.md")
    print(f"Optimization complete! Final NACA {final_run['naca_code']} L/D = {final_run['metrics']['ld_ratio']:.2f}")


if __name__ == "__main__":
    main()
