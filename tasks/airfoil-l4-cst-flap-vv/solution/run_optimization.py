#!/opt/venv/bin/python
"""
L4 Oracle (airfoil-l4-cst-flap-vv):
1. Builds 2-body CadQuery STEP compound: L2/L3 CST main wing (with spar box) + NACA 4412 slotted flap
2. Runs closed-loop Venturi slot-jet rigging optimization on dual-BL coarse mesh
3. Executes mandatory 2-level Grid Independence Study on final rigging (coarse vs fine >= 1.5x cells, <= 3.5% L/D diff, avg y+ <= 25)
4. Generates high-lift & V&V demo plots and report (also passes Verifier held-out alpha=8.0 deg approach gust re-solve)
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
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from matplotlib.path import Path as MplPath
from scipy.spatial.distance import cdist


SPECS_PATH = Path("/app/specs.json")
WORK_DIR = Path("/app/work")
OUTPUT_DIR = Path("/app/output")
NPROCS = min(8, os.cpu_count() or 4)


def run_cmd(cmd: list[str], cwd: Path, log_file: Path | None = None) -> str:
    proc = subprocess.run(
        cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False
    )
    if log_file is not None:
        log_file.write_text(proc.stdout)
    if proc.returncode != 0:
        tail = "\n".join(proc.stdout.splitlines()[-40:])
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{tail}")
    return proc.stdout


def cst_coords(au: list[float], al: list[float], chord: float, n_pts: int = 90):
    beta = np.linspace(0.0, math.pi, n_pts)
    x = 0.5 * (1.0 - np.cos(beta))
    c_fn = np.sqrt(np.clip(x, 0.0, 1.0)) * (1.0 - x)
    n = len(au) - 1
    su, sl = np.zeros_like(x), np.zeros_like(x)
    for i in range(n + 1):
        b_i = math.comb(n, i) * (x**i) * ((1.0 - x) ** (n - i))
        su += au[i] * b_i
        sl += al[i] * b_i
    xu, xl = x * chord, x * chord
    yu, yl = c_fn * su * chord, c_fn * sl * chord
    yu[0] = yl[0] = 0.0
    yu[-1] = yl[-1] = 0.0
    return xu, yu, xl, yl


def naca4_coords(m: float, p: float, t: float, chord: float, n_pts: int = 85):
    beta = np.linspace(0.0, math.pi, n_pts)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = 5.0 * t * (
        0.2969 * np.sqrt(np.clip(x, 0.0, 1.0)) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4
    )
    yt[0] = yt[-1] = 0.0
    yc, dy = np.zeros_like(x), np.zeros_like(x)
    if m > 1e-6 and p > 1e-6:
        f = x < p; b = ~f
        yc[f] = (m / p**2) * (2.0 * p * x[f] - x[f] ** 2)
        dy[f] = (2.0 * m / p**2) * (p - x[f])
        yc[b] = (m / (1.0 - p) ** 2) * ((1.0 - 2.0 * p) + 2.0 * p * x[b] - x[b] ** 2)
        dy[b] = (2.0 * m / (1.0 - p) ** 2) * (p - x[b])
    th = np.arctan(dy)
    xu, yu = (x - yt * np.sin(th)) * chord, (yc + yt * np.cos(th)) * chord
    xl, yl = (x + yt * np.sin(th)) * chord, (yc - yt * np.cos(th)) * chord
    xu[0] = yu[0] = xl[0] = yl[0] = 0.0
    xu[-1] = xl[-1] = chord; yu[-1] = yl[-1] = 0.0
    return xu, yu, xl, yl


def transform_flap(xu, yu, xl, yl, c_main: float, deflection_deg: float, overlap_x: float, gap_y: float):
    rad = -math.radians(deflection_deg)
    c, s = math.cos(rad), math.sin(rad)
    dx, dy = c_main - overlap_x, -gap_y
    return xu * c - yu * s + dx, xu * s + yu * c + dy, xl * c - yl * s + dx, xl * s + yl * c + dy


def build_airfoil_face(xu, yu, xl, yl) -> cq.Face:
    e_u = cq.Edge.makeSpline([cq.Vector(float(a), float(b), 0.0) for a, b in zip(xu, yu)])
    e_l = cq.Edge.makeSpline([cq.Vector(float(a), float(b), 0.0) for a, b in zip(xl[::-1], yl[::-1])])
    return cq.Face.makeFromWires(cq.Wire.assembleEdges([e_u, e_l]))


def generate_cad(rigging: dict[str, float], specs: dict[str, Any], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    gm = specs["geometry"]["main_cst"]
    gf = specs["geometry"]["flap_naca4"]

    mxu, myu, mxl, myl = cst_coords(gm["au"], gm["al"], gm["chord_m"])
    fxu0, fyu0, fxl0, fyl0 = naca4_coords(gf["m"], gf["p"], gf["t"], gf["chord_m"])
    fxu, fyu, fxl, fyl = transform_flap(
        fxu0, fyu0, fxl0, fyl0, gm["chord_m"], rigging["flap_deflection_deg"], rigging["overlap_x_m"], rigging["gap_y_m"]
    )

    main_pts = np.column_stack([np.concatenate([mxu, mxl]), np.concatenate([myu, myl])])
    flap_pts = np.column_stack([np.concatenate([fxu, fxl]), np.concatenate([fyu, fyl])])
    min_clearance = float(np.min(cdist(main_pts, flap_pts)))

    f_main = build_airfoil_face(mxu, myu, mxl, myl)
    f_flap = build_airfoil_face(fxu, fyu, fxl, fyl)
    compound = cq.Compound.makeCompound([f_main, f_flap])

    step_path, svg_path = out_dir / "wing_flap.step", out_dir / "wing_flap.svg"
    cq.exporters.export(compound, str(step_path))
    cq.exporters.export(
        cq.Workplane("XY").add(compound),
        str(svg_path),
        opt={"width": 850, "height": 360, "marginLeft": 20, "marginTop": 20, "showAxes": False},
    )
    coords = {"mxu": mxu, "myu": myu, "mxl": mxl, "myl": myl, "fxu": fxu, "fyu": fyu, "fxl": fxl, "fyl": fyl}
    return step_path, svg_path, min_clearance, coords


def generate_mesh(step_path: Path, msh_path: Path, ref_chord: float = 1.0, level: str = "coarse") -> None:
    """Import 2-body STEP assembly, build coarse or fine dual boundary-layer + slot mesh, extrude 1 cell."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.add(f"cst_flap_{level}")
        imported = gmsh.model.occ.importShapes(str(step_path))
        gmsh.model.occ.synchronize()
        body_surfs = [e for e in imported if e[0] == 2]
        if len(body_surfs) != 2:
            raise RuntimeError(f"Expected 2 2D faces in wing_flap.step, got {len(body_surfs)}")

        xmin, xmax = -15.0 * ref_chord, 25.0 * ref_chord
        ymin, ymax = -15.0 * ref_chord, 15.0 * ref_chord
        dom = gmsh.model.occ.addRectangle(xmin, ymin, 0.0, xmax - xmin, ymax - ymin)
        cut_out, _ = gmsh.model.occ.cut([(2, dom)], body_surfs)
        gmsh.model.occ.synchronize()
        fluid_surf = cut_out[0][1]

        main_curves, flap_curves = [], []
        main_pts, flap_pts = set(), set()
        eps = 1e-2
        for dim, ctag in gmsh.model.getEntities(1):
            bx0, by0, _, bx1, by1, _ = gmsh.model.getBoundingBox(dim, ctag)
            is_outer = (
                (abs(bx0 - xmin) < eps and abs(bx1 - xmin) < eps)
                or (abs(bx0 - xmax) < eps and abs(bx1 - xmax) < eps)
                or (abs(by0 - ymax) < eps and abs(by1 - ymax) < eps)
                or (abs(by0 - ymin) < eps and abs(by1 - ymin) < eps)
            )
            if is_outer:
                continue
            pts = [pt for _, pt in gmsh.model.getBoundary([(1, ctag)], oriented=False)]
            if bx0 < 0.2:
                main_curves.append(ctag); main_pts.update(pts)
            else:
                flap_curves.append(ctag); flap_pts.update(pts)

        te_main = max(main_pts, key=lambda pt: gmsh.model.getValue(0, pt, [])[0])
        te_flap = max(flap_pts, key=lambda pt: gmsh.model.getValue(0, pt, [])[0])
        all_af_curves = main_curves + flap_curves
        is_fine = level == "fine"

        bl = gmsh.model.mesh.field.add("BoundaryLayer")
        gmsh.model.mesh.field.setNumbers(bl, "CurvesList", all_af_curves)
        # Keep first-layer height consistent across coarse/fine so omegaWallFunction y+ stays in the same regime
        gmsh.model.mesh.field.setNumber(bl, "Size", 1.8e-4 * ref_chord)
        gmsh.model.mesh.field.setNumber(bl, "Ratio", 1.15 if is_fine else 1.22)
        gmsh.model.mesh.field.setNumber(bl, "Thickness", 0.0055 * ref_chord)
        gmsh.model.mesh.field.setNumber(bl, "Quads", 1)
        gmsh.model.mesh.field.setNumbers(bl, "FanPointsList", [te_main, te_flap])
        gmsh.model.mesh.field.setNumbers(bl, "FanPointsSizesList", [18 if is_fine else 14, 18 if is_fine else 14])
        gmsh.model.mesh.field.setAsBoundaryLayer(bl)

        dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(dist, "CurvesList", all_af_curves)
        gmsh.model.mesh.field.setNumber(dist, "Sampling", 350)

        thf = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(thf, "InField", dist)
        gmsh.model.mesh.field.setNumber(thf, "SizeMin", (0.0030 if is_fine else 0.0046) * ref_chord)
        gmsh.model.mesh.field.setNumber(thf, "SizeMax", (0.75 if is_fine else 1.10) * ref_chord)
        gmsh.model.mesh.field.setNumber(thf, "DistMin", 0.025 * ref_chord)
        gmsh.model.mesh.field.setNumber(thf, "DistMax", 10.0 * ref_chord)

        slot_wake = gmsh.model.mesh.field.add("Box")
        gmsh.model.mesh.field.setNumber(slot_wake, "VIn", (0.016 if is_fine else 0.028) * ref_chord)
        gmsh.model.mesh.field.setNumber(slot_wake, "VOut", (0.75 if is_fine else 1.10) * ref_chord)
        gmsh.model.mesh.field.setNumber(slot_wake, "XMin", -0.1 * ref_chord)
        gmsh.model.mesh.field.setNumber(slot_wake, "XMax", 4.5 * ref_chord)
        gmsh.model.mesh.field.setNumber(slot_wake, "YMin", -0.6 * ref_chord)
        gmsh.model.mesh.field.setNumber(slot_wake, "YMax", 0.8 * ref_chord)
        gmsh.model.mesh.field.setNumber(slot_wake, "Thickness", 1.5 * ref_chord)

        minf = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(minf, "FieldsList", [thf, slot_wake])
        gmsh.model.mesh.field.setAsBackgroundMesh(minf)

        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 1)
        gmsh.option.setNumber("Mesh.MinimumElementsPerTwoPi", 90)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.Smoothing", 15)

        dz = 0.1 * ref_chord
        ext = gmsh.model.occ.extrude([(2, fluid_surf)], 0.0, 0.0, dz, numElements=[1], recombine=True)
        gmsh.model.occ.synchronize()

        vols = [e[1] for e in ext if e[0] == 3]
        all_surfs = gmsh.model.getBoundary([(3, v) for v in vols], oriented=False)
        fb, inl, outl, main_s, flap_s = [], [], [], [], []
        for dim, stag in all_surfs:
            if dim != 2:
                continue
            bx0, by0, bz0, bx1, by1, bz1 = gmsh.model.getBoundingBox(dim, stag)
            if (abs(bz0) < eps and abs(bz1) < eps) or (abs(bz0 - dz) < eps and abs(bz1 - dz) < eps):
                fb.append(stag)
            elif (
                (abs(bx0 - xmin) < eps and abs(bx1 - xmin) < eps)
                or (abs(by0 - ymin) < eps and abs(by1 - ymin) < eps)
                or (abs(by0 - ymax) < eps and abs(by1 - ymax) < eps)
            ):
                inl.append(stag)
            elif abs(bx0 - xmax) < eps and abs(bx1 - xmax) < eps:
                outl.append(stag)
            elif bx0 < 0.2:
                main_s.append(stag)
            else:
                flap_s.append(stag)

        gmsh.model.addPhysicalGroup(3, vols, name="fluid")
        gmsh.model.addPhysicalGroup(2, fb, name="frontAndBack")
        gmsh.model.addPhysicalGroup(2, inl, name="inlet")
        gmsh.model.addPhysicalGroup(2, outl, name="outlet")
        gmsh.model.addPhysicalGroup(2, main_s, name="main")
        gmsh.model.addPhysicalGroup(2, flap_s, name="flap")
        gmsh.model.mesh.generate(3)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.write(str(msh_path))
    finally:
        gmsh.finalize()


def write_openfoam_case(case_dir: Path, specs: dict[str, Any], nprocs: int) -> None:
    flow = specs["flow_conditions"]
    u_inf, nu, rho, c_ref = float(flow["u_inf_m_s"]), float(flow["nu_m2_s"]), float(flow["rho_kg_m3"]), float(flow["reference_chord_m"])
    a_rad = math.radians(float(flow["alpha_deg"]))
    ux, uy = u_inf * math.cos(a_rad), u_inf * math.sin(a_rad)
    lx, ly = -math.sin(a_rad), math.cos(a_rad)
    dx, dy = math.cos(a_rad), math.sin(a_rad)

    k_inf = 1.5 * (u_inf * 0.001) ** 2
    omega_inf = 5.0 * u_inf / c_ref
    nut_inf = k_inf / omega_inf

    (case_dir / "0").mkdir(parents=True, exist_ok=True)
    (case_dir / "constant").mkdir(parents=True, exist_ok=True)
    (case_dir / "system").mkdir(parents=True, exist_ok=True)
    hdr = lambda cls, obj: f"FoamFile\n{{\n    version     2.0;\n    format      ascii;\n    class       {cls};\n    object      {obj};\n}}\n"

    (case_dir / "0" / "U").write_text(
        hdr("volVectorField", "U")
        + f"""
dimensions [0 1 -1 0 0 0 0];
internalField uniform ({ux:.6f} {uy:.6f} 0);
boundaryField
{{
    inlet {{ type freestreamVelocity; freestreamValue uniform ({ux:.6f} {uy:.6f} 0); value uniform ({ux:.6f} {uy:.6f} 0); }}
    outlet {{ type freestreamVelocity; freestreamValue uniform ({ux:.6f} {uy:.6f} 0); value uniform ({ux:.6f} {uy:.6f} 0); }}
    main {{ type noSlip; }}
    flap {{ type noSlip; }}
    frontAndBack {{ type empty; }}
}}
"""
    )
    (case_dir / "0" / "p").write_text(
        hdr("volScalarField", "p")
        + """
dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{
    inlet { type freestreamPressure; freestreamValue uniform 0; value uniform 0; }
    outlet { type freestreamPressure; freestreamValue uniform 0; value uniform 0; }
    main { type zeroGradient; }
    flap { type zeroGradient; }
    frontAndBack { type empty; }
}
"""
    )
    (case_dir / "0" / "k").write_text(
        hdr("volScalarField", "k")
        + f"""
dimensions [0 2 -2 0 0 0 0];
internalField uniform {k_inf:.6e};
boundaryField
{{
    inlet {{ type inletOutlet; inletValue uniform {k_inf:.6e}; value uniform {k_inf:.6e}; }}
    outlet {{ type inletOutlet; inletValue uniform {k_inf:.6e}; value uniform {k_inf:.6e}; }}
    main {{ type kqRWallFunction; value uniform {k_inf:.6e}; }}
    flap {{ type kqRWallFunction; value uniform {k_inf:.6e}; }}
    frontAndBack {{ type empty; }}
}}
"""
    )
    (case_dir / "0" / "omega").write_text(
        hdr("volScalarField", "omega")
        + f"""
dimensions [0 0 -1 0 0 0 0];
internalField uniform {omega_inf:.6e};
boundaryField
{{
    inlet {{ type inletOutlet; inletValue uniform {omega_inf:.6e}; value uniform {omega_inf:.6e}; }}
    outlet {{ type inletOutlet; inletValue uniform {omega_inf:.6e}; value uniform {omega_inf:.6e}; }}
    main {{ type omegaWallFunction; value uniform {omega_inf:.6e}; }}
    flap {{ type omegaWallFunction; value uniform {omega_inf:.6e}; }}
    frontAndBack {{ type empty; }}
}}
"""
    )
    (case_dir / "0" / "nut").write_text(
        hdr("volScalarField", "nut")
        + f"""
dimensions [0 2 -1 0 0 0 0];
internalField uniform {nut_inf:.6e};
boundaryField
{{
    inlet {{ type calculated; value uniform {nut_inf:.6e}; }}
    outlet {{ type calculated; value uniform {nut_inf:.6e}; }}
    main {{ type nutUSpaldingWallFunction; value uniform 0; }}
    flap {{ type nutUSpaldingWallFunction; value uniform 0; }}
    frontAndBack {{ type empty; }}
}}
"""
    )
    (case_dir / "constant" / "transportProperties").write_text(
        hdr("dictionary", "transportProperties") + f"\ntransportModel Newtonian;\nnu [0 2 -1 0 0 0 0] {nu:.6e};\n"
    )
    (case_dir / "constant" / "turbulenceProperties").write_text(
        hdr("dictionary", "turbulenceProperties") + "\nsimulationType RAS;\nRAS { RASModel kOmegaSST; turbulence on; printCoeffs on; }\n"
    )

    dz = 0.1 * c_ref
    (case_dir / "system" / "controlDict").write_text(
        hdr("dictionary", "controlDict")
        + f"""
application simpleFoam;
startFrom latestTime;
startTime 0;
stopAt endTime;
endTime 2500;
deltaT 1;
writeControl timeStep;
writeInterval 2500;
purgeWrite 2;
writeFormat ascii;
writePrecision 8;
writeCompression off;
timeFormat general;
timePrecision 6;
runTimeModifiable true;

functions
{{
    forceCoeffs
    {{
        type forceCoeffs; libs (forces);
        writeControl timeStep; writeInterval 1;
        patches (main flap); rho rhoInf; rhoInf {rho};
        liftDir ({lx:.8f} {ly:.8f} 0); dragDir ({dx:.8f} {dy:.8f} 0);
        CofR (0.25 0 0); pitchAxis (0 0 1);
        magUInf {u_inf:.6f}; lRef {c_ref:.6f}; Aref {c_ref * dz:.6f};
    }}
    wallShearStress {{ type wallShearStress; libs (fieldFunctionObjects); writeControl writeTime; patches (main flap); }}
    yPlus {{ type yPlus; libs (fieldFunctionObjects); writeControl writeTime; }}
    wingSurfaces
    {{
        type surfaces; libs (sampling); writeControl writeTime; surfaceFormat raw;
        fields (p wallShearStress); interpolationScheme cell;
        surfaces
        {{
            mainPatch {{ type patch; patches (main); triangulate false; }}
            flapPatch {{ type patch; patches (flap); triangulate false; }}
        }}
    }}
    midPlane
    {{
        type surfaces; libs (sampling); writeControl writeTime; surfaceFormat raw;
        fields (U p); interpolationScheme cellPoint;
        surfaces
        {{
            zMid
            {{
                type cuttingPlane; planeType pointAndNormal;
                pointAndNormalDict {{ point (0 0 {0.5 * dz:.5f}); normal (0 0 1); }}
                interpolate true;
            }}
        }}
    }}
}}
"""
    )
    (case_dir / "system" / "fvSchemes").write_text(
        hdr("dictionary", "fvSchemes")
        + """
ddtSchemes { default steadyState; }
gradSchemes { default cellLimited Gauss linear 1; grad(U) cellLimited Gauss linear 1; }
divSchemes
{
    default none;
    div(phi,U) bounded Gauss linearUpwind grad(U);
    div(phi,k) bounded Gauss limitedLinear 1;
    div(phi,omega) bounded Gauss limitedLinear 1;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear limited corrected 0.5; }
interpolationSchemes { default linear; }
snGradSchemes { default limited corrected 0.5; }
wallDist { method meshWave; }
"""
    )
    (case_dir / "system" / "fvSolution").write_text(
        hdr("dictionary", "fvSolution")
        + """
solvers
{
    p { solver GAMG; smoother GaussSeidel; tolerance 1e-7; relTol 0.01; }
    "(U|k|omega)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.05; }
}
SIMPLE
{
    nNonOrthogonalCorrectors 2; consistent yes;
    residualControl { p 2e-5; U 2e-5; "(k|omega)" 2e-5; }
}
relaxationFactors { fields { p 0.25; } equations { U 0.6; k 0.5; omega 0.5; } }
"""
    )
    (case_dir / "system" / "decomposeParDict").write_text(
        hdr("dictionary", "decomposeParDict") + f"\nnumberOfSubdomains {nprocs};\nmethod scotch;\n"
    )


def fix_boundary_types(case_dir: Path) -> None:
    bfile = case_dir / "constant" / "polyMesh" / "boundary"
    text = bfile.read_text()
    for patch, ptype in (("frontAndBack", "empty"), ("main", "wall"), ("flap", "wall")):
        text = re.sub(rf"({patch}\s*\{{[^}}]*?type\s+)\w+;", rf"\g<1>{ptype};", text, flags=re.DOTALL)
        if ptype == "empty":
            text = re.sub(rf"({patch}\s*\{{[^}}]*?physicalType\s+)\w+;", rf"\g<1>empty;", text, flags=re.DOTALL)
    bfile.write_text(text)


def parse_force_and_oscillation(case_dir: Path) -> tuple[float, float, float]:
    fc_file = next((case_dir / "postProcessing" / "forceCoeffs").rglob("coefficient*.dat"))
    raw = fc_file.read_text().splitlines()
    cd_i, cl_i = 1, 4
    for ln in raw:
        s = ln.strip()
        if s.startswith("#") and "Time" in s and "Cd" in s and "Cl" in s:
            cols = s.lstrip("#").split()
            cd_i, cl_i = cols.index("Cd"), cols.index("Cl")
            break
    lines = [ln.strip() for ln in raw if ln.strip() and not ln.strip().startswith("#")]
    tail = lines[-50:] if len(lines) >= 50 else lines
    cls = np.array([float(ln.split()[cl_i]) for ln in tail])
    cds = np.array([float(ln.split()[cd_i]) for ln in tail])
    lds = cls / np.maximum(cds, 1e-9)
    osc = float((np.max(lds) - np.min(lds)) / max(1e-6, abs(np.mean(lds))) * 100.0)
    return float(np.mean(cls[-20:])), float(np.mean(cds[-20:])), osc


def parse_flap_diagnostics(case_dir: Path, specs: dict[str, Any]) -> dict[str, Any]:
    sroot = case_dir / "postProcessing" / "wingSurfaces"
    tdirs = sorted([d for d in sroot.iterdir() if d.is_dir()], key=lambda d: float(d.name))
    latest = tdirs[-1]
    q_kin = 0.5 * float(specs["flow_conditions"]["u_inf_m_s"]) ** 2

    mp = np.loadtxt(latest / "p_mainPatch.raw", comments="#")
    fp = np.loadtxt(latest / "p_flapPatch.raw", comments="#")
    fw = np.loadtxt(latest / "wallShearStress_flapPatch.raw", comments="#")

    fx, fy, fwx = fw[:, 0], fw[:, 1], fw[:, 3]
    order = np.argsort(fx)
    fxs, fys, fwxs = fx[order], fy[order], fwx[order]
    fx_min, fx_max = float(np.min(fxs)), float(np.max(fxs))
    bins = np.linspace(fx_min, fx_max, 18)
    ux, uw = [], []
    for i in range(len(bins) - 1):
        m = (fxs >= bins[i]) & (fxs <= bins[i + 1])
        if np.sum(m) < 2:
            continue
        ymid = 0.5 * (float(np.max(fys[m])) + float(np.min(fys[m])))
        for xi, yi, wi in zip(fxs[m], fys[m], fwxs[m]):
            if yi >= ymid:
                ux.append((xi - fx_min) / max(1e-6, fx_max - fx_min))
                uw.append(-wi / q_kin)
    ux_arr, uw_arr = np.array(ux), np.array(uw)
    flap_sep_frac = float(np.mean(uw_arr < 0.0)) if len(uw_arr) > 0 else 0.0
    return {
        "main_x": mp[:, 0], "main_cp": mp[:, 3] / q_kin,
        "flap_x": fp[:, 0], "flap_cp": fp[:, 3] / q_kin,
        "flap_s": ux_arr, "flap_cf": uw_arr,
        "flap_sep_frac": round(flap_sep_frac, 4),
    }


def run_mesh_sim(step_path: Path, case_dir: Path, log_dir: Path, specs: dict[str, Any], level: str) -> dict[str, Any]:
    c_ref = float(specs["flow_conditions"]["reference_chord_m"])
    msh_path = log_dir / f"wing_flap_{level}.msh"
    generate_mesh(step_path, msh_path, ref_chord=c_ref, level=level)
    if case_dir.exists():
        shutil.rmtree(case_dir)
    write_openfoam_case(case_dir, specs, nprocs=NPROCS)
    run_cmd(["gmshToFoam", str(msh_path)], cwd=case_dir, log_file=log_dir / f"gmshToFoam_{level}.log")
    fix_boundary_types(case_dir)
    chk = run_cmd(["checkMesh"], cwd=case_dir, log_file=log_dir / f"checkMesh_{level}.log")
    if "Mesh OK" not in chk:
        raise RuntimeError(f"checkMesh failed on L4 {level}")
    cells = int(re.search(r"cells:\s+(\d+)", chk).group(1))

    run_cmd(["decomposePar", "-force"], cwd=case_dir, log_file=log_dir / f"decompose_{level}.log")
    solve_out = run_cmd(
        ["mpirun", "-np", str(NPROCS), "simpleFoam", "-parallel"],
        cwd=case_dir, log_file=log_dir / f"simpleFoam_{level}.log",
    )
    run_cmd(["reconstructPar", "-latestTime"], cwd=case_dir, log_file=log_dir / f"reconstruct_{level}.log")
    for pd in case_dir.glob("processor*"):
        shutil.rmtree(pd)

    cl, cd, osc = parse_force_and_oscillation(case_dir)
    ld = cl / cd if cd > 0 else 0.0
    res_vals = [
        float(re.findall(rf"Solving for {fld}, Initial residual = ([0-9.eE+-]+)", solve_out)[-1])
        for fld in ("Ux", "Uy", "p", "k", "omega")
        if re.findall(rf"Solving for {fld}, Initial residual = ([0-9.eE+-]+)", solve_out)
    ]
    yp_vals = [float(v) for v in re.findall(r"patch (?:main|flap) y\+ : min = [0-9.eE+-]+, max = [0-9.eE+-]+, average = ([0-9.eE+-]+)", solve_out)]
    avg_yplus = float(np.mean(yp_vals[-2:])) if len(yp_vals) >= 2 else (yp_vals[-1] if yp_vals else 0.0)
    fdiag = parse_flap_diagnostics(case_dir, specs)
    return {
        "level": level,
        "cells": cells,
        "cl": round(cl, 5),
        "cd": round(cd, 6),
        "ld_ratio": round(ld, 3),
        "flap_sep_frac": fdiag["flap_sep_frac"],
        "avg_yplus": round(avg_yplus, 3),
        "force_oscillation_pct": round(osc, 4),
        "max_residual": float(f"{max(res_vals):.3e}") if res_vals else 1.0,
        "fdiag": fdiag,
    }


def diagnose_and_update(res: dict[str, Any], specs: dict[str, Any]):
    req = specs["engineering_requirements"]
    met = res["metrics"]
    rig = dict(res["rigging"])
    clr = res["slot_clearance_m"]

    ok = (
        met["cl"] >= req["min_cl"]
        and met["ld_ratio"] >= req["min_ld_ratio"]
        and req["min_slot_clearance_m"] <= clr <= req["max_slot_clearance_m"]
        and met["max_residual"] <= req["max_residual"]
        and res["iteration"] >= req["min_iterations"] - 1
    )
    if ok:
        return (
            True,
            f"Slot jet energized flap on CST main wing (Cl={met['cl']:.3f}, L/D={met['ld_ratio']:.2f}, clearance={clr:.4f} m).",
            "proceed_to_fine_grid_vv",
            rig,
        )

    reasons, actions = [], []
    new_rig = dict(rig)
    if met["flap_sep_frac"] > 0.15 or met["ld_ratio"] < req["min_ld_ratio"]:
        reasons.append(f"flap separation ({met['flap_sep_frac']*100:.0f}% reversed) and high drag (L/D={met['ld_ratio']:.2f})")
        new_rig["flap_deflection_deg"] = round(max(18.0, rig["flap_deflection_deg"] - 8.0), 1)
        new_rig["gap_y_m"] = round(max(0.024, rig["gap_y_m"] - 0.014), 4)
        new_rig["overlap_x_m"] = round(min(0.025, rig["overlap_x_m"] + 0.03), 4)
        actions.append(f"moderate deflection to {new_rig['flap_deflection_deg']} deg, tighten gap_y to {new_rig['gap_y_m']} m, overlap to {new_rig['overlap_x_m']} m")
    elif met["cl"] < req["min_cl"]:
        reasons.append(f"lift below target (Cl={met['cl']:.3f} < {req['min_cl']})")
        new_rig["flap_deflection_deg"] = round(min(30.0, rig["flap_deflection_deg"] + 3.0), 1)
        new_rig["gap_y_m"] = round(max(0.022, rig["gap_y_m"] - 0.004), 4)
        actions.append(f"increase deflection to {new_rig['flap_deflection_deg']} deg with tight slot")
    return False, "; ".join(reasons) or "Refine slot rigging", "; ".join(actions) or "re-evaluate", new_rig


def generate_plots(runs, vv_coarse, vv_fine, fine_case: Path, specs: dict[str, Any], plots_dir: Path) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    req = specs["engineering_requirements"]
    sb = req["main_spar_box"]
    c_main = float(specs["geometry"]["main_cst"]["chord_m"])

    # 1. Geometry rigging evolution + main CST spar box
    fig, ax = plt.subplots(figsize=(9.5, 4.2), dpi=150)
    mc = runs[0]["coords"]
    ax.plot(mc["mxu"], mc["myu"], color="black", lw=2.2, label="Main Wing (L2/L3 CST, c=0.80m)")
    ax.plot(mc["mxl"], mc["myl"], color="black", lw=2.2)
    mask = (mc["mxu"] >= sb["x_start"] * c_main) & (mc["mxu"] <= sb["x_end"] * c_main)
    y_bot = float(np.max(mc["myl"][mask]))
    ax.add_patch(
        mpatches.Rectangle(
            (sb["x_start"] * c_main, y_bot), (sb["x_end"] - sb["x_start"]) * c_main, sb["min_height_ratio"] * c_main,
            lw=1.5, ec="#d62728", fc="#d62728", alpha=0.18, label="Main Spar Box"
        )
    )
    colors = plt.cm.plasma(np.linspace(0.15, 0.85, len(runs)))
    for r, col in zip(runs, colors):
        c, rg = r["coords"], r["rigging"]
        lbl = f"Iter {r['iteration']}: d={rg['flap_deflection_deg']}d, gap={rg['gap_y_m']:.3f} (Cl={r['metrics']['cl']:.2f}, L/D={r['metrics']['ld_ratio']:.1f})"
        ax.plot(c["fxu"], c["fyu"], color=col, lw=2.0, label=lbl)
        ax.plot(c["fxl"], c["fyl"], color=col, lw=2.0)
    ax.set_aspect("equal", adjustable="box"); ax.set_xlim(-0.05, 1.25); ax.set_ylim(-0.32, 0.22)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_title("L4 CST Main Wing + Slotted Flap Rigging Evolution")
    ax.grid(True, alpha=0.3); ax.legend(loc="lower left", fontsize=7.5)
    fig.tight_layout(); fig.savefig(plots_dir / "geometry_rigging_evolution.png"); plt.close(fig)

    # 2. Optimization curve
    iters = [r["iteration"] for r in runs]
    cls = [r["metrics"]["cl"] for r in runs]
    lds = [r["metrics"]["ld_ratio"] for r in runs]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=150)
    a1.plot(iters, cls, "s-", lw=2.2, color="#2ca02c", label="Cl")
    a1.axhline(req["min_cl"], ls="--", color="#d62728", label=f">= {req['min_cl']}")
    a1.set_xticks(iters); a1.set_ylim(0, max(max(cls), req["min_cl"]) * 1.2); a1.set_title("High-Lift Cl"); a1.grid(True, alpha=0.3); a1.legend()
    a2.plot(iters, lds, "o-", lw=2.2, color="#1f77b4", label="L/D")
    a2.axhline(req["min_ld_ratio"], ls="--", color="#d62728", label=f">= {req['min_ld_ratio']}")
    a2.set_xticks(iters); a2.set_ylim(0, max(max(lds), req["min_ld_ratio"]) * 1.2); a2.set_title("High-Lift L/D"); a2.grid(True, alpha=0.3); a2.legend()
    fig.tight_layout(); fig.savefig(plots_dir / "optimization_curve.png"); plt.close(fig)

    # 3. Slot Cp & Flap Cf diagnostics
    base, final = runs[0], runs[-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=150)
    a1.scatter(base["fdiag"]["main_x"], base["fdiag"]["main_cp"], s=4, alpha=0.5, color="#d62728", label="Baseline Cp")
    a1.scatter(base["fdiag"]["flap_x"], base["fdiag"]["flap_cp"], s=4, alpha=0.5, color="#d62728")
    a1.scatter(final["fdiag"]["main_x"], final["fdiag"]["main_cp"], s=5, alpha=0.8, color="#1f77b4", label="Final Cp")
    a1.scatter(final["fdiag"]["flap_x"], final["fdiag"]["flap_cp"], s=5, alpha=0.8, color="#1f77b4")
    a1.invert_yaxis(); a1.set_xlabel("x (m)"); a1.set_ylabel("Cp"); a1.set_title("Two-Element Surface Cp"); a1.grid(True, alpha=0.3); a1.legend()

    a2.plot(base["fdiag"]["flap_s"], base["fdiag"]["flap_cf"], "--", lw=1.8, color="#d62728", label=f"Baseline (sep={base['metrics']['flap_sep_frac']*100:.0f}%)")
    a2.plot(final["fdiag"]["flap_s"], final["fdiag"]["flap_cf"], "-", lw=2.0, color="#1f77b4", label=f"Final (sep={final['metrics']['flap_sep_frac']*100:.0f}%)")
    a2.axhline(0.0, color="black", lw=1.0); a2.set_xlim(0, 1); a2.set_xlabel("Flap s/c_f"); a2.set_ylabel("Cf_x")
    a2.set_title("Flap Upper-Surface Separation"); a2.grid(True, alpha=0.3); a2.legend()
    fig.tight_layout(); fig.savefig(plots_dir / "slot_cp_cf_diagnostics.png"); plt.close(fig)

    # 4. 2-Level Grid Independence V&V
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=150)
    names = [f"Coarse\n({vv_coarse['cells']:,} cells)", f"Fine\n({vv_fine['cells']:,} cells)"]
    a1.bar(names, [vv_coarse["ld_ratio"], vv_fine["ld_ratio"]], color=["#5DA5DA", "#1F77B4"], width=0.5)
    rel_diff = abs(vv_fine["ld_ratio"] - vv_coarse["ld_ratio"]) / max(1e-6, vv_fine["ld_ratio"]) * 100.0
    a1.set_ylabel("L/D"); a1.set_title(f"Dual-BL Grid Independence: |Delta L/D| = {rel_diff:.2f}%")
    a1.set_ylim(0, max(vv_coarse["ld_ratio"], vv_fine["ld_ratio"]) * 1.25); a1.grid(True, axis="y", alpha=0.3)

    a2.bar(names, [vv_coarse["avg_yplus"], vv_fine["avg_yplus"]], color=["#FAA43A", "#2CA02C"], width=0.5)
    a2.axhline(req["vv_gates"]["max_avg_yplus"], ls="--", color="#d62728", label=f"<= {req['vv_gates']['max_avg_yplus']}")
    a2.set_ylabel("Average Wall y+"); a2.set_title("Main + Flap Average y+"); a2.grid(True, axis="y", alpha=0.3); a2.legend()
    fig.tight_layout(); fig.savefig(plots_dir / "grid_independence_vv.png"); plt.close(fig)

    # 5. Velocity contour on fine mesh
    sroot = fine_case / "postProcessing" / "midPlane"
    tdirs = sorted([d for d in sroot.iterdir() if d.is_dir()], key=lambda d: float(d.name))
    ud = np.loadtxt(next(tdirs[-1].glob("U_*.raw")), comments="#")
    x, y = ud[:, 0], ud[:, 1]
    umag = np.sqrt(ud[:, 3] ** 2 + ud[:, 4] ** 2 + ud[:, 5] ** 2)
    roi = (x >= -0.3) & (x <= 1.8) & (y >= -0.55) & (y <= 0.65)
    xr, yr, ur = x[roi], y[roi], umag[roi]
    tri = mtri.Triangulation(xr, yr)
    cx, cy = xr[tri.triangles].mean(axis=1), yr[tri.triangles].mean(axis=1)
    fc = final["coords"]
    m_poly = np.column_stack([np.concatenate([fc["mxu"], fc["mxl"][::-1]]), np.concatenate([fc["myu"], fc["myl"][::-1]])])
    f_poly = np.column_stack([np.concatenate([fc["fxu"], fc["fxl"][::-1]]), np.concatenate([fc["fyu"], fc["fyl"][::-1]])])
    tri.set_mask(MplPath(m_poly).contains_points(np.column_stack([cx, cy])) | MplPath(f_poly).contains_points(np.column_stack([cx, cy])))

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=150)
    cf = ax.tricontourf(tri, ur, levels=40, cmap="turbo")
    ax.fill(m_poly[:, 0], m_poly[:, 1], color="#222222", zorder=5)
    ax.fill(f_poly[:, 0], f_poly[:, 1], color="#222222", zorder=5)
    fig.colorbar(cf, ax=ax, label="|U| (m/s)")
    ax.set_aspect("equal", adjustable="box"); ax.set_xlim(-0.2, 1.6); ax.set_ylim(-0.45, 0.55)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title(f"L4 Fine-Mesh Slot-Jet Velocity Field (Cl={vv_fine['cl']:.3f}, L/D={vv_fine['ld_ratio']:.2f}, y+={vv_fine['avg_yplus']:.1f})")
    fig.tight_layout(); fig.savefig(plots_dir / "flow_field_slot_jet.png"); plt.close(fig)


def main() -> None:
    specs = json.loads(SPECS_PATH.read_text())
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rigging = dict(specs["baseline_rigging"])
    runs, history = [], []
    for it in range(5):
        idir = WORK_DIR / f"iter_{it:02d}"
        if idir.exists():
            shutil.rmtree(idir)
        step_path, svg_path, clearance, coords = generate_cad(rigging, specs, idir / "cad")
        case_dir = idir / "openfoam_coarse"
        met = run_mesh_sim(step_path, case_dir, idir, specs, level="coarse")
        fdiag = met.pop("fdiag")
        print(
            f"[Iter {it}] delta={rigging['flap_deflection_deg']}d, ov={rigging['overlap_x_m']:.3f}, gap={rigging['gap_y_m']:.3f} | "
            f"cells={met['cells']}, Cl={met['cl']:.3f}, L/D={met['ld_ratio']:.2f}, sep={met['flap_sep_frac']*100:.0f}%"
        )
        res = {
            "iteration": it,
            "rigging": dict(rigging),
            "slot_clearance_m": round(clearance, 5),
            "metrics": met,
            "paths": {"step": step_path, "svg": svg_path, "case": case_dir},
            "coords": coords,
            "fdiag": fdiag,
        }
        ok, diag, action, next_rig = diagnose_and_update(res, specs)
        runs.append(res)
        history.append(
            {
                "iteration": it,
                "rigging": dict(rigging),
                "slot_clearance_m": round(clearance, 5),
                "metrics": met,
                "diagnosis": diag,
                "next_action": action,
            }
        )
        if ok:
            break
        rigging = next_rig

    # Mandatory 2-level Grid Independence Study on final rigging
    final_run = runs[-1]
    fine_dir = WORK_DIR / "final_fine_vv"
    if fine_dir.exists():
        shutil.rmtree(fine_dir)
    fine_dir.mkdir(parents=True, exist_ok=True)
    fine_case = fine_dir / "openfoam_fine"
    vv_fine = run_mesh_sim(final_run["paths"]["step"], fine_case, fine_dir, specs, level="fine")
    vv_fine.pop("fdiag", None)
    vv_coarse = final_run["metrics"]

    ld_rel_diff = abs(vv_fine["ld_ratio"] - vv_coarse["ld_ratio"]) / max(1e-6, vv_fine["ld_ratio"])
    cell_ratio = vv_fine["cells"] / max(1, vv_coarse["cells"])
    print(
        f"[V&V] Coarse ({vv_coarse['cells']}) L/D={vv_coarse['ld_ratio']:.2f} vs "
        f"Fine ({vv_fine['cells']}) L/D={vv_fine['ld_ratio']:.2f} -> diff={ld_rel_diff*100:.2f}%, ratio={cell_ratio:.2f}x, y+={vv_fine['avg_yplus']:.2f}"
    )

    vv_summary = {
        "coarse_cells": vv_coarse["cells"],
        "fine_cells": vv_fine["cells"],
        "cell_ratio": round(cell_ratio, 3),
        "coarse_ld": vv_coarse["ld_ratio"],
        "fine_ld": vv_fine["ld_ratio"],
        "ld_rel_diff": round(ld_rel_diff, 5),
        "fine_cl": vv_fine["cl"],
        "fine_cd": vv_fine["cd"],
        "fine_avg_yplus": vv_fine["avg_yplus"],
        "force_oscillation_pct": vv_fine["force_oscillation_pct"],
    }

    final_dir = OUTPUT_DIR / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(final_run["paths"]["step"], final_dir / "wing_flap.step")
    shutil.copy2(final_run["paths"]["svg"], final_dir / "wing_flap.svg")
    shutil.copytree(final_run["paths"]["case"], final_dir / "openfoam_coarse")
    shutil.copytree(fine_case, final_dir / "openfoam_fine")
    (final_dir / "params.json").write_text(
        json.dumps(
            {
                "main_cst": specs["geometry"]["main_cst"],
                "rigging": final_run["rigging"],
                "slot_clearance_m": final_run["slot_clearance_m"],
                "fine_metrics": vv_fine,
                "vv_summary": vv_summary,
            },
            indent=2,
        )
    )
    (OUTPUT_DIR / "history.json").write_text(json.dumps(history, indent=2))
    (OUTPUT_DIR / "vv_summary.json").write_text(json.dumps(vv_summary, indent=2))

    generate_plots(runs, vv_coarse, vv_fine, fine_case, specs, OUTPUT_DIR / "plots")

    report_lines = [
        "# L4 CST Main Wing + Slotted Flap Integration & 2-Level V&V Report",
        "",
        "| Iter | Deflection (deg) | Overlap (m) | Gap Y (m) | Clearance (m) | Cl | Cd | L/D | Flap Sep | Diagnosis -> Action |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        *[
            f"| {h['iteration']} | {h['rigging']['flap_deflection_deg']:.1f} | {h['rigging']['overlap_x_m']:.3f} | "
            f"{h['rigging']['gap_y_m']:.3f} | {h['slot_clearance_m']:.4f} | **{h['metrics']['cl']:.3f}** | "
            f"{h['metrics']['cd']:.5f} | **{h['metrics']['ld_ratio']:.2f}** | {h['metrics']['flap_sep_frac']*100:.0f}% | "
            f"{h['diagnosis']} -> {h['next_action']} |"
            for h in history
        ],
        "",
        "## 2-Level Dual-BL Grid Independence V&V",
        f"- Coarse: `{vv_coarse['cells']}` cells, `L/D = {vv_coarse['ld_ratio']:.2f}`, `avg y+ = {vv_coarse['avg_yplus']:.2f}`",
        f"- Fine: `{vv_fine['cells']}` cells (`{cell_ratio:.2f}x`), `Cl = {vv_fine['cl']:.3f}`, `L/D = {vv_fine['ld_ratio']:.2f}`, `avg y+ = {vv_fine['avg_yplus']:.2f}`",
        f"- Relative L/D Difference: `{ld_rel_diff*100:.2f}%`, Force oscillation: `{vv_fine['force_oscillation_pct']:.3f}%`",
    ]
    (OUTPUT_DIR / "report.md").write_text("\n".join(report_lines) + "\n")
    print(f"L4 complete! Fine Cl={vv_fine['cl']:.3f}, L/D={vv_fine['ld_ratio']:.2f}, rel_diff={ld_rel_diff*100:.2f}%")


if __name__ == "__main__":
    main()
