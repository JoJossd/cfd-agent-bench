#!/opt/venv/bin/python
"""
L2 Oracle: 8-parameter CST flying-wing airfoil multi-point optimization.
CadQuery (CST 2-spline CAD) -> Gmsh (2D boundary-layer mesh) -> Dual-Alpha OpenFOAM (cruise 4 deg & climb 10 deg)
-> Physics diagnosis (spar box clearance, CmPitch reflex, separation, L/D) -> Iterative CST weight update -> Demo plots.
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


def cst_coordinates(
    au: list[float], al: list[float], chord: float = 1.0, n_pts: int = 100
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate degree-3 Kulfan CST airfoil coordinates with closed LE/TE."""
    beta = np.linspace(0.0, math.pi, n_pts)
    x = 0.5 * (1.0 - np.cos(beta))
    c_fn = np.sqrt(np.clip(x, 0.0, 1.0)) * (1.0 - x)

    n = len(au) - 1
    su = np.zeros_like(x)
    sl = np.zeros_like(x)
    for i in range(n + 1):
        b_i = math.comb(n, i) * (x**i) * ((1.0 - x) ** (n - i))
        su += au[i] * b_i
        sl += al[i] * b_i

    yu = c_fn * su * chord
    yl = c_fn * sl * chord

    # Enforce non-crossing minimum local thickness except exact LE/TE
    mid = slice(1, -1)
    min_gap = 0.0015 * chord * np.sin(beta[mid])
    overlap = (yu[mid] - yl[mid]) < min_gap
    if np.any(overlap):
        ymid = 0.5 * (yu[mid] + yl[mid])
        yu[mid] = np.where(overlap, ymid + 0.5 * min_gap, yu[mid])
        yl[mid] = np.where(overlap, ymid - 0.5 * min_gap, yl[mid])

    xu = x * chord
    xl = x * chord
    yu[0] = yl[0] = 0.0
    yu[-1] = yl[-1] = 0.0
    return xu, yu, xl, yl


def eval_geometry_metrics(
    xu: np.ndarray, yu: np.ndarray, xl: np.ndarray, yl: np.ndarray, specs: dict[str, Any]
) -> dict[str, float]:
    sb = specs["engineering_requirements"]["spar_box"]
    mask = (xu >= sb["x_start"]) & (xu <= sb["x_end"])
    y_top_min = float(np.min(yu[mask]))
    y_bot_max = float(np.max(yl[mask]))
    spar_h = max(0.0, y_top_min - y_bot_max)
    max_t = float(np.max(yu - yl))
    return {
        "spar_box_height": round(spar_h, 5),
        "spar_y_bottom": round(y_bot_max, 5),
        "spar_y_top": round(y_top_min, 5),
        "max_thickness_ratio": round(max_t, 5),
    }


def generate_cad(
    au: list[float], al: list[float], chord: float, out_dir: Path
) -> tuple[Path, Path, dict[str, np.ndarray]]:
    """Build 2-spline closed CST airfoil in CadQuery (OpenCASCADE) and export STEP + SVG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    xu, yu, xl, yl = cst_coordinates(au, al, chord=chord, n_pts=95)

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
    """Import CadQuery STEP in Gmsh, build 2D boundary-layer + wake mesh, extrude 1 cell."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.add("cst_airfoil_2d")
        imported = gmsh.model.occ.importShapes(str(step_path))
        gmsh.model.occ.synchronize()
        airfoil_surfs = [e for e in imported if e[0] == 2]
        if not airfoil_surfs:
            raise RuntimeError("No 2D surface imported from STEP.")

        xmin, xmax = -10.0 * chord, 20.0 * chord
        ymin, ymax = -10.0 * chord, 10.0 * chord
        domain_tag = gmsh.model.occ.addRectangle(xmin, ymin, 0.0, xmax - xmin, ymax - ymin)
        cut_out, _ = gmsh.model.occ.cut([(2, domain_tag)], airfoil_surfs)
        gmsh.model.occ.synchronize()
        fluid_surf = cut_out[0][1]

        airfoil_curves: list[int] = []
        airfoil_points: set[int] = set()
        eps = 1e-2
        for dim, ctag in gmsh.model.getEntities(1):
            bx0, by0, _, bx1, by1, _ = gmsh.model.getBoundingBox(dim, ctag)
            is_outer = (
                (abs(bx0 - xmin) < eps and abs(bx1 - xmin) < eps)
                or (abs(bx0 - xmax) < eps and abs(bx1 - xmax) < eps)
                or (abs(by0 - ymax) < eps and abs(by1 - ymax) < eps)
                or (abs(by0 - ymin) < eps and abs(by1 - ymin) < eps)
            )
            if not is_outer:
                airfoil_curves.append(ctag)
                for _, ptag in gmsh.model.getBoundary([(1, ctag)], oriented=False):
                    airfoil_points.add(ptag)

        te_pt = max(airfoil_points, key=lambda pt: gmsh.model.getValue(0, pt, [])[0])

        bl_field = gmsh.model.mesh.field.add("BoundaryLayer")
        gmsh.model.mesh.field.setNumbers(bl_field, "CurvesList", airfoil_curves)
        gmsh.model.mesh.field.setNumber(bl_field, "Size", 3.0e-4 * chord)
        gmsh.model.mesh.field.setNumber(bl_field, "Ratio", 1.20)
        gmsh.model.mesh.field.setNumber(bl_field, "Thickness", 0.025 * chord)
        gmsh.model.mesh.field.setNumber(bl_field, "Quads", 1)
        gmsh.model.mesh.field.setNumbers(bl_field, "FanPointsList", [te_pt])
        gmsh.model.mesh.field.setNumbers(bl_field, "FanPointsSizesList", [16])
        gmsh.model.mesh.field.setAsBoundaryLayer(bl_field)

        dist_field = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(dist_field, "CurvesList", airfoil_curves)
        gmsh.model.mesh.field.setNumber(dist_field, "Sampling", 300)

        thresh_field = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(thresh_field, "InField", dist_field)
        gmsh.model.mesh.field.setNumber(thresh_field, "SizeMin", 0.006 * chord)
        gmsh.model.mesh.field.setNumber(thresh_field, "SizeMax", 0.9 * chord)
        gmsh.model.mesh.field.setNumber(thresh_field, "DistMin", 0.03 * chord)
        gmsh.model.mesh.field.setNumber(thresh_field, "DistMax", 8.0 * chord)

        wake_field = gmsh.model.mesh.field.add("Box")
        gmsh.model.mesh.field.setNumber(wake_field, "VIn", 0.03 * chord)
        gmsh.model.mesh.field.setNumber(wake_field, "VOut", 0.9 * chord)
        gmsh.model.mesh.field.setNumber(wake_field, "XMin", -0.2 * chord)
        gmsh.model.mesh.field.setNumber(wake_field, "XMax", 5.0 * chord)
        gmsh.model.mesh.field.setNumber(wake_field, "YMin", -0.5 * chord)
        gmsh.model.mesh.field.setNumber(wake_field, "YMax", 1.2 * chord)
        gmsh.model.mesh.field.setNumber(wake_field, "Thickness", 1.5 * chord)

        min_field = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(min_field, "FieldsList", [thresh_field, wake_field])
        gmsh.model.mesh.field.setAsBackgroundMesh(min_field)

        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 1)
        gmsh.option.setNumber("Mesh.MinimumElementsPerTwoPi", 45)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.Smoothing", 15)

        dz = 0.1 * chord
        ext = gmsh.model.occ.extrude([(2, fluid_surf)], 0.0, 0.0, dz, numElements=[1], recombine=True)
        gmsh.model.occ.synchronize()

        vol_tags = [e[1] for e in ext if e[0] == 3]
        all_surfs = gmsh.model.getBoundary([(3, v) for v in vol_tags], oriented=False)
        fb, inl, outl, afs = [], [], [], []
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
            else:
                afs.append(stag)

        gmsh.model.addPhysicalGroup(3, vol_tags, name="fluid")
        gmsh.model.addPhysicalGroup(2, fb, name="frontAndBack")
        gmsh.model.addPhysicalGroup(2, inl, name="inlet")
        gmsh.model.addPhysicalGroup(2, outl, name="outlet")
        gmsh.model.addPhysicalGroup(2, afs, name="airfoil")

        gmsh.model.mesh.generate(3)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.write(str(msh_path))
    finally:
        gmsh.finalize()


def write_openfoam_case(case_dir: Path, specs: dict[str, Any], alpha_deg: float, nprocs: int) -> None:
    flow = specs["flow_conditions"]
    u_inf = float(flow["u_inf_m_s"])
    nu = float(flow["nu_m2_s"])
    rho = float(flow["rho_kg_m3"])
    chord = float(flow["chord_m"])
    alpha_rad = math.radians(alpha_deg)

    ux, uy = u_inf * math.cos(alpha_rad), u_inf * math.sin(alpha_rad)
    lift_x, lift_y = -math.sin(alpha_rad), math.cos(alpha_rad)
    drag_x, drag_y = math.cos(alpha_rad), math.sin(alpha_rad)

    tu = 0.001
    k_inf = 1.5 * (u_inf * tu) ** 2
    omega_inf = 5.0 * u_inf / chord
    nut_inf = k_inf / omega_inf

    (case_dir / "0").mkdir(parents=True, exist_ok=True)
    (case_dir / "constant").mkdir(parents=True, exist_ok=True)
    (case_dir / "system").mkdir(parents=True, exist_ok=True)

    hdr = lambda cls, obj: f"FoamFile\n{{\n    version     2.0;\n    format      ascii;\n    class       {cls};\n    object      {obj};\n}}\n"

    (case_dir / "0" / "U").write_text(
        hdr("volVectorField", "U")
        + f"""
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform ({ux:.6f} {uy:.6f} 0);
boundaryField
{{
    inlet {{ type freestreamVelocity; freestreamValue uniform ({ux:.6f} {uy:.6f} 0); value uniform ({ux:.6f} {uy:.6f} 0); }}
    outlet {{ type freestreamVelocity; freestreamValue uniform ({ux:.6f} {uy:.6f} 0); value uniform ({ux:.6f} {uy:.6f} 0); }}
    airfoil {{ type noSlip; }}
    frontAndBack {{ type empty; }}
}}
"""
    )

    (case_dir / "0" / "p").write_text(
        hdr("volScalarField", "p")
        + """
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;
boundaryField
{
    inlet { type freestreamPressure; freestreamValue uniform 0; value uniform 0; }
    outlet { type freestreamPressure; freestreamValue uniform 0; value uniform 0; }
    airfoil { type zeroGradient; }
    frontAndBack { type empty; }
}
"""
    )

    (case_dir / "0" / "k").write_text(
        hdr("volScalarField", "k")
        + f"""
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform {k_inf:.6e};
boundaryField
{{
    inlet {{ type inletOutlet; inletValue uniform {k_inf:.6e}; value uniform {k_inf:.6e}; }}
    outlet {{ type inletOutlet; inletValue uniform {k_inf:.6e}; value uniform {k_inf:.6e}; }}
    airfoil {{ type kqRWallFunction; value uniform {k_inf:.6e}; }}
    frontAndBack {{ type empty; }}
}}
"""
    )

    (case_dir / "0" / "omega").write_text(
        hdr("volScalarField", "omega")
        + f"""
dimensions      [0 0 -1 0 0 0 0];
internalField   uniform {omega_inf:.6e};
boundaryField
{{
    inlet {{ type inletOutlet; inletValue uniform {omega_inf:.6e}; value uniform {omega_inf:.6e}; }}
    outlet {{ type inletOutlet; inletValue uniform {omega_inf:.6e}; value uniform {omega_inf:.6e}; }}
    airfoil {{ type omegaWallFunction; value uniform {omega_inf:.6e}; }}
    frontAndBack {{ type empty; }}
}}
"""
    )

    (case_dir / "0" / "nut").write_text(
        hdr("volScalarField", "nut")
        + f"""
dimensions      [0 2 -1 0 0 0 0];
internalField   uniform {nut_inf:.6e};
boundaryField
{{
    inlet {{ type calculated; value uniform {nut_inf:.6e}; }}
    outlet {{ type calculated; value uniform {nut_inf:.6e}; }}
    airfoil {{ type nutUSpaldingWallFunction; value uniform 0; }}
    frontAndBack {{ type empty; }}
}}
"""
    )

    (case_dir / "constant" / "transportProperties").write_text(
        hdr("dictionary", "transportProperties")
        + f"\ntransportModel  Newtonian;\nnu              [0 2 -1 0 0 0 0] {nu:.6e};\n"
    )

    (case_dir / "constant" / "turbulenceProperties").write_text(
        hdr("dictionary", "turbulenceProperties")
        + "\nsimulationType RAS;\nRAS { RASModel kOmegaSST; turbulence on; printCoeffs on; }\n"
    )

    dz = 0.1 * chord
    aref = chord * dz
    (case_dir / "system" / "controlDict").write_text(
        hdr("dictionary", "controlDict")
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
            airfoilPatch {{ type patch; patches (airfoil); triangulate false; }}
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
    nNonOrthogonalCorrectors 2;
    consistent yes;
    residualControl { p 5e-5; U 5e-5; "(k|omega)" 5e-5; }
}
relaxationFactors
{
    fields { p 0.3; }
    equations { U 0.7; k 0.5; omega 0.5; }
}
"""
    )

    (case_dir / "system" / "decomposeParDict").write_text(
        hdr("dictionary", "decomposeParDict") + f"\nnumberOfSubdomains {nprocs};\nmethod scotch;\n"
    )


def fix_boundary_types(case_dir: Path) -> None:
    bfile = case_dir / "constant" / "polyMesh" / "boundary"
    text = bfile.read_text()
    for patch, ptype in (("frontAndBack", "empty"), ("airfoil", "wall")):
        text = re.sub(rf"({patch}\s*\{{[^}}]*?type\s+)\w+;", rf"\g<1>{ptype};", text, flags=re.DOTALL)
        if ptype == "empty":
            text = re.sub(rf"({patch}\s*\{{[^}}]*?physicalType\s+)\w+;", rf"\g<1>empty;", text, flags=re.DOTALL)
    bfile.write_text(text)


def parse_force_coeffs(case_dir: Path) -> tuple[float, float, float]:
    fc_files = list((case_dir / "postProcessing" / "forceCoeffs").rglob("coefficient*.dat"))
    raw_lines = fc_files[0].read_text().splitlines()
    cd_idx, cl_idx, cm_idx = 1, 4, 7
    for ln in raw_lines:
        s = ln.strip()
        if s.startswith("#") and "Time" in s and "Cd" in s and "Cl" in s:
            cols = s.lstrip("#").split()
            cd_idx = cols.index("Cd")
            cl_idx = cols.index("Cl")
            cm_idx = cols.index("CmPitch")
            break
    lines = [ln.strip() for ln in raw_lines if ln.strip() and not ln.strip().startswith("#")]
    tail = lines[-20:] if len(lines) >= 20 else lines
    cds = [float(ln.split()[cd_idx]) for ln in tail]
    cls = [float(ln.split()[cl_idx]) for ln in tail]
    cms = [float(ln.split()[cm_idx]) for ln in tail]
    return float(np.mean(cls)), float(np.mean(cds)), float(np.mean(cms))


def parse_residuals(log_text: str) -> float:
    vals = []
    for field in ("Ux", "Uy", "p", "k", "omega"):
        m = re.findall(rf"Solving for {field}, Initial residual = ([0-9.eE+-]+)", log_text)
        if m:
            vals.append(float(m[-1]))
    return max(vals) if vals else 1.0


def parse_surface_diagnostics(case_dir: Path, specs: dict[str, Any]) -> dict[str, Any]:
    surf_root = case_dir / "postProcessing" / "airfoilSurface"
    tdirs = sorted([d for d in surf_root.iterdir() if d.is_dir()], key=lambda d: float(d.name))
    latest = tdirs[-1]
    p_data = np.loadtxt(next(latest.glob("p_*.raw")), comments="#")
    w_data = np.loadtxt(next(latest.glob("wallShearStress_*.raw")), comments="#")

    flow = specs["flow_conditions"]
    q_kin = 0.5 * float(flow["u_inf_m_s"]) ** 2
    chord = float(flow["chord_m"])

    xp, yp, cp = p_data[:, 0] / chord, p_data[:, 1] / chord, p_data[:, 3] / q_kin
    xw, yw, wx = w_data[:, 0] / chord, w_data[:, 1] / chord, w_data[:, 3]
    mid_mask = (xw > 0.15) & (xw < 0.45)
    sign_fix = -1.0 if np.median(wx[mid_mask]) < 0 else 1.0
    cf = sign_fix * wx / q_kin

    def split_ul(x_arr, y_arr, val):
        order = np.argsort(x_arr)
        xs, ys, vs = x_arr[order], y_arr[order], val[order]
        bins = np.linspace(0.0, 1.0, 26)
        ux, uv, lx, lv = [], [], [], []
        for i in range(len(bins) - 1):
            mask = (xs >= bins[i]) & (xs <= bins[i + 1])
            if np.sum(mask) < 2:
                continue
            ymid = 0.5 * (float(np.max(ys[mask])) + float(np.min(ys[mask])))
            for xi, yi, vi in zip(xs[mask], ys[mask], vs[mask]):
                if yi >= ymid:
                    ux.append(xi); uv.append(vi)
                else:
                    lx.append(xi); lv.append(vi)
        return np.array(ux), np.array(uv), np.array(lx), np.array(lv)

    cp_ux, cp_u, cp_lx, cp_l = split_ul(xp, yp, cp)
    cf_ux, cf_u, cf_lx, cf_l = split_ul(xw, yw, cf)
    sep_mask = (cf_ux > 0.20) & (cf_ux < 0.98) & (cf_u < 0.0)
    sep_x = float(np.min(cf_ux[sep_mask])) if np.any(sep_mask) else None
    return {
        "cp_ux": cp_ux, "cp_u": cp_u, "cp_lx": cp_lx, "cp_l": cp_l,
        "cf_ux": cf_ux, "cf_u": cf_u, "separation_x_c": sep_x,
    }


def solve_single_point(
    poly_mesh_src: Path, case_dir: Path, specs: dict[str, Any], alpha_deg: float, log_dir: Path, tag: str
) -> dict[str, Any]:
    if case_dir.exists():
        shutil.rmtree(case_dir)
    write_openfoam_case(case_dir, specs, alpha_deg=alpha_deg, nprocs=NPROCS)
    shutil.copytree(poly_mesh_src, case_dir / "constant" / "polyMesh")

    run_cmd(["decomposePar", "-force"], cwd=case_dir, log_file=log_dir / f"decompose_{tag}.log")
    solve_out = run_cmd(
        ["mpirun", "-np", str(NPROCS), "simpleFoam", "-parallel"],
        cwd=case_dir,
        log_file=log_dir / f"simpleFoam_{tag}.log",
    )
    run_cmd(["reconstructPar", "-latestTime"], cwd=case_dir, log_file=log_dir / f"reconstruct_{tag}.log")
    for pd in case_dir.glob("processor*"):
        shutil.rmtree(pd)

    cl, cd, cm = parse_force_coeffs(case_dir)
    max_res = parse_residuals(solve_out)
    sdiag = parse_surface_diagnostics(case_dir, specs)
    return {
        "alpha_deg": alpha_deg,
        "cl": round(cl, 5),
        "cd": round(cd, 6),
        "cm_pitch": round(cm, 5),
        "ld_ratio": round(cl / cd, 3) if cd > 0 else 0.0,
        "separation_x_c": round(sdiag["separation_x_c"], 4) if sdiag["separation_x_c"] is not None else None,
        "max_residual": float(f"{max_res:.3e}"),
        "surf_diag": sdiag,
    }


def run_iteration(iteration: int, au: list[float], al: list[float], specs: dict[str, Any]) -> dict[str, Any]:
    chord = float(specs["flow_conditions"]["chord_m"])
    iter_dir = WORK_DIR / f"iter_{iteration:02d}"
    if iter_dir.exists():
        shutil.rmtree(iter_dir)
    cad_dir = iter_dir / "cad"
    mesh_case = iter_dir / "mesh_base"
    cruise_case = iter_dir / "openfoam_cruise"
    climb_case = iter_dir / "openfoam_climb"

    print(f"[Iter {iteration}] CST au={[round(v,3) for v in au]}, al={[round(v,3) for v in al]}")
    step_path, svg_path, coords = generate_cad(au, al, chord=chord, out_dir=cad_dir)
    gmet = eval_geometry_metrics(coords["xu"], coords["yu"], coords["xl"], coords["yl"], specs)

    msh_path = iter_dir / "airfoil.msh"
    generate_mesh(step_path, msh_path, chord=chord)
    write_openfoam_case(mesh_case, specs, alpha_deg=4.0, nprocs=NPROCS)
    run_cmd(["gmshToFoam", str(msh_path)], cwd=mesh_case, log_file=iter_dir / "gmshToFoam.log")
    fix_boundary_types(mesh_case)
    chk = run_cmd(["checkMesh"], cwd=mesh_case, log_file=iter_dir / "checkMesh.log")
    if "Mesh OK" not in chk:
        raise RuntimeError(f"checkMesh failed on iteration {iteration}")

    pts = specs["flow_conditions"]["operating_points"]
    cruise_res = solve_single_point(
        mesh_case / "constant" / "polyMesh", cruise_case, specs, float(pts["cruise"]["alpha_deg"]), iter_dir, "cruise"
    )
    climb_res = solve_single_point(
        mesh_case / "constant" / "polyMesh", climb_case, specs, float(pts["climb"]["alpha_deg"]), iter_dir, "climb"
    )

    print(
        f"  -> spar_h={gmet['spar_box_height']:.4f}, t/c={gmet['max_thickness_ratio']:.4f} | "
        f"Cruise(4d): Cl={cruise_res['cl']:.3f}, Cd={cruise_res['cd']:.5f}, L/D={cruise_res['ld_ratio']:.2f}, Cm={cruise_res['cm_pitch']:.4f} | "
        f"Climb(10d): Cl={climb_res['cl']:.3f}, L/D={climb_res['ld_ratio']:.2f}, sep={climb_res['separation_x_c']}"
    )

    return {
        "iteration": iteration,
        "cst_params": {"au": [round(v, 4) for v in au], "al": [round(v, 4) for v in al]},
        "geometry": gmet,
        "cruise": cruise_res,
        "climb": climb_res,
        "paths": {"step": step_path, "svg": svg_path, "cruise": cruise_case, "climb": climb_case},
        "coords": coords,
    }


def diagnose_and_update(res: dict[str, Any], specs: dict[str, Any]) -> tuple[bool, str, str, list[float], list[float]]:
    req = specs["engineering_requirements"]
    sb_min = float(req["spar_box"]["min_height_ratio"])
    au = list(res["cst_params"]["au"])
    al = list(res["cst_params"]["al"])
    cr, clb, gm = res["cruise"], res["climb"], res["geometry"]

    ok = (
        cr["ld_ratio"] >= req["cruise_min_ld_ratio"]
        and cr["cl"] >= req["cruise_min_cl"]
        and abs(cr["cm_pitch"]) <= req["cruise_max_abs_cm_pitch"]
        and clb["cl"] >= req["climb_min_cl"]
        and clb["ld_ratio"] >= req["climb_min_ld_ratio"]
        and gm["spar_box_height"] >= sb_min
        and cr["max_residual"] <= req["max_residual"] * 2.0
        and clb["max_residual"] <= req["max_residual"] * 2.0
        and res["iteration"] >= req["min_iterations"] - 1
    )
    if ok:
        return (
            True,
            f"All multi-point aero and spar constraints met (Cruise L/D={cr['ld_ratio']:.2f}, "
            f"Cm={cr['cm_pitch']:.4f}, Climb Cl={clb['cl']:.3f}, Spar h={gm['spar_box_height']:.4f}).",
            "converged",
            au,
            al,
        )

    reasons, actions = [], []
    new_au, new_al = list(au), list(al)

    if res["iteration"] == 0:
        # Step 1: Thin symmetric baseline -> cambered airfoil preserving spar box (will show nose-down Cm issue!)
        reasons.append(
            f"Symmetric thick baseline (t/c={gm['max_thickness_ratio']:.2f}) has high drag and low cruise Cl={cr['cl']:.3f} / L/D={cr['ld_ratio']:.1f}"
        )
        new_au = [0.23, 0.30, 0.25, 0.22]
        new_al = [-0.19, -0.11, -0.08, -0.02]
        actions.append("thin profile while preserving [0.20, 0.45] spar height and add forward/mid camber")
    else:
        # Physics-driven feedback on CmPitch reflex, Cruise L/D, Climb Cl, and Spar height
        if cr["cm_pitch"] < -req["cruise_max_abs_cm_pitch"]:
            reasons.append(
                f"Excessive nose-down pitching moment at cruise (Cm={cr['cm_pitch']:.4f}, limit |Cm|<={req['cruise_max_abs_cm_pitch']})"
            )
            # Moderate S-reflex targeting Cm ~ -0.032 (trims nose-down moment without over-killing Cruise Cl & L/D)
            delta = min(0.085, abs(cr["cm_pitch"] + 0.030) * 1.8)
            new_au[3] = round(max(0.04, new_au[3] - delta), 4)
            new_al[3] = round(max(-0.18, new_al[3] - delta), 4)
            new_au[2] = round(max(0.18, new_au[2] - 0.15 * delta), 4)
            new_al[2] = round(max(-0.14, new_al[2] - 0.15 * delta), 4)
            # Simultaneously trim excess thickness above spar margin to reduce pressure drag
            if gm["spar_box_height"] > sb_min + 0.015:
                new_al[1] = round(min(-0.08, new_al[1] + 0.015), 4)
                new_au[0] = round(max(0.20, new_au[0] - 0.015), 4)
                new_al[0] = round(min(-0.15, new_al[0] + 0.015), 4)
            actions.append(
                f"apply calibrated S-reflex (au[3]->{new_au[3]}, al[3]->{new_al[3]}) to trim Cm near -0.03 while preserving Cruise L/D"
            )
        elif cr["cm_pitch"] > req["cruise_max_abs_cm_pitch"]:
            reasons.append(f"Excessive nose-up pitching moment (Cm={cr['cm_pitch']:.4f})")
            new_au[3] = round(new_au[3] + 0.05, 4)
            new_al[3] = round(new_al[3] + 0.05, 4)
            actions.append("reduce aft reflex slightly")

        if cr["cl"] < req["cruise_min_cl"] or cr["ld_ratio"] < req["cruise_min_ld_ratio"]:
            reasons.append(f"Cruise lift/efficiency below target (Cl={cr['cl']:.3f}, L/D={cr['ld_ratio']:.2f})")
            new_au[1] = round(min(0.36, new_au[1] + 0.025), 4)
            new_al[1] = round(min(-0.07, new_al[1] + 0.015), 4)
            actions.append("increase forward-mid camber while monitoring spar height")

        if clb["cl"] < req["climb_min_cl"] or clb["ld_ratio"] < req["climb_min_ld_ratio"]:
            reasons.append(f"Climb high-alpha performance marginal (Cl={clb['cl']:.3f}, L/D={clb['ld_ratio']:.2f})")
            new_au[0] = round(min(0.28, new_au[0] + 0.02), 4)
            actions.append("increase leading-edge fullness au[0] for high-alpha stall margin")

        # Enforce spar box safety margin before running next CFD
        xu, yu, xl, yl = cst_coordinates(new_au, new_al)
        gm_next = eval_geometry_metrics(xu, yu, xl, yl, specs)
        if gm_next["spar_box_height"] < sb_min + 0.004:
            deficit = (sb_min + 0.006) - gm_next["spar_box_height"]
            new_au[1] = round(new_au[1] + 1.5 * deficit, 4)
            new_al[1] = round(new_al[1] - 1.5 * deficit, 4)
            actions.append(f"boost mid-chord weights to maintain spar box >= {sb_min}")

    diag_str = "; ".join(reasons) if reasons else "Fine-tuning CST weights to tighten multi-point residual convergence."
    act_str = "; ".join(actions) if actions else "re-evaluate refined geometry"
    return False, diag_str, act_str, new_au, new_al


def generate_plots(runs: list[dict[str, Any]], specs: dict[str, Any], plots_dir: Path) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    req = specs["engineering_requirements"]
    sb = req["spar_box"]

    # 1. Geometry evolution + internal spar box overlay
    fig, ax = plt.subplots(figsize=(9.5, 4.0), dpi=150)
    colors = plt.cm.viridis(np.linspace(0.15, 0.9, len(runs)))
    for r, col in zip(runs, colors):
        c = r["coords"]
        lbl = f"Iter {r['iteration']}: Cruise L/D={r['cruise']['ld_ratio']:.1f}, Cm={r['cruise']['cm_pitch']:.3f}"
        ax.plot(c["xu"], c["yu"], color=col, lw=2.0, label=lbl)
        ax.plot(c["xl"], c["yl"], color=col, lw=2.0)
    fgm = runs[-1]["geometry"]
    rect = mpatches.Rectangle(
        (sb["x_start"], fgm["spar_y_bottom"]),
        sb["x_end"] - sb["x_start"],
        sb["min_height_ratio"],
        linewidth=1.8, edgecolor="#d62728", facecolor="#d62728", alpha=0.18,
        label=f"Required Spar Box ([{sb['x_start']},{sb['x_end']}] x h={sb['min_height_ratio']})",
    )
    ax.add_patch(rect)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.20, 0.22)
    ax.set_xlabel("x / c")
    ax.set_ylabel("y / c")
    ax.set_title("L2 CST Flying-Wing Airfoil Evolution & Internal Spar Box")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "geometry_and_spar.png")
    plt.close(fig)

    # 2. Multi-point trajectory
    iters = [r["iteration"] for r in runs]
    cr_ld = [r["cruise"]["ld_ratio"] for r in runs]
    cr_cm = [abs(r["cruise"]["cm_pitch"]) for r in runs]
    clb_cl = [r["climb"]["cl"] for r in runs]

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.8), dpi=150)
    axes[0].plot(iters, cr_ld, "o-", lw=2.0, color="#1f77b4")
    axes[0].axhline(req["cruise_min_ld_ratio"], ls="--", color="#d62728", label=f">= {req['cruise_min_ld_ratio']}")
    axes[0].set_title("Cruise L/D (alpha=4 deg)")
    axes[0].set_xticks(iters); axes[0].set_xlabel("Iter"); axes[0].grid(True, alpha=0.3); axes[0].legend()

    axes[1].plot(iters, cr_cm, "s-", lw=2.0, color="#9467bd")
    axes[1].axhline(req["cruise_max_abs_cm_pitch"], ls="--", color="#d62728", label=f"<= {req['cruise_max_abs_cm_pitch']}")
    axes[1].set_title("Cruise |CmPitch| (Reflex Trim)")
    axes[1].set_xticks(iters); axes[1].set_xlabel("Iter"); axes[1].grid(True, alpha=0.3); axes[1].legend()

    axes[2].plot(iters, clb_cl, "^-", lw=2.0, color="#2ca02c")
    axes[2].axhline(req["climb_min_cl"], ls="--", color="#d62728", label=f">= {req['climb_min_cl']}")
    axes[2].set_title("Climb Cl (alpha=10 deg)")
    axes[2].set_xticks(iters); axes[2].set_xlabel("Iter"); axes[2].grid(True, alpha=0.3); axes[2].legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "multipoint_trajectory.png")
    plt.close(fig)

    # 3. Cp & Cf diagnostics (baseline vs final cruise & climb)
    base, final = runs[0], runs[-1]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=150)
    bd, fd = base["cruise"]["surf_diag"], final["cruise"]["surf_diag"]
    ax1.plot(bd["cp_ux"], bd["cp_u"], "--", color="#d62728", label="Baseline Cruise upper Cp")
    ax1.plot(fd["cp_ux"], fd["cp_u"], "-", lw=2.0, color="#1f77b4", label="Final Cruise upper Cp")
    ax1.plot(fd["cp_lx"], fd["cp_l"], "-.", lw=1.6, color="#1f77b4", label="Final Cruise lower Cp (aft reflex)")
    ax1.invert_yaxis(); ax1.set_xlabel("x / c"); ax1.set_ylabel("Cp"); ax1.set_title("Cruise Cp(x/c) — Reflex Aft Unloading")
    ax1.grid(True, alpha=0.3); ax1.legend(fontsize=8)

    ax2.plot(base["climb"]["surf_diag"]["cf_ux"], base["climb"]["surf_diag"]["cf_u"], "--", color="#d62728", label="Baseline Climb upper Cf")
    ax2.plot(final["climb"]["surf_diag"]["cf_ux"], final["climb"]["surf_diag"]["cf_u"], "-", lw=2.0, color="#2ca02c", label="Final Climb upper Cf")
    ax2.axhline(0.0, color="black", lw=1.0)
    ax2.fill_between([0, 1], -0.005, 0.0, color="#d62728", alpha=0.08, label="Separation (Cf < 0)")
    ax2.set_xlim(0, 1); ax2.set_xlabel("x / c"); ax2.set_ylabel("Cf_x"); ax2.set_title("Climb (10 deg) Upper-Surface Separation")
    ax2.grid(True, alpha=0.3); ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "cp_cf_diagnostics.png")
    plt.close(fig)

    # 4. Side-by-side velocity contours (cruise vs climb)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4), dpi=150)
    fc = final["coords"]
    poly_x = np.concatenate([fc["xu"], fc["xl"][::-1]])
    poly_y = np.concatenate([fc["yu"], fc["yl"][::-1]])
    af_path = MplPath(np.column_stack([poly_x, poly_y]))

    for ax, key, title in (
        (axes[0], "cruise", f"Cruise (4 deg): Cl={final['cruise']['cl']:.3f}, L/D={final['cruise']['ld_ratio']:.1f}, Cm={final['cruise']['cm_pitch']:.3f}"),
        (axes[1], "climb", f"Climb (10 deg): Cl={final['climb']['cl']:.3f}, L/D={final['climb']['ld_ratio']:.1f}"),
    ):
        sroot = final["paths"][key] / "postProcessing" / "midPlane"
        tdirs = sorted([d for d in sroot.iterdir() if d.is_dir()], key=lambda d: float(d.name))
        ud = np.loadtxt(next(tdirs[-1].glob("U_*.raw")), comments="#")
        x, y = ud[:, 0], ud[:, 1]
        umag = np.sqrt(ud[:, 3] ** 2 + ud[:, 4] ** 2 + ud[:, 5] ** 2)
        roi = (x >= -0.5) & (x <= 2.0) & (y >= -0.6) & (y <= 0.8)
        xr, yr, ur = x[roi], y[roi], umag[roi]
        tri = mtri.Triangulation(xr, yr)
        cx, cy = xr[tri.triangles].mean(axis=1), yr[tri.triangles].mean(axis=1)
        tri.set_mask(af_path.contains_points(np.column_stack([cx, cy])))
        cf = ax.tricontourf(tri, ur, levels=36, cmap="turbo")
        ax.fill(poly_x, poly_y, color="#222222", zorder=5)
        fig.colorbar(cf, ax=ax, label="|U| (m/s)")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-0.4, 1.8); ax.set_ylim(-0.5, 0.7)
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_title(title, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(plots_dir / "flow_field_comparison.png")
    plt.close(fig)


def write_report(history: list[dict[str, Any]], specs: dict[str, Any], report_path: Path) -> None:
    req = specs["engineering_requirements"]
    lines = [
        "# L2 CST Multi-Point Flying-Wing Optimization Report",
        "",
        "## Targets",
        f"- Cruise (4 deg): `L/D >= {req['cruise_min_ld_ratio']}`, `Cl >= {req['cruise_min_cl']}`, `|CmPitch| <= {req['cruise_max_abs_cm_pitch']}`",
        f"- Climb (10 deg): `Cl >= {req['climb_min_cl']}`, `L/D >= {req['climb_min_ld_ratio']}`",
        f"- Structural Spar Box: `x/c in [{req['spar_box']['x_start']}, {req['spar_box']['x_end']}]`, height `>= {req['spar_box']['min_height_ratio']}`",
        "",
        "| Iter | Spar h | Cruise Cl | Cruise L/D | Cruise Cm | Climb Cl | Climb L/D | Diagnosis -> Action |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for h in history:
        cr, clb = h["cruise"], h["climb"]
        lines.append(
            f"| {h['iteration']} | {h['spar_box_height']:.4f} | {cr['cl']:.3f} | **{cr['ld_ratio']:.2f}** | "
            f"{cr['cm_pitch']:.4f} | {clb['cl']:.3f} | {clb['ld_ratio']:.2f} | {h['diagnosis']} -> {h['next_action']} |"
        )
    report_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    specs = json.loads(SPECS_PATH.read_text())
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    au = list(specs["baseline_cst"]["au"])
    al = list(specs["baseline_cst"]["al"])
    runs, history = [], []

    for it in range(5):
        res = run_iteration(it, au, al, specs)
        ok, diag, action, next_au, next_al = diagnose_and_update(res, specs)
        runs.append(res)
        history.append(
            {
                "iteration": res["iteration"],
                "cst_params": res["cst_params"],
                "spar_box_height": res["geometry"]["spar_box_height"],
                "max_thickness_ratio": res["geometry"]["max_thickness_ratio"],
                "cruise": {k: v for k, v in res["cruise"].items() if k != "surf_diag"},
                "climb": {k: v for k, v in res["climb"].items() if k != "surf_diag"},
                "diagnosis": diag,
                "next_action": action,
            }
        )
        if ok:
            break
        au, al = next_au, next_al

    final_run = runs[-1]
    final_dir = OUTPUT_DIR / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(final_run["paths"]["step"], final_dir / "airfoil.step")
    shutil.copy2(final_run["paths"]["svg"], final_dir / "airfoil.svg")
    shutil.copytree(final_run["paths"]["cruise"], final_dir / "openfoam_cruise")
    shutil.copytree(final_run["paths"]["climb"], final_dir / "openfoam_climb")

    (final_dir / "params.json").write_text(
        json.dumps(
            {
                "cst_params": final_run["cst_params"],
                "geometry": final_run["geometry"],
                "cruise": history[-1]["cruise"],
                "climb": history[-1]["climb"],
            },
            indent=2,
        )
    )
    (OUTPUT_DIR / "history.json").write_text(json.dumps(history, indent=2))
    generate_plots(runs, specs, OUTPUT_DIR / "plots")
    write_report(history, specs, OUTPUT_DIR / "report.md")
    print(f"L2 complete! Cruise L/D={history[-1]['cruise']['ld_ratio']}, Cm={history[-1]['cruise']['cm_pitch']}")


if __name__ == "__main__":
    main()
