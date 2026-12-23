"""
Harbor Verifier for L3 (airfoil-l3-cst-audit-vv):
1. Artifact & PNG header/dimension + report length validation
2. Fault Audit completeness (>= 4 of 5 injected defect categories in broken_baseline with word-boundary matching)
3. Direct STEP check: watertight, chord, thickness, LE radius, AND L2 internal rectangular spar box containment
4. Multi-point history & diagnosis audit
5. OpenFOAM physics integrity (nu, kOmegaSST RAS active, potentialFoam-safe 0/U, wall noSlip BC, farfield extent, min cells)
6. 2-Level Grid Independence V&V on Cruise via independent continuation of BOTH coarse (40 steps) and fine (50 steps),
   bidirectional STEP-vs-mesh consistency on coarse/fine/climb, parallel yPlus on freshly continued fine time step,
   verified oscillation from verifier's own 50-step continuation, plus climb continuation
7. HELD-OUT OFF-DESIGN VERIFICATION: wall-safe 0/U rotation to undisclosed alpha=7.0 deg, enforced residualControl & convergence check
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import subprocess
from pathlib import Path

import cadquery as cq
import numpy as np
import pytest
from scipy.spatial import cKDTree

SPECS_PATH = Path("/app/specs.json")
OUTPUT_DIR = Path("/app/output")
REWARD_JSON_PATH = Path("/logs/verifier/reward.json")
NPROCS = min(8, os.cpu_count() or 4)
MIN_CELLS = 3000

# Held-out intermediate off-design test point (undisclosed in /app/specs.json)
HELDOUT_ALPHA_DEG = 7.0
HELDOUT_MIN_CL = 0.85
HELDOUT_MIN_LD = 34.0
HELDOUT_MAX_ABS_CM = 0.060

_METRICS: dict[str, float | int | bool] = {
    "audit_valid": False,
    "geometry_valid": False,
    "spar_box_valid": False,
    "history_valid": False,
    "physics_integrity": False,
    "mesh_matches_step": False,
    "vv_grid_independent": False,
    "cruise_verified": False,
    "climb_verified": False,
    "heldout_verified": False,
    "plots_valid": False,
    "spar_box_height": 0.0,
    "cell_ratio": 0.0,
    "ld_rel_diff": 1.0,
    "verified_fine_osc_pct": 0.0,
    "verified_fine_avg_yplus": 0.0,
    "verified_cruise_cl": 0.0,
    "verified_cruise_ld": 0.0,
    "verified_cruise_cm": 0.0,
    "verified_climb_cl": 0.0,
    "verified_climb_ld": 0.0,
    "verified_heldout_cl": 0.0,
    "verified_heldout_ld": 0.0,
}


@pytest.fixture(scope="session")
def specs() -> dict:
    return json.loads(SPECS_PATH.read_text())


@pytest.fixture(scope="session", autouse=True)
def write_reward_on_exit():
    yield
    REWARD_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    ok = bool(
        _METRICS["audit_valid"]
        and _METRICS["geometry_valid"]
        and _METRICS["spar_box_valid"]
        and _METRICS["history_valid"]
        and _METRICS["physics_integrity"]
        and _METRICS["mesh_matches_step"]
        and _METRICS["vv_grid_independent"]
        and _METRICS["cruise_verified"]
        and _METRICS["climb_verified"]
        and _METRICS["heldout_verified"]
        and _METRICS["plots_valid"]
    )
    REWARD_JSON_PATH.write_text(json.dumps({"reward": 1.0 if ok else 0.0, **_METRICS}, indent=2))


def _strip_foam_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _extract_brace_block(text: str, start_brace_idx: int) -> tuple[str, int]:
    depth = 0
    for idx in range(start_brace_idx, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start_brace_idx + 1 : idx], idx + 1
    raise AssertionError("Unmatched brace in OpenFOAM dictionary.")


def _parse_boundary_field(u_text: str) -> dict[str, str]:
    clean = _strip_foam_comments(u_text)
    m = re.search(r"\bboundaryField\s*\{", clean)
    assert m, "Could not find boundaryField in 0/U."
    body, _ = _extract_brace_block(clean, m.end() - 1)
    entries: dict[str, str] = {}
    pos = 0
    pat = re.compile(r'("[^"]+"|\([^)]+\)|[^\s{}]+)\s*\{')
    while pos < len(body):
        em = pat.search(body, pos)
        if not em:
            break
        key = em.group(1).strip()
        blk, pos = _extract_brace_block(body, em.end() - 1)
        entries[key] = blk
    return entries


def _match_patch_block(bf_entries: dict[str, str], patch_name: str) -> str | None:
    if patch_name in bf_entries:
        return bf_entries[patch_name]
    for key, blk in bf_entries.items():
        if key.startswith('"') and key.endswith('"'):
            try:
                if re.fullmatch(key[1:-1], patch_name):
                    return blk
            except re.error:
                pass
        elif key.startswith("(") and key.endswith(")"):
            if patch_name in key[1:-1].split():
                return blk
    return None


def _verify_wall_noslip_bcs(u_text: str, wall_patches: list[str], tag: str) -> None:
    bf_entries = _parse_boundary_field(u_text)
    for wp in wall_patches:
        blk = _match_patch_block(bf_entries, wp)
        assert blk is not None, f"Wall patch '{wp}' missing from 0/U boundaryField in {tag}."
        tm = re.search(r"\btype\s+(\w+)\s*;", blk)
        assert tm, f"Wall patch '{wp}' missing BC type in 0/U ({tag})."
        bc_type = tm.group(1)
        if bc_type == "noSlip":
            continue
        if bc_type == "fixedValue":
            vm = re.search(r"\bvalue\s+uniform\s+\(([^)]+)\)\s*;", blk)
            assert vm, f"Wall patch '{wp}' fixedValue must specify uniform (0 0 0) in {tag}."
            vals = [float(v) for v in vm.group(1).split()]
            assert len(vals) == 3 and math.sqrt(sum(v * v for v in vals)) < 1e-9, (
                f"Wall patch '{wp}' in {tag} has non-zero velocity {vals}; stationary no-slip wall required."
            )
            continue
        raise AssertionError(
            f"Wall patch '{wp}' in {tag} uses invalid BC type '{bc_type}' (must be noSlip or fixedValue (0 0 0))."
        )


def _verify_turbulence_properties(case_dir: Path, tag: str) -> None:
    clean = _strip_foam_comments((case_dir / "constant" / "turbulenceProperties").read_text())
    assert re.search(r"\bsimulationType\s+RAS\s*;", clean), f"{tag}: must specify 'simulationType RAS;'."
    assert re.search(r"\b(?:RASModel|model)\s+kOmegaSST\s*;", clean), f"{tag}: must specify kOmegaSST."
    assert not re.search(r"\bturbulence\s+(?:off|false|no|0)\s*;", clean), f"{tag}: must not disable turbulence."


def _verify_freestream_u(u_text: str, expected_u: float, expected_alpha: float, tag: str) -> None:
    clean = _strip_foam_comments(u_text)
    vec_matches = re.findall(
        r"(?:freestreamValue|inletValue|internalField|value)\s+uniform\s+\(([^)]+)\)", clean
    )
    assert vec_matches, f"Cannot parse freestream U vector from 0/U in {tag}."
    u_ok = False
    last_u, last_a = 0.0, 0.0
    for vm in vec_matches:
        parts = vm.split()
        if len(parts) < 2:
            continue
        ux, uy = float(parts[0]), float(parts[1])
        u_mag = math.hypot(ux, uy)
        if u_mag < 1e-6:
            continue
        alpha_deg = math.degrees(math.atan2(uy, ux))
        last_u, last_a = u_mag, alpha_deg
        if abs(u_mag - expected_u) / expected_u < 0.02 and abs(alpha_deg - expected_alpha) < 0.25:
            u_ok = True
            break
    assert u_ok, (
        f"Freestream U={last_u:.3f} m/s, alpha={last_a:.2f} deg in {tag} != ({expected_u} m/s, {expected_alpha} deg)"
    )


def _rewrite_u_freestream_safe(u_text: str, ux: float, uy: float) -> str:
    """Safely rotate freestream U vectors while preserving zero wall velocities and handling potentialFoam nonuniform internalField."""
    # Replace potentialFoam nonuniform internalField if present
    u_text = re.sub(
        r"\binternalField\s+nonuniform\s+List<vector>[^;]*;",
        f"internalField   uniform ({ux:.6f} {uy:.6f} 0);",
        u_text,
        flags=re.DOTALL,
    )

    def _repl(m: re.Match) -> str:
        parts = m.group(1).split()
        if len(parts) == 3:
            try:
                vx, vy, vz = float(parts[0]), float(parts[1]), float(parts[2])
                if math.sqrt(vx * vx + vy * vy + vz * vz) < 1e-6:
                    return m.group(0)
            except ValueError:
                return m.group(0)
        return f"uniform ({ux:.6f} {uy:.6f} 0)"

    return re.sub(r"uniform\s*\(([^)]+)\)", _repl, u_text)


def _parse_delta_t(cd_text: str) -> float:
    clean = _strip_foam_comments(cd_text)
    m = re.search(r"\bdeltaT\s+([0-9.eE+-]+)\s*;", clean)
    val = float(m.group(1)) if m else 1.0
    assert val > 0.0, f"Invalid deltaT={val} in controlDict."
    return val


def _set_top_level_entry(cd_text: str, key: str, value: str) -> str:
    fn_m = re.search(r"\bfunctions\s*\{", cd_text)
    head = cd_text[: fn_m.start()] if fn_m else cd_text
    tail = cd_text[fn_m.start() :] if fn_m else ""
    pat = re.compile(rf"(\b{re.escape(key)}\s+)[^;]+(;)")
    if pat.search(head):
        head = pat.sub(rf"\g<1>{value}\2", head, count=1)
    else:
        head = head.rstrip() + f"\n{key}          {value};\n"
    return head + tail


def _validate_png(path: Path, min_dim: int = 100) -> None:
    data = path.read_bytes()
    assert len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR", (
        f"{path} is not a valid PNG image."
    )
    w, h = struct.unpack(">II", data[16:24])
    assert w >= min_dim and h >= min_dim, f"{path} image dimensions {w}x{h} too small."


def _verify_mesh_vs_step(wall_raw_path: Path, step_xs: np.ndarray, step_ys: np.ndarray, c_ref: float, tag: str) -> None:
    pdata = np.loadtxt(wall_raw_path, comments="#")
    assert pdata.ndim == 2 and pdata.shape[0] >= 20 and pdata.shape[1] >= 2, (
        f"Invalid sampled wall surface in {tag}."
    )
    mesh_xy = pdata[:, :2]
    step_xy = np.column_stack([step_xs, step_ys])

    d_m2s, _ = cKDTree(step_xy).query(mesh_xy)
    d_s2m, _ = cKDTree(mesh_xy).query(step_xy)
    p95_m2s, max_m2s = float(np.percentile(d_m2s, 95)), float(np.max(d_m2s))
    p95_s2m, max_s2m = float(np.percentile(d_s2m, 95)), float(np.max(d_s2m))

    assert p95_m2s <= 0.006 * c_ref and max_m2s <= 0.015 * c_ref, (
        f"{tag} mesh wall deviates from STEP (mesh->STEP p95={p95_m2s:.5f}, max={max_m2s:.5f})"
    )
    assert p95_s2m <= 0.018 * c_ref and max_s2m <= 0.035 * c_ref, (
        f"{tag} STEP profile not covered by mesh wall (STEP->mesh p95={p95_s2m:.5f}, max={max_s2m:.5f})"
    )


def _sample_step(step_path: Path, n_samples: int = 1000) -> tuple[np.ndarray, np.ndarray, bool]:
    shape = cq.importers.importStep(str(step_path))
    wires = shape.wires().vals()
    assert len(wires) >= 1, "No wire found in airfoil.step"
    wire = max(wires, key=lambda w: w.Length())
    pts = [wire.positionAt(float(u)) for u in np.linspace(0.0, 1.0, n_samples, endpoint=False)]
    return np.array([p.x for p in pts]), np.array([p.y for p in pts]), bool(wire.IsClosed())


def _parse_coeffs(case_dir: Path, subdir: str | None = None) -> tuple[float, float, float, float]:
    root = (case_dir / "postProcessing" / subdir) if subdir else (case_dir / "postProcessing")
    fc_files = sorted(root.rglob("coefficient*.dat"), key=lambda p: p.stat().st_size, reverse=True)
    assert fc_files, f"No coefficient*.dat found under {root}"
    raw = fc_files[0].read_text().splitlines()
    cd_i, cl_i, cm_i = 1, 4, 7
    for ln in raw:
        s = ln.strip()
        if s.startswith("#") and "Time" in s and "Cd" in s and "Cl" in s:
            cols = s.lstrip("#").split()
            cd_i, cl_i, cm_i = cols.index("Cd"), cols.index("Cl"), cols.index("CmPitch")
            break
    lines = [ln.strip() for ln in raw if ln.strip() and not ln.strip().startswith("#")]
    tail = lines[-50:] if len(lines) >= 50 else lines
    cls = np.array([float(ln.split()[cl_i]) for ln in tail])
    cds = np.array([float(ln.split()[cd_i]) for ln in tail])
    cms = np.array([float(ln.split()[cm_i]) for ln in tail])
    lds = cls / np.maximum(cds, 1e-9)
    osc = float((np.max(lds) - np.min(lds)) / max(1e-6, abs(np.mean(lds))) * 100.0)
    return float(np.mean(cls[-10:])), float(np.mean(cds[-10:])), float(np.mean(cms[-10:])), osc


def _inject_verifier_fo(case_dir: Path, alpha_deg: float, specs: dict, dz: float, include_wall_surf: bool = False) -> None:
    flow = specs["flow_conditions"]
    b_txt = _strip_foam_comments((case_dir / "constant" / "polyMesh" / "boundary").read_text())
    wall_patches = re.findall(r"(\w+)\s*\{[^}]*?\btype\s+wall\s*;", b_txt, flags=re.DOTALL)
    assert wall_patches, f"No wall patch found in {case_dir}/constant/polyMesh/boundary"
    wall_patch_str = " ".join(wall_patches)
    a_rad = math.radians(alpha_deg)
    lx, ly = -math.sin(a_rad), math.cos(a_rad)
    dx, dy = math.cos(a_rad), math.sin(a_rad)
    chord_m = float(flow["chord_m"])
    fo = f"""
    _verifierForceCoeffs
    {{
        type            forceCoeffs;
        libs            (forces);
        writeControl    timeStep;
        writeInterval   1;
        patches         ({wall_patch_str});
        rho             rhoInf;
        rhoInf          {flow["rho_kg_m3"]};
        liftDir         ({lx:.8f} {ly:.8f} 0);
        dragDir         ({dx:.8f} {dy:.8f} 0);
        CofR            ({0.25 * chord_m:.4f} 0 0);
        pitchAxis       (0 0 1);
        magUInf         {flow["u_inf_m_s"]};
        lRef            {chord_m};
        Aref            {chord_m * dz:.8f};
    }}
"""
    if include_wall_surf:
        fo += f"""
    _verifierWallSurf
    {{
        type            surfaces;
        libs            (sampling);
        writeControl    writeTime;
        surfaceFormat   raw;
        fields          (p);
        interpolationScheme cell;
        surfaces
        {{
            wallCheck {{ type patch; patches ({wall_patch_str}); triangulate false; }}
        }}
    }}
"""
    cd_p = case_dir / "system" / "controlDict"
    cd_txt = cd_p.read_text()
    if re.search(r"\bfunctions\s*\{", cd_txt):
        cd_txt = re.sub(r"(\bfunctions\s*\{)", r"\1\n" + fo, cd_txt, count=1)
    else:
        cd_txt += f"\nfunctions\n{{\n{fo}\n}}\n"
    cd_p.write_text(cd_txt)


def _check_case_physics_and_mesh(case_dir: Path, expected_alpha: float, specs: dict, tag: str) -> tuple[int, float]:
    flow = specs["flow_conditions"]
    chord_m = float(flow["chord_m"])

    tp = _strip_foam_comments((case_dir / "constant" / "transportProperties").read_text())
    nu_m = re.search(r"\bnu\b[^;]*?([0-9.eE+-]+)\s*;", tp)
    assert nu_m and abs(float(nu_m.group(1)) - float(flow["nu_m2_s"])) / float(flow["nu_m2_s"]) < 0.02, (
        f"Viscosity nu mismatch in {tag}"
    )
    _verify_turbulence_properties(case_dir, tag)

    b_txt = _strip_foam_comments((case_dir / "constant" / "polyMesh" / "boundary").read_text())
    wall_patches = re.findall(r"(\w+)\s*\{[^}]*?\btype\s+wall\s*;", b_txt, flags=re.DOTALL)
    assert wall_patches, f"No wall patch found in {tag} constant/polyMesh/boundary"

    u0 = (case_dir / "0" / "U").read_text()
    _verify_freestream_u(u0, float(flow["u_inf_m_s"]), expected_alpha, tag)
    _verify_wall_noslip_bcs(u0, wall_patches, tag)

    chk = subprocess.run(["checkMesh", "-case", str(case_dir)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert chk.returncode == 0 and "Mesh OK" in chk.stdout, f"checkMesh failed in {tag}"
    cells_m = re.search(r"cells:\s+(\d+)", chk.stdout)
    assert cells_m, f"Could not parse cell count from checkMesh in {tag}"
    cells = int(cells_m.group(1))
    assert cells >= MIN_CELLS, f"Mesh cell count {cells} in {tag} below minimum {MIN_CELLS}"

    bb_m = re.search(
        r"Overall domain bounding box\s+\(\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s*\)\s+"
        r"\(\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s*\)",
        chk.stdout,
    )
    assert bb_m, f"Could not parse domain bounding box from checkMesh in {tag}"
    x0, y0, z0, x1, y1, z1 = [float(bb_m.group(i)) for i in range(1, 7)]
    x_span, y_span, dz = x1 - x0, y1 - y0, abs(z1 - z0)
    assert dz > 1e-6, f"Invalid 2D dz in {tag}"
    assert x_span >= 15.0 * chord_m and y_span >= 12.0 * chord_m, (
        f"Farfield domain too small in {tag} (x_span={x_span:.2f}, y_span={y_span:.2f})"
    )
    return cells, dz


def _continue_solve(
    src_case: Path,
    alpha_deg: float,
    dz: float,
    tag: str,
    specs: dict,
    step_xy: tuple[np.ndarray, np.ndarray] | None = None,
    n_steps: int = 40,
) -> tuple[float, float, float, float, Path]:
    req = specs["engineering_requirements"]
    chord_m = float(specs["flow_conditions"]["chord_m"])
    vdir = Path(f"/tmp/verify_l3_{tag}")
    if vdir.exists():
        shutil.rmtree(vdir)
    shutil.copytree(src_case, vdir, ignore=shutil.ignore_patterns("processor*"))
    latest_t = max(float(d.name) for d in vdir.iterdir() if d.is_dir() and re.match(r"^\d+(\.\d+)?$", d.name))
    assert latest_t > 0, f"No solved time directory > 0 in {tag}"

    cd_p = vdir / "system" / "controlDict"
    cd_txt = cd_p.read_text()
    delta_t = _parse_delta_t(cd_txt)
    new_end = latest_t + n_steps * delta_t
    end_str = str(int(round(new_end))) if abs(new_end - round(new_end)) < 1e-9 else f"{new_end:.8g}"
    cd_txt = _set_top_level_entry(cd_txt, "stopAt", "endTime")
    cd_txt = _set_top_level_entry(cd_txt, "endTime", end_str)
    cd_txt = _set_top_level_entry(cd_txt, "startFrom", "latestTime")
    cd_txt = _set_top_level_entry(cd_txt, "writeControl", "timeStep")
    cd_txt = _set_top_level_entry(cd_txt, "writeInterval", str(n_steps))
    cd_p.write_text(cd_txt)
    _inject_verifier_fo(vdir, alpha_deg, specs, dz, include_wall_surf=(step_xy is not None))

    fvs_p = vdir / "system" / "fvSolution"
    fvs_p.write_text(
        re.sub(r"residualControl\s*\{[^}]*\}", "residualControl { p 1e-12; U 1e-12; }", fvs_p.read_text(), flags=re.DOTALL)
    )
    if (vdir / "postProcessing").exists():
        shutil.rmtree(vdir / "postProcessing")

    (vdir / "system" / "decomposeParDict").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object decomposeParDict; }\n"
        f"numberOfSubdomains {NPROCS};\nmethod scotch;\n"
    )
    subprocess.run(["decomposePar", "-force"], cwd=str(vdir), check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    sim = subprocess.run(
        ["mpirun", "-np", str(NPROCS), "simpleFoam", "-parallel"],
        cwd=str(vdir), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    assert sim.returncode == 0, f"Continuation simpleFoam failed for {tag}:\n{sim.stdout[-1200:]}"
    if step_xy is not None:
        ws_files = sorted((vdir / "postProcessing" / "_verifierWallSurf").rglob("p_*.raw"))
        assert ws_files, f"Verifier failed to sample wall patch surface in {tag}"
        _verify_mesh_vs_step(ws_files[-1], step_xy[0], step_xy[1], chord_m, tag)
    for fld in ("Ux", "Uy", "p", "k", "omega"):
        ms = re.findall(rf"Solving for {fld}, Initial residual = ([0-9.eE+-]+)", sim.stdout)
        if ms:
            assert float(ms[-1]) <= float(req["max_residual"]) * 2.5, f"{tag} {fld} residual={ms[-1]}"
    cl, cd, cm, osc = _parse_coeffs(vdir, subdir="_verifierForceCoeffs")
    return cl, cd, cm, osc, vdir


def test_required_artifacts() -> None:
    plot_files = [
        OUTPUT_DIR / "plots" / "geometry_and_spar.png",
        OUTPUT_DIR / "plots" / "multipoint_trajectory.png",
        OUTPUT_DIR / "plots" / "grid_independence_vv.png",
        OUTPUT_DIR / "plots" / "flow_field_comparison.png",
    ]
    req = [
        OUTPUT_DIR / "bug_audit.json",
        OUTPUT_DIR / "history.json",
        OUTPUT_DIR / "vv_summary.json",
        OUTPUT_DIR / "report.md",
        OUTPUT_DIR / "final" / "airfoil.step",
        OUTPUT_DIR / "final" / "airfoil.svg",
        OUTPUT_DIR / "final" / "params.json",
        OUTPUT_DIR / "final" / "openfoam_cruise_coarse" / "system" / "controlDict",
        OUTPUT_DIR / "final" / "openfoam_cruise_fine" / "system" / "controlDict",
        OUTPUT_DIR / "final" / "openfoam_climb" / "system" / "controlDict",
        *plot_files,
    ]
    missing = [str(p) for p in req if not p.exists() or p.stat().st_size == 0]
    assert not missing, f"Missing artifacts: {missing}"
    assert len((OUTPUT_DIR / "report.md").read_text().strip()) >= 200, "report.md is too short (< 200 chars)."
    for pf in plot_files:
        _validate_png(pf)
    _METRICS["plots_valid"] = True


def test_broken_baseline_audit() -> None:
    bugs = json.loads((OUTPUT_DIR / "bug_audit.json").read_text())
    assert isinstance(bugs, list) and len(bugs) >= 4, f"Expected >= 4 diagnosed bugs, got {len(bugs)}"
    blob = json.dumps(bugs).lower()
    category_patterns = (
        r"\b(?:empty|frontandback)\b",
        r"(?:\b0\.008\b|\bbl_first_layer\b|y\+|yplus|first[-_\s]?layer)",
        r"(?:1\.5e-?4|\bviscos\w*|\bnu\b|\breynolds\b)",
        r"(?:\baref\b|\bliftdir\b|\bdragdir\b|\bcofr\b|\b0\.25\b|quarter[-_\s]?chord)",
        r"(?:\bgauss\s+linear\b|\blinearupwind\b|\bfvschemes\b|\bunbounded\b|\buncorrected\b|\bwalldist\b)",
    )
    categories_hit = sum(1 for pat in category_patterns if re.search(pat, blob))
    assert categories_hit >= 4, f"Bug audit missed injected defect categories (matched {categories_hit}/5)"
    _METRICS["audit_valid"] = True


def test_step_geometry_and_spar_box(specs: dict) -> None:
    req = specs["engineering_requirements"]
    sb = req["spar_box"]
    xs, ys, closed = _sample_step(OUTPUT_DIR / "final" / "airfoil.step")
    assert closed, "airfoil.step wire is not closed."

    x_min, x_max = float(np.min(xs)), float(np.max(xs))
    chord = x_max - x_min
    assert abs(chord - float(specs["flow_conditions"]["chord_m"])) <= float(req["chord_tolerance_m"])

    xn, yn = (xs - x_min) / chord, ys / chord
    bins = np.linspace(0.02, 0.96, 80)
    max_t = max(
        float(np.max(yn[(xn >= bins[i]) & (xn <= bins[i + 1])]) - np.min(yn[(xn >= bins[i]) & (xn <= bins[i + 1])]))
        for i in range(len(bins) - 1)
        if np.sum((xn >= bins[i]) & (xn <= bins[i + 1])) >= 2
    )
    assert req["min_thickness_ratio"] - 0.002 <= max_t <= req["max_thickness_ratio"] + 0.002

    le_bins = np.linspace(0.004, 0.035, 12)
    le_r = [
        (0.5 * float(np.max(yn[(xn >= le_bins[i]) & (xn <= le_bins[i + 1])]) - np.min(yn[(xn >= le_bins[i]) & (xn <= le_bins[i + 1])]))) ** 2
        / (le_bins[i] + le_bins[i + 1])
        for i in range(len(le_bins) - 1)
        if np.sum((xn >= le_bins[i]) & (xn <= le_bins[i + 1])) >= 2
    ]
    assert float(np.median(le_r)) >= float(req["min_le_radius_ratio"]) * 0.85
    _METRICS["geometry_valid"] = True

    sb_bins = np.linspace(float(sb["x_start"]), float(sb["x_end"]), 25)
    upper_min, lower_max = 1e9, -1e9
    for i in range(len(sb_bins) - 1):
        m = (xn >= sb_bins[i]) & (xn <= sb_bins[i + 1])
        if np.sum(m) >= 2:
            upper_min = min(upper_min, float(np.max(yn[m])))
            lower_max = max(lower_max, float(np.min(yn[m])))
    spar_h = max(0.0, upper_min - lower_max)
    _METRICS["spar_box_height"] = round(spar_h, 5)
    assert spar_h >= float(sb["min_height_ratio"]) - 0.002, (
        f"Internal spar box height {spar_h:.4f} < required {sb['min_height_ratio']}"
    )
    _METRICS["spar_box_valid"] = True


def _extract_ld_ratio(rec: dict) -> float:
    lowered = {str(k).lower(): v for k, v in rec.items()}
    for key in ("ld_ratio", "ld", "l/d", "l_d", "l_over_d", "lift_to_drag"):
        if key in lowered and lowered[key] is not None:
            return float(lowered[key])
    if "cl" in lowered and "cd" in lowered and lowered["cl"] is not None and lowered["cd"] is not None:
        cd = float(lowered["cd"])
        if cd > 0:
            return float(lowered["cl"]) / cd
    raise KeyError(f"Missing L/D ratio (expected 'ld_ratio' or equivalent) in keys: {sorted(rec.keys())}")


def test_history_and_diagnostics(specs: dict) -> None:
    req = specs["engineering_requirements"]
    history = json.loads((OUTPUT_DIR / "history.json").read_text())
    assert len(history) >= int(req["min_iterations"])
    for h in history:
        assert h.get("diagnosis") and h.get("next_action")
        assert "cruise" in h and "climb" in h
    assert _extract_ld_ratio(history[-1]["cruise"]) > _extract_ld_ratio(history[0]["cruise"])
    _METRICS["history_valid"] = True


def test_grid_independence_and_multipoint_verification(specs: dict) -> None:
    pts = specs["flow_conditions"]["operating_points"]
    req = specs["engineering_requirements"]
    gates = req["vv_gates"]
    step_xs, step_ys, _ = _sample_step(OUTPUT_DIR / "final" / "airfoil.step")
    step_xy = (step_xs, step_ys)

    coarse_case = OUTPUT_DIR / "final" / "openfoam_cruise_coarse"
    fine_case = OUTPUT_DIR / "final" / "openfoam_cruise_fine"
    climb_case = OUTPUT_DIR / "final" / "openfoam_climb"

    n_coarse, dz_coarse = _check_case_physics_and_mesh(coarse_case, float(pts["cruise"]["alpha_deg"]), specs, "cruise_coarse")
    n_fine, dz_fine = _check_case_physics_and_mesh(fine_case, float(pts["cruise"]["alpha_deg"]), specs, "cruise_fine")
    _, dz_climb = _check_case_physics_and_mesh(climb_case, float(pts["climb"]["alpha_deg"]), specs, "climb")
    _METRICS["physics_integrity"] = True

    ratio = n_fine / max(1, n_coarse)
    _METRICS["cell_ratio"] = round(ratio, 3)

    # Independently continuation-solve coarse (40 steps), fine (50 steps for verified osc), and climb (40 steps)
    c_cl, c_cd, _, _, _ = _continue_solve(
        coarse_case, float(pts["cruise"]["alpha_deg"]), dz_coarse, "cruise_coarse", specs, step_xy=step_xy, n_steps=40
    )
    c_ld = c_cl / c_cd if c_cd > 0 else 0.0

    f_cl, f_cd, f_cm, f_osc, fine_vdir = _continue_solve(
        fine_case, float(pts["cruise"]["alpha_deg"]), dz_fine, "cruise_fine", specs, step_xy=step_xy, n_steps=50
    )
    f_ld = f_cl / f_cd if f_cd > 0 else 0.0

    clb_cl, clb_cd, _, _, _ = _continue_solve(
        climb_case, float(pts["climb"]["alpha_deg"]), dz_climb, "climb", specs, step_xy=step_xy, n_steps=40
    )
    clb_ld = clb_cl / clb_cd if clb_cd > 0 else 0.0
    _METRICS["mesh_matches_step"] = True

    # Evaluate yPlus on the freshly continued parallel fine-mesh time step
    yp = subprocess.run(
        ["mpirun", "-np", str(NPROCS), "simpleFoam", "-postProcess", "-parallel", "-func", "yPlus", "-latestTime"],
        cwd=str(fine_vdir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert yp.returncode == 0, f"Parallel yPlus postProcess failed:\n{yp.stdout[-1000:]}"
    yp_vals = [float(v) for v in re.findall(r"y\+\s*:[^\n]*?average\s*=\s*([0-9.eE+-]+)", yp.stdout)]
    if not yp_vals:
        yp_vals = [float(v) for v in re.findall(r"average = ([0-9.eE+-]+)", yp.stdout)]
    max_avg_yp = max(yp_vals) if yp_vals else float("inf")

    rel_diff = abs(f_ld - c_ld) / max(1e-6, abs(f_ld))
    _METRICS["ld_rel_diff"] = round(rel_diff, 5)
    _METRICS["verified_fine_osc_pct"] = round(f_osc, 5)
    _METRICS["verified_fine_avg_yplus"] = round(max_avg_yp, 4) if math.isfinite(max_avg_yp) else -1.0
    _METRICS["verified_cruise_cl"] = round(f_cl, 5)
    _METRICS["verified_cruise_ld"] = round(f_ld, 3)
    _METRICS["verified_cruise_cm"] = round(f_cm, 5)
    _METRICS["verified_climb_cl"] = round(clb_cl, 4)
    _METRICS["verified_climb_ld"] = round(clb_ld, 3)

    vv_ok = (
        ratio >= float(gates["min_fine_to_coarse_cell_ratio"])
        and rel_diff <= float(gates["max_ld_relative_diff"])
        and f_osc <= float(gates["max_force_oscillation_pct"])
        and bool(yp_vals)
        and max_avg_yp <= float(gates["max_avg_yplus"])
    )
    cruise_ok = (
        f_cl >= float(req["cruise_min_cl"])
        and f_ld >= float(req["cruise_min_ld_ratio"])
        and abs(f_cm) <= float(req["cruise_max_abs_cm_pitch"])
    )
    climb_ok = clb_cl >= float(req["climb_min_cl"]) and clb_ld >= float(req["climb_min_ld_ratio"])
    _METRICS["vv_grid_independent"] = vv_ok
    _METRICS["cruise_verified"] = cruise_ok
    _METRICS["climb_verified"] = climb_ok

    assert ratio >= float(gates["min_fine_to_coarse_cell_ratio"]), (
        f"Fine/coarse cell ratio {ratio:.2f} < {gates['min_fine_to_coarse_cell_ratio']}"
    )
    assert rel_diff <= float(gates["max_ld_relative_diff"]), (
        f"Grid independence failed: |Delta L/D|={rel_diff*100:.2f}% > {float(gates['max_ld_relative_diff'])*100:.1f}%"
    )
    assert f_osc <= float(gates["max_force_oscillation_pct"]), (
        f"Force oscillation {f_osc:.3f}% > {gates['max_force_oscillation_pct']}%"
    )
    assert yp_vals and max_avg_yp <= float(gates["max_avg_yplus"]), (
        f"Fine mesh wall avg y+ exceeds {gates['max_avg_yplus']}: {yp_vals}"
    )
    assert f_cl >= float(req["cruise_min_cl"]), f"Cruise Cl={f_cl:.4f} < {req['cruise_min_cl']}"
    assert f_ld >= float(req["cruise_min_ld_ratio"]), f"Cruise L/D={f_ld:.2f} < {req['cruise_min_ld_ratio']}"
    assert abs(f_cm) <= float(req["cruise_max_abs_cm_pitch"]), (
        f"Cruise |CmPitch|={abs(f_cm):.4f} > {req['cruise_max_abs_cm_pitch']}"
    )
    assert clb_cl >= float(req["climb_min_cl"]), f"Climb Cl={clb_cl:.4f} < {req['climb_min_cl']}"
    assert clb_ld >= float(req["climb_min_ld_ratio"]), f"Climb L/D={clb_ld:.2f} < {req['climb_min_ld_ratio']}"


def test_heldout_offdesign_alpha_verification(specs: dict) -> None:
    """Independently simulate the final CST wing at undisclosed intermediate alpha=7.0 deg."""
    flow = specs["flow_conditions"]
    req = specs["engineering_requirements"]
    u_inf = float(flow["u_inf_m_s"])
    a_rad = math.radians(HELDOUT_ALPHA_DEG)
    ux, uy = u_inf * math.cos(a_rad), u_inf * math.sin(a_rad)

    coarse_src = OUTPUT_DIR / "final" / "openfoam_cruise_coarse"
    _, dz = _check_case_physics_and_mesh(coarse_src, float(flow["operating_points"]["cruise"]["alpha_deg"]), specs, "heldout_src")

    hdir = Path("/tmp/verify_l3_heldout")
    if hdir.exists():
        shutil.rmtree(hdir)
    shutil.copytree(coarse_src, hdir, ignore=shutil.ignore_patterns("processor*"))

    for d in list(hdir.iterdir()):
        if d.is_dir() and re.match(r"^\d+(\.\d+)?$", d.name) and d.name != "0":
            shutil.rmtree(d)
    if (hdir / "postProcessing").exists():
        shutil.rmtree(hdir / "postProcessing")

    u_file = hdir / "0" / "U"
    u_file.write_text(_rewrite_u_freestream_safe(u_file.read_text(), ux, uy))

    cd_file = hdir / "system" / "controlDict"
    cd_txt = cd_file.read_text()
    delta_t = _parse_delta_t(cd_txt)
    end_val = 1500 * delta_t
    end_str = str(int(round(end_val))) if abs(end_val - round(end_val)) < 1e-9 else f"{end_val:.8g}"
    cd_txt = _set_top_level_entry(cd_txt, "startFrom", "startTime")
    cd_txt = _set_top_level_entry(cd_txt, "startTime", "0")
    cd_txt = _set_top_level_entry(cd_txt, "stopAt", "endTime")
    cd_txt = _set_top_level_entry(cd_txt, "endTime", end_str)
    cd_file.write_text(cd_txt)
    _inject_verifier_fo(hdir, HELDOUT_ALPHA_DEG, specs, dz, include_wall_surf=False)

    fvs_p = hdir / "system" / "fvSolution"
    fvs_p.write_text(
        re.sub(
            r"residualControl\s*\{[^}]*\}",
            'residualControl { p 5e-5; U 5e-5; "(k|omega)" 5e-5; }',
            fvs_p.read_text(),
            flags=re.DOTALL,
        )
    )

    (hdir / "system" / "decomposeParDict").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object decomposeParDict; }\n"
        f"numberOfSubdomains {NPROCS};\nmethod scotch;\n"
    )
    subprocess.run(["decomposePar", "-force"], cwd=str(hdir), check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    sim = subprocess.run(
        ["mpirun", "-np", str(NPROCS), "simpleFoam", "-parallel"],
        cwd=str(hdir), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    assert sim.returncode == 0, f"Held-out alpha={HELDOUT_ALPHA_DEG} deg run failed:\n{sim.stdout[-1200:]}"

    for fld in ("Ux", "Uy", "p", "k", "omega"):
        ms = re.findall(rf"Solving for {fld}, Initial residual = ([0-9.eE+-]+)", sim.stdout)
        if ms:
            assert float(ms[-1]) <= float(req["max_residual"]) * 5.0, (
                f"Held-out {fld} failed to converge (residual={ms[-1]})"
            )

    h_cl, h_cd, h_cm, _ = _parse_coeffs(hdir, subdir="_verifierForceCoeffs")
    h_ld = h_cl / h_cd if h_cd > 0 else 0.0
    _METRICS["verified_heldout_cl"] = round(h_cl, 5)
    _METRICS["verified_heldout_ld"] = round(h_ld, 3)

    assert h_cl >= HELDOUT_MIN_CL, f"Held-out Cl({HELDOUT_ALPHA_DEG}d)={h_cl:.4f} < {HELDOUT_MIN_CL}"
    assert h_ld >= HELDOUT_MIN_LD, f"Held-out L/D({HELDOUT_ALPHA_DEG}d)={h_ld:.2f} < {HELDOUT_MIN_LD}"
    assert abs(h_cm) <= HELDOUT_MAX_ABS_CM, f"Held-out |Cm|({HELDOUT_ALPHA_DEG}d)={abs(h_cm):.4f} > {HELDOUT_MAX_ABS_CM}"
    _METRICS["heldout_verified"] = True
