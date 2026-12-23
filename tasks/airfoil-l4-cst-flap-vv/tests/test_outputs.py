"""
Harbor Verifier for L4 (airfoil-l4-cst-flap-vv):
1. Artifact & PNG header/dimension + report length validation
2. Direct 2-body STEP check: 2 disjoint closed wires, exact main/flap chords, valid slot clearance,
   preservation of the fixed L2/L3 CST main wing shape & internal rectangular spar box, and valid downstream flap profile
3. Rigging optimization history audit
4. OpenFOAM physics integrity (nu, kOmegaSST RAS active, potentialFoam-safe 0/U, wall noSlip BC, farfield extent, min cells)
5. 2-Level Dual-BL Grid Independence V&V via independent continuation of BOTH coarse (40 steps) and fine (50 steps),
   bidirectional 2-body STEP-vs-mesh consistency on both meshes, parallel yPlus on freshly continued fine time step,
   verified oscillation from verifier's own 50-step continuation
6. HELD-OUT APPROACH GUST VERIFICATION: wall-safe 0/U rotation to undisclosed alpha=8.0 deg, enforced residualControl & convergence check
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
from scipy.spatial.distance import cdist

SPECS_PATH = Path("/app/specs.json")
OUTPUT_DIR = Path("/app/output")
REWARD_JSON_PATH = Path("/logs/verifier/reward.json")
NPROCS = min(8, os.cpu_count() or 4)
MIN_CELLS = 5000

# Undisclosed held-out approach gust verification point
HELDOUT_ALPHA_DEG = 8.0
HELDOUT_MIN_CL = 1.80
HELDOUT_MIN_LD = 20.0

_METRICS: dict[str, float | int | bool] = {
    "topology_valid": False,
    "main_spar_box_valid": False,
    "history_valid": False,
    "physics_integrity": False,
    "mesh_matches_step": False,
    "vv_grid_independent": False,
    "design_verified": False,
    "heldout_verified": False,
    "plots_valid": False,
    "slot_clearance_m": 0.0,
    "main_spar_box_ratio": 0.0,
    "cell_ratio": 0.0,
    "ld_rel_diff": 1.0,
    "verified_fine_osc_pct": 0.0,
    "verified_fine_avg_yplus": 0.0,
    "verified_cl": 0.0,
    "verified_ld_ratio": 0.0,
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
        _METRICS["topology_valid"]
        and _METRICS["main_spar_box_valid"]
        and _METRICS["history_valid"]
        and _METRICS["physics_integrity"]
        and _METRICS["mesh_matches_step"]
        and _METRICS["vv_grid_independent"]
        and _METRICS["design_verified"]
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


def _reference_cst_points(au: list[float], al: list[float], chord: float, n_pts: int = 200) -> np.ndarray:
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
    return np.vstack([np.column_stack([xu, yu]), np.column_stack([xl, yl])])


def _sample_two_body_step(step_path: Path, n_samples: int = 600) -> tuple[tuple[float, np.ndarray], tuple[float, np.ndarray]]:
    shape = cq.importers.importStep(str(step_path))
    wires = shape.wires().vals()
    assert len(wires) == 2, f"Expected exactly 2 disjoint closed airfoil wires, got {len(wires)}"
    bodies = []
    for w in wires:
        assert w.IsClosed(), "Airfoil wire is not closed/watertight."
        pts = [w.positionAt(float(u)) for u in np.linspace(0.0, 1.0, n_samples, endpoint=False)]
        arr = np.array([[p.x, p.y] for p in pts])
        chord = float(np.max(cdist(arr[::2], arr[::2])))
        bodies.append((chord, arr))
    bodies.sort(key=lambda b: b[0], reverse=True)
    return bodies[0], bodies[1]


def _verify_mesh_vs_step(wall_raw_path: Path, step_xy: np.ndarray, c_ref: float, tag: str) -> None:
    pdata = np.loadtxt(wall_raw_path, comments="#")
    assert pdata.ndim == 2 and pdata.shape[0] >= 40 and pdata.shape[1] >= 2, (
        f"Invalid sampled wall surface in {tag}."
    )
    mesh_xy = pdata[:, :2]
    d_m2s, _ = cKDTree(step_xy).query(mesh_xy)
    d_s2m, _ = cKDTree(mesh_xy).query(step_xy)
    p95_m2s, max_m2s = float(np.percentile(d_m2s, 95)), float(np.max(d_m2s))
    p95_s2m, max_s2m = float(np.percentile(d_s2m, 95)), float(np.max(d_s2m))

    assert p95_m2s <= 0.006 * c_ref and max_m2s <= 0.015 * c_ref, (
        f"{tag} mesh wall deviates from 2-body STEP (mesh->STEP p95={p95_m2s:.5f}, max={max_m2s:.5f})"
    )
    assert p95_s2m <= 0.018 * c_ref and max_s2m <= 0.035 * c_ref, (
        f"{tag} 2-body STEP not covered by mesh wall (STEP->mesh p95={p95_s2m:.5f}, max={max_s2m:.5f})"
    )


def _parse_coeffs(case_dir: Path, subdir: str | None = None) -> tuple[float, float, float]:
    root = (case_dir / "postProcessing" / subdir) if subdir else (case_dir / "postProcessing")
    fc_files = sorted(root.rglob("coefficient*.dat"), key=lambda p: p.stat().st_size, reverse=True)
    assert fc_files, f"No coefficient*.dat found under {root}"
    raw = fc_files[0].read_text().splitlines()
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
    return float(np.mean(cls[-10:])), float(np.mean(cds[-10:])), osc


def _inject_verifier_fo(case_dir: Path, alpha_deg: float, specs: dict, dz: float, include_wall_surf: bool = False) -> None:
    flow = specs["flow_conditions"]
    b_txt = _strip_foam_comments((case_dir / "constant" / "polyMesh" / "boundary").read_text())
    wall_patches = re.findall(r"(\w+)\s*\{[^}]*?\btype\s+wall\s*;", b_txt, flags=re.DOTALL)
    assert wall_patches, f"No wall patches found in {case_dir}/constant/polyMesh/boundary"
    wall_patch_str = " ".join(wall_patches)
    a_rad = math.radians(alpha_deg)
    lx, ly = -math.sin(a_rad), math.cos(a_rad)
    dx, dy = math.cos(a_rad), math.sin(a_rad)
    c_ref = float(flow["reference_chord_m"])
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
        CofR            (0.25 0 0);
        pitchAxis       (0 0 1);
        magUInf         {flow["u_inf_m_s"]};
        lRef            {c_ref};
        Aref            {c_ref * dz:.8f};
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


def _check_mesh_and_physics(case_dir: Path, specs: dict, tag: str) -> tuple[int, float]:
    flow = specs["flow_conditions"]
    c_ref = float(flow["reference_chord_m"])

    tp = _strip_foam_comments((case_dir / "constant" / "transportProperties").read_text())
    nu_m = re.search(r"\bnu\b[^;]*?([0-9.eE+-]+)\s*;", tp)
    assert nu_m and abs(float(nu_m.group(1)) - float(flow["nu_m2_s"])) / float(flow["nu_m2_s"]) < 0.02, (
        f"Viscosity nu mismatch in {tag}"
    )
    _verify_turbulence_properties(case_dir, tag)

    b_txt = _strip_foam_comments((case_dir / "constant" / "polyMesh" / "boundary").read_text())
    wall_patches = re.findall(r"(\w+)\s*\{[^}]*?\btype\s+wall\s*;", b_txt, flags=re.DOTALL)
    assert wall_patches, f"No wall patches found in {tag} constant/polyMesh/boundary"

    u0 = (case_dir / "0" / "U").read_text()
    _verify_freestream_u(u0, float(flow["u_inf_m_s"]), float(flow["alpha_deg"]), tag)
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
    assert x_span >= 15.0 * c_ref and y_span >= 12.0 * c_ref, (
        f"Farfield domain too small in {tag} (x_span={x_span:.2f}, y_span={y_span:.2f})"
    )
    return cells, dz


def _continue_solve(
    src_case: Path,
    dz: float,
    tag: str,
    specs: dict,
    step_xy: np.ndarray,
    n_steps: int = 40,
) -> tuple[float, float, float, Path]:
    flow = specs["flow_conditions"]
    req = specs["engineering_requirements"]
    c_ref = float(flow["reference_chord_m"])

    vdir = Path(f"/tmp/verify_l4_{tag}")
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
    _inject_verifier_fo(vdir, float(flow["alpha_deg"]), specs, dz, include_wall_surf=True)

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
    assert sim.returncode == 0, f"L4 {tag} verification failed:\n{sim.stdout[-1200:]}"

    ws_files = sorted((vdir / "postProcessing" / "_verifierWallSurf").rglob("p_*.raw"))
    assert ws_files, f"Verifier failed to sample 2-body wall patch surface in {tag}"
    _verify_mesh_vs_step(ws_files[-1], step_xy, c_ref, tag)

    for fld in ("Ux", "Uy", "p", "k", "omega"):
        ms = re.findall(rf"Solving for {fld}, Initial residual = ([0-9.eE+-]+)", sim.stdout)
        if ms:
            assert float(ms[-1]) <= float(req["max_residual"]) * 3.0, f"{tag} {fld} residual={ms[-1]}"

    cl, cd, osc = _parse_coeffs(vdir, subdir="_verifierForceCoeffs")
    return cl, cd, osc, vdir


def test_required_artifacts() -> None:
    plot_files = [
        OUTPUT_DIR / "plots" / "geometry_rigging_evolution.png",
        OUTPUT_DIR / "plots" / "optimization_curve.png",
        OUTPUT_DIR / "plots" / "slot_cp_cf_diagnostics.png",
        OUTPUT_DIR / "plots" / "grid_independence_vv.png",
        OUTPUT_DIR / "plots" / "flow_field_slot_jet.png",
    ]
    req = [
        OUTPUT_DIR / "history.json",
        OUTPUT_DIR / "vv_summary.json",
        OUTPUT_DIR / "report.md",
        OUTPUT_DIR / "final" / "wing_flap.step",
        OUTPUT_DIR / "final" / "wing_flap.svg",
        OUTPUT_DIR / "final" / "params.json",
        OUTPUT_DIR / "final" / "openfoam_coarse" / "system" / "controlDict",
        OUTPUT_DIR / "final" / "openfoam_fine" / "system" / "controlDict",
        *plot_files,
    ]
    missing = [str(p) for p in req if not p.exists() or p.stat().st_size == 0]
    assert not missing, f"Missing artifacts: {missing}"
    assert len((OUTPUT_DIR / "report.md").read_text().strip()) >= 200, "report.md is too short (< 200 chars)."
    for pf in plot_files:
        _validate_png(pf)
    _METRICS["plots_valid"] = True


def test_two_body_step_topology_spar_and_clearance(specs: dict) -> None:
    req = specs["engineering_requirements"]
    gm = specs["geometry"]["main_cst"]
    gf = specs["geometry"]["flap_naca4"]
    sb = req["main_spar_box"]

    (main_chord, main_pts), (flap_chord, flap_pts) = _sample_two_body_step(OUTPUT_DIR / "final" / "wing_flap.step")
    tol = float(req["chord_tolerance_m"])
    assert abs(main_chord - float(gm["chord_m"])) <= tol, f"Main chord {main_chord:.4f} != {gm['chord_m']}"
    assert abs(flap_chord - float(gf["chord_m"])) <= tol, f"Flap chord {flap_chord:.4f} != {gf['chord_m']}"

    # Verify flap is positioned aft of main wing and matches expected NACA 4412 thickness ratio
    assert float(np.max(flap_pts[:, 0])) > float(np.max(main_pts[:, 0])), (
        "Flap must be positioned aft of the main wing trailing edge."
    )
    sub = flap_pts[::2]
    dmat = cdist(sub, sub)
    i0, i1 = np.unravel_index(int(np.argmax(dmat)), dmat.shape)
    p0, p1 = sub[i0], sub[i1]
    if p1[0] < p0[0]:
        p0, p1 = p1, p0
    vec = p1 - p0
    ang = math.atan2(vec[1], vec[0])
    ca, sa = math.cos(-ang), math.sin(-ang)
    rel = flap_pts - p0
    fx_loc = (rel[:, 0] * ca - rel[:, 1] * sa) / flap_chord
    fy_loc = (rel[:, 0] * sa + rel[:, 1] * ca) / flap_chord
    fbins = np.linspace(0.05, 0.90, 40)
    f_thicks = [
        float(np.max(fy_loc[(fx_loc >= fbins[i]) & (fx_loc <= fbins[i + 1])]) - np.min(fy_loc[(fx_loc >= fbins[i]) & (fx_loc <= fbins[i + 1])]))
        for i in range(len(fbins) - 1)
        if np.sum((fx_loc >= fbins[i]) & (fx_loc <= fbins[i + 1])) >= 2
    ]
    assert f_thicks, "Could not measure flap thickness ratio."
    flap_t = max(f_thicks)
    expected_flap_t = float(gf["t"])
    assert abs(flap_t - expected_flap_t) <= 0.02, (
        f"Flap max thickness ratio {flap_t:.4f} deviates from NACA {gf['code']} ({expected_flap_t})"
    )

    # Verify main wing preserves the fixed L2/L3 CST geometry from specs.json
    ref_main = _reference_cst_points(gm["au"], gm["al"], float(gm["chord_m"]))
    mx_min = float(np.min(main_pts[:, 0]))
    aligned_main = np.column_stack([main_pts[:, 0] - mx_min, main_pts[:, 1]])
    d_m2r, _ = cKDTree(ref_main).query(aligned_main)
    d_r2m, _ = cKDTree(aligned_main).query(ref_main)
    assert float(np.percentile(d_m2r, 95)) <= 0.005 * main_chord and float(np.max(d_m2r)) <= 0.012 * main_chord, (
        f"Main wing geometry deviates from fixed specs main_cst (p95={np.percentile(d_m2r, 95):.5f}, max={np.max(d_m2r):.5f})"
    )
    assert float(np.percentile(d_r2m, 95)) <= 0.005 * main_chord and float(np.max(d_r2m)) <= 0.012 * main_chord, (
        f"Fixed specs main_cst not matched by STEP main wing (p95={np.percentile(d_r2m, 95):.5f}, max={np.max(d_r2m):.5f})"
    )

    clearance = float(np.min(cdist(main_pts, flap_pts)))
    _METRICS["slot_clearance_m"] = round(clearance, 5)
    assert float(req["min_slot_clearance_m"]) <= clearance <= float(req["max_slot_clearance_m"]), (
        f"Slot clearance {clearance:.4f} m outside [{req['min_slot_clearance_m']}, {req['max_slot_clearance_m']}]"
    )
    _METRICS["topology_valid"] = True

    # Verify L2/L3 rectangular spar box is preserved inside the CST main wing
    xn = (main_pts[:, 0] - mx_min) / main_chord
    yn = main_pts[:, 1] / main_chord
    sb_bins = np.linspace(float(sb["x_start"]), float(sb["x_end"]), 25)
    u_min, l_max = 1e9, -1e9
    for i in range(len(sb_bins) - 1):
        m = (xn >= sb_bins[i]) & (xn <= sb_bins[i + 1])
        if np.sum(m) >= 2:
            u_min = min(u_min, float(np.max(yn[m])))
            l_max = max(l_max, float(np.min(yn[m])))
    spar_ratio = max(0.0, u_min - l_max)
    _METRICS["main_spar_box_ratio"] = round(spar_ratio, 5)
    assert spar_ratio >= float(sb["min_height_ratio"]) - 0.002, (
        f"Main CST wing spar box ratio {spar_ratio:.4f} < {sb['min_height_ratio']}"
    )
    _METRICS["main_spar_box_valid"] = True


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
    m0 = history[0]["metrics"] if isinstance(history[0].get("metrics"), dict) else history[0]
    mf = history[-1]["metrics"] if isinstance(history[-1].get("metrics"), dict) else history[-1]
    assert _extract_ld_ratio(mf) > _extract_ld_ratio(m0)
    _METRICS["history_valid"] = True


def test_grid_independence_and_design_verification(specs: dict) -> None:
    req = specs["engineering_requirements"]
    gates = req["vv_gates"]
    coarse_case = OUTPUT_DIR / "final" / "openfoam_coarse"
    fine_case = OUTPUT_DIR / "final" / "openfoam_fine"

    (_, main_pts), (_, flap_pts) = _sample_two_body_step(OUTPUT_DIR / "final" / "wing_flap.step")
    step_xy = np.vstack([main_pts, flap_pts])

    n_coarse, dz_coarse = _check_mesh_and_physics(coarse_case, specs, "coarse")
    n_fine, dz_fine = _check_mesh_and_physics(fine_case, specs, "fine")
    _METRICS["physics_integrity"] = True

    ratio = n_fine / max(1, n_coarse)
    _METRICS["cell_ratio"] = round(ratio, 3)

    # Independently continuation-solve BOTH coarse (40 steps) and fine (50 steps for verified osc) + 2-body STEP-vs-mesh check
    c_cl, c_cd, _, _ = _continue_solve(coarse_case, dz_coarse, "coarse", specs, step_xy, n_steps=40)
    c_ld = c_cl / c_cd if c_cd > 0 else 0.0

    f_cl, f_cd, f_osc, fine_vdir = _continue_solve(fine_case, dz_fine, "fine", specs, step_xy, n_steps=50)
    f_ld = f_cl / f_cd if f_cd > 0 else 0.0
    _METRICS["mesh_matches_step"] = True

    # Evaluate dual-wall yPlus on the freshly continued parallel fine-mesh time step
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
    _METRICS["verified_cl"] = round(f_cl, 5)
    _METRICS["verified_ld_ratio"] = round(f_ld, 3)

    vv_ok = (
        ratio >= float(gates["min_fine_to_coarse_cell_ratio"])
        and rel_diff <= float(gates["max_ld_relative_diff"])
        and f_osc <= float(gates["max_force_oscillation_pct"])
        and bool(yp_vals)
        and max_avg_yp <= float(gates["max_avg_yplus"])
    )
    design_ok = f_cl >= float(req["min_cl"]) and f_ld >= float(req["min_ld_ratio"])
    _METRICS["vv_grid_independent"] = vv_ok
    _METRICS["design_verified"] = design_ok

    assert ratio >= float(gates["min_fine_to_coarse_cell_ratio"]), (
        f"Fine/coarse ratio {ratio:.2f} < {gates['min_fine_to_coarse_cell_ratio']}"
    )
    assert rel_diff <= float(gates["max_ld_relative_diff"]), (
        f"Dual-BL grid independence failed: |Delta L/D|={rel_diff*100:.2f}% > {float(gates['max_ld_relative_diff'])*100:.1f}%"
    )
    assert f_osc <= float(gates["max_force_oscillation_pct"]), (
        f"Force oscillation {f_osc:.3f}% > {gates['max_force_oscillation_pct']}%"
    )
    assert yp_vals and max_avg_yp <= float(gates["max_avg_yplus"]), (
        f"Fine mesh wall avg y+ exceeds {gates['max_avg_yplus']}: {yp_vals}"
    )
    assert f_cl >= float(req["min_cl"]), f"Verified Cl={f_cl:.4f} < {req['min_cl']}"
    assert f_ld >= float(req["min_ld_ratio"]), f"Verified L/D={f_ld:.2f} < {req['min_ld_ratio']}"


def test_heldout_approach_gust_verification(specs: dict) -> None:
    """Independently simulate the final 2-body CST+flap mesh at undisclosed gust alpha=8.0 deg."""
    flow = specs["flow_conditions"]
    req = specs["engineering_requirements"]
    u_inf = float(flow["u_inf_m_s"])
    a_rad = math.radians(HELDOUT_ALPHA_DEG)
    ux, uy = u_inf * math.cos(a_rad), u_inf * math.sin(a_rad)

    coarse_src = OUTPUT_DIR / "final" / "openfoam_coarse"
    _, dz = _check_mesh_and_physics(coarse_src, specs, "heldout_src")

    hdir = Path("/tmp/verify_l4_heldout")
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
    end_val = 1800 * delta_t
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
    assert sim.returncode == 0, f"Held-out gust alpha={HELDOUT_ALPHA_DEG} deg run failed:\n{sim.stdout[-1200:]}"

    for fld in ("Ux", "Uy", "p", "k", "omega"):
        ms = re.findall(rf"Solving for {fld}, Initial residual = ([0-9.eE+-]+)", sim.stdout)
        if ms:
            assert float(ms[-1]) <= float(req["max_residual"]) * 5.0, (
                f"Held-out {fld} failed to converge (residual={ms[-1]})"
            )

    h_cl, h_cd, _ = _parse_coeffs(hdir, subdir="_verifierForceCoeffs")
    h_ld = h_cl / h_cd if h_cd > 0 else 0.0
    _METRICS["verified_heldout_cl"] = round(h_cl, 5)
    _METRICS["verified_heldout_ld"] = round(h_ld, 3)

    assert h_cl >= HELDOUT_MIN_CL, f"Held-out Cl({HELDOUT_ALPHA_DEG}d)={h_cl:.4f} < {HELDOUT_MIN_CL}"
    assert h_ld >= HELDOUT_MIN_LD, f"Held-out L/D({HELDOUT_ALPHA_DEG}d)={h_ld:.2f} < {HELDOUT_MIN_LD}"
    _METRICS["heldout_verified"] = True
