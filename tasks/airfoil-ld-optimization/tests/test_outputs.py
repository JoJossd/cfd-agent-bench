"""
Harbor verifier for airfoil-ld-optimization (L1):
1. Artifact & output contract completeness (including PNG header/size & report length checks)
2. Direct OpenCASCADE/CadQuery STEP geometry verification (chord, thickness, LE radius, TE thickness, watertight)
3. Closed-loop iteration & diagnostic audit
4. OpenFOAM physics integrity (nu, kOmegaSST RAS active, wall noSlip BC, farfield extent, min cells),
   checkMesh, bidirectional STEP-vs-mesh consistency, and deltaT-aware independent continuation re-solve
5. Writes multi-metric /logs/verifier/reward.json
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

_VERIFIED_METRICS: dict[str, float | int | bool] = {
    "geometry_valid": False,
    "history_valid": False,
    "physics_integrity": False,
    "mesh_matches_step": False,
    "cfd_verified": False,
    "plots_valid": False,
    "iterations": 0,
    "thickness_ratio": 0.0,
    "le_radius_ratio": 0.0,
    "verified_cl": 0.0,
    "verified_cd": 0.0,
    "verified_ld_ratio": 0.0,
}


def _save_reward_json() -> None:
    REWARD_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    all_pass = bool(
        _VERIFIED_METRICS["geometry_valid"]
        and _VERIFIED_METRICS["history_valid"]
        and _VERIFIED_METRICS["physics_integrity"]
        and _VERIFIED_METRICS["mesh_matches_step"]
        and _VERIFIED_METRICS["cfd_verified"]
        and _VERIFIED_METRICS["plots_valid"]
    )
    payload = {"reward": 1.0 if all_pass else 0.0, **_VERIFIED_METRICS}
    REWARD_JSON_PATH.write_text(json.dumps(payload, indent=2))


@pytest.fixture(scope="session")
def specs() -> dict:
    return json.loads(SPECS_PATH.read_text())


@pytest.fixture(scope="session", autouse=True)
def write_metrics_on_exit():
    yield
    _save_reward_json()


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
            pattern = key[1:-1]
            try:
                if re.fullmatch(pattern, patch_name):
                    return blk
            except re.error:
                pass
        elif key.startswith("(") and key.endswith(")"):
            names = key[1:-1].split()
            if patch_name in names:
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
    assert re.search(r"\bsimulationType\s+RAS\s*;", clean), (
        f"turbulenceProperties in {tag} must specify 'simulationType RAS;'."
    )
    assert re.search(r"\b(?:RASModel|model)\s+kOmegaSST\s*;", clean), (
        f"turbulenceProperties in {tag} must specify kOmegaSST model."
    )
    assert not re.search(r"\bturbulence\s+(?:off|false|no|0)\s*;", clean), (
        f"turbulenceProperties in {tag} must not disable turbulence."
    )


def _verify_freestream_u(u_text: str, expected_u: float, expected_alpha: float, tag: str) -> None:
    clean = _strip_foam_comments(u_text)
    vec_matches = re.findall(
        r"(?:freestreamValue|inletValue|internalField|value)\s+uniform\s+\(([^)]+)\)", clean
    )
    assert vec_matches, f"Could not parse freestream U vector from 0/U in {tag}."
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
        if (
            abs(u_mag - expected_u) / expected_u < 0.02
            and abs(alpha_deg - expected_alpha) < 0.25
        ):
            u_ok = True
            break
    assert u_ok, (
        f"Freestream U={last_u:.3f} m/s, alpha={last_a:.2f} deg in {tag} does not match spec "
        f"({expected_u} m/s, {expected_alpha} deg)"
    )


def _parse_checkmesh_metrics(chk_stdout: str, c_ref: float, tag: str) -> tuple[int, float]:
    cells_m = re.search(r"cells:\s+(\d+)", chk_stdout)
    assert cells_m, f"Could not parse cell count from checkMesh in {tag}."
    cells = int(cells_m.group(1))
    assert cells >= MIN_CELLS, f"Mesh cell count {cells} in {tag} below minimum {MIN_CELLS}."

    bb_m = re.search(
        r"Overall domain bounding box\s+\(\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s*\)\s+"
        r"\(\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s*\)",
        chk_stdout,
    )
    assert bb_m, f"Could not parse domain bounding box from checkMesh in {tag}."
    x0, y0, z0, x1, y1, z1 = [float(bb_m.group(i)) for i in range(1, 7)]
    x_span, y_span, dz = x1 - x0, y1 - y0, abs(z1 - z0)
    assert dz > 1e-6, f"Invalid 2D extrusion thickness dz={dz} in {tag}."
    assert x_span >= 15.0 * c_ref and y_span >= 12.0 * c_ref, (
        f"Farfield domain too small in {tag} (x_span={x_span:.2f}, y_span={y_span:.2f}; "
        f"require >= {15.0 * c_ref:.1f} x {12.0 * c_ref:.1f} m to prevent blockage bias)."
    )
    return cells, dz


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


def _sample_step_profile(step_path: Path, n_samples: int = 800) -> tuple[np.ndarray, np.ndarray, bool]:
    shape = cq.importers.importStep(str(step_path))
    wires = shape.wires().vals()
    assert len(wires) >= 1, "No closed wire found in airfoil.step"
    wire = max(wires, key=lambda w: w.Length())
    is_closed = bool(wire.IsClosed())
    ts = np.linspace(0.0, 1.0, n_samples, endpoint=False)
    pts = [wire.positionAt(float(u)) for u in ts]
    xs = np.array([pt.x for pt in pts])
    ys = np.array([pt.y for pt in pts])
    return xs, ys, is_closed


def test_required_files_exist() -> None:
    plot_files = [
        OUTPUT_DIR / "plots" / "geometry_evolution.png",
        OUTPUT_DIR / "plots" / "optimization_curve.png",
        OUTPUT_DIR / "plots" / "cp_cf_diagnostics.png",
        OUTPUT_DIR / "plots" / "flow_field_final.png",
    ]
    required = [
        OUTPUT_DIR / "history.json",
        OUTPUT_DIR / "report.md",
        OUTPUT_DIR / "final" / "airfoil.step",
        OUTPUT_DIR / "final" / "airfoil.svg",
        OUTPUT_DIR / "final" / "params.json",
        OUTPUT_DIR / "final" / "openfoam_case" / "system" / "controlDict",
        OUTPUT_DIR / "final" / "openfoam_case" / "constant" / "polyMesh" / "boundary",
        *plot_files,
    ]
    missing = [str(p) for p in required if not p.exists() or p.stat().st_size == 0]
    assert not missing, f"Missing or empty required artifacts: {missing}"
    assert len((OUTPUT_DIR / "report.md").read_text().strip()) >= 200, "report.md is too short (< 200 chars)."
    for pf in plot_files:
        _validate_png(pf)
    _VERIFIED_METRICS["plots_valid"] = True


def test_step_geometry_constraints(specs: dict) -> None:
    req = specs["engineering_requirements"]
    chord_target = float(specs["flow_conditions"]["chord_m"])
    step_path = OUTPUT_DIR / "final" / "airfoil.step"
    xs, ys, is_closed = _sample_step_profile(step_path)

    assert is_closed, "Airfoil profile wire in airfoil.step is not watertight/closed."

    x_min, x_max = float(np.min(xs)), float(np.max(xs))
    chord = x_max - x_min
    assert abs(chord - chord_target) <= float(req["chord_tolerance_m"]), (
        f"Chord {chord:.5f} m outside tolerance {chord_target} +- {req['chord_tolerance_m']}"
    )

    xn = (xs - x_min) / chord
    yn = ys / chord

    bins = np.linspace(0.02, 0.96, 80)
    thicknesses = []
    for i in range(len(bins) - 1):
        mask = (xn >= bins[i]) & (xn <= bins[i + 1])
        if np.sum(mask) >= 2:
            thicknesses.append(float(np.max(yn[mask]) - np.min(yn[mask])))
    assert thicknesses, "Could not evaluate thickness distribution from STEP geometry."
    max_t = max(thicknesses)
    _VERIFIED_METRICS["thickness_ratio"] = round(max_t, 5)

    assert max_t >= float(req["min_thickness_ratio"]) - 0.002, (
        f"Max thickness ratio {max_t:.4f} violates structural minimum {req['min_thickness_ratio']}"
    )
    assert max_t <= float(req["max_thickness_ratio"]) + 0.002, (
        f"Max thickness ratio {max_t:.4f} exceeds maximum {req['max_thickness_ratio']}"
    )

    te_mask = xn >= 0.995
    if np.sum(te_mask) >= 2:
        te_t = float(np.max(yn[te_mask]) - np.min(yn[te_mask]))
        assert te_t <= float(req["max_te_thickness_ratio"]) + 0.001, (
            f"Trailing-edge thickness {te_t:.5f} exceeds limit {req['max_te_thickness_ratio']}"
        )

    le_radii = []
    le_bins = np.linspace(0.004, 0.035, 12)
    for i in range(len(le_bins) - 1):
        mask = (xn >= le_bins[i]) & (xn <= le_bins[i + 1])
        if np.sum(mask) >= 2:
            x_mid = 0.5 * (le_bins[i] + le_bins[i + 1])
            half_t = 0.5 * float(np.max(yn[mask]) - np.min(yn[mask]))
            le_radii.append((half_t**2) / (2.0 * x_mid))
    assert le_radii, "Could not estimate leading-edge radius from STEP geometry."
    r_le = float(np.median(le_radii))
    _VERIFIED_METRICS["le_radius_ratio"] = round(r_le, 5)

    assert r_le >= float(req["min_le_radius_ratio"]) * 0.85, (
        f"Leading-edge radius ratio {r_le:.5f} below minimum {req['min_le_radius_ratio']}"
    )
    _VERIFIED_METRICS["geometry_valid"] = True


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
    base = specs["baseline_naca4"]
    history = json.loads((OUTPUT_DIR / "history.json").read_text())

    assert isinstance(history, list), "history.json must be a JSON list."
    assert len(history) >= int(req["min_iterations"]), (
        f"Expected at least {req['min_iterations']} iterations, got {len(history)}"
    )
    _VERIFIED_METRICS["iterations"] = len(history)

    p0 = history[0]["params"]
    assert abs(float(p0["t"]) - float(base["t"])) <= 0.01, f"Iter 0 thickness {p0['t']} != baseline {base['t']}"
    assert abs(float(p0["m"]) - float(base["m"])) <= 0.005, f"Iter 0 camber {p0['m']} != baseline {base['m']}"

    for idx, entry in enumerate(history):
        assert entry.get("diagnosis"), f"Missing physical diagnosis in iteration {idx}"
        assert entry.get("next_action"), f"Missing next_action in iteration {idx}"
        met = entry["metrics"]
        met_lower = {str(k).lower(): v for k, v in met.items()}
        for key in ("cl", "cd"):
            assert key in met_lower and met_lower[key] is not None, f"Missing metric {key} in iteration {idx}"
        _extract_ld_ratio(met)

    pf = history[-1]["params"]
    changed = (
        abs(float(pf["t"]) - float(p0["t"])) > 0.005
        or abs(float(pf["m"]) - float(p0["m"])) > 0.005
    )
    assert changed, "Final airfoil parameters did not change from baseline."
    assert _extract_ld_ratio(history[-1]["metrics"]) > _extract_ld_ratio(history[0]["metrics"]), (
        "Final L/D did not improve over baseline L/D."
    )
    _VERIFIED_METRICS["history_valid"] = True


def test_openfoam_integrity_and_independent_verification(specs: dict) -> None:
    flow = specs["flow_conditions"]
    req = specs["engineering_requirements"]
    chord_m = float(flow["chord_m"])
    src_case = OUTPUT_DIR / "final" / "openfoam_case"

    # 1. Verify operating physics & boundary conditions were not tampered with
    tp = _strip_foam_comments((src_case / "constant" / "transportProperties").read_text())
    nu_match = re.search(r"\bnu\b[^;]*?([0-9.eE+-]+)\s*;", tp)
    assert nu_match, "Could not parse viscosity nu from transportProperties."
    nu_val = float(nu_match.group(1))
    assert abs(nu_val - float(flow["nu_m2_s"])) / float(flow["nu_m2_s"]) < 0.02, (
        f"Viscosity nu={nu_val} does not match spec {flow['nu_m2_s']}"
    )

    _verify_turbulence_properties(src_case, "openfoam_case")

    b_txt = _strip_foam_comments((src_case / "constant" / "polyMesh" / "boundary").read_text())
    wall_patches = re.findall(r"(\w+)\s*\{[^}]*?\btype\s+wall\s*;", b_txt, flags=re.DOTALL)
    assert wall_patches, "No wall patch found in constant/polyMesh/boundary."
    wall_patch_str = " ".join(wall_patches)

    u0 = (src_case / "0" / "U").read_text()
    _verify_freestream_u(u0, float(flow["u_inf_m_s"]), float(flow["alpha_deg"]), "openfoam_case")
    _verify_wall_noslip_bcs(u0, wall_patches, "openfoam_case")

    # 2. Verify mesh quality, minimum cells, and farfield extent via checkMesh
    chk = subprocess.run(
        ["checkMesh", "-case", str(src_case)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    assert chk.returncode == 0 and "Mesh OK" in chk.stdout, f"checkMesh failed:\n{chk.stdout[-1000:]}"
    _, dz = _parse_checkmesh_metrics(chk.stdout, chord_m, "openfoam_case")
    _VERIFIED_METRICS["physics_integrity"] = True

    # 3. Copy case to /tmp and run deltaT-aware 40-step continuation + bidirectional STEP-vs-mesh check
    step_xs, step_ys, _ = _sample_step_profile(OUTPUT_DIR / "final" / "airfoil.step")

    verify_dir = Path("/tmp/verify_openfoam_case")
    if verify_dir.exists():
        shutil.rmtree(verify_dir)
    shutil.copytree(src_case, verify_dir, ignore=shutil.ignore_patterns("processor*"))

    num_times = []
    for d in verify_dir.iterdir():
        if d.is_dir():
            try:
                num_times.append((float(d.name), d.name))
            except ValueError:
                pass
    assert num_times, "No time directories found in final OpenFOAM case."
    latest_t, _ = max(num_times)
    assert latest_t > 0, "Final OpenFOAM case has no solved time step > 0."

    (verify_dir / "system" / "decomposeParDict").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object decomposeParDict; }\n"
        f"numberOfSubdomains {NPROCS};\nmethod scotch;\n"
    )

    alpha_rad = math.radians(float(flow["alpha_deg"]))
    lx, ly = -math.sin(alpha_rad), math.cos(alpha_rad)
    dx, dy = math.cos(alpha_rad), math.sin(alpha_rad)
    aref = chord_m * dz
    verify_fo = f"""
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
        Aref            {aref:.8f};
    }}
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
    n_steps = 40
    cd_path = verify_dir / "system" / "controlDict"
    cd_text = cd_path.read_text()
    delta_t = _parse_delta_t(cd_text)
    new_end = latest_t + n_steps * delta_t
    end_str = str(int(round(new_end))) if abs(new_end - round(new_end)) < 1e-9 else f"{new_end:.8g}"
    cd_text = _set_top_level_entry(cd_text, "stopAt", "endTime")
    cd_text = _set_top_level_entry(cd_text, "endTime", end_str)
    cd_text = _set_top_level_entry(cd_text, "startFrom", "latestTime")
    cd_text = _set_top_level_entry(cd_text, "writeControl", "timeStep")
    cd_text = _set_top_level_entry(cd_text, "writeInterval", str(n_steps))
    if re.search(r"\bfunctions\s*\{", cd_text):
        cd_text = re.sub(r"(\bfunctions\s*\{)", r"\1\n" + verify_fo, cd_text, count=1)
    else:
        cd_text += f"\nfunctions\n{{\n{verify_fo}\n}}\n"
    cd_path.write_text(cd_text)

    fvs_path = verify_dir / "system" / "fvSolution"
    fvs_text = fvs_path.read_text()
    fvs_text = re.sub(r"residualControl\s*\{[^}]*\}", "residualControl { p 1e-12; U 1e-12; }", fvs_text, flags=re.DOTALL)
    fvs_path.write_text(fvs_text)

    if (verify_dir / "postProcessing").exists():
        shutil.rmtree(verify_dir / "postProcessing")

    subprocess.run(["decomposePar", "-force"], cwd=str(verify_dir), check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    sim = subprocess.run(
        ["mpirun", "-np", str(NPROCS), "simpleFoam", "-parallel"],
        cwd=str(verify_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    assert sim.returncode == 0, f"Verification simpleFoam run failed:\n{sim.stdout[-1500:]}"

    ws_files = sorted((verify_dir / "postProcessing" / "_verifierWallSurf").rglob("p_*.raw"))
    assert ws_files, "Verifier failed to sample wall patch surface from OpenFOAM mesh."
    _verify_mesh_vs_step(ws_files[-1], step_xs, step_ys, chord_m, "openfoam_case")
    _VERIFIED_METRICS["mesh_matches_step"] = True

    for field in ("Ux", "Uy", "p", "k", "omega"):
        mres = re.findall(rf"Solving for {field}, Initial residual = ([0-9.eE+-]+)", sim.stdout)
        if mres:
            assert float(mres[-1]) <= float(req["max_residual"]) * 2.0, (
                f"Field {field} not converged in verification run (residual={mres[-1]})"
            )

    fc_files = list((verify_dir / "postProcessing" / "_verifierForceCoeffs").rglob("coefficient*.dat"))
    assert fc_files, "Verification run did not produce _verifierForceCoeffs output."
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
    tail = lines[-10:] if len(lines) >= 10 else lines
    cds = [float(ln.split()[cd_idx]) for ln in tail]
    cls = [float(ln.split()[cl_idx]) for ln in tail]
    v_cl = float(np.mean(cls))
    v_cd = float(np.mean(cds))
    v_ld = v_cl / v_cd if v_cd > 0 else 0.0

    _VERIFIED_METRICS["verified_cl"] = round(v_cl, 5)
    _VERIFIED_METRICS["verified_cd"] = round(v_cd, 6)
    _VERIFIED_METRICS["verified_ld_ratio"] = round(v_ld, 3)

    assert v_cl >= float(req["min_cl"]), f"Verified Cl={v_cl:.4f} < required {req['min_cl']}"
    assert v_ld >= float(req["min_ld_ratio"]), f"Verified L/D={v_ld:.2f} < required {req['min_ld_ratio']}"

    _VERIFIED_METRICS["cfd_verified"] = True
