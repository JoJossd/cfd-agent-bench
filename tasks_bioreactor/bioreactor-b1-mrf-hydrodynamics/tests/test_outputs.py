"""
Harbor verifier for bioreactor-b1-mrf-hydrodynamics (B1):
1. Artifact & output contract completeness (PNG headers/sizes, report length, CAD/OpenFOAM files)
2. Direct OpenCASCADE/CadQuery STEP verification (baffled tank integrity, impeller D/T, baffle clearance, watertight)
3. Closed-loop iteration & physical diagnostic audit
4. OpenFOAM MRF physics integrity (nu, kOmegaSST RAS, MRFProperties omega/zone/axis, tankWall noSlip,
   checkMesh, bidirectional STEP-vs-mesh check on both impeller & tank walls, angular momentum closure,
   and deltaT-aware independent 40-step continuation re-solve)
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

_VERIFIED_METRICS: dict[str, float | int | bool] = {
    "geometry_valid": False,
    "history_valid": False,
    "physics_integrity": False,
    "mesh_matches_step": False,
    "cfd_verified": False,
    "plots_valid": False,
    "iterations": 0,
    "impeller_diameter_ratio": 0.0,
    "baffle_clearance_m": 0.0,
    "verified_u_mean_m_s": 0.0,
    "verified_dead_zone_fraction": 1.0,
    "verified_impeller_wss_p95_pa": 999.0,
    "verified_tau_k_max_pa": 999.0,
    "verified_power_per_volume_w_m3": 9999.0,
    "verified_torque_imbalance_ratio": 1.0,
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
            try:
                if re.fullmatch(key[1:-1], patch_name):
                    return blk
            except re.error:
                pass
        elif key.startswith("(") and key.endswith(")"):
            if patch_name in key[1:-1].split():
                return blk
    return None


def _validate_png(path: Path, min_dim: int = 100) -> None:
    data = path.read_bytes()
    assert len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR", (
        f"{path} is not a valid PNG image."
    )
    w, h = struct.unpack(">II", data[16:24])
    assert w >= min_dim and h >= min_dim, f"{path} image dimensions {w}x{h} too small."


def _sample_step_wire(step_path: Path, n_samples: int = 1000) -> tuple[np.ndarray, np.ndarray, bool]:
    shape = cq.importers.importStep(str(step_path))
    wires = shape.wires().vals()
    assert len(wires) >= 1, f"No closed wire found in {step_path.name}"
    wire = max(wires, key=lambda w: w.Length())
    is_closed = bool(wire.IsClosed())
    ts = np.linspace(0.0, 1.0, n_samples, endpoint=False)
    pts = [wire.positionAt(float(u)) for u in ts]
    xs = np.array([pt.x for pt in pts])
    ys = np.array([pt.y for pt in pts])
    return xs, ys, is_closed


def _verify_mesh_vs_step(wall_raw_path: Path, step_xs: np.ndarray, step_ys: np.ndarray, ref_d: float, tag: str) -> None:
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

    assert p95_m2s <= 0.015 * ref_d and max_m2s <= 0.035 * ref_d, (
        f"{tag} mesh wall deviates from STEP (mesh->STEP p95={p95_m2s:.5f}, max={max_m2s:.5f})"
    )
    assert p95_s2m <= 0.020 * ref_d and max_s2m <= 0.045 * ref_d, (
        f"{tag} STEP profile not covered by mesh wall (STEP->mesh p95={p95_s2m:.5f}, max={max_s2m:.5f})"
    )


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


def _read_internal_scalar(path: Path) -> np.ndarray:
    m = re.search(
        r"internalField\s+nonuniform\s+List<scalar>\s*\n(\d+)\s*\n\((.*?)\n\)",
        path.read_text(),
        re.DOTALL,
    )
    assert m, f"Failed to parse internal scalar field {path}"
    return np.fromstring(m.group(2), sep="\n")


def _read_internal_vector(path: Path) -> np.ndarray:
    m = re.search(
        r"internalField\s+nonuniform\s+List<vector>\s*\n(\d+)\s*\n\((.*?)\n\)",
        path.read_text(),
        re.DOTALL,
    )
    assert m, f"Failed to parse internal vector field {path}"
    return np.fromstring(m.group(2).replace("(", " ").replace(")", " "), sep=" ").reshape(-1, 3)


def _read_patch_vector(path: Path, patch_name: str) -> np.ndarray:
    m = re.search(
        rf"\b{re.escape(patch_name)}\s*\{{.*?nonuniform\s+List<vector>\s*\n(\d+)\s*\n\((.*?)\n\)",
        path.read_text(),
        re.DOTALL,
    )
    assert m, f"Failed to parse patch '{patch_name}' vector field in {path}"
    return np.fromstring(m.group(2).replace("(", " ").replace(")", " "), sep=" ").reshape(-1, 3)


def _parse_mrf_omega_and_zone(case_dir: Path) -> tuple[float, str]:
    mrf_path = case_dir / "constant" / "MRFProperties"
    assert mrf_path.exists(), "Missing constant/MRFProperties."
    clean = _strip_foam_comments(mrf_path.read_text())
    assert not re.search(r"\bactive\s+(?:no|false|off|0)\s*;", clean), "MRF zone must be active."

    cz_m = re.search(r"\bcellZone\s+(\w+)\s*;", clean)
    assert cz_m, "Could not parse cellZone from constant/MRFProperties."
    cz_name = cz_m.group(1)

    ax_m = re.search(r"\baxis\s+\(\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s*\)\s*;", clean)
    assert ax_m, "Could not parse axis from constant/MRFProperties."
    ax = np.array([float(ax_m.group(i)) for i in (1, 2, 3)])
    ax_norm = float(np.linalg.norm(ax))
    assert ax_norm > 1e-6 and abs(ax[2]) / ax_norm > 0.99, f"MRF axis {ax.tolist()} must be aligned with Z."

    om_m = re.search(r"\bomega\s+(?:constant\s+)?([0-9.eE+-]+)\s*;", clean)
    assert om_m, "Could not parse omega (rad/s) from constant/MRFProperties."
    omega = abs(float(om_m.group(1)))
    assert omega > 0.1, f"MRF omega={omega} rad/s is unexpectedly small."
    return omega, cz_name


def _parse_latest_mz(case_dir: Path, fo_name: str) -> float:
    files = sorted((case_dir / "postProcessing" / fo_name).rglob("moment*.dat"))
    assert files, f"Verification run did not produce moment.dat for {fo_name}."
    lines = [l.strip() for l in files[-1].read_text().splitlines() if l.strip() and not l.strip().startswith("#")]
    assert lines, f"Empty moment.dat for {fo_name}."
    tail = lines[-10:] if len(lines) >= 10 else lines
    mzs = []
    for ln in tail:
        vals = [float(x) for x in re.findall(r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", ln)]
        assert len(vals) >= 4, f"Unexpected moment.dat row in {fo_name}: {ln}"
        mzs.append(vals[3])
    return float(np.mean(mzs))


def test_required_files_exist() -> None:
    plot_files = [
        OUTPUT_DIR / "plots" / "geometry_evolution.png",
        OUTPUT_DIR / "plots" / "optimization_curve.png",
        OUTPUT_DIR / "plots" / "shear_deadzone_diagnostics.png",
        OUTPUT_DIR / "plots" / "flow_field_final.png",
    ]
    required = [
        OUTPUT_DIR / "history.json",
        OUTPUT_DIR / "report.md",
        OUTPUT_DIR / "final" / "tank_envelope.step",
        OUTPUT_DIR / "final" / "impeller.step",
        OUTPUT_DIR / "final" / "bioreactor.svg",
        OUTPUT_DIR / "final" / "params.json",
        OUTPUT_DIR / "final" / "openfoam_case" / "system" / "controlDict",
        OUTPUT_DIR / "final" / "openfoam_case" / "constant" / "MRFProperties",
        OUTPUT_DIR / "final" / "openfoam_case" / "constant" / "polyMesh" / "boundary",
        OUTPUT_DIR / "final" / "openfoam_case" / "constant" / "polyMesh" / "cellZones",
        *plot_files,
    ]
    missing = [str(p) for p in required if not p.exists() or p.stat().st_size == 0]
    assert not missing, f"Missing or empty required artifacts: {missing}"
    assert len((OUTPUT_DIR / "report.md").read_text().strip()) >= 200, "report.md is too short (< 200 chars)."
    for pf in plot_files:
        _validate_png(pf)
    _VERIFIED_METRICS["plots_valid"] = True


def test_step_geometry_constraints(specs: dict) -> None:
    tank_cfg = specs["tank_geometry"]
    bounds = specs["parameter_bounds"]
    req = specs["engineering_requirements"]

    tank_d = float(tank_cfg["tank_diameter_m"])
    baffle_w = float(tank_cfg["baffle_width_m"])
    r_tank_exp = 0.5 * tank_d
    r_baffle_tip_exp = r_tank_exp - baffle_w

    tx, ty, t_closed = _sample_step_wire(OUTPUT_DIR / "final" / "tank_envelope.step", n_samples=1200)
    assert t_closed, "tank_envelope.step outer wire is not watertight/closed."
    t_span_x = float(np.max(tx) - np.min(tx))
    t_span_y = float(np.max(ty) - np.min(ty))
    tol = float(req["tank_diameter_tolerance_m"])
    assert abs(t_span_x - tank_d) <= tol and abs(t_span_y - tank_d) <= tol, (
        f"Tank outer spans ({t_span_x:.4f}, {t_span_y:.4f}) m outside {tank_d} +- {tol}"
    )

    # Confirm 4 wall baffles protrude inward at 0, 90, 180, 270 deg (anti-cheat: cannot omit baffles)
    tr = np.hypot(tx, ty)
    tang = np.degrees(np.arctan2(ty, tx)) % 360.0
    for b_deg in (0.0, 90.0, 180.0, 270.0):
        d_ang = np.abs(((tang - b_deg + 180.0) % 360.0) - 180.0)
        mask = d_ang <= 6.0
        assert np.any(mask), f"No tank boundary samples near baffle angle {b_deg} deg."
        r_local_min = float(np.min(tr[mask]))
        assert r_local_min <= r_baffle_tip_exp + 0.004, (
            f"Missing or undersized baffle at {b_deg} deg (r_min={r_local_min:.4f} > {r_baffle_tip_exp + 0.004:.4f})"
        )

    ix, iy, i_closed = _sample_step_wire(OUTPUT_DIR / "final" / "impeller.step", n_samples=1200)
    assert i_closed, "impeller.step profile wire is not watertight/closed."
    ir = np.hypot(ix, iy)
    r_tip = float(np.max(ir))
    r_min_imp = float(np.min(ir))
    d_imp = 2.0 * r_tip
    d_ratio = d_imp / tank_d
    clearance = r_baffle_tip_exp - r_tip

    _VERIFIED_METRICS["impeller_diameter_ratio"] = round(d_ratio, 4)
    _VERIFIED_METRICS["baffle_clearance_m"] = round(clearance, 5)

    dr_lo, dr_hi = bounds["impeller_diameter_ratio_range"]
    assert dr_lo - 0.01 <= d_ratio <= dr_hi + 0.01, (
        f"Impeller D/T={d_ratio:.4f} outside allowed bounds [{dr_lo}, {dr_hi}]"
    )
    assert clearance >= float(req["min_baffle_clearance_m"]) - 0.001, (
        f"Impeller-to-baffle radial clearance {clearance:.4f} m < minimum {req['min_baffle_clearance_m']} m"
    )
    assert r_min_imp <= float(tank_cfg["hub_radius_m"]) + 0.005, (
        f"Impeller inner radius {r_min_imp:.4f} m inconsistent with shaft hub {tank_cfg['hub_radius_m']} m"
    )

    params_doc = json.loads((OUTPUT_DIR / "final" / "params.json").read_text())
    p = params_doc.get("params", params_doc)
    assert abs(float(p["impeller_diameter_ratio"]) - d_ratio) <= 0.025, (
        f"params.json D/T={p['impeller_diameter_ratio']} mismatches impeller.step D/T={d_ratio:.4f}"
    )
    n_lo, n_hi = bounds["n_blades_range"]
    s_lo, s_hi = bounds["blade_sweep_deg_range"]
    t_lo, t_hi = bounds["blade_thickness_m_range"]
    r_lo, r_hi = bounds["rpm_range"]
    assert n_lo <= int(p["n_blades"]) <= n_hi, f"n_blades={p['n_blades']} out of bounds"
    assert s_lo - 0.5 <= float(p["blade_sweep_deg"]) <= s_hi + 0.5, f"blade_sweep_deg={p['blade_sweep_deg']} out of bounds"
    assert t_lo - 5e-4 <= float(p["blade_thickness_m"]) <= t_hi + 5e-4, f"blade_thickness_m={p['blade_thickness_m']} out of bounds"
    assert r_lo <= float(p["rpm"]) <= r_hi, f"rpm={p['rpm']} out of bounds"

    _VERIFIED_METRICS["geometry_valid"] = True


def test_history_and_diagnostics(specs: dict) -> None:
    req = specs["engineering_requirements"]
    base = specs["baseline_design"]
    history = json.loads((OUTPUT_DIR / "history.json").read_text())

    assert isinstance(history, list), "history.json must be a JSON list."
    assert len(history) >= int(req["min_iterations"]), (
        f"Expected at least {req['min_iterations']} iterations, got {len(history)}"
    )
    _VERIFIED_METRICS["iterations"] = len(history)

    p0 = history[0]["params"]
    assert abs(float(p0["impeller_diameter_ratio"]) - float(base["impeller_diameter_ratio"])) <= 0.015, (
        f"Iter 0 D/T {p0['impeller_diameter_ratio']} != baseline {base['impeller_diameter_ratio']}"
    )
    assert abs(float(p0["rpm"]) - float(base["rpm"])) <= 10.0, (
        f"Iter 0 rpm {p0['rpm']} != baseline {base['rpm']}"
    )

    for idx, entry in enumerate(history):
        assert entry.get("diagnosis"), f"Missing physical diagnosis in iteration {idx}"
        assert entry.get("next_action"), f"Missing next_action in iteration {idx}"
        met = entry["metrics"]
        for key in (
            "u_mean_m_s",
            "dead_zone_fraction",
            "impeller_wss_p95_pa",
            "tau_k_max_pa",
            "power_per_volume_w_m3",
        ):
            assert key in met, f"Missing metric {key} in iteration {idx}"

    pf = history[-1]["params"]
    changed = (
        abs(float(pf["impeller_diameter_ratio"]) - float(p0["impeller_diameter_ratio"])) > 0.02
        or abs(float(pf["rpm"]) - float(p0["rpm"])) > 15.0
        or abs(float(pf["blade_sweep_deg"]) - float(p0["blade_sweep_deg"])) > 5.0
    )
    assert changed, "Final bioreactor impeller/operating parameters did not change from baseline."
    assert float(history[-1]["metrics"]["impeller_wss_p95_pa"]) < float(history[0]["metrics"]["impeller_wss_p95_pa"]), (
        "Final impeller wall shear stress p95 did not improve over baseline."
    )
    _VERIFIED_METRICS["history_valid"] = True


def test_openfoam_mrf_integrity_and_independent_verification(specs: dict) -> None:
    tank_cfg = specs["tank_geometry"]
    fluid = specs["fluid_properties"]
    req = specs["engineering_requirements"]
    bounds = specs["parameter_bounds"]

    tank_d = float(tank_cfg["tank_diameter_m"])
    rho = float(fluid["rho_kg_m3"])
    nu = float(fluid["nu_m2_s"])
    u_dead_thresh = float(req["dead_zone_velocity_threshold_m_s"])
    src_case = OUTPUT_DIR / "final" / "openfoam_case"

    # 1. Verify transportProperties & turbulenceProperties
    tp = _strip_foam_comments((src_case / "constant" / "transportProperties").read_text())
    nu_m = re.search(r"\bnu\b[^;]*?([0-9.eE+-]+)\s*;", tp)
    assert nu_m, "Could not parse viscosity nu from transportProperties."
    nu_val = float(nu_m.group(1))
    assert abs(nu_val - nu) / nu < 0.02, f"Viscosity nu={nu_val} does not match spec {nu}"

    turb_clean = _strip_foam_comments((src_case / "constant" / "turbulenceProperties").read_text())
    assert re.search(r"\bsimulationType\s+RAS\s*;", turb_clean), "turbulenceProperties must use RAS."
    assert re.search(r"\b(?:RASModel|model)\s+kOmegaSST\s*;", turb_clean), "turbulenceProperties must use kOmegaSST."
    assert not re.search(r"\bturbulence\s+(?:off|false|no|0)\s*;", turb_clean), "Turbulence must be enabled."

    # 2. Verify MRFProperties & cellZone existence
    omega_mrf, cz_name = _parse_mrf_omega_and_zone(src_case)
    cz_text = (src_case / "constant" / "polyMesh" / "cellZones").read_text()
    assert re.search(rf"\b{re.escape(cz_name)}\b", cz_text), (
        f"MRF cellZone '{cz_name}' not found in constant/polyMesh/cellZones."
    )
    params_doc = json.loads((OUTPUT_DIR / "final" / "params.json").read_text())
    p_fin = params_doc.get("params", params_doc)
    omega_expected = float(p_fin["rpm"]) * 2.0 * math.pi / 60.0
    assert abs(omega_mrf - omega_expected) / max(omega_expected, 1e-6) < 0.02, (
        f"MRFProperties omega={omega_mrf:.4f} rad/s mismatches params.json rpm={p_fin['rpm']} ({omega_expected:.4f} rad/s)"
    )
    r_lo, r_hi = bounds["rpm_range"]
    rpm_from_mrf = omega_mrf * 60.0 / (2.0 * math.pi)
    assert r_lo - 1.0 <= rpm_from_mrf <= r_hi + 1.0, f"MRF RPM={rpm_from_mrf:.1f} outside bounds [{r_lo}, {r_hi}]"

    # 3. Verify wall patches & stationary tankWall noSlip BC
    b_txt = _strip_foam_comments((src_case / "constant" / "polyMesh" / "boundary").read_text())
    wall_patches = re.findall(r"(\w+)\s*\{[^}]*?\btype\s+wall\s*;", b_txt, flags=re.DOTALL)
    assert "impellerWall" in wall_patches and "tankWall" in wall_patches, (
        f"Expected wall patches 'impellerWall' and 'tankWall'; found {wall_patches}"
    )

    bf_u = _parse_boundary_field((src_case / "0" / "U").read_text())
    tank_blk = _match_patch_block(bf_u, "tankWall")
    assert tank_blk is not None, "tankWall missing from 0/U."
    tm = re.search(r"\btype\s+(\w+)\s*;", tank_blk)
    assert tm and tm.group(1) in ("noSlip", "fixedValue"), f"Invalid tankWall BC type in 0/U: {tank_blk}"
    if tm.group(1) == "fixedValue":
        vm = re.search(r"\bvalue\s+uniform\s+\(([^)]+)\)\s*;", tank_blk)
        assert vm and np.linalg.norm([float(v) for v in vm.group(1).split()]) < 1e-9, (
            "tankWall must be stationary (noSlip or fixedValue (0 0 0))."
        )

    # 4. Run checkMesh & verify cell count and domain bounding box
    chk = subprocess.run(
        ["checkMesh", "-case", str(src_case)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    assert chk.returncode == 0 and "Mesh OK" in chk.stdout, f"checkMesh failed:\n{chk.stdout[-1000:]}"
    cm = re.search(r"cells:\s+(\d+)", chk.stdout)
    assert cm and int(cm.group(1)) >= int(req["min_cells"]), (
        f"Mesh cell count below required minimum {req['min_cells']}"
    )
    bb_m = re.search(
        r"Overall domain bounding box\s+\(\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s*\)\s+"
        r"\(\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s*\)",
        chk.stdout,
    )
    assert bb_m, "Could not parse domain bounding box from checkMesh."
    x0, y0, z0, x1, y1, z1 = [float(bb_m.group(i)) for i in range(1, 7)]
    assert abs((x1 - x0) - tank_d) <= 0.005 and abs((y1 - y0) - tank_d) <= 0.005, (
        f"Mesh bounding box spans ({x1-x0:.4f}, {y1-y0:.4f}) do not match tank diameter {tank_d} m"
    )
    assert abs(z1 - z0) > 1e-5, "Invalid 2D extrusion thickness dz."

    _VERIFIED_METRICS["physics_integrity"] = True

    # 5. Copy case to /tmp and run independent 40-step continuation re-solve
    tank_xs, tank_ys, _ = _sample_step_wire(OUTPUT_DIR / "final" / "tank_envelope.step", n_samples=1000)
    imp_xs, imp_ys, _ = _sample_step_wire(OUTPUT_DIR / "final" / "impeller.step", n_samples=1000)

    verify_dir = Path("/tmp/verify_bioreactor_case")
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
    latest_t, latest_name = max(num_times)
    assert latest_t > 0, "Final OpenFOAM case has no solved time step > 0."

    # Remove derived postProcess fields from latest time dir before parallel continuation
    # so functionObjects re-register cleanly without duplicate objectRegistry collisions.
    latest_dir = verify_dir / latest_name
    for derived in list(latest_dir.glob("turbulenceProperties:*")) + [
        latest_dir / fn for fn in ("V", "C", "Cx", "Cy", "Cz", "wallShearStress")
    ]:
        if derived.exists():
            derived.unlink()

    (verify_dir / "system" / "decomposeParDict").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object decomposeParDict; }\n"
        f"numberOfSubdomains {NPROCS};\nmethod scotch;\n"
    )

    verify_fo = f"""
    _verifierImpellerForces
    {{
        type            forces;
        libs            (forces);
        writeControl    timeStep;
        writeInterval   1;
        patches         (impellerWall);
        rho             rhoInf;
        rhoInf          {rho};
        CofR            (0 0 0);
    }}
    _verifierTankForces
    {{
        type            forces;
        libs            (forces);
        writeControl    timeStep;
        writeInterval   1;
        patches         (tankWall);
        rho             rhoInf;
        rhoInf          {rho};
        CofR            (0 0 0);
    }}
    _verifierTurbEpsilon
    {{
        type            turbulenceFields;
        libs            (fieldFunctionObjects);
        writeControl    writeTime;
        fields          (epsilon);
    }}
    _verifierWSS
    {{
        type            wallShearStress;
        libs            (fieldFunctionObjects);
        writeControl    writeTime;
        patches         (impellerWall tankWall);
    }}
    _verifierWallSurfs
    {{
        type            surfaces;
        libs            (sampling);
        writeControl    writeTime;
        surfaceFormat   raw;
        fields          (p);
        interpolationScheme cell;
        surfaces
        {{
            impCheck  {{ type patch; patches (impellerWall); triangulate false; }}
            tankCheck {{ type patch; patches (tankWall); triangulate false; }}
        }}
    }}
"""
    n_steps = 40
    cd_path = verify_dir / "system" / "controlDict"
    cd_text = _strip_foam_comments(cd_path.read_text())
    delta_t = _parse_delta_t(cd_text)
    new_end = latest_t + n_steps * delta_t
    end_str = str(int(round(new_end))) if abs(new_end - round(new_end)) < 1e-9 else f"{new_end:.8g}"
    # Strip any existing agent functions block so verifier functionObjects never collide
    fn_m = re.search(r"\bfunctions\s*\{", cd_text)
    if fn_m:
        _, fn_end = _extract_brace_block(cd_text, fn_m.end() - 1)
        cd_text = cd_text[: fn_m.start()] + cd_text[fn_end:]
    cd_text = _set_top_level_entry(cd_text, "stopAt", "endTime")
    cd_text = _set_top_level_entry(cd_text, "endTime", end_str)
    cd_text = _set_top_level_entry(cd_text, "startFrom", "latestTime")
    cd_text = _set_top_level_entry(cd_text, "writeControl", "timeStep")
    cd_text = _set_top_level_entry(cd_text, "writeInterval", str(n_steps))
    cd_text += f"\nfunctions\n{{\n{verify_fo}\n}}\n"
    cd_path.write_text(cd_text)

    fvs_path = verify_dir / "system" / "fvSolution"
    fvs_text = fvs_path.read_text()
    fvs_text = re.sub(r"residualControl\s*\{[^}]*\}", "residualControl { p 1e-12; U 1e-12; }", fvs_text, flags=re.DOTALL)
    fvs_path.write_text(fvs_text)

    if (verify_dir / "postProcessing").exists():
        shutil.rmtree(verify_dir / "postProcessing")

    subprocess.run(
        ["decomposePar", "-latestTime", "-force"],
        cwd=str(verify_dir),
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    sim = subprocess.run(
        ["mpirun", "-np", str(NPROCS), "simpleFoam", "-parallel"],
        cwd=str(verify_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    assert sim.returncode == 0, (
        f"Verification simpleFoam continuation failed:\n{sim.stdout[:1200]}\n...\n{sim.stdout[-1200:]}"
    )

    subprocess.run(["reconstructPar", "-latestTime"], cwd=str(verify_dir), check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    subprocess.run(["postProcess", "-func", "writeCellVolumes", "-latestTime"], cwd=str(verify_dir), check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    # 6. Bidirectional STEP-vs-mesh checks for BOTH impellerWall and tankWall
    imp_raw = sorted((verify_dir / "postProcessing" / "_verifierWallSurfs").rglob("*impCheck*.raw"))
    tank_raw = sorted((verify_dir / "postProcessing" / "_verifierWallSurfs").rglob("*tankCheck*.raw"))
    assert imp_raw and tank_raw, "Verifier failed to sample impellerWall and tankWall surfaces."
    _verify_mesh_vs_step(imp_raw[-1], imp_xs, imp_ys, tank_d, "impellerWall")
    _verify_mesh_vs_step(tank_raw[-1], tank_xs, tank_ys, tank_d, "tankWall")
    _VERIFIED_METRICS["mesh_matches_step"] = True

    # 7. Residuals check
    for fld in ("Ux", "Uy", "p", "k", "omega"):
        mres = re.findall(rf"Solving for {fld}, Initial residual = ([0-9.eE+-]+)", sim.stdout)
        if mres:
            assert float(mres[-1]) <= float(req["max_residual"]) * 2.0, (
                f"Field {fld} not converged in verification run (residual={mres[-1]})"
            )

    # 8. Extract reconstructed fields & verify rotating impellerWall velocity
    new_times = []
    for d in verify_dir.iterdir():
        if d.is_dir():
            try:
                val = float(d.name)
                if val > 0:
                    new_times.append((val, d.name))
            except ValueError:
                pass
    _, ver_tname = max(new_times)
    tdir = verify_dir / ver_tname

    u_imp_wall = _read_patch_vector(tdir / "U", "impellerWall")
    u_imp_mag = np.linalg.norm(u_imp_wall, axis=1)
    r_hub = float(tank_cfg["hub_radius_m"])
    assert float(np.median(u_imp_mag)) >= 0.5 * omega_mrf * r_hub, (
        f"impellerWall velocity median={np.median(u_imp_mag):.4f} m/s is near zero; "
        f"MRF rotation is NOT acting on impellerWall!"
    )

    vols = _read_internal_scalar(tdir / "V")
    u_vec = _read_internal_vector(tdir / "U")
    u_mag = np.linalg.norm(u_vec, axis=1)
    eps_path = tdir / "turbulenceProperties:epsilon"
    assert eps_path.exists(), "Verifier failed to write turbulenceProperties:epsilon."
    eps = np.maximum(_read_internal_scalar(eps_path), 0.0)
    wss_imp = np.linalg.norm(_read_patch_vector(tdir / "wallShearStress", "impellerWall"), axis=1) * rho

    mz_imp = _parse_latest_mz(verify_dir, "_verifierImpellerForces")
    mz_tank = _parse_latest_mz(verify_dir, "_verifierTankForces")

    v_tot = float(np.sum(vols))
    pv = abs(mz_imp) * omega_mrf / v_tot
    torque_imb = abs(mz_imp + mz_tank) / max(abs(mz_imp), 1e-12)
    u_mean = float(np.sum(u_mag * vols) / v_tot)
    dead_frac = float(np.sum(vols[u_mag < u_dead_thresh]) / v_tot)
    tau_k = rho * np.sqrt(nu * eps)
    tau_k_max = float(np.max(tau_k))
    wss_p95 = float(np.percentile(wss_imp, 95))

    _VERIFIED_METRICS["verified_u_mean_m_s"] = round(u_mean, 5)
    _VERIFIED_METRICS["verified_dead_zone_fraction"] = round(dead_frac, 5)
    _VERIFIED_METRICS["verified_impeller_wss_p95_pa"] = round(wss_p95, 4)
    _VERIFIED_METRICS["verified_tau_k_max_pa"] = round(tau_k_max, 4)
    _VERIFIED_METRICS["verified_power_per_volume_w_m3"] = round(pv, 3)
    _VERIFIED_METRICS["verified_torque_imbalance_ratio"] = round(torque_imb, 5)

    assert torque_imb <= float(req["max_torque_imbalance_ratio"]), (
        f"Angular momentum imbalance {torque_imb*100:.2f}% > {req['max_torque_imbalance_ratio']*100:.1f}% "
        f"(Mz_imp={mz_imp:.6f}, Mz_tank={mz_tank:.6f})"
    )
    assert u_mean >= float(req["min_mean_velocity_m_s"]), (
        f"Verified U_mean={u_mean:.4f} m/s < required {req['min_mean_velocity_m_s']} m/s"
    )
    assert dead_frac <= float(req["max_dead_zone_fraction"]), (
        f"Verified dead_zone={dead_frac*100:.2f}% > limit {req['max_dead_zone_fraction']*100:.1f}%"
    )
    assert wss_p95 <= float(req["max_impeller_wss_p95_pa"]), (
        f"Verified impeller WSS p95={wss_p95:.2f} Pa > cell-safe limit {req['max_impeller_wss_p95_pa']} Pa"
    )
    assert tau_k_max <= float(req["max_tau_kolmogorov_pa"]), (
        f"Verified bulk tau_K max={tau_k_max:.2f} Pa > cell-safe limit {req['max_tau_kolmogorov_pa']} Pa"
    )
    assert pv <= float(req["max_power_per_volume_w_m3"]), (
        f"Verified P/V={pv:.2f} W/m^3 > limit {req['max_power_per_volume_w_m3']} W/m^3"
    )

    _VERIFIED_METRICS["cfd_verified"] = True
