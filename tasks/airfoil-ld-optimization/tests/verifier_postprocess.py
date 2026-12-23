#!/usr/bin/env python3
"""
Unified standard CFD verifier post-processing script.

Reads OpenFOAM cases natively via PyVista's VTK POpenFOAMReader (zero hand-rolled
polyMesh/VTK topology parsing), samples 2D fields directly onto a regular probe
grid with exact fluid-domain masking (vtkValidPointMask), and renders standardized:
  1. <case_name>_flow_field.png   (velocity magnitude + streamlines + wall outlines)
  2. <case_name>_convergence.png  (force/moment history + 1st-pass initial residuals)
  3. postprocess_summary.json     (field ranges, tail drift, 1st-pass residuals)

Usage:
  # Inside Harbor verifier (default):
  /opt/venv/bin/python /tests/verifier_postprocess.py \
      --output-dir /app/output \
      --out-dir /logs/verifier/plots \
      --summary /logs/verifier/postprocess_summary.json

  # Offline on a single OpenFOAM case:
  python scripts/verifier_postprocess.py --case path/to/openfoam_case --out-dir ./plots

  # Offline across all trials in a Harbor jobs directory:
  python scripts/verifier_postprocess.py --jobs-dir jobs/eval-qwen38-flash-l1-extra2
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _strip_foam_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _discover_cases(output_dir: Path) -> list[Path]:
    """Find all valid OpenFOAM case directories under output_dir/final (or output_dir)."""
    search_roots = [output_dir / "final", output_dir]
    seen: set[Path] = set()
    cases: list[Path] = []
    for root in search_roots:
        if not root.is_dir():
            continue
        for cd in sorted(root.rglob("controlDict")):
            if cd.parent.name != "system":
                continue
            case_dir = cd.parent.parent.resolve()
            if case_dir in seen:
                continue
            if (case_dir / "constant" / "polyMesh" / "boundary").is_file():
                seen.add(case_dir)
                cases.append(case_dir)
        if cases:
            break
    return cases


def _parse_wall_patch_names(case_dir: Path) -> list[str]:
    """Return all patch names with `type wall;` from constant/polyMesh/boundary."""
    bnd_path = case_dir / "constant" / "polyMesh" / "boundary"
    if not bnd_path.is_file():
        return []
    clean = _strip_foam_comments(bnd_path.read_text(errors="ignore"))
    walls: list[str] = []
    for m in re.finditer(r"(\w+)\s*\{([^{}]*)\}", clean):
        name, body = m.group(1), m.group(2)
        if re.search(r"\btype\s+wall\s*;", body):
            walls.append(name)
    return walls


def _parse_force_coeffs(case_dir: Path) -> dict[str, Any] | None:
    """Parse forceCoeffs coefficient.dat (airfoil tasks) dynamically from header."""
    pp = case_dir / "postProcessing"
    if not pp.is_dir():
        return None
    candidates = sorted(pp.glob("*forceCoeffs*/*/coefficient.dat"))
    if not candidates:
        candidates = sorted(pp.rglob("coefficient.dat"))
    if not candidates:
        return None

    # Prefer the file with the most data rows (skip tiny verifier-injected 10-step runs if present)
    best_path = None
    best_rows: list[list[float]] = []
    best_cols: dict[str, int] = {}

    for cand in candidates:
        cols: dict[str, int] = {}
        rows: list[list[float]] = []
        with cand.open(errors="ignore") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                if s.startswith("#"):
                    if "Time" in s and ("Cd" in s or "Cl" in s):
                        hdr = s.lstrip("#").split()
                        cols = {name: idx for idx, name in enumerate(hdr)}
                    continue
                parts = s.split()
                try:
                    rows.append([float(x) for x in parts])
                except ValueError:
                    continue
        if len(rows) > len(best_rows):
            best_rows = rows
            best_cols = cols
            best_path = cand

    if not best_rows or best_path is None:
        return None

    arr = np.asarray(best_rows, dtype=float)
    t_idx = best_cols.get("Time", 0)
    cd_idx = best_cols.get("Cd", 1)
    cl_idx = best_cols.get("Cl", 4 if arr.shape[1] > 4 else 1)

    t = arr[:, t_idx]
    cd = arr[:, cd_idx]
    cl = arr[:, cl_idx]

    # Tail window: last 500 iterations (or last 25% of span if shorter)
    span = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    win = min(500.0, max(0.25 * span, 1.0))
    tail_mask = t >= (t[-1] - win)
    cl_tail = cl[tail_mask]
    cd_tail = cd[tail_mask]

    cl_delta = float(cl_tail.max() - cl_tail.min())
    cd_delta = float(cd_tail.max() - cd_tail.min())
    cl_rel = cl_delta / max(abs(float(cl[-1])), 1e-12)
    cd_rel = cd_delta / max(abs(float(cd[-1])), 1e-12)

    return {
        "kind": "forceCoeffs",
        "source": str(best_path.relative_to(case_dir)),
        "time": t,
        "cl": cl,
        "cd": cd,
        "tail_window_iters": win,
        "cl_final": float(cl[-1]),
        "cd_final": float(cd[-1]),
        "ld_final": float(cl[-1] / cd[-1]) if abs(cd[-1]) > 1e-12 else float("nan"),
        "cl_tail_delta": cl_delta,
        "cl_tail_rel": cl_rel,
        "cd_tail_delta": cd_delta,
        "cd_tail_rel": cd_rel,
    }


def _parse_moment_history(case_dir: Path) -> dict[str, Any] | None:
    """Fallback for bioreactor/rotating machinery tasks: parse forces/moment.dat Mz."""
    pp = case_dir / "postProcessing"
    if not pp.is_dir():
        return None
    candidates = sorted(pp.rglob("moment*.dat"))
    if not candidates:
        return None

    best_path = None
    best_t: list[float] = []
    best_mz: list[float] = []
    for cand in candidates:
        ts: list[float] = []
        mzs: list[float] = []
        with cand.open(errors="ignore") as fh:
            for line in fh:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                nums = [float(x) for x in re.findall(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", s)]
                if len(nums) >= 4:
                    ts.append(nums[0])
                    # total_z is index 3 in OpenFOAM v2412 moment.dat (Time total_x total_y total_z ...)
                    mzs.append(nums[3])
        if len(ts) > len(best_t):
            best_t, best_mz, best_path = ts, mzs, cand

    if not best_t or best_path is None:
        return None

    t = np.asarray(best_t, dtype=float)
    mz = np.asarray(best_mz, dtype=float)
    span = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    win = min(500.0, max(0.25 * span, 1.0))
    tail = mz[t >= (t[-1] - win)]
    delta = float(tail.max() - tail.min())
    rel = delta / max(abs(float(mz[-1])), 1e-12)
    return {
        "kind": "moment",
        "source": str(best_path.relative_to(case_dir)),
        "time": t,
        "mz": mz,
        "tail_window_iters": win,
        "mz_final": float(mz[-1]),
        "mz_tail_delta": delta,
        "mz_tail_rel": rel,
    }


def _parse_solver_residuals(case_dir: Path) -> dict[str, Any] | None:
    """
    Parse simpleFoam (or other solver) log for per-timestep FIRST-PASS initial residuals.

    Capturing the first `Solving for <field>, Initial residual = ...` per timestep
    prevents multi-pass non-orthogonal correctors from masking a stalled pressure
    residual plateau with the final corrector pass value.
    """
    log_candidates = [
        case_dir / "simpleFoam.log",
        case_dir / "log.simpleFoam",
        *sorted(case_dir.glob("*.log")),
    ]
    seen: set[Path] = set()
    log_path: Path | None = None
    for cand in log_candidates:
        if cand in seen or not cand.is_file():
            continue
        seen.add(cand)
        head = cand.read_text(errors="ignore")[:4000]
        if "Solving for " in head or "Time = " in head:
            log_path = cand
            break
    if log_path is None:
        return None

    times: list[float] = []
    first_pass: dict[str, list[float]] = {}
    last_pass_final: dict[str, float] = {}

    cur_time: float | None = None
    cur_first: dict[str, float] = {}
    cur_last: dict[str, float] = {}

    time_re = re.compile(r"^Time = ([0-9.eE+-]+)")
    solve_re = re.compile(r"Solving for (\w+), Initial residual = ([0-9.eE+-]+)")

    def _flush() -> None:
        if cur_time is None or not cur_first:
            return
        idx = len(times)
        times.append(cur_time)
        for field in set(first_pass) | set(cur_first):
            if field not in first_pass:
                first_pass[field] = [math.nan] * idx
            first_pass[field].append(cur_first.get(field, math.nan))
        last_pass_final.clear()
        last_pass_final.update(cur_last)

    with log_path.open(errors="ignore") as fh:
        for line in fh:
            tm = time_re.match(line)
            if tm:
                _flush()
                try:
                    cur_time = float(tm.group(1))
                except ValueError:
                    cur_time = None
                cur_first = {}
                cur_last = {}
                continue
            sm = solve_re.search(line)
            if sm and cur_time is not None:
                field = sm.group(1)
                val = float(sm.group(2))
                if field not in cur_first:
                    cur_first[field] = val
                cur_last[field] = val
    _flush()

    if not times:
        return None

    t_arr = np.asarray(times, dtype=float)
    final_first = {k: float(v[-1]) for k, v in first_pass.items() if not math.isnan(v[-1])}
    return {
        "source": str(log_path.relative_to(case_dir)),
        "time": t_arr,
        "first_pass": {k: np.asarray(v, dtype=float) for k, v in first_pass.items()},
        "final_first_pass": final_first,
        "final_last_pass": {k: float(v) for k, v in last_pass_final.items()},
    }


def _load_case_with_pyvista(case_dir: Path) -> dict[str, Any]:
    """Load latest OpenFOAM time step cleanly using VTK's C++ POpenFOAMReader."""
    import pyvista as pv

    marker = case_dir / ".verifier_postprocess.foam"
    created_marker = not marker.exists()
    if created_marker:
        marker.touch()
    try:
        reader = pv.POpenFOAMReader(str(marker))
        time_values = list(reader.time_values)
        if not time_values:
            raise RuntimeError(f"No time directories found by POpenFOAMReader in {case_dir}")
        latest_time = max(time_values)
        reader.set_active_time_value(latest_time)
        reader.enable_all_patch_arrays()
        reader.cell_to_point_creation = True
        mb = reader.read()
    finally:
        if created_marker and marker.exists():
            marker.unlink()

    internal = mb["internalMesh"]
    if internal is None or internal.n_cells == 0:
        raise RuntimeError(f"Empty internalMesh in {case_dir}")

    if "U" not in internal.cell_data and "U" not in internal.point_data:
        raise RuntimeError(f"Velocity field 'U' missing at time {latest_time} in {case_dir}")

    # Extract wall patch meshes from boundary multiblock for geometry outlines & framing
    wall_names = _parse_wall_patch_names(case_dir)
    boundary_mb = mb["boundary"] if "boundary" in mb.keys() else None
    wall_meshes: dict[str, Any] = {}
    if boundary_mb is not None:
        avail = set(boundary_mb.keys())
        for wn in wall_names:
            if wn in avail and boundary_mb[wn] is not None and boundary_mb[wn].n_points > 0:
                wall_meshes[wn] = boundary_mb[wn]

    return {
        "latest_time": float(latest_time),
        "internal": internal,
        "wall_meshes": wall_meshes,
    }


def _compute_view_window(internal: Any, wall_meshes: dict[str, Any]) -> tuple[float, float, float, float, bool]:
    """Return (vx0, vx1, vy0, vy1, is_external_flow) based on domain vs wall bounds."""
    xmin, xmax, ymin, ymax, _, _ = internal.bounds
    dom_span = max(xmax - xmin, ymax - ymin, 1e-6)

    if wall_meshes:
        wxs = [m.bounds[0] for m in wall_meshes.values()] + [m.bounds[1] for m in wall_meshes.values()]
        wys = [m.bounds[2] for m in wall_meshes.values()] + [m.bounds[3] for m in wall_meshes.values()]
        wxmin, wxmax = min(wxs), max(wxs)
        wymin, wymax = min(wys), max(wys)
        wall_span = max(wxmax - wxmin, wymax - wymin, 1e-6)

        # External flow around immersed body/bodies (airfoil, wing+flap)
        if wall_span < 0.5 * dom_span:
            L = max(wxmax - wxmin, 1e-6)
            vx0 = max(xmin, wxmin - 0.6 * L)
            vx1 = min(xmax, wxmax + 2.0 * L)
            vy_mid = 0.5 * (wymin + wymax)
            vy_half = max(0.85 * L, 0.85 * (wymax - wymin))
            vy0 = max(ymin, vy_mid - vy_half)
            vy1 = min(ymax, vy_mid + vy_half)
            return vx0, vx1, vy0, vy1, True

    # Internal / enclosed flow (e.g., bioreactor vessel)
    dx = xmax - xmin
    dy = ymax - ymin
    pad_x = 0.04 * dx
    pad_y = 0.04 * dy
    return xmin - pad_x, xmax + pad_x, ymin - pad_y, ymax + pad_y, False


def _extract_wall_segments_2d(wall_mesh: Any, z_mid: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Slice a 3D extruded wall surface at z_mid to get clean 2D wall contour line segments."""
    try:
        sliced = wall_mesh.slice(normal="z", origin=(0.0, 0.0, z_mid))
    except Exception:
        return []
    if sliced is None or sliced.n_cells == 0:
        return []

    pts = np.asarray(sliced.points)
    segs: list[tuple[np.ndarray, np.ndarray]] = []
    # Extract line cells (each line in pyvista lines array is [n_pts, i0, i1, ...])
    lines = sliced.lines
    idx = 0
    while idx < len(lines):
        n = int(lines[idx])
        conn = lines[idx + 1 : idx + 1 + n]
        idx += 1 + n
        if len(conn) >= 2:
            p = pts[conn]
            segs.append((p[:, 0], p[:, 1]))
    return segs


def _render_flow_field(
    case_dir: Path,
    case_label: str,
    data: dict[str, Any],
    out_png: Path,
    force_info: dict[str, Any] | None,
) -> dict[str, Any]:
    """Sample velocity field onto a regular 2D probe grid via VTK and render standardized PNG."""
    import pyvista as pv

    internal = data["internal"]
    wall_meshes = data["wall_meshes"]
    latest_time = data["latest_time"]

    # Ensure point_data['U'] exists for VTK probe interpolation
    if "U" not in internal.point_data:
        internal = internal.cell_data_to_point_data()

    u_cell = np.asarray(internal.cell_data["U"]) if "U" in internal.cell_data else np.asarray(internal.point_data["U"])
    umag_cell = np.linalg.norm(u_cell, axis=1)

    _, _, _, _, zmin, zmax = internal.bounds
    z_mid = 0.5 * (zmin + zmax)
    vx0, vx1, vy0, vy1, is_external = _compute_view_window(internal, wall_meshes)

    aspect = (vx1 - vx0) / max(vy1 - vy0, 1e-9)
    nx = 520
    ny = max(200, min(520, int(round(nx / max(aspect, 0.4)))))
    gx = np.linspace(vx0, vx1, nx)
    gy = np.linspace(vy0, vy1, ny)

    grid = pv.RectilinearGrid(gx, gy, np.array([z_mid], dtype=float))
    sampled = grid.sample(internal)

    valid = np.asarray(sampled["vtkValidPointMask"]).reshape((ny, nx)) > 0
    u_samp = np.asarray(sampled["U"]).reshape((ny, nx, 3))
    ux = np.where(valid, u_samp[:, :, 0], np.nan)
    uy = np.where(valid, u_samp[:, :, 1], np.nan)
    umag = np.where(valid, np.linalg.norm(u_samp, axis=2), np.nan)

    vmax = float(np.nanpercentile(umag, 99.8)) if np.any(valid) else float(umag_cell.max())
    vmax = max(vmax, 1e-6)

    fig_w = 11.5
    fig_h = max(4.2, min(8.5, fig_w / max(aspect, 0.7) + 0.8))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_facecolor("#222222")

    mesh_img = ax.pcolormesh(
        gx,
        gy,
        umag,
        shading="gouraud",
        cmap="turbo",
        vmin=0.0,
        vmax=vmax,
        rasterized=True,
    )
    cbar = fig.colorbar(mesh_img, ax=ax, pad=0.02)
    cbar.set_label("|U| (m/s)")

    # Overlay clean streamlines (broken_streamlines=True avoids artificial arrow columns)
    if np.any(valid):
        try:
            ax.streamplot(
                gx,
                gy,
                ux,
                uy,
                color=(0.0, 0.0, 0.0, 0.35),
                density=1.1,
                linewidth=0.65,
                arrowsize=0.7,
                broken_streamlines=True,
            )
        except Exception:
            pass

    # Draw exact wall outlines from OpenFOAM boundary patches
    for wm in wall_meshes.values():
        for sx, sy in _extract_wall_segments_2d(wm, z_mid):
            ax.plot(sx, sy, color="white", lw=1.2, zorder=6)

    title_parts = [f"Verifier Standard Flow Field: {case_label} (t={latest_time:g}, {internal.n_cells:,} cells)"]
    if force_info and force_info["kind"] == "forceCoeffs":
        title_parts.append(
            f"Cl={force_info['cl_final']:.4f}, Cd={force_info['cd_final']:.5f}, L/D={force_info['ld_final']:.2f}"
        )
    elif force_info and force_info["kind"] == "moment":
        title_parts.append(f"Mz={force_info['mz_final']:.5e} N*m")
    ax.set_title(" | ".join(title_parts), fontsize=10.5)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_xlim(vx0, vx1)
    ax.set_ylim(vy0, vy1)
    ax.set_aspect("equal")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    return {
        "n_cells": int(internal.n_cells),
        "latest_time": float(latest_time),
        "is_external_flow": is_external,
        "u_mag_min": float(umag_cell.min()),
        "u_mag_median": float(np.median(umag_cell)),
        "u_mag_p99": float(np.percentile(umag_cell, 99.0)),
        "u_mag_max": float(umag_cell.max()),
        "valid_grid_fraction": float(valid.mean()),
        "wall_patches": sorted(wall_meshes.keys()),
        "plot_path": str(out_png),
    }


def _render_convergence(
    case_label: str,
    force_info: dict[str, Any] | None,
    res_info: dict[str, Any] | None,
    out_png: Path,
) -> str | None:
    """Render standardized 2-panel convergence diagnostic (forces/moments + 1st-pass residuals)."""
    if force_info is None and res_info is None:
        return None

    fig, (ax_f, ax_r) = plt.subplots(1, 2, figsize=(12.5, 4.6))

    # Panel 1: Integrated forces / moments
    if force_info is not None and force_info["kind"] == "forceCoeffs":
        t = force_info["time"]
        cl = force_info["cl"]
        cd = force_info["cd"]
        ln1 = ax_f.plot(t, cl, color="tab:blue", lw=1.4, label=f"Cl (final={force_info['cl_final']:.5f})")
        ax_f.set_xlabel("Iteration")
        ax_f.set_ylabel("Cl", color="tab:blue")
        ax_f.tick_params(axis="y", labelcolor="tab:blue")
        ax_f.grid(alpha=0.3)

        ax_cd = ax_f.twinx()
        ln2 = ax_cd.plot(t, cd, color="tab:orange", lw=1.4, label=f"Cd (final={force_info['cd_final']:.5f})")
        ax_cd.set_ylabel("Cd", color="tab:orange")
        ax_cd.tick_params(axis="y", labelcolor="tab:orange")

        # Clip extreme initial transient spikes for readability
        if len(cl) > 20:
            cl_mid = np.median(cl[len(cl) // 2 :])
            cl_span = max(abs(cl_mid) * 0.35, float(np.percentile(np.abs(cl - cl_mid), 90)) * 1.5, 0.05)
            ax_f.set_ylim(cl_mid - cl_span, cl_mid + cl_span)
            cd_mid = np.median(cd[len(cd) // 2 :])
            cd_span = max(abs(cd_mid) * 0.5, float(np.percentile(np.abs(cd - cd_mid), 90)) * 1.5, 0.005)
            ax_cd.set_ylim(max(0.0, cd_mid - cd_span), cd_mid + cd_span)

        lns = ln1 + ln2
        ax_f.legend(lns, [l.get_label() for l in lns], loc="upper right", fontsize=8.5)
        ax_f.set_title(
            f"Force History (last {force_info['tail_window_iters']:.0f} iters: "
            f"dCl={force_info['cl_tail_delta']:.2e}, dCd={force_info['cd_tail_delta']:.2e})",
            fontsize=9.5,
        )
    elif force_info is not None and force_info["kind"] == "moment":
        t = force_info["time"]
        mz = force_info["mz"]
        ax_f.plot(t, mz, color="tab:blue", lw=1.4, label=f"Mz (final={force_info['mz_final']:.4e})")
        if len(mz) > 20:
            mz_mid = float(np.median(mz[len(mz) // 2 :]))
            mz_span = max(abs(mz_mid) * 1.5, float(np.percentile(np.abs(mz - mz_mid), 90)) * 2.0, 1e-6)
            ax_f.set_ylim(mz_mid - mz_span, mz_mid + mz_span)
        ax_f.set_xlabel("Iteration")
        ax_f.set_ylabel("Moment Mz (N*m)")
        ax_f.grid(alpha=0.3)
        ax_f.legend(fontsize=8.5)
        ax_f.set_title(
            f"Torque History (last {force_info['tail_window_iters']:.0f} iters: "
            f"dMz={force_info['mz_tail_delta']:.2e}, rel={force_info['mz_tail_rel']:.2e})",
            fontsize=9.5,
        )
    else:
        ax_f.text(0.5, 0.5, "No forceCoeffs / moment.dat found", ha="center", va="center", transform=ax_f.transAxes)
        ax_f.set_title("Force / Moment History", fontsize=9.5)

    # Panel 2: First-pass initial residuals
    if res_info is not None:
        t = res_info["time"]
        for field in ("p", "Ux", "Uy", "Uz", "k", "omega", "epsilon"):
            if field in res_info["first_pass"]:
                vals = res_info["first_pass"][field]
                valid = np.isfinite(vals) & (vals > 0)
                if np.any(valid):
                    ax_r.semilogy(
                        t[valid],
                        vals[valid],
                        lw=1.2,
                        label=f"{field} ({vals[valid][-1]:.2e})",
                    )
        ax_r.axhline(1e-4, color="crimson", ls="--", lw=1.0, label="1e-4 ref")
        ax_r.set_xlabel("Iteration")
        ax_r.set_ylabel("1st-pass Initial Residual")
        ax_r.grid(True, which="both", alpha=0.25)
        ax_r.legend(loc="upper right", fontsize=8.0, ncol=2)
        ax_r.set_title(f"1st-Pass Initial Residuals ({res_info['source']})", fontsize=9.5)
    else:
        ax_r.text(
            0.5,
            0.5,
            "No solver log archived in openfoam_case\n(archive simpleFoam.log to plot residuals)",
            ha="center",
            va="center",
            transform=ax_r.transAxes,
            fontsize=9.5,
            color="0.35",
        )
        ax_r.set_title("1st-Pass Initial Residuals", fontsize=9.5)

    fig.suptitle(f"Verifier Convergence Audit: {case_label}", fontsize=11)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return str(out_png)


def process_case(case_dir: Path, out_dir: Path, prefix: str | None = None) -> dict[str, Any]:
    """Run standardized PyVista + convergence post-processing on one OpenFOAM case."""
    case_dir = case_dir.resolve()
    case_label = prefix or case_dir.name
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", case_label)

    record: dict[str, Any] = {
        "case_dir": str(case_dir),
        "case_name": case_label,
        "status": "ok",
        "errors": [],
    }

    force_info = _parse_force_coeffs(case_dir) or _parse_moment_history(case_dir)
    res_info = _parse_solver_residuals(case_dir)

    if force_info is not None:
        record["forces"] = {k: v for k, v in force_info.items() if not isinstance(v, np.ndarray)}
    if res_info is not None:
        record["residuals"] = {
            "source": res_info["source"],
            "n_steps": int(len(res_info["time"])),
            "final_first_pass": res_info["final_first_pass"],
            "final_last_pass": res_info["final_last_pass"],
        }

    # 1. Convergence plot (does not depend on PyVista)
    try:
        conv_png = out_dir / f"{safe_name}_convergence.png"
        conv_path = _render_convergence(case_label, force_info, res_info, conv_png)
        if conv_path:
            record["convergence_plot"] = conv_path
    except Exception as exc:
        record["errors"].append(f"convergence_plot: {exc}")

    # 2. Flow-field plot via PyVista POpenFOAMReader
    try:
        pv_data = _load_case_with_pyvista(case_dir)
        ff_png = out_dir / f"{safe_name}_flow_field.png"
        record["flow_field"] = _render_flow_field(case_dir, case_label, pv_data, ff_png, force_info)
    except Exception as exc:
        record["status"] = "partial"
        record["errors"].append(f"flow_field_plot: {exc}")

    return record


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified standard OpenFOAM verifier post-processor (PyVista).")
    parser.add_argument("--output-dir", type=Path, default=Path("/app/output"), help="Task output root directory.")
    parser.add_argument("--case", type=Path, default=None, help="Process a single OpenFOAM case directory.")
    parser.add_argument("--jobs-dir", type=Path, default=None, help="Batch-process all trials under a jobs directory.")
    parser.add_argument("--out-dir", type=Path, default=Path("/logs/verifier/plots"), help="Directory for rendered PNGs.")
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("/logs/verifier/postprocess_summary.json"),
        help="Path to write JSON summary.",
    )
    args = parser.parse_args()

    if args.jobs_dir is not None:
        jobs_root = args.jobs_dir.resolve()
        demo_dirs = sorted(jobs_root.rglob("demo_artifacts"))
        all_results: list[dict[str, Any]] = []
        for demo in demo_dirs:
            trial_dir = demo.parent.parent
            ver_plots = trial_dir / "verifier" / "plots"
            ver_summary = trial_dir / "verifier" / "postprocess_summary.json"
            cases = _discover_cases(demo)
            if not cases:
                continue
            trial_res = [process_case(c, ver_plots) for c in cases]
            ver_summary.parent.mkdir(parents=True, exist_ok=True)
            ver_summary.write_text(json.dumps({"cases": trial_res}, indent=2))
            all_results.extend(trial_res)
            print(f"[verifier_postprocess] {trial_dir.name}: rendered {len(trial_res)} case(s) -> {ver_plots}")
        return 0

    cases = [args.case.resolve()] if args.case is not None else _discover_cases(args.output_dir)
    if not cases:
        print(f"[verifier_postprocess] No OpenFOAM cases found under {args.output_dir}", file=sys.stderr)
        return 0

    results = [process_case(c, args.out_dir) for c in cases]
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps({"cases": results}, indent=2))

    for rec in results:
        errs = f" (errors: {rec['errors']})" if rec["errors"] else ""
        print(f"[verifier_postprocess] {rec['case_name']}: status={rec['status']}{errs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
