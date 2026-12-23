#!/usr/bin/env python3
"""
CFD Agent Bench (L1-L4) 3-Layer Benchmark Scorer & Leaderboard Generator.

Layers:
  1. Hard Binary Pass (0/1) -> pass_rate, unbiased pass@k, production pass^k
  2. Gated Continuous Score (0~100) -> multiplicative integrity gate + stage breakdown
  3. Efficiency & Failure Taxonomy -> wall-time, tokens, iterations, root-cause bucket

Usage:
  python3 scripts/score_benchmark.py jobs/qwen38-flash-suite-k3 -k 3
  python3 scripts/score_benchmark.py jobs/l1-oracle jobs/l2-oracle jobs/l3-planb-oracle jobs/l4-planb-oracle --group oracle -k 1
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

SUITE_CONFIGS: dict[str, dict[str, Any]] = {
    "airfoil": {
        "title": "CFD Agent Bench (L1-L4 Airfoil)",
        "perf_col": "Aero/40",
        "tier_order": ("L1", "L2", "L3", "L4"),
        "tier_weights": {"L1": 0.10, "L2": 0.20, "L3": 0.30, "L4": 0.40},
    },
    "bioreactor": {
        "title": "BioCFD Agent Bench (Bioreactor MRF)",
        "perf_col": "BioCFD/40",
        "tier_order": ("B1",),
        "tier_weights": {"B1": 1.00},
    },
}

TIER_WEIGHTS: dict[str, float] = SUITE_CONFIGS["airfoil"]["tier_weights"]
TIER_ORDER: tuple[str, ...] = SUITE_CONFIGS["airfoil"]["tier_order"]

TASK_TO_TIER: dict[str, str] = {
    "airfoil-ld-optimization": "L1",
    "cfd-agent-bench/airfoil-ld-optimization": "L1",
    "airfoil-l2-cst-multipoint": "L2",
    "cfd-agent-bench/airfoil-l2-cst-multipoint": "L2",
    "airfoil-l3-cst-audit-vv": "L3",
    "cfd-agent-bench/airfoil-l3-cst-audit-vv": "L3",
    "airfoil-l4-cst-flap-vv": "L4",
    "cfd-agent-bench/airfoil-l4-cst-flap-vv": "L4",
    "bioreactor-b1-mrf-hydrodynamics": "B1",
    "cfd-agent-bench/bioreactor-b1-mrf-hydrodynamics": "B1",
}


def clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def ramp(val: float, low: float, target: float) -> float:
    if target <= low:
        return 1.0 if val >= target else 0.0
    return clip01((val - low) / (target - low))


def inv_ramp(val: float, target: float, high: float) -> float:
    if high <= target:
        return 1.0 if val <= target else 0.0
    return clip01((high - val) / (high - target))


def _as_bool(v: Any, default: bool = False) -> bool:
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v) > 0.5
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes")
    return default


def _as_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _parse_iso_duration_sec(start_s: str | None, end_s: str | None) -> float:
    if not start_s or not end_s:
        return 0.0
    try:
        t0 = datetime.fromisoformat(start_s.replace("Z", "+00:00"))
        t1 = datetime.fromisoformat(end_s.replace("Z", "+00:00"))
        return max(0.0, (t1 - t0).total_seconds())
    except ValueError:
        return 0.0


def _detect_tier(task_name: str | None, trial_dir_name: str) -> str | None:
    if task_name and task_name in TASK_TO_TIER:
        return TASK_TO_TIER[task_name]
    prefix = trial_dir_name.split("__")[0]
    return TASK_TO_TIER.get(prefix)


def classify_failure(tier: str, m: dict[str, Any], exc_type: str | None, binary_pass: int) -> str:
    if binary_pass == 1:
        return "PASS"
    if exc_type:
        if "Timeout" in exc_type:
            return "TIMEOUT"
        return f"AGENT_ERR:{exc_type}"
    if not m:
        return "NO_VERIFIER_OUTPUT"
    if not _as_bool(m.get("plots_valid")):
        return "MISSING_ARTIFACTS"
    if tier == "L3" and not _as_bool(m.get("audit_valid")):
        return "AUDIT_FAIL"
    geom_ok = (
        _as_bool(m.get("topology_valid")) and _as_bool(m.get("main_spar_box_valid"))
        if tier == "L4"
        else _as_bool(m.get("geometry_valid")) and (tier in ("L1", "B1") or _as_bool(m.get("spar_box_valid")))
    )
    if not geom_ok:
        return "GEOMETRY_FAIL"
    if not _as_bool(m.get("history_valid")):
        return "HISTORY_FAIL"
    if not _as_bool(m.get("physics_integrity"), default=True):
        return "PHYSICS_INTEGRITY_FAIL"
    if not _as_bool(m.get("mesh_matches_step"), default=True):
        return "MESH_STEP_MISMATCH"
    if tier in ("L3", "L4") and not _as_bool(m.get("vv_grid_independent")):
        return "VV_FAIL"
    if tier == "B1" and not _as_bool(m.get("cfd_verified")):
        return "BIO_CFD_OR_SHEAR_FAIL"
    if tier == "L1" and not _as_bool(m.get("cfd_verified")):
        return "CFD_OR_AERO_FAIL"
    if tier in ("L2", "L3") and (not _as_bool(m.get("cruise_verified")) or not _as_bool(m.get("climb_verified"))):
        return "CFD_OR_AERO_FAIL"
    if tier == "L4" and not _as_bool(m.get("design_verified")):
        return "CFD_OR_AERO_FAIL"
    if tier in ("L3", "L4") and not _as_bool(m.get("heldout_verified")):
        return "HELDOUT_FAIL"
    return "OTHER_FAIL"


@dataclass
class TrialScore:
    tier: str
    trial_name: str
    model_name: str
    binary_pass: int
    continuous_score: float
    stage_geom: float
    stage_aero: float
    stage_rigor: float
    stage_proc: float
    integrity_gate: float
    failure_category: str
    wall_time_sec: float
    agent_time_sec: float
    input_tokens: int
    cache_tokens: int
    output_tokens: int
    cost_usd: float | None
    iterations: int


def score_trial_metrics(
    tier: str,
    m: dict[str, Any],
    trial_name: str,
    model_name: str,
    exc_type: str | None = None,
    wall_time_sec: float = 0.0,
    agent_time_sec: float = 0.0,
    input_tokens: int = 0,
    cache_tokens: int = 0,
    output_tokens: int = 0,
    cost_usd: float | None = None,
) -> TrialScore:
    # Gate 0: Hard integrity gate (defaults True for legacy pre-fix reward.json lacking explicit keys,
    # while requiring at least one verified CFD metric > 0 before awarding aero points).
    has_explicit_integrity = ("physics_integrity" in m) or ("mesh_matches_step" in m)
    if has_explicit_integrity:
        integrity_ok = _as_bool(m.get("physics_integrity"), True) and _as_bool(m.get("mesh_matches_step"), True)
    else:
        integrity_ok = True
    g_int = 1.0 if integrity_ok else 0.0

    # Stage 1: CAD Geometry & Structural Constraints (20 pts)
    if tier in ("L1", "B1"):
        s_geom = 20.0 * float(_as_bool(m.get("geometry_valid")))
    elif tier in ("L2", "L3"):
        s_geom = 10.0 * float(_as_bool(m.get("geometry_valid"))) + 10.0 * float(_as_bool(m.get("spar_box_valid")))
    else:  # L4
        s_geom = 10.0 * float(_as_bool(m.get("topology_valid"))) + 10.0 * float(_as_bool(m.get("main_spar_box_valid")))

    # Stage 2: CFD Convergence & Aerodynamic / Bio-Hydrodynamic Performance (40 pts, gated by g_int)
    if tier == "B1":
        u_mean = _as_float(m.get("verified_u_mean_m_s"), 0.0)
        dead_z = _as_float(m.get("verified_dead_zone_fraction"), 1.0)
        wss95 = _as_float(m.get("verified_impeller_wss_p95_pa"), 999.0)
        tauk = _as_float(m.get("verified_tau_k_max_pa"), 999.0)
        pv = _as_float(m.get("verified_power_per_volume_w_m3"), 9999.0)
        if u_mean > 0.0:
            s_aero = g_int * (
                8.0 * ramp(u_mean, 0.22, 0.34)
                + 8.0 * inv_ramp(dead_z, 0.28, 0.45)
                + 10.0 * inv_ramp(wss95, 10.0, 24.0)
                + 6.0 * inv_ramp(tauk, 8.5, 16.0)
                + 8.0 * inv_ramp(pv, 95.0, 160.0)
            )
        else:
            s_aero = 0.0
    elif tier == "L1":
        cl = _as_float(m.get("verified_cl"))
        ld = _as_float(m.get("verified_ld_ratio"))
        s_aero = g_int * (15.0 * ramp(cl, 0.30, 0.70) + 25.0 * ramp(ld, 20.0, 45.0))
    elif tier in ("L2", "L3"):
        ld = _as_float(m.get("verified_cruise_ld"))
        cm_raw = m.get("verified_cruise_cm")
        cm_val = abs(_as_float(cm_raw, 1.0)) if (cm_raw is not None and ld > 0.0) else 1.0
        cm_p = 1.0 if cm_val <= 0.045 else clip01(1.0 - (cm_val - 0.045) / 0.045)
        clb_cl = _as_float(m.get("verified_climb_cl"))
        s_aero = g_int * (
            16.0 * ramp(ld, 18.0, 38.0)
            + 12.0 * cm_p
            + 12.0 * ramp(clb_cl, 0.70, 1.05)
        )
    else:  # L4
        cl = _as_float(m.get("verified_cl"))
        ld = _as_float(m.get("verified_ld_ratio"))
        s_aero = g_int * (20.0 * ramp(cl, 1.00, 1.65) + 20.0 * ramp(ld, 10.0, 24.0))

    # Stage 3: Engineering Rigor - Audit / V&V / Conservation / Held-out (30 pts, gated by g_int)
    if tier == "B1":
        if _as_bool(m.get("cfd_verified")):
            s_rigor = g_int * 30.0
        elif _as_float(m.get("verified_u_mean_m_s"), 0.0) > 0.0 and _as_float(m.get("verified_torque_imbalance_ratio"), 1.0) <= 0.10:
            s_rigor = g_int * 15.0
        else:
            s_rigor = 0.0
    elif tier == "L1":
        s_rigor = g_int * (30.0 if _as_bool(m.get("cfd_verified")) else 0.0)
    elif tier == "L2":
        both_ok = _as_bool(m.get("cruise_verified")) and _as_bool(m.get("climb_verified"))
        one_ok = _as_bool(m.get("cruise_verified")) or _as_bool(m.get("climb_verified"))
        s_rigor = g_int * (30.0 if both_ok else (15.0 if one_ok else 0.0))
    elif tier == "L3":
        s_audit = 8.0 * float(_as_bool(m.get("audit_valid")))
        s_vv = 12.0 * g_int * float(_as_bool(m.get("vv_grid_independent")))
        s_ho = 10.0 * g_int * float(_as_bool(m.get("heldout_verified")))
        s_rigor = s_audit + s_vv + s_ho
    else:  # L4
        s_vv = 15.0 * g_int * float(_as_bool(m.get("vv_grid_independent")))
        s_ho = 15.0 * g_int * float(_as_bool(m.get("heldout_verified")))
        s_rigor = s_vv + s_ho

    # Stage 4: Closed-loop Optimization & Deliverables (10 pts)
    s_proc = 6.0 * float(_as_bool(m.get("history_valid"))) + 4.0 * float(_as_bool(m.get("plots_valid")))

    binary_pass = 1 if _as_float(m.get("reward")) >= 1.0 else 0
    total = round(s_geom + s_aero + s_rigor + s_proc, 2)
    if binary_pass == 0:
        total = min(total, 85.0)

    failure_cat = classify_failure(tier, m, exc_type, binary_pass)
    return TrialScore(
        tier=tier,
        trial_name=trial_name,
        model_name=model_name,
        binary_pass=binary_pass,
        continuous_score=total,
        stage_geom=round(s_geom, 2),
        stage_aero=round(s_aero, 2),
        stage_rigor=round(s_rigor, 2),
        stage_proc=round(s_proc, 2),
        integrity_gate=g_int,
        failure_category=failure_cat,
        wall_time_sec=round(wall_time_sec, 1),
        agent_time_sec=round(agent_time_sec, 1),
        input_tokens=int(input_tokens),
        cache_tokens=int(cache_tokens),
        output_tokens=int(output_tokens),
        cost_usd=cost_usd,
        iterations=int(_as_float(m.get("iterations"), 0)),
    )


def compute_reliability(pass_results: list[int], k: int) -> dict[str, float]:
    n = len(pass_results)
    c = sum(pass_results)
    if n == 0:
        return {"n": 0, "c": 0, "pass_rate": 0.0, f"pass@{k}": 0.0, f"pass^{k}": 0.0}
    pass_rate = c / n
    if n < k:
        pass_at_k = float(c > 0)
    elif n - c < k:
        pass_at_k = 1.0
    else:
        pass_at_k = 1.0 - math.comb(n - c, k) / math.comb(n, k)
    pass_pow_k = pass_rate**k
    return {
        "n": n,
        "c": c,
        "pass_rate": round(pass_rate, 4),
        f"pass@{k}": round(pass_at_k, 4),
        f"pass^{k}": round(pass_pow_k, 4),
    }


def load_trials_from_dirs(job_dirs: list[Path], group_override: str | None = None) -> list[TrialScore]:
    trials: list[TrialScore] = []
    for jdir in job_dirs:
        if not jdir.is_dir():
            continue
        for tdir in sorted(jdir.iterdir()):
            if not tdir.is_dir():
                continue
            res_path = tdir / "result.json"
            rew_path = tdir / "verifier" / "reward.json"
            if not res_path.exists() and not rew_path.exists():
                continue

            res: dict[str, Any] = json.loads(res_path.read_text()) if res_path.exists() else {}
            tier = _detect_tier(res.get("task_name"), tdir.name)
            if tier is None:
                continue

            if rew_path.exists():
                metrics = json.loads(rew_path.read_text())
            else:
                metrics = ((res.get("verifier_result") or {}).get("rewards")) or {}

            agent_info = res.get("agent_info") or {}
            model_info = agent_info.get("model_info") or {}
            if group_override:
                model_name = group_override
            elif model_info.get("name"):
                model_name = str(model_info["name"])
            elif agent_info.get("name"):
                model_name = str(agent_info["name"])
            else:
                model_name = jdir.name

            exc_info = res.get("exception_info") or {}
            exc_type = exc_info.get("exception_type")

            wall_s = _parse_iso_duration_sec(res.get("started_at"), res.get("finished_at"))
            agent_exec = res.get("agent_execution") or {}
            agent_s = _parse_iso_duration_sec(agent_exec.get("started_at"), agent_exec.get("finished_at"))

            ar = res.get("agent_result") or {}
            trials.append(
                score_trial_metrics(
                    tier=tier,
                    m=metrics,
                    trial_name=tdir.name,
                    model_name=model_name,
                    exc_type=exc_type,
                    wall_time_sec=wall_s,
                    agent_time_sec=agent_s,
                    input_tokens=int(ar.get("n_input_tokens") or 0),
                    cache_tokens=int(ar.get("n_cache_tokens") or 0),
                    output_tokens=int(ar.get("n_output_tokens") or 0),
                    cost_usd=ar.get("cost_usd"),
                )
            )
    return trials


def _resolve_suite(trials: list[TrialScore], suite_arg: str) -> str:
    if suite_arg in SUITE_CONFIGS:
        return suite_arg
    tiers = {t.tier for t in trials}
    if tiers and all(t.startswith("B") for t in tiers):
        return "bioreactor"
    return "airfoil"


def aggregate_report(trials: list[TrialScore], k: int, suite: str = "airfoil") -> dict[str, Any]:
    cfg = SUITE_CONFIGS[suite]
    tier_order: tuple[str, ...] = cfg["tier_order"]
    tier_weights: dict[str, float] = cfg["tier_weights"]
    allowed = set(tier_order)
    trials = [t for t in trials if t.tier in allowed]

    by_model: dict[str, list[TrialScore]] = {}
    for t in trials:
        by_model.setdefault(t.model_name, []).append(t)

    leaderboard: list[dict[str, Any]] = []
    for model, m_trials in sorted(by_model.items()):
        tier_stats: dict[str, dict[str, Any]] = {}
        w_pass_rate = 0.0
        w_pass_at_k = 0.0
        w_pass_pow_k = 0.0
        w_cont_score = 0.0
        highest_tier = "None"
        taxonomy: dict[str, int] = {}

        for t in m_trials:
            taxonomy[t.failure_category] = taxonomy.get(t.failure_category, 0) + 1

        for tier in tier_order:
            tt = [t for t in m_trials if t.tier == tier]
            rel = compute_reliability([t.binary_pass for t in tt], k)
            avg_score = round(sum(t.continuous_score for t in tt) / len(tt), 2) if tt else 0.0
            avg_wall_min = round(sum(t.wall_time_sec for t in tt) / len(tt) / 60.0, 2) if tt else 0.0
            avg_out_tok = round(sum(t.output_tokens for t in tt) / len(tt), 1) if tt else 0.0
            tier_stats[tier] = {
                **rel,
                "avg_score": avg_score,
                "avg_wall_min": avg_wall_min,
                "avg_output_tokens": avg_out_tok,
                "failures": [t.failure_category for t in tt if t.binary_pass == 0],
            }
            w = tier_weights[tier]
            w_pass_rate += w * rel["pass_rate"]
            w_pass_at_k += w * rel[f"pass@{k}"]
            w_pass_pow_k += w * rel[f"pass^{k}"]
            w_cont_score += w * avg_score
            if rel["n"] > 0 and rel[f"pass^{k}"] >= 0.5:
                highest_tier = tier

        total_in = sum(t.input_tokens for t in m_trials)
        total_cache = sum(t.cache_tokens for t in m_trials)
        total_out = sum(t.output_tokens for t in m_trials)
        avg_wall_all = round(sum(t.wall_time_sec for t in m_trials) / max(1, len(m_trials)) / 60.0, 2)

        leaderboard.append(
            {
                "model": model,
                "k": k,
                "total_trials": len(m_trials),
                "suite_weighted_pass_rate": round(w_pass_rate, 4),
                f"suite_weighted_pass@{k}": round(w_pass_at_k, 4),
                f"suite_weighted_pass^{k}": round(w_pass_pow_k, 4),
                "suite_weighted_score": round(w_cont_score, 2),
                "highest_solved_tier": highest_tier,
                "avg_wall_min": avg_wall_all,
                "total_input_tokens": total_in,
                "total_cache_tokens": total_cache,
                "total_output_tokens": total_out,
                "failure_taxonomy": taxonomy,
                "tiers": tier_stats,
            }
        )

    leaderboard.sort(
        key=lambda r: (r[f"suite_weighted_pass^{k}"], r["suite_weighted_pass_rate"], r["suite_weighted_score"]),
        reverse=True,
    )
    return {
        "suite": suite,
        "k": k,
        "tier_order": list(tier_order),
        "tier_weights": tier_weights,
        "leaderboard": leaderboard,
        "trials": [asdict(t) for t in trials],
    }


def render_markdown(report: dict[str, Any]) -> str:
    k = report["k"]
    suite = report.get("suite", "airfoil")
    cfg = SUITE_CONFIGS.get(suite, SUITE_CONFIGS["airfoil"])
    tier_order = report.get("tier_order", list(cfg["tier_order"]))
    lines: list[str] = []
    lines.append(f"# {cfg['title']} Evaluation Report (k={k})")
    lines.append("")
    lines.append("## Suite Leaderboard")
    lines.append("")
    lines.append(
        f"| Model | Trials | Weighted Pass | Weighted pass@{k} | Weighted pass^{k} | Gated Score (0-100) | Highest Tier | Avg Time (min) | Out Tokens |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for row in report["leaderboard"]:
        lines.append(
            f"| {row['model']} | {row['total_trials']} | {row['suite_weighted_pass_rate']*100:.1f}% "
            f"| {row[f'suite_weighted_pass@{k}']*100:.1f}% | {row[f'suite_weighted_pass^{k}']*100:.1f}% "
            f"| {row['suite_weighted_score']:.2f} | {row['highest_solved_tier']} "
            f"| {row['avg_wall_min']:.2f} | {row['total_output_tokens']:,} |"
        )
    lines.append("")
    lines.append("## Per-Tier Breakdown")
    lines.append("")
    lines.append(
        f"| Model | Tier | Pass (c/n) | pass@{k} | pass^{k} | Gated Score | Avg Time (min) | Failure Reasons |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    for row in report["leaderboard"]:
        for tier in tier_order:
            ts = row["tiers"][tier]
            fails = ", ".join(ts["failures"]) if ts["failures"] else "-"
            lines.append(
                f"| {row['model']} | {tier} | {ts['c']}/{ts['n']} | {ts[f'pass@{k}']*100:.1f}% "
                f"| {ts[f'pass^{k}']*100:.1f}% | {ts['avg_score']:.2f} | {ts['avg_wall_min']:.2f} | {fails} |"
            )
    lines.append("")
    lines.append("## Per-Trial Details")
    lines.append("")
    lines.append(
        f"| Model | Tier | Trial | Pass | Score | Geom/20 | {cfg['perf_col']} | Rigor/30 | Proc/10 | Time (min) | Status |"
    )
    lines.append("| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    for t in report["trials"]:
        lines.append(
            f"| {t['model_name']} | {t['tier']} | {t['trial_name']} | {t['binary_pass']} | {t['continuous_score']:.2f} "
            f"| {t['stage_geom']:.1f} | {t['stage_aero']:.1f} | {t['stage_rigor']:.1f} | {t['stage_proc']:.1f} "
            f"| {t['wall_time_sec']/60.0:.2f} | {t['failure_category']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Score CFD Agent Bench (Airfoil L1-L4 / Bioreactor B1) Harbor jobs.")
    parser.add_argument("job_dirs", nargs="+", type=Path, help="One or more Harbor job directories (e.g. jobs/my-eval)")
    parser.add_argument("-k", type=int, default=3, help="Reliability horizon k for pass@k and pass^k (default: 3)")
    parser.add_argument("--suite", choices=["auto", "airfoil", "bioreactor"], default="auto", help="Benchmark suite (default: auto)")
    parser.add_argument("--group", type=str, default=None, help="Optional label override to group all passed job dirs as one model")
    parser.add_argument("--out-json", type=Path, default=None, help="Output JSON report path")
    parser.add_argument("--out-md", type=Path, default=None, help="Output Markdown report path")
    args = parser.parse_args()

    trials = load_trials_from_dirs(args.job_dirs, group_override=args.group)
    if not trials:
        raise SystemExit(f"No benchmark trials found in: {[str(p) for p in args.job_dirs]}")

    suite = _resolve_suite(trials, args.suite)
    report = aggregate_report(trials, k=max(1, args.k), suite=suite)
    md = render_markdown(report)
    print(md)

    out_json = args.out_json
    out_md = args.out_md
    if len(args.job_dirs) == 1 and args.job_dirs[0].is_dir():
        if out_json is None:
            out_json = args.job_dirs[0] / "benchmark_score.json"
        if out_md is None:
            out_md = args.job_dirs[0] / "benchmark_score.md"

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2))
        print(f"Saved JSON report: {out_json}")
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md)
        print(f"Saved Markdown report: {out_md}")


if __name__ == "__main__":
    main()
