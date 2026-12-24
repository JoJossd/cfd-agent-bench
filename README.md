# CFD Agent Bench — 4-Tier Aerodynamic Optimization Suite (Harbor Format)

<p align="center">
  <a href="https://jojossd.github.io/cfd-agent-bench/">
    <img src="https://img.shields.io/badge/Live_Dashboard-Interactive_Demo-4f46e5?style=for-the-badge&logo=githubpages&logoColor=white" alt="Live Interactive Dashboard" />
  </a>
  <img src="https://img.shields.io/badge/Harbor-v1.4-0891b2?style=for-the-badge" alt="Harbor Schema 1.4" />
  <img src="https://img.shields.io/badge/OpenFOAM-v2412-059669?style=for-the-badge" alt="OpenFOAM v2412" />
  <img src="https://img.shields.io/badge/CAD_%2B_Mesh-CadQuery_2.8_%7C_Gmsh_4.15-d97706?style=for-the-badge" alt="CadQuery and Gmsh" />
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-64748b?style=for-the-badge" alt="MIT License" />
  </a>
</p>

Four strictly progressive Harbor benchmark tasks (`schema_version = "1.4"`, `L1 ⊂ L2 ⊂ L3 ⊂ L4`) built around the **same UAV wing development program** (`Re = 1e6`, `U_inf = 15.0 m/s`, `nu = 1.5e-5 m^2/s`, `c = 1.0 m`) on a unified open-source CAD-Mesh-CFD toolchain (**CadQuery 2.8 / OpenCASCADE** -> **Gmsh 2D Boundary-Layer Meshing** -> **OpenFOAM v2412 `simpleFoam` `kOmegaSST`** -> **Zero-Trust Verifier Re-Simulation**).

**Live Interactive Dashboard:** https://jojossd.github.io/cfd-agent-bench/ ([L1–L4 Geometry & S-Reflex Lab](https://jojossd.github.io/cfd-agent-bench/?tab=s2&tier=L2) · [Zero-Trust Verifier & Scoring Sandbox](https://jojossd.github.io/cfd-agent-bench/?tab=s3) · [k=3 Results & Trajectory Replay](https://jojossd.github.io/cfd-agent-bench/?tab=s4))

> **Headline Finding (`qwen38-flash`, `k=3`, 12 trials across L1–L4):** Unconstrained pass rate is **7/12** (`L1 3/3`, `L2 2/3`, `L3 2/3`, `L4 0/3`), dropping to **2/12** under practical engineering budgets (`<= 2.5h` and `<= 250k` tokens). See the [Results tab](https://jojossd.github.io/cfd-agent-bench/?tab=s4) for Pareto frontiers, failure attribution, and full trial traces.

## Benchmark Suite (`L1 ⊂ L2 ⊂ L3 ⊂ L4`)

| Tier | Task Directory | Progression (`Ln+1 = Ln + Delta`) | Key Specs & Constraints | `nop` / `oracle` |
| :---: | :--- | :--- | :--- | :---: |
| **L1** | `tasks/airfoil-ld-optimization` | Single-point cruise optimization from NACA 0024 baseline | 3-param NACA 4-digit, `alpha=4 deg`, `L/D >= 45.0`, `Cl >= 0.70`, `t/c >= 0.12`, `r_LE >= 0.012` | `0.0` / `1.0` (`L/D=45.53`) |
| **L2** | `tasks/airfoil-l2-cst-multipoint` | `L1` + 8-param CST + multi-point + spar box + S-reflex trim | Degree-3 CST, spar box `[0.20, 0.45] x h >= 0.105`, `abs(CmPitch) <= 0.045`, cruise (`4 deg`) `L/D >= 38.0`, climb (`10 deg`) `Cl >= 1.05` | `0.0` / `1.0` (`L/D=39.97`, `Cm=-0.0397`) |
| **L3** | `tasks/airfoil-l3-cst-audit-vv` | `L2` + 5-bug CFD fault audit + 2-level grid V&V + held-out test | All L2 specs + `bug_audit.json` (`>= 4` defects), `cells_fine/coarse >= 1.5x`, `abs(Delta L/D) <= 3%`, `y+ <= 25`, held-out `alpha=7 deg` | `0.0` / `1.0` (`Delta=1.76%`, `L/D=44.79`) |
| **L4** | `tasks/airfoil-l4-cst-flap-vv` | `L2/L3` + 2-body slotted flap + dual-BL V&V + gust held-out | 2-body STEP (`main 0.80m` w/ spar box + `flap 0.30m`), slot gap `[0.015, 0.065] m`, `alpha=6 deg`, `Cl >= 1.65`, `L/D >= 24.0`, `abs(Delta L/D) <= 3.5%`, held-out `alpha=8 deg` | `0.0` / `1.0` (`Cl=2.295`, `L/D=44.95`, `Delta=0.12%`) |

Full task prompts, geometry/mesh gates, and required `/app/output/` deliverables are documented in each task's `instruction.md` and visualized on the [interactive dashboard](https://jojossd.github.io/cfd-agent-bench/?tab=s2).

> **Extension Suite:** Bioreactor stirred-tank MRF hydrodynamics and shear-safety benchmark — see [`tasks_bioreactor/README.md`](tasks_bioreactor/README.md).

## Setup

1. **Configure local model & MCP settings** (git-ignored to avoid committing keys or internal endpoints):
   ```bash
   cp codex-mcp-config.example.toml codex-mcp-config.toml
   # Set base_url and env_key in codex-mcp-config.toml, then export the API key (e.g., DGX_API_KEY)
   ```
2. **Build the offline documentation RAG index** (used by the in-container `cfd_docs` MCP server for OpenFOAM v2412 / Gmsh docs):
   ```bash
   python3 offline_rag/fetch_upstream_docs.py
   python3 offline_rag/build_index.py
   ```
3. **Optional host overrides:** Adjust `cpuset: "0-7"` in `docker-compose.host-net.yaml` if your host has fewer than 8 cores. Custom PyPI/Node mirrors can be passed via Docker `--build-arg` (`UV_INDEX_URL`, `NPM_REGISTRY`, `NODE_TARBALL_URL`).

## Quickstart (Harbor CLI)

```bash
# Verify any tier with the reference oracle (or use -a nop for zero-score baseline)
harbor run -p tasks/airfoil-ld-optimization   -a oracle -o jobs --job-name l1-oracle
harbor run -p tasks/airfoil-l2-cst-multipoint -a oracle -o jobs --job-name l2-oracle
harbor run -p tasks/airfoil-l3-cst-audit-vv   -a oracle -o jobs --job-name l3-oracle
harbor run -p tasks/airfoil-l4-cst-flap-vv    -a oracle -o jobs --job-name l4-oracle

# Run the full 4-tier suite with an LLM agent
harbor run -p tasks -a <agent-name> -m <model-name> -o jobs --job-name llm-suite
```

Each trial automatically exports `/app/output` (STEP/SVG CAD, OpenFOAM cases, `history.json`, `report.md`, diagnostic plots) into `artifacts/demo_artifacts/` via Harbor `[[artifacts]]`.

## Evaluation & Scoring

The benchmark uses a 3-layer scoring framework (`Binary Pass` -> `pass@k` / `pass^k`, `0-100` gated continuous score, and wall-time/token efficiency + failure attribution) weighted `L1:L2:L3:L4 = 10%:20%:30%:40%`.

```bash
# Standard k=3 reliability run across L1-L4 (auto-generates score report)
./scripts/run_eval.sh --job-name eval-qwen38-flash-k3 -k 3 -n 1

# Quick k=1 smoke run
./scripts/run_eval.sh --job-name eval-qwen38-flash-k1 -k 1 -n 1

# Re-score an existing job -> jobs/<job-name>/benchmark_score.{json,md}
./scripts/run_eval.sh --score-only --job-name eval-qwen38-flash-k3 -k 3

# Multi-job leaderboard comparison
python3 scripts/score_benchmark.py jobs/eval-qwen38-flash-k3 jobs/oracle-demo jobs/l2-oracle jobs/l3-planb-oracle jobs/l4-planb-oracle -k 3 --out-md jobs/leaderboard.md --out-json jobs/leaderboard.json
```

Pass `-c <your-harbor-config.yaml>` to `scripts/run_eval.sh` to evaluate a different model/config.

## Local Dashboard Preview

The hosted dashboard auto-deploys via `.github/workflows/pages.yml`. To preview `dashboard/cfd_agent_bench_dashboard.html` offline:

```bash
python3 -m http.server 8765 --directory dashboard
```

Open `http://127.0.0.1:8765/cfd_agent_bench_dashboard.html` (supports `?tab=s1..s4&theme=dark|light&tier=L1..L4`).
