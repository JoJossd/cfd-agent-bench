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

Four strictly progressive Harbor benchmark tasks (`schema_version = "1.4"`, `L1 ⊂ L2 ⊂ L3 ⊂ L4`) built around the **same UAV wing development program** (`Re = 1e6`, `U_inf = 15.0 m/s`, `nu = 1.5e-5 m^2/s`, `c = 1.0 m`) on a unified open-source CAD-Mesh-CFD toolchain (**CadQuery 2.8 / OpenCASCADE** -> **Gmsh 2D Boundary-Layer Meshing** -> **OpenFOAM v2412 `simpleFoam` `kOmegaSST`** -> **Physics Diagnostics & Independent Verifier Re-Simulation**).

<p align="center">
  <a href="https://jojossd.github.io/cfd-agent-bench/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/dashboard-hero-dark.png">
      <source media="(prefers-color-scheme: light)" srcset="docs/assets/dashboard-hero-light.png">
      <img alt="CFD Agent Bench Interactive Engineering Dashboard" src="docs/assets/dashboard-hero-light.png" width="100%">
    </picture>
  </a>
</p>
<p align="center">
  <sub>点击上方预览图直达在线交互看板（支持浅色/深色主题自动适配）：包含 L1–L4 几何/S-Reflex 滑块实验、Zero-Trust Verifier 打分沙盒与 k=3 轨迹复盘。</sub>
</p>

## Interactive Dashboard & Key Findings (实测结果与交互展板)

针对 `qwen38-flash`（`k=3`，L1–L4 共 12 次正式试跑）的实测表明：不限预算下通过率为 **7/12**（`L1 3/3`、`L2 2/3`、`L3 2/3`、`L4 0/3`）；叠加合理的工程时间与 Token 门槛（如 `<= 2.5h` & `<= 250k`）后，真实达标率骤降至 **2/12**，暴露出长程物理推理中的源头建模失误与错误方向空转问题。

<p align="center">
  <a href="https://jojossd.github.io/cfd-agent-bench/?tab=s4">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/dashboard-tab4-results-dark.png">
      <source media="(prefers-color-scheme: light)" srcset="docs/assets/dashboard-tab4-results-light.png">
      <img alt="L1-L4 k=3 Evaluation Results and Pareto Frontier" src="docs/assets/dashboard-tab4-results-light.png" width="100%">
    </picture>
  </a>
</p>

<details>
<summary><b>展开预览看板其余交互模块（L1–L4 工况滑块实验室 / Zero-Trust Verifier 打分沙盒）</b></summary>

### Tab 2 · L1–L4 工况示意与 L2 S-Reflex 交互实验室 ([在线体验](https://jojossd.github.io/cfd-agent-bench/?tab=s2&tier=L2))

<p align="center">
  <a href="https://jojossd.github.io/cfd-agent-bench/?tab=s2&tier=L2">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/dashboard-tab2-l2-dark.png">
      <source media="(prefers-color-scheme: light)" srcset="docs/assets/dashboard-tab2-l2-light.png">
      <img alt="L2 CST Spar Box and S-Reflex Interactive Lab" src="docs/assets/dashboard-tab2-l2-light.png" width="100%">
    </picture>
  </a>
</p>

### Tab 3 · Zero-Trust Verifier 防作弊核验与门控打分沙盒 ([在线体验](https://jojossd.github.io/cfd-agent-bench/?tab=s3))

<p align="center">
  <a href="https://jojossd.github.io/cfd-agent-bench/?tab=s3">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/dashboard-tab3-verifier-dark.png">
      <source media="(prefers-color-scheme: light)" srcset="docs/assets/dashboard-tab3-verifier-light.png">
      <img alt="Zero-Trust Verifier and Gated Scoring Sandbox" src="docs/assets/dashboard-tab3-verifier-light.png" width="100%">
    </picture>
  </a>
</p>

</details>

## Benchmark Suite Matrix (`L1 ⊂ L2 ⊂ L3 ⊂ L4`)

| Tier | Task Directory | Cumulative Progression (`Ln+1 = Ln + Delta`) | Parameter Space & Constraints | Verified `nop` / `oracle` |
| :---: | :--- | :--- | :--- | :---: |
| **L1** | `tasks/airfoil-ld-optimization` | **Phase 1**: Single-point cruise wing section from thick symmetric baseline (NACA 0024) | NACA 4-digit (3 params), `alpha=4 deg`, `L/D >= 45.0`, `Cl >= 0.70`, `t/c >= 0.12`, `r_LE >= 0.012` | `0.0` / `1.0` (`L/D=45.53`) |
| **L2** | `tasks/airfoil-l2-cst-multipoint` | **Phase 2 (= L1 + CST/Multi-Point/Structure/Trim)**: Freeform flying-wing section (`cruise 4 deg` & `climb 10 deg`) + internal spar box + S-reflex trim | 8-param CST (degree 3), internal rectangular spar box `[0.20, 0.45] x h >= 0.105`, `abs(CmPitch) <= 0.045`, `Cruise L/D >= 38.0`, `Climb Cl >= 1.05` | `0.0` / `1.0` (`L/D=39.97`, `Cm=-0.0397`, `h=0.130`) |
| **L3** | `tasks/airfoil-l3-cst-audit-vv` | **Phase 3 (= L2 + Fault Audit + 2-Level V&V + Held-Out)**: Repair fault-injected L2 CST baseline (5 silent/fatal CFD bugs), satisfy all L2 multi-point/spar/reflex specs, prove 2-level grid independence, pass held-out `alpha=7 deg` | All L2 CST constraints + `bug_audit.json` (`>= 4` defects), `cells_fine/coarse >= 1.5x`, `abs(Delta L/D) <= 3%`, `y+ <= 25`, `osc <= 0.5%`, held-out `alpha=7 deg` | `0.0` / `1.0` (`Delta=1.76%`, `L/D=44.79`, `Cm=-0.0393`, `Heldout L/D=48.75`) |
| **L4** | `tasks/airfoil-l4-cst-flap-vv` | **Phase 4 (= L2/L3 + 2-Body Slotted Flap + Dual-BL V&V + Gust Held-Out)**: Integrate trailing-edge slotted flap onto the L2/L3 CST main wing (preserving spar box), tune Venturi slot-jet rigging, prove dual-BL 2-level V&V, pass held-out `alpha=8 deg` gust | 2-body STEP (`main CST 0.80m` with spar box + `flap 0.30m`), slot clearance `[0.015, 0.065] m`, `alpha=6 deg`, `Cl >= 1.65`, `L/D >= 24.0`, `cells_fine/coarse >= 1.5x`, `abs(Delta L/D) <= 3.5%`, held-out `alpha=8 deg` | `0.0` / `1.0` (`Cl=2.295`, `L/D=44.95`, `Delta=0.12%`, `Heldout Cl=2.528`) |

> 另附独立扩展套件：生物反应器搅拌釜 MRF 流体与细胞安全剪切评测见 [`tasks_bioreactor/README.md`](tasks_bioreactor/README.md)。

## Task Specifications (L1–L4 严格递进题面总结)

四级任务围绕**同一款长航时无人机机翼**（统一流动基准 `Re = 1e6`, `U_inf = 15.0 m/s`, `nu = 1.5e-5 m^2/s`, `c = 1.0 m`）逐层叠加工程维度，均基于 **CadQuery 2.8 (OpenCASCADE)** -> **Gmsh 2D 边界层网格 (`gmshToFoam` + `checkMesh`)** -> **OpenFOAM v2412 (`simpleFoam`, 2D 定常不可压 RANS, `kOmegaSST`)**。通用数值门槛：`checkMesh` 报 `Mesh OK`、残差 `< 1e-4`、至少 2 轮基于物理诊断的完整闭环迭代，并由 Verifier 独立续算复现验证。

### L1: 概念巡航单翼型闭环优化 (`tasks/airfoil-ld-optimization`)

- **任务目标与基线**：从高阻厚对称翼型 **NACA 0024** (`m=0.00, p=0.00, t=0.24`) 出发，在经典 NACA 4 位数参数空间 (`m in [0.00, 0.09]`, `p in [0.20, 0.60]` when `m > 0`, `t in [0.12, 0.30]`) 内完成巡航点单目标气动减阻增升设计。
- **流动工况与气动指标**：`alpha = 4.0 deg`。
  - `L/D >= 45.0`、`Cl >= 0.70`
- **几何与结构约束**（直接校验 `/app/output/final/airfoil.step`）：
  - 水密闭合 2D 翼型，弦长 `1.000 +- 0.005 m`（LE 近 `x=0`, TE 近 `x=1`），`t/c in [0.12, 0.30]`，`r_LE >= 0.012 * c`，后缘厚度 `<= 0.004 * c`
- **必交产物 (`/app/output/`)**：`history.json`、`final/airfoil.{step,svg}`、`final/params.json`、`final/openfoam_case/`、`plots/{geometry_evolution,optimization_curve,cp_cf_diagnostics,flow_field_final}.png`、`report.md`。

### L2: 飞翼 8 参数 CST 多工况 + 结构翼梁盒 + 配平 (`tasks/airfoil-l2-cst-multipoint`)

- **相对 L1 的增量**：参数空间由 3 参 NACA 升级为 **3 阶 CST（8 自由参数 `au[0..3]`, `al[0..3]`）**，从厚对称基线（`au = [0.34]*4`, `al = [-0.34]*4`）出发，在**巡航/爬升双工况**、**内部矩形翼梁盒结构空间**与 **低俯仰力矩（后缘 S 反弯 reflex）** 之间实现多目标权衡。
- **流动工况与气动指标**：
  - **工况 1 — 巡航 (`alpha = 4.0 deg`)**：`L/D >= 38.0`、`Cl >= 0.55`、绕 1/4 弦长 (`CofR = (0.25, 0, 0)`) 俯仰力矩 `abs(CmPitch) <= 0.045`
  - **工况 2 — 爬升 (`alpha = 10.0 deg`)**：`Cl >= 1.05`（防前缘过早失速）、`L/D >= 25.0`
- **几何与结构约束**（直接校验 `/app/output/final/airfoil.step`）：
  - 水密闭合 2D CST 翼型，弦长 `1.000 +- 0.005 m`，`t/c in [0.12, 0.28]`，`r_LE >= 0.012 * c`
  - **内部矩形翼梁盒 (Spar Box)**：在 `x/c in [0.20, 0.45]` 区间内完整包络轴对齐矩形，满足 `min_x(y_upper) - max_x(y_lower) >= 0.105 * c`
- **必交产物 (`/app/output/`)**：`history.json`、`final/airfoil.{step,svg}`、`final/params.json`、`final/openfoam_cruise/` 与 `final/openfoam_climb/`、`plots/{geometry_and_spar,multipoint_trajectory,cp_cf_diagnostics,flow_field_comparison}.png`、`report.md`。

### L3: CST 主翼故障基线审计修复 + 两级网格 V&V + 盲测验证 (`tasks/airfoil-l3-cst-audit-vv`)

- **相对 L2 的增量**：完整继承 L2 的 **8 参 CST + 双工况 + 翼梁盒 + 俯仰配平** 全部指标，新增三项真实工程验证门槛：
  1. **故障基线审计与修复**：`/app/broken_baseline/` 中遗留了一套含 5 处静默/致命缺陷的 L2 CST 仿真模板（`frontAndBack` 边界类型、首层 `y+`、粘度 `nu`、参考面积 `Aref`/攻角方向/`CofR`、无界离散格式 `fvSchemes`），需检出至少 4 类并记录于 `bug_audit.json`。
  2. **强制两级网格无关性验证 (V&V)**：对最终 CST 主翼的巡航点 (`alpha = 4.0 deg`) 同时交付粗/细两套收敛网格（`openfoam_cruise_coarse/` 与 `openfoam_cruise_fine/`），满足 `cells_fine / cells_coarse >= 1.5`、`|L/D_fine - L/D_coarse| / L/D_fine <= 3.0%`、细网格平均 `y+ <= 25.0`、末 50 步力峰峰值波动 `<= 0.5%`；并交付收敛的爬升算例 `openfoam_climb/`。
  3. **非设计点盲测 (Held-Out Verification)**：Verifier 在题面未公开的中间攻角（实际为 `alpha = 7.0 deg`）上独立重算，验证升力、升阻比与俯仰力矩鲁棒性。
- **必交产物 (`/app/output/`)**：`bug_audit.json`、`history.json`、`vv_summary.json`、`final/airfoil.{step,svg}`、`final/params.json`、`final/openfoam_cruise_coarse/`、`final/openfoam_cruise_fine/`、`final/openfoam_climb/`、`plots/{geometry_and_spar,multipoint_trajectory,grid_independence_vv,flow_field_comparison}.png`、`report.md`。

### L4: CST 主翼 + 开缝襟翼多体增升集成 + 双边界层 V&V + 阵风盲测 (`tasks/airfoil-l4-cst-flap-vv`)

- **相对 L2/L3 的增量**：将已验证的 **L2/L3 CST 主翼**（缩放到 `chord_m = 0.80 m` 且**保持内部矩形翼梁盒**）作为固定主翼，在后缘集成可收放**开缝襟翼**（NACA 4412, `chord_m = 0.30 m`, 参考弦长 `lRef = 1.0 m`），攻克全栈最高难度：
  1. **多体 CAD 装配与缝道射流优化**：从大偏角失速安装基线（`flap_deflection_deg = 36.0`, `overlap_x_m = -0.04`, `gap_y_m = 0.055`）出发，在进近工况 (`alpha = 6.0 deg`) 下调优襟翼 rigging，激发**缝道文丘里射流 (slot Venturi jet)** 消除襟翼上表面分离，满足 `Cl >= 1.65`、`L/D >= 24.0`（合力计入 `main + flap`）。
  2. **双体拓扑与主翼翼梁盒校验**：直接校验 `/app/output/final/wing_flap.step`——严格包含 2 个互不相交闭合 2D 面（主翼 `0.80 +- 0.008 m` + 襟翼 `0.30 +- 0.008 m`）、主翼保持 `x/c_main in [0.20, 0.45]` 翼梁盒高度 `>= 0.105 * c_main`、最小欧氏缝道间隙在 `[0.015, 0.065] m` 内。
  3. **双边界层两级网格 V&V + 进近阵风盲测**：同时交付粗/细两套双边界层网格算例（`openfoam_coarse/` 与 `openfoam_fine/`），满足 `cells_fine / cells_coarse >= 1.5`、`|L/D_fine - L/D_coarse| / L/D_fine <= 3.5%`、双壁面平均 `y+ <= 25.0`、末 50 步波动 `<= 1.0%`；并通过 Verifier 未公开的高攻角进近阵风盲测（实际为 `alpha = 8.0 deg`）。
- **必交产物 (`/app/output/`)**：`history.json`、`vv_summary.json`、`final/wing_flap.{step,svg}`、`final/params.json`、`final/openfoam_coarse/`、`final/openfoam_fine/`、`plots/{geometry_rigging_evolution,optimization_curve,slot_cp_cf_diagnostics,grid_independence_vv,flow_field_slot_jet}.png`、`report.md`。

## Setup & Prerequisites (环境准备)

1. **生成本地模型与 MCP 配置**（本地配置已在 `.gitignore` 中排除，防止误提交密钥与内网地址）：
   ```bash
   cp codex-mcp-config.example.toml codex-mcp-config.toml
   # 编辑 codex-mcp-config.toml 中的 base_url 与 env_key，并在宿主机导出对应环境变量（如 DGX_API_KEY）
   ```
2. **构建离线文档 RAG 索引**（供容器内 `cfd_docs` MCP 检索 OpenFOAM v2412 / Gmsh 官方文档）：
   ```bash
   python3 offline_rag/fetch_upstream_docs.py
   python3 offline_rag/build_index.py
   ```
3. **可选环境说明**：
   - 宿主机不足 8 核时，请相应调整 `docker-compose.host-net.yaml` 中的 `cpuset: "0-7"`。
   - 国内网络构建任务 Docker 镜像时，可通过 `--build-arg` 覆盖镜像源：
     `UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple`、`NPM_REGISTRY=https://registry.npmmirror.com`、`NODE_TARBALL_URL=https://npmmirror.com/mirrors/node/v20.19.0/node-v20.19.0-linux-x64.tar.gz`。

## Quickstart (Harbor CLI)

```bash
# Run any tier with oracle (reference verification) or nop (zero-score baseline)
harbor run -p tasks/airfoil-ld-optimization   -a oracle -o jobs --job-name l1-oracle
harbor run -p tasks/airfoil-l2-cst-multipoint -a oracle -o jobs --job-name l2-oracle
harbor run -p tasks/airfoil-l3-cst-audit-vv   -a oracle -o jobs --job-name l3-oracle
harbor run -p tasks/airfoil-l4-cst-flap-vv    -a oracle -o jobs --job-name l4-oracle

# Run the entire 4-task suite with a real LLM agent
harbor run -p tasks -a <agent-name> -m <model-name> -o jobs --job-name llm-suite
```

All tasks automatically export `/app/output` (STEP/SVG CAD, OpenFOAM cases, `history.json`, `report.md`, and diagnostic PNG plots) into each trial's `artifacts/demo_artifacts/` directory via Harbor `[[artifacts]]`.

## 3-Layer Evaluation & Scoring (一键评测与打分)

评测采用三层体系（`Binary Pass` -> `pass@k` / `pass^k`、`Gated Score 0-100` 门控连续分、耗时/Token 效率与失败归因），套件加权权重为 `L1:L2:L3:L4 = 10%:20%:30%:40%`，过线即满分 `100`。相关文件：`harbor-eval-qwen38-flash.yaml`、`scripts/run_eval.sh`、`scripts/score_benchmark.py`。

```bash
# 1. 标准可靠性评测：L1-L4 各跑 k=3 次（计算 pass@3 / pass^3 + 门控连续分 + 耗时/Token），自动生成报告
./scripts/run_eval.sh --job-name eval-qwen38-flash-k3 -k 3 -n 1

# 2. 快速单轮摸底：L1-L4 各跑 k=1 次
./scripts/run_eval.sh --job-name eval-qwen38-flash-k1 -k 1 -n 1

# 3. 仅对已有/中断后恢复的 job 重新打分（输出到 jobs/<job-name>/benchmark_score.{json,md}）
./scripts/run_eval.sh --score-only --job-name eval-qwen38-flash-k3 -k 3

# 4. 多模型 / 多任务横向对比榜单（示例：对比 Oracle 与 qwen38-flash）
python3 scripts/score_benchmark.py jobs/eval-qwen38-flash-k3 jobs/oracle-demo jobs/l2-oracle jobs/l3-planb-oracle jobs/l4-planb-oracle -k 3 --out-md jobs/leaderboard.md --out-json jobs/leaderboard.json
```

运行前确认宿主机已设置 `DGX_API_KEY`（对应 `codex-mcp-config.toml`）；如需评测其他模型，传入 `-c <your-harbor-config.yaml>` 即可。

## Local Preview of the Interactive Dashboard (本地浏览看板)

在线版本由 `.github/workflows/pages.yml` 自动部署至 GitHub Pages。如需离线本地打开 `dashboard/cfd_agent_bench_dashboard.html`：

```bash
python3 -m http.server 8765 --directory dashboard
```

在浏览器或 IDE 内置浏览器中打开 `http://127.0.0.1:8765/cfd_agent_bench_dashboard.html`（支持 URL 参数 `?tab=s1..s4&theme=dark|light&tier=L1..L4`）。
