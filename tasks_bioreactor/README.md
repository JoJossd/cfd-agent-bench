# BioCFD Agent Bench — Stirred-Tank Bioreactor MRF Suite (Harbor Format)

Dedicated bio-engineering CFD benchmark suite separated from the UAV airfoil suite ([tasks/](../tasks/)), reusing the shared Harbor Docker/OpenFOAM v2412/CadQuery/Gmsh toolchain, `StdinCodex` MCP agent harness, `scripts/run_eval.sh`, and 3-layer scorer (`scripts/score_benchmark.py`).

## Suite Matrix (`B1` Active, `B2–B4` Planned)

| Tier | Task Directory | Focus | Key Bio-CFD Metrics |
| :---: | :--- | :--- | :--- |
| **B1** | `tasks_bioreactor/bioreactor-b1-mrf-hydrodynamics` | 2D Baffled Stirred-Tank MRF Hydrodynamics & Cell-Safe Shear Optimization | `U_mean >= 0.34 m/s`, `dead_zone <= 28%`, `impeller WSS p95 <= 10.0 Pa`, `tau_K max <= 8.5 Pa`, `P/V <= 95.0 W/m^3`, torque closure `<= 10%` |
| **B2** | *(planned)* | Bioprocess Coupling (`kLa`, mixing time `t_95`, `DO` Monod uptake) | Frozen-flow `scalarTransportFoam` + `kLa` vs. cell-shear tradeoff |
| **B3** | *(planned)* | Bio-CFD Fault Audit + Experimental Data Calibration + 2-Level V&V | 5 MRF/bio faults + `exp_data.csv` MAPE + held-out RPM/VVM |
| **B4** | *(planned)* | Scale-Up Engineering Decision (2L -> 50L/200L) | DOE sensitivity matrix, Pareto frontier, reusable templates & report |

## Quickstart

```bash
# Verify B1 zero-score baseline (nop) and reference solution (oracle)
harbor run -p tasks_bioreactor/bioreactor-b1-mrf-hydrodynamics -a nop    -o jobs --job-name bio-b1-nop
harbor run -p tasks_bioreactor/bioreactor-b1-mrf-hydrodynamics -a oracle -o jobs --job-name bio-b1-oracle

# Run LLM evaluation using the shared runner and bioreactor Harbor config
./scripts/run_eval.sh -c harbor-eval-bioreactor.yaml --job-name eval-bio-b1-k1 -k 1 -n 1

# Score any bioreactor job with the shared 3-layer scorer
python3 scripts/score_benchmark.py jobs/bio-b1-oracle -k 1
```
