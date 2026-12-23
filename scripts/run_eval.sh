#!/usr/bin/env bash
set -euo pipefail

# One-command L1-L4 benchmark runner + 3-layer scorer for Harbor.
# Usage:
#   ./scripts/run_eval.sh --job-name eval-qwen38-flash-k3 -k 3
#   ./scripts/run_eval.sh --job-name eval-qwen38-flash-k1 -k 1 -n 1
#   ./scripts/run_eval.sh --config harbor-eval-qwen38-flash.yaml --job-name eval-qwen38-flash-k3 -k 3

CONFIG="harbor-eval-qwen38-flash.yaml"
JOBS_DIR="jobs"
JOB_NAME="eval-qwen38-flash-$(date +%Y%m%d-%H%M%S)"
N_ATTEMPTS=3
N_CONCURRENT=1
SCORE_ONLY=0
EXTRA_HARBOR_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -c|--config)
      CONFIG="$2"; shift 2 ;;
    -o|--jobs-dir)
      JOBS_DIR="$2"; shift 2 ;;
    --job-name)
      JOB_NAME="$2"; shift 2 ;;
    -k|--n-attempts)
      N_ATTEMPTS="$2"; shift 2 ;;
    -n|--n-concurrent)
      N_CONCURRENT="$2"; shift 2 ;;
    --score-only)
      SCORE_ONLY=1; shift ;;
    --)
      shift; EXTRA_HARBOR_ARGS+=("$@"); break ;;
    *)
      EXTRA_HARBOR_ARGS+=("$1"); shift ;;
  esac
done

JOB_PATH="${JOBS_DIR}/${JOB_NAME}"

if [[ "${SCORE_ONLY}" -eq 0 ]]; then
  REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  export CFD_BENCH_ROOT="${REPO_ROOT}"
  export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
  echo ">>> Running Harbor L1-L4 evaluation: job=${JOB_NAME}, config=${CONFIG}, k=${N_ATTEMPTS}, n=${N_CONCURRENT}"
  harbor run \
    -c "${CONFIG}" \
    -o "${JOBS_DIR}" \
    --job-name "${JOB_NAME}" \
    -k "${N_ATTEMPTS}" \
    -n "${N_CONCURRENT}" \
    "${EXTRA_HARBOR_ARGS[@]}"
fi

echo ">>> Computing 3-layer benchmark score (k=${N_ATTEMPTS}) for ${JOB_PATH}"
python3 scripts/score_benchmark.py "${JOB_PATH}" -k "${N_ATTEMPTS}"
