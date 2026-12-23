#!/bin/bash
set -u

mkdir -p /logs/verifier

if /opt/venv/bin/pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi

/opt/venv/bin/python /tests/verifier_postprocess.py \
  --output-dir /app/output \
  --out-dir /logs/verifier/plots \
  --summary /logs/verifier/postprocess_summary.json || true
