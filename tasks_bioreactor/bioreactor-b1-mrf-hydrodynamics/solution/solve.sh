#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
/opt/venv/bin/python "${SCRIPT_DIR}/run_optimization.py"
