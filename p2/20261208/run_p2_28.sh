#!/bin/bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
export PYTHONPATH="$ROOT:$ROOT/p2/20261130:$ROOT/docs/handover_20261205/p2_25_candidate_recall:$ROOT/docs/handover_20261205/p2_26_solver_v8${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" "$HERE/p2_28_solver_benchmark.py" "$@"
