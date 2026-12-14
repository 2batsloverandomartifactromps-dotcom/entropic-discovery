#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
if [ -x ".venv/bin/python" ]; then
  PYTHON=".venv/bin/python"
fi

echo "=== 1. Running Unit & Red-Team Regression Tests ==="
PYTHONPATH="$ROOT" "$PYTHON" -m pytest -v

echo ""
echo "=== 2. Deterministically Replaying All Logged Policies (Zero API Keys Required) ==="
PYTHONPATH="$ROOT" "$PYTHON" scripts/verify_logged_runs.py --runs-dir runs

echo ""
echo "=== 3. Recomputing Statistical Tables & Publication Figures (Figures 1-10) ==="
PYTHONPATH="$ROOT" "$PYTHON" scripts/analyze_extended.py
if ls runs/phase3/exp_*.jsonl >/dev/null 2>&1; then
  PYTHONPATH="$ROOT" "$PYTHON" scripts/analyze_phase3.py
fi

echo ""
echo "=== VERIFICATION COMPLETE ==="
