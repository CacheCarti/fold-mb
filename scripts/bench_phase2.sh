#!/usr/bin/env bash
set -e
cd /home/yoges/fold-mb
source .venv/bin/activate
echo "=== Running Phase 2 Cross-Industry Suite on GCP ==="
python3 benchmarks/bench_phase2_sota.py
