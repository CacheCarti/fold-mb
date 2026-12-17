#!/usr/bin/env bash
set -e
cd /home/yoges/fold-mb
source .venv/bin/activate
echo "=== Running Fair Audit SOTA Benchmark on GCP ==="
python3 benchmarks/bench_fair_audit.py
