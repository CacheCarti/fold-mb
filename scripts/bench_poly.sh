#!/usr/bin/env bash
set -e
cd /home/yoges/fold-mb
source .venv/bin/activate
echo "=== Running Polynomial SOTA Benchmark on GCP ==="
python3 benchmarks/bench_polynomial_sota.py
