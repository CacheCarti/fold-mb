#!/usr/bin/env bash
set -e
cd /home/yoges/fold-mb
source .venv/bin/activate
echo "=== Running Clean SOTA Physics Suite on GCP ==="
python3 benchmarks/bench_clean_sota.py
