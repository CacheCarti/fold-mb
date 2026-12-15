#!/usr/bin/env bash
set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." >/dev/null 2>&1 && pwd )"
cd "$DIR"

echo "=== Building FOLD C++20 Hardware-Native Core Engine (_core.so) ==="

PY_INC=$(python3 -m pybind11 --includes)
EXT_SUFFIX=$(python3-config --extension-suffix 2>/dev/null || python3 -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")

g++ -O3 -Wall -shared -std=c++20 -fPIC -fopenmp $PY_INC src/fold_core.cpp -o "fold_mb/_core${EXT_SUFFIX}"

echo "=== Build Succeeded: fold_mb/_core${EXT_SUFFIX} ==="
python3 -c "import fold_mb._core as c; print('Loaded FOLD C++20 Core! mulmod test:', c.mulmod_61(123456789, 987654321, 2305843009213693951))"
