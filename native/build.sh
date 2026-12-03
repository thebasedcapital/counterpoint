#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
g++ -O3 -march=native -ffast-math -fopenmp -shared -fPIC gdn_cpu.cpp -o libgdn_cpu.so
echo "Built $(pwd)/libgdn_cpu.so"
