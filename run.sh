#!/usr/bin/env bash
set -euo pipefail

make clean
make build
make data

mkdir -p logs output
./bin/batch_processor \
  -i data/input \
  -o output \
  -l logs/metrics.csv \
  -m sobel \
  -b 16 \
  -s 1 | tee logs/execution_log.txt

echo "Verification: $(ls -1 output/*.png | wc -l) output PNGs generated."
head -n 10 logs/metrics.csv
