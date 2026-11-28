#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p tests/output

TEST_DIR=$(mktemp -d tests/output/blocks_full.XXXXXX)
BASELINE_DIR=$(mktemp -d)

trap 'rm -rf "$BASELINE_DIR"' EXIT

BLOCK_PASS=0
STRIP_PASS=0
SERIAL_PASS=0

echo "===================================="
echo "COMPREHENSIVE LOCAL VERIFICATION"
echo "===================================="

date -Iseconds

echo "Baseline checkpoint: e74e14a"
echo "Current HEAD: $(git rev-parse --short HEAD)"

echo ""
echo "===== SOURCE CHECKSUMS ====="

sha256sum CMakeLists.txt src/*.cpp src/*.hpp

echo ""
echo "===== BUILD VERIFIED BASELINE ====="

git archive e74e14a CMakeLists.txt src |
    tar -xf - -C "$BASELINE_DIR"

cmake -S "$BASELINE_DIR" \
      -B "$BASELINE_DIR/build" \
      -DCMAKE_BUILD_TYPE=Release

cmake --build "$BASELINE_DIR/build" -j4

BASELINE="$BASELINE_DIR/build/heat"

echo ""
echo "===== BUILD CURRENT SOLVER ====="

cmake --build build -j4

for CASE in 1 2 V; do
    for N in 8 9 10 17; do

        echo ""
        echo "===== CASE=$CASE N=$N ====="

        REF="$TEST_DIR/reference_${CASE}_${N}.bin"
        SERIAL="$TEST_DIR/serial_${CASE}_${N}.bin"

        "$BASELINE" \
            --case "$CASE" \
            --N "$N" \
            --r 0.2 \
            --steps 10 \
            --decomp serial \
            --out "$REF"

        ./build/heat \
            --case "$CASE" \
            --N "$N" \
            --r 0.2 \
            --steps 10 \
            --decomp serial \
            --out "$SERIAL"

        cmp "$REF" "$SERIAL"

        SERIAL_PASS=$((SERIAL_PASS + 1))

        echo "PASS: serial regression case=$CASE N=$N"

        for P in 1 2 3 4; do

            OUT="$TEST_DIR/strips_${CASE}_${N}_${P}.bin"

            timeout 60s mpirun \
                -np "$P" \
                --bind-to none \
                ./build/heat \
                --case "$CASE" \
                --N "$N" \
                --r 0.2 \
                --steps 10 \
                --decomp strips \
                --out "$OUT"

            cmp "$REF" "$OUT"

            STRIP_PASS=$((STRIP_PASS + 1))

            echo "PASS: strips case=$CASE N=$N P=$P"

        done

        for P in 1 2 3 4 6 8 9; do

            OUT="$TEST_DIR/blocks_${CASE}_${N}_${P}.bin"

            timeout 60s mpirun \
                -np "$P" \
                --bind-to none \
                ./build/heat \
                --case "$CASE" \
                --N "$N" \
                --r 0.2 \
                --steps 10 \
                --decomp blocks \
                --out "$OUT"

            cmp "$REF" "$OUT"

            BLOCK_PASS=$((BLOCK_PASS + 1))

            echo "PASS: blocks case=$CASE N=$N P=$P"

        done
    done
done

TOTAL=$((SERIAL_PASS + STRIP_PASS + BLOCK_PASS))

echo ""
echo "===================================="
echo "SERIAL REGRESSION: $SERIAL_PASS/12"
echo "STRIP REGRESSION:  $STRIP_PASS/48"
echo "BLOCK CORRECTNESS: $BLOCK_PASS/84"
echo "TOTAL PASSED:      $TOTAL/144"
echo "===================================="

test "$TOTAL" -eq 144
