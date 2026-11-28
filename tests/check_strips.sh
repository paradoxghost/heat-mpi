#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p tests/output

passed=0
failed=0

for N in 8 9 10 17; do
    for case in 1 2 V; do
        for P in 1 2 3 4; do

            ./build/heat \
                --case "$case" \
                --N "$N" \
                --r 0.2 \
                --steps 10 \
                --decomp serial \
                --out tests/output/serial.bin \
                >/dev/null

            mpirun -np "$P" --bind-to none \
                ./build/heat \
                --case "$case" \
                --N "$N" \
                --r 0.2 \
                --steps 10 \
                --decomp strips \
                --out tests/output/strips.bin \
                >/dev/null

            if cmp -s \
                tests/output/serial.bin \
                tests/output/strips.bin; then

                echo "PASS case=$case N=$N P=$P"
                passed=$((passed + 1))
            else
                echo "FAIL case=$case N=$N P=$P"
                failed=$((failed + 1))
            fi

        done
    done
done

echo "----------------------------"
echo "PASSED=$passed FAILED=$failed"

if [ "$failed" -ne 0 ]; then
    exit 1
fi

echo "ALL STRIP TESTS PASSED"
