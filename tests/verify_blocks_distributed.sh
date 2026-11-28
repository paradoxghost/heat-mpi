#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p tests/output

TEST_DIR=$(mktemp -d tests/output/blocks_distributed.XXXXXX)

PASS=0
MULTI_PASS=0

MPI_ARGS=(
    --hostfile hosts
    --map-by node
    --bind-to none
    --mca oob_tcp_if_include tailscale0
    --mca btl_tcp_if_include tailscale0
    --mca btl tcp,self
    --wdir /home/kassisvito/heat-mpi
)

echo "===================================="
echo "DISTRIBUTED BLOCK VERIFICATION"
echo "===================================="

date -Iseconds

echo "Source checkpoint: $(git rev-parse --short HEAD)"

echo ""
echo "===== VERIFY SOURCE INTEGRITY ====="

git diff --exit-code 0103b42 -- CMakeLists.txt src/

MASTER_HASH=$(sha256sum CMakeLists.txt src/*.cpp src/*.hpp)

echo "$MASTER_HASH"

for HOST in 100.92.162.8 100.67.132.85; do

    REMOTE_HASH=$(ssh -o BatchMode=yes \
        -o ConnectTimeout=10 "kassisvito@$HOST" '
        cd ~/heat-mpi &&
        sha256sum CMakeLists.txt src/*.cpp src/*.hpp
    ')

    if [ "$MASTER_HASH" != "$REMOTE_HASH" ]; then
        echo "FAIL: Source mismatch on $HOST"
        exit 1
    fi

    echo "PASS: Source integrity on $HOST"

done

echo ""
echo "===== BUILD LOCAL SOLVER ====="

cmake --build build -j4

echo ""
echo "===== VERIFY PROCESS PLACEMENT ====="

for P in 1 2 3 4 6 8 9; do

    echo "----- P=$P -----"

    timeout 60s mpirun \
        "${MPI_ARGS[@]}" \
        -np "$P" \
        --tag-output \
        hostname

done

echo ""
echo "===== NUMERICAL CORRECTNESS ====="

for CASE in 1 2 V; do
    for N in 8 9 17; do

        REF="$TEST_DIR/serial_${CASE}_${N}.bin"

        ./build/heat \
            --case "$CASE" \
            --N "$N" \
            --r 0.2 \
            --steps 10 \
            --decomp serial \
            --out "$REF"

        for P in 1 2 3 4 6 8 9; do

            OUT="$TEST_DIR/blocks_${CASE}_${N}_${P}.bin"

            echo ""
            echo "Testing case=$CASE N=$N P=$P"

            timeout 90s mpirun \
                "${MPI_ARGS[@]}" \
                -np "$P" \
                --display-map \
                /home/kassisvito/heat-mpi/build/heat \
                --case "$CASE" \
                --N "$N" \
                --r 0.2 \
                --steps 10 \
                --decomp blocks \
                --out "$OUT"

            cmp "$REF" "$OUT"

            PASS=$((PASS + 1))

            if [ "$P" -gt 1 ]; then
                MULTI_PASS=$((MULTI_PASS + 1))
            fi

            echo "PASS: case=$CASE N=$N P=$P"

        done
    done
done

echo ""
echo "===================================="
echo "MULTI-MACHINE PASSED: $MULTI_PASS/54"
echo "TOTAL PASSED: $PASS/63"
echo "===================================="

test "$PASS" -eq 63
test "$MULTI_PASS" -eq 54
