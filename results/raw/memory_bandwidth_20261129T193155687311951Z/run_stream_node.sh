#!/usr/bin/env bash

set -euo pipefail
export LC_ALL=C

EXPECTED_HOST="$1"
EXPECTED_SHA="$2"
shift 2

NODE=$(hostname)

test "$NODE" = "$EXPECTED_HOST"

mkdir -p evidence/raw

echo "===== MACHINE: $NODE ====="

echo "===== VERIFY SOURCE ====="
echo "$EXPECTED_SHA  stream.c" | sha256sum -c -

echo "===== RECORD ENVIRONMENT ====="

{
    date -u
    hostname
    uname -a

    echo "===== CPU ====="
    lscpu

    echo "===== CPU TOPOLOGY ====="
    lscpu -e

    echo "===== MEMORY ====="
    free -h

    echo "===== COMPILER ====="
    gcc --version

    echo "===== CPU AFFINITY ====="
    taskset -pc $$

    echo "===== SOURCE CHECKSUM ====="
    sha256sum stream.c

    echo "===== COMPILATION FLAGS ====="
    echo "-O3 -march=native -fopenmp"
    echo "STREAM_ARRAY_SIZE=40000000"
    echo "NTIMES=20"

} > evidence/environment.txt

echo "===== COMPILE STREAM ====="

gcc -O3 -march=native -fopenmp \
    -DSTREAM_ARRAY_SIZE=40000000 \
    -DNTIMES=20 \
    stream.c -o stream

sha256sum stream > evidence/executable_sha256.txt

for THREADS in "$@"
do
    for REP in 1 2 3
    do
        FILE="evidence/raw/${NODE}_threads${THREADS}_rep${REP}.txt"

        test ! -e "$FILE"

        echo
        echo "========================================"
        echo "NODE: $NODE"
        echo "THREADS: $THREADS"
        echo "REPETITION: $REP"
        echo "========================================"

        OMP_NUM_THREADS="$THREADS" \
        OMP_DYNAMIC=false \
        OMP_PROC_BIND=spread \
        OMP_PLACES=threads \
        OMP_DISPLAY_ENV=TRUE \
            ./stream 2>&1 | tee "$FILE"

        echo "===== VERIFY RESULT ====="

        grep -Fq "Solution Validates" "$FILE"

        grep -Eq \
            "^Number of Threads counted[[:space:]]*=[[:space:]]*${THREADS}[[:space:]]*$" \
            "$FILE"

        test "$(grep -Ec '^(Copy|Scale|Add|Triad):' "$FILE")" -eq 4

        echo "VALIDATED: $NODE threads=$THREADS rep=$REP"

        sleep 2
    done
done

echo "NODE CAMPAIGN: PASS ($NODE)"
