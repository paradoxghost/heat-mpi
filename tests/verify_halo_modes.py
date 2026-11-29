#!/usr/bin/env python3
"""Local numerical regression for all three halo modes against serial."""
import argparse
import math
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--heat', type=Path, default=ROOT / 'build/halo-opt/heat')
args = parser.parse_args()
heat = str(args.heat.resolve(strict=True))
modes = ('blocking', 'nonblocking', 'overlap')


def run(command):
    result = subprocess.run(command, check=True, text=True, capture_output=True,
                            timeout=90, cwd=ROOT)
    lines = [line for line in result.stdout.splitlines() if line.startswith('decomp=')]
    assert len(lines) == 1, result.stdout
    return dict(token.split('=', 1) for token in lines[0].split() if '=' in token)


def check(fields, mode, P, gathered):
    assert fields['halo'] == mode, fields
    assert int(fields['P']) == P, fields
    assert int(fields['gathered']) == gathered, fields
    assert 0 <= int(fields['slowest_rank']) < P, fields
    total, comp, comm = (float(fields[k]) for k in
                          ('t_total', 't_comp_slowest', 't_comm_slowest'))
    assert all(math.isfinite(t) and t >= 0 for t in (total, comp, comm)), fields
    assert total > 0 and comp + comm <= total + max(1e-9, total * 1e-9), fields


# Covers singleton subdomains, two-cell dimensions, uneven partitions,
# non-square Cartesian grids, ordinary interior rectangles and --T.
configs = [(2, 1, ['--steps', '1']), (3, 2, ['--steps', '10']),
           (4, 3, ['--steps', '10']), (5, 4, ['--steps', '10']),
           (8, 6, ['--steps', '11']), (17, 4, ['--T', '0.01'])]
comparisons = functional = invalid = 0
with tempfile.TemporaryDirectory() as folder:
    ref = Path(folder) / 'serial.bin'
    out = Path(folder) / 'mpi.bin'
    for N, P, time_args in configs:
        for case in ('1', '2', 'V'):
            common = ['--case', case, '--N', str(N), '--r', '0.24', *time_args]
            serial = run([heat, *common, '--decomp', 'serial', '--out', str(ref)])
            expected = ref.read_bytes()
            assert len(expected) == (N + 1)**2 * 8
            for decomp in ('strips', 'blocks'):
                for mode in modes:
                    out.unlink(missing_ok=True)
                    cmd = ['mpirun', '--oversubscribe', '--bind-to', 'none', '-np', str(P),
                           heat, *common, '--decomp', decomp, '--halo', mode, '--out', str(out)]
                    fields = run(cmd)
                    check(fields, mode, P, 1)
                    assert fields['decomp'] == decomp and fields['case'] == case
                    assert int(fields['N']) == N
                    for k in ('steps', 'r', 't_final'):
                        assert fields[k] == serial[k], (k, fields, serial)
                    assert out.read_bytes() == expected, (case, N, P, decomp, mode)
                    if case == 'V':
                        for k in ('err_inf', 'err_l2_h'):
                            assert fields[k] == serial[k], (k, fields, serial)
                    comparisons += 1
                    print(f'PASS binary case={case} N={N} P={P} {decomp} {mode}', flush=True)
    # Check default remains blocking, and no-output Case 2 avoids gathering.
    for decomp in ('strips', 'blocks'):
        for mode in modes:
            cmd = ['mpirun', '--oversubscribe', '--bind-to', 'none', '-np', '4', heat,
                   '--case', '2', '--N', '64', '--r', '0.24', '--steps', '10', '--decomp', decomp]
            if mode != 'blocking':
                cmd += ['--halo', mode]
            fields = run(cmd)
            check(fields, mode, 4, 0)
            functional += 1
            print(f'PASS no-output {decomp} {mode}', flush=True)
    for decomp, mode in [('strips', 'invalid'), ('serial', 'overlap'), ('serial', 'nonblocking')]:
        result = subprocess.run([heat, '--case', '2', '--N', '8', '--r', '0.24',
                                 '--steps', '1', '--decomp', decomp, '--halo', mode],
                                capture_output=True, text=True, timeout=15)
        assert result.returncode != 0 and (
            '--halo' in result.stderr or 'halo modes require' in result.stderr), result
        invalid += 1
        print(f'PASS invalid CLI {decomp} {mode}', flush=True)
assert (comparisons, functional, invalid) == (108, 6, 3)
print(f'TOTAL PASSED: {comparisons} binary + {functional} functional + {invalid} invalid CLI = 117/117')
