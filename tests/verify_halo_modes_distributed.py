#!/usr/bin/env python3
"""Distributed regression of all halo modes against the preserved serial baseline."""
import math
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / 'build/heat'
HEAT = ROOT / 'build/halo-opt/heat'
N, STEPS, R = 64, 10, 0.24
MODES = ('blocking', 'nonblocking', 'overlap')
MPI_ARGS = ['mpirun', '--hostfile', str(ROOT / 'hosts'), '--nooversubscribe',
            '--bind-to', 'none', '--mca', 'oob_tcp_if_include', 'tailscale0',
            '--mca', 'btl_tcp_if_include', 'tailscale0', '--mca', 'btl', 'tcp,self',
            '--wdir', str(ROOT), '--tag-output', '--display-map']
WRAPPER = 'printf "BENCH_RANK=%s BENCH_HOST=%s\\n" "$OMPI_COMM_WORLD_RANK" "$(hostname)"; exec "$@"'

# Reuse the actual baseline mapping records rather than guessing rank placement.
mappings = {}
key = None
for line in (ROOT / 'results/predictions/rank_placement.txt').read_text().splitlines():
    header = re.fullmatch(r'placement=(node|slot) P=(\d+)', line.strip())
    if header:
        key = (header[1], int(header[2]))
        mappings[key] = {}
        continue
    match = re.search(r'\[\d+,(\d+)\]<stdout>:(\S+)', line)
    if match and key is not None:
        mappings[key][int(match[1])] = match[2]


def execute(command, mapping=None):
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, timeout=120, cwd=ROOT)
    print(result.stdout, end='', flush=True)
    result.check_returncode()
    if mapping is not None:
        pairs = re.findall(r'BENCH_RANK=(\d+)\s+BENCH_HOST=(\S+)', result.stdout)
        actual = {int(rank): host for rank, host in pairs}
        assert len(pairs) == len(mapping) and actual == mapping, (actual, mapping)
    lines = [line[m.start():] for line in result.stdout.splitlines()
             if (m := re.search(r'\bdecomp=(?:serial|strips|blocks)\b', line))]
    assert len(lines) == 1, lines
    return dict(token.split('=', 1) for token in lines[0].split() if '=' in token)


def main():
    assert BASELINE.is_file() and HEAT.is_file()
    (ROOT / 'tests/output').mkdir(parents=True, exist_ok=True)
    passed = binary = 0
    with tempfile.TemporaryDirectory(dir=ROOT / 'tests/output') as tmp:
        folder = Path(tmp)
        for case in ('1', '2', 'V'):
            common = ['--case', case, '--N', str(N), '--steps', str(STEPS), '--r', str(R)]
            ref = folder / 'reference.bin'
            serial = execute([str(BASELINE), *common, '--decomp', 'serial', '--out', str(ref)])
            expected_bytes = ref.read_bytes()
            assert len(expected_bytes) == (N + 1)**2 * 8
            for P, placement in ((4, 'node'), (10, 'slot')):
                mapping = mappings[placement, P]
                assert len(mapping) == P and len(set(mapping.values())) == 3
                for decomp in ('strips', 'blocks'):
                    for mode in MODES:
                        for output in (True, False):
                            path = folder / 'mpi.bin'
                            path.unlink(missing_ok=True)
                            cmd = [*MPI_ARGS, '--map-by', placement, '-np', str(P),
                                   'bash', '-c', WRAPPER, 'bash', str(HEAT), *common,
                                   '--decomp', decomp, '--halo', mode]
                            if output:
                                cmd += ['--out', str(path)]
                            f = execute(cmd, mapping)
                            assert (f['decomp'], f['halo'], f['case']) == (decomp, mode, case), f
                            assert (int(f['P']), int(f['N']), int(f['steps'])) == (P, N, STEPS), f
                            assert math.isclose(float(f['r']), R) and f['t_final'] == serial['t_final'], f
                            assert int(f['gathered']) == int(output or case == 'V'), f
                            assert 0 <= int(f['slowest_rank']) < P, f
                            total, comp, comm = (float(f[k]) for k in ('t_total', 't_comp_slowest', 't_comm_slowest'))
                            assert all(math.isfinite(t) and t >= 0 for t in (total, comp, comm)), f
                            assert total > 0 and comp + comm <= total + max(1e-9, total * 1e-9), f
                            assert path.exists() == output
                            if output:
                                assert path.read_bytes() == expected_bytes, (case, P, placement, decomp, mode)
                                binary += 1
                            if case == 'V':
                                for k in ('err_inf', 'err_l2_h'):
                                    assert math.isclose(float(f[k]), float(serial[k]), rel_tol=1e-10, abs_tol=1e-14), f
                            passed += 1
                            print(f'PASS [{passed}/72] case={case} P={P} {placement} {decomp} {mode} output={output}', flush=True)
    assert (passed, binary) == (72, 36)
    print('TOTAL PASSED: 36 binary + 36 no-output = 72/72 distributed checks')


if __name__ == '__main__':
    main()
