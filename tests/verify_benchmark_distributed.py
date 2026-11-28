#!/usr/bin/env python3

import math
import subprocess
import tempfile

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEAT = ROOT / "build" / "heat"

N = 64
STEPS = 10
R = 0.24

MPI_ARGS = [
    "mpirun",
    "--hostfile", str(ROOT / "hosts"),
    "--nooversubscribe",
    "--bind-to", "none",
    "--mca", "oob_tcp_if_include", "tailscale0",
    "--mca", "btl_tcp_if_include", "tailscale0",
    "--mca", "btl", "tcp,self",
    "--wdir", str(ROOT)
]

def execute(command):
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=120
    )

    print(result.stdout, end="", flush=True)
    result.check_returncode()

    lines = [
        line for line in result.stdout.splitlines()
        if line.startswith("decomp=")
    ]

    assert len(lines) == 1

    return dict(
        token.split("=", 1)
        for token in lines[0].split()
        if "=" in token
    )


passed = 0

with tempfile.TemporaryDirectory(
    dir=ROOT / "tests" / "output"
) as folder:

    folder = Path(folder)

    for case in ["1", "2", "V"]:

        reference = folder / f"serial_{case}.bin"

        common = [
            "--case", case,
            "--N", str(N),
            "--steps", str(STEPS),
            "--r", str(R)
        ]

        serial = execute([
            str(HEAT),
            *common,
            "--decomp", "serial",
            "--out", str(reference)
        ])

        for decomp in ["strips", "blocks"]:

            for P, placement in [
                (4, "node"),
                (10, "slot")
            ]:

                for output in [False, True]:

                    path = folder / (
                        f"{decomp}_{case}_{P}_{output}.bin"
                    )

                    command = [
                        *MPI_ARGS,
                        "--map-by", placement,
                        "-np", str(P),
                        "--display-map",
                        str(HEAT),
                        *common,
                        "--decomp", decomp
                    ]

                    if output:
                        command += ["--out", str(path)]

                    fields = execute(command)

                    assert fields["decomp"] == decomp
                    assert fields["case"] == case
                    assert int(fields["P"]) == P
                    assert int(fields["N"]) == N
                    assert int(fields["steps"]) == STEPS
                    assert math.isclose(float(fields["r"]), R)

                    expected = int(
                        output or case == "V"
                    )

                    assert int(fields["gathered"]) == expected

                    rank = int(fields["slowest_rank"])
                    assert 0 <= rank < P

                    total = float(fields["t_total"])
                    comp = float(fields["t_comp_slowest"])
                    comm = float(fields["t_comm_slowest"])

                    assert all(
                        math.isfinite(t) and t >= 0
                        for t in [total, comp, comm]
                    )

                    assert total > 0

                    assert comp + comm <= (
                        total + max(1e-9, total * 1e-9)
                    )

                    assert path.exists() == output

                    if output:
                        assert path.read_bytes() == (
                            reference.read_bytes()
                        )

                    if case == "V":
                        for key in ["err_inf", "err_l2_h"]:
                            assert math.isclose(
                                float(fields[key]),
                                float(serial[key]),
                                rel_tol=1e-10,
                                abs_tol=1e-14
                            )

                    passed += 1

                    print(
                        f"PASS [{passed}/24]: "
                        f"{decomp} case={case} "
                        f"P={P} placement={placement} "
                        f"output={output} "
                        f"gathered={expected} "
                        f"comm_share={100 * comm / total:.2f}%",
                        flush=True
                    )

print(f"\nTOTAL PASSED: {passed}/24")
assert passed == 24
