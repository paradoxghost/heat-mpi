#!/usr/bin/env python3

import subprocess
import tempfile
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEAT = ROOT / "build" / "heat"

passed = 0

with tempfile.TemporaryDirectory() as folder:
    for decomp in ["strips", "blocks"]:
        for case in ["1", "2", "V"]:
            for output in [False, True]:

                path = Path(folder) / "field.bin"

                if path.exists():
                    path.unlink()

                cmd = [
                    "mpirun", "-np", "4",
                    "--bind-to", "none",
                    str(HEAT),
                    "--case", case,
                    "--N", "64",
                    "--r", "0.2",
                    "--steps", "10",
                    "--decomp", decomp
                ]

                if output:
                    cmd += ["--out", str(path)]

                result = subprocess.check_output(
                    cmd, text=True, timeout=30
                ).strip()

                fields = dict(
                    item.split("=", 1)
                    for item in result.split()
                    if "=" in item
                )

                expected = int(output or case == "V")

                assert int(fields["gathered"]) == expected
                assert 0 <= int(fields["slowest_rank"]) < 4

                total = float(fields["t_total"])
                comp = float(fields["t_comp_slowest"])
                comm = float(fields["t_comm_slowest"])

                assert all(
                    math.isfinite(t) and t >= 0
                    for t in [total, comp, comm]
                )

                assert total > 0
                assert comp + comm <= total + 1e-9
                assert path.exists() == output

                if output:
                    assert path.stat().st_size == 65 * 65 * 8

                if case == "V":
                    assert math.isfinite(float(fields["err_inf"]))
                    assert math.isfinite(float(fields["err_l2_h"]))

                passed += 1

                print(
                    f"PASS: {decomp} case={case} "
                    f"output={output} gathered={expected} "
                    f"comm_share={100 * comm / total:.2f}%"
                )

print(f"TOTAL PASSED: {passed}/12")
assert passed == 12
