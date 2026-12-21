"""GFN2-xTB Hessians by dxtb, run in dxtb's own Python environment.

This file imports nothing from aromir: aromir starts it by its path with the Python that
holds dxtb (``AROMIR_DXTB_PYTHON``), because dxtb 0.4.0 needs numpy 1 and a torch of its
own, which aromir's environment need not have.

    python dxtb_worker.py check
    python dxtb_worker.py hessians <job.json> <out folder> <shard> <shards>

A job names the elements and, by name, the geometries (bohr, flat). Each geometry of this
shard (its index in the sorted names modulo ``shards``) whose ``<name>.json`` is not in the
out folder gets its Hessian, written through a temporary file, and one progress line.

Each Hessian is central differences of dxtb's exact autograd forces at FD_STEP bohr,
symmetrised: the xtb binary's own Hessian is projected for translations and rotations and
unusable away from a minimum. Every force call uses a fresh calculator, because a second
call on one calculator returned a wrong gradient in dxtb 0.4.0 (fixed in dxtb's main
branch by pull request 278, in no release yet). GFN2 needs the libcint integral driver and
the autograd calculator: dxtb 0.4.0 has no analytic GFN2 gradient.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

FD_STEP = 1e-3
"""Bohr: the central differences' step on exact forces (truncation about 1e-6 relative)."""
ATOMIC_NUMBERS = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "P": 15, "S": 16, "Cl": 17}
OPTIONS = {
    "maxiter": 200,
    "mixer": "anderson",
    "scf_mode": "full",
    "verbosity": 0,
    "f_atol": 1e-10,
    "x_atol": 1e-10,
    "int_driver": "libcint",
}
METHOD = "central differences of dxtb's autograd forces, step 1e-3 bohr, symmetrised"


def _gradient(symbols: list[str], geometry: np.ndarray) -> np.ndarray:
    import torch  # noqa: PLC0415  dxtb's environment only
    from dxtb import GFN2_XTB  # noqa: PLC0415
    from dxtb.calculators import AutogradCalculator  # noqa: PLC0415

    options: dict[str, Any] = {"dtype": torch.double, "device": torch.device("cpu")}
    numbers = torch.tensor([ATOMIC_NUMBERS[s] for s in symbols])
    calculator = AutogradCalculator(numbers, GFN2_XTB, opts=OPTIONS, **options)
    position = torch.tensor(geometry.reshape(-1, 3), **options).requires_grad_(True)  # noqa: FBT003
    forces = calculator.forces(position, 0)
    return np.asarray(-forces.detach().numpy().reshape(-1), dtype=float)


def hessian(symbols: list[str], geometry: np.ndarray) -> np.ndarray:
    """Return the Cartesian Hessian (hartree/bohr², 3N × 3N) at a geometry (bohr, flat)."""
    x = np.asarray(geometry, dtype=float).reshape(-1)
    out = np.zeros((x.size, x.size))
    for k in range(x.size):
        plus, minus = x.copy(), x.copy()
        plus[k] += FD_STEP
        minus[k] -= FD_STEP
        out[:, k] = (_gradient(symbols, plus) - _gradient(symbols, minus)) / (2 * FD_STEP)
    return 0.5 * (out + out.T)


def _write(path: Path, record: dict[str, Any]) -> None:
    # a name of this process's own: a worker of a stopped run may still be writing
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(record), encoding="utf-8")
    os.replace(temporary, path)  # noqa: PTH105  the atomic move


def hessians(job_file: Path, out: Path, shard: int, shards: int) -> None:
    """Compute this shard's Hessians of a job that are not in ``out`` yet."""
    import dxtb  # noqa: PLC0415  dxtb's environment only

    job = json.loads(job_file.read_text(encoding="utf-8"))
    names = sorted(job["geometries"])
    mine = [name for i, name in enumerate(names) if i % shards == shard]
    todo = [name for name in mine if not (out / f"{name}.json").is_file()]
    for k, name in enumerate(todo, 1):
        started = time.monotonic()
        geometry = np.asarray(job["geometries"][name], dtype=float)
        record = {
            "name": name,
            "symbols": job["symbols"],
            "geometry": geometry.tolist(),
            "hessian": hessian(job["symbols"], geometry).reshape(-1).tolist(),
            "method": METHOD,
            "dxtb": dxtb.__version__,
        }
        _write(out / f"{name}.json", record)
        seconds = time.monotonic() - started
        print(f"hessian {k}/{len(todo)} of shard {shard}: {name} in {seconds:.1f} s", flush=True)  # noqa: T201  the worker reports on standard output


def check() -> None:
    """Print the versions of dxtb and torch, or fail if they do not import."""
    import dxtb  # noqa: PLC0415  dxtb's environment only
    import torch  # noqa: PLC0415

    print(f"dxtb {dxtb.__version__}, torch {torch.__version__}, numpy {np.__version__}", flush=True)  # noqa: T201  the answer


def main(argv: list[str]) -> int:
    """Run the worker's command; return its exit code."""
    if argv[:1] == ["check"]:
        check()
        return 0
    if len(argv) == 5 and argv[0] == "hessians":
        hessians(Path(argv[1]), Path(argv[2]), int(argv[3]), int(argv[4]))
        return 0
    print(__doc__, file=sys.stderr)  # noqa: T201  the usage
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
