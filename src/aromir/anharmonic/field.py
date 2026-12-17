"""A molecule's GFN2-xTB quartic force field, computed by the xtb binary and by dxtb.

Three steps, each kept in the result folder as it ends, so a run that is stopped takes up
where it was:

1. the GFN2-xTB minimum, by the xtb binary (``--opt extreme``) from the B3LYP minimum;
2. dxtb's Hessian there (``dxtb_worker.py``), and its harmonic analysis;
3. dxtb's Hessian at ±0.10 along every mode, in ``processes`` worker processes.

xtb and dxtb are not aromir's dependencies: they are found as ``AROMIR_XTB`` (or ``xtb``
on the path) and ``AROMIR_DXTB_PYTHON``, a Python that imports dxtb, and both are asked
before the first quantum-chemistry step (``tools``), so a run that cannot finish is
refused before it starts.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, TextIO

import numpy as np

from aromir import records
from aromir.anharmonic import dxtb_worker, qff
from aromir.constants import ANGSTROM_PER_BOHR
from aromir.errors import AromirError

if TYPE_CHECKING:
    from aromir.molecule import FloatArray

XTB_VARIABLE: Final = "AROMIR_XTB"
DXTB_VARIABLE: Final = "AROMIR_DXTB_PYTHON"
XTB_ACCURACY: Final = "0.01"
"""xtb's --acc: the SCC and integral accuracy of the optimisation."""
MINIMUM_FILE: Final = "xtb_minimum.json"
HESSIANS_FOLDER: Final = "hessians"
JOB_FILE: Final = "job.json"
SAME_GEOMETRY_BOHR: Final = 1e-9
"""A saved Hessian belongs to a geometry when no coordinate differs by more than this."""
_TIMEOUT_S: Final = 120


class FieldError(AromirError):
    """The xtb binary or dxtb failed, or a saved step does not belong to this run."""


@dataclass(frozen=True)
class Tools:
    """The two programs the force field needs, and what they said of their versions."""

    xtb: Path
    dxtb_python: Path
    xtb_version: str
    dxtb_version: str


def _version_of_xtb(xtb: Path) -> str:
    done = subprocess.run(  # noqa: S603  a program the user named
        [str(xtb), "--version"], capture_output=True, text=True, timeout=_TIMEOUT_S, check=False
    )
    line = next((x for x in done.stdout.splitlines() if "xtb version" in x), "")
    if done.returncode != 0 or not line:
        msg = f"{xtb} --version did not say an xtb version (exit {done.returncode})"
        raise FieldError(msg)
    return line.strip(" *")


def _version_of_dxtb(python: Path) -> str:
    done = subprocess.run(  # noqa: S603  a program the user named
        [str(python), "-I", dxtb_worker.__file__, "check"],
        capture_output=True,
        text=True,
        timeout=_TIMEOUT_S,
        check=False,
    )
    if done.returncode != 0:
        msg = f"{python} cannot run dxtb: {(done.stderr or done.stdout).strip()[-300:]}"
        raise FieldError(msg)
    return done.stdout.strip()


def tools() -> Tools:
    """Return the xtb binary and dxtb's Python, each asked for its version.

    Raises:
        FieldError: Either is missing or does not run; the message says which variable
            names it.
    """
    named_xtb = os.environ.get(XTB_VARIABLE) or shutil.which("xtb")
    named_dxtb = os.environ.get(DXTB_VARIABLE)
    missing = []
    if not named_xtb:
        missing.append(f"no xtb binary: set {XTB_VARIABLE} or put xtb on the path")
    if not named_dxtb:
        missing.append(f"no Python with dxtb: set {DXTB_VARIABLE}")
    if missing:
        raise FieldError("; ".join(missing))
    xtb, python = Path(str(named_xtb)), Path(str(named_dxtb))
    return Tools(xtb, python, _version_of_xtb(xtb), _version_of_dxtb(python))


def children_peak_mb() -> float | None:
    """Return the largest resident memory a finished child process reached, in MB.

    The children are xtb and the dxtb workers; None where the system does not say (Windows).
    """
    if sys.platform == "win32":
        return None
    import resource  # noqa: PLC0415  not on Windows

    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    # getrusage says kilobytes on Linux and bytes on macOS
    return round(peak / (1024**2 if sys.platform == "darwin" else 1024), 1)


def _write_xyz(path: Path, symbols: tuple[str, ...], geometry: FloatArray) -> None:
    lines = [str(len(symbols)), ""]
    angstrom = np.asarray(geometry, dtype=float).reshape(-1, 3) * ANGSTROM_PER_BOHR
    lines += [
        f"{s} {x:.10f} {y:.10f} {z:.10f}" for s, (x, y, z) in zip(symbols, angstrom, strict=True)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _read_xyz(path: Path, symbols: tuple[str, ...]) -> FloatArray:
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = [line.split() for line in lines[2 : 2 + int(lines[0])]]
    if tuple(r[0] for r in rows) != symbols:
        msg = f"xtb returned the atoms as {[r[0] for r in rows]}, not as given"
        raise FieldError(msg)
    angstrom: FloatArray = np.array([[float(v) for v in r[1:4]] for r in rows])
    return angstrom / ANGSTROM_PER_BOHR


def _optimise(tools: Tools, symbols: tuple[str, ...], start: FloatArray, log: TextIO) -> FloatArray:
    """Return the GFN2-xTB minimum from a start geometry (bohr, N × 3)."""
    with tempfile.TemporaryDirectory(prefix="aromir_xtb_") as work:
        folder = Path(work)
        _write_xyz(folder / "in.xyz", symbols, start)
        environment = {**os.environ, "OMP_STACKSIZE": os.environ.get("OMP_STACKSIZE", "1G")}
        done = subprocess.run(  # noqa: S603  a program the user named
            [str(tools.xtb), "in.xyz", "--gfn", "2", "--acc", XTB_ACCURACY, "--opt", "extreme"],
            cwd=folder,
            capture_output=True,
            text=True,
            env=environment,
            check=False,
        )
        log.write(done.stdout[-4000:])
        if done.returncode != 0 or "normal termination of xtb" not in done.stdout + done.stderr:
            msg = (
                f"the xtb optimisation failed (exit {done.returncode}): "
                f"{done.stderr.strip()[-300:]}"
            )
            raise FieldError(msg)
        return _read_xyz(folder / "xtbopt.xyz", symbols)


def _saved_minimum(folder: Path, start: FloatArray) -> FloatArray | None:
    path = folder / MINIMUM_FILE
    if not path.is_file():
        return None
    saved = json.loads(path.read_text(encoding="utf-8"))
    if np.abs(np.asarray(saved["from_bohr"]) - start).max() > SAME_GEOMETRY_BOHR:
        msg = f"{path} is the xtb minimum of another start geometry"
        raise FieldError(msg)
    return np.asarray(saved["minimum_bohr"], dtype=float)


def minimum(
    tools: Tools, symbols: tuple[str, ...], start: FloatArray, folder: Path, log: TextIO
) -> FloatArray:
    """Return the GFN2-xTB minimum from the B3LYP one, computed once and kept in ``folder``."""
    saved = _saved_minimum(folder, start)
    if saved is not None:
        return saved
    found = _optimise(tools, symbols, start, log)
    records.write_json(
        folder / MINIMUM_FILE, {"from_bohr": start.tolist(), "minimum_bohr": found.tolist()}
    )
    return found


def _saved(path: Path, geometry: FloatArray) -> qff.HessianRecord:
    stored = json.loads(path.read_text(encoding="utf-8"))
    kept = np.asarray(stored["geometry"], dtype=float)
    if kept.shape != geometry.shape or np.abs(kept - geometry).max() > SAME_GEOMETRY_BOHR:
        msg = f"{path} holds the Hessian of another geometry"
        raise FieldError(msg)
    n = geometry.size
    return qff.HessianRecord(
        path.stem, kept, np.asarray(stored["hessian"], dtype=float).reshape(n, n)
    )


def hessians(
    tools: Tools,
    symbols: tuple[str, ...],
    geometries: dict[str, FloatArray],
    folder: Path,
    processes: tuple[int, int],
) -> list[qff.HessianRecord]:
    """Return dxtb's Hessian at every geometry, computing those ``folder`` does not hold.

    ``processes`` is (worker processes, threads each). The records come sorted by name.

    Raises:
        FieldError: A worker failed, or a saved Hessian is another geometry's.
    """
    out = folder / HESSIANS_FOLDER
    out.mkdir(parents=True, exist_ok=True)
    flat = {name: np.asarray(x, dtype=float).ravel() for name, x in geometries.items()}
    todo = sorted(name for name in flat if not (out / f"{name}.json").is_file())
    if todo:
        job = folder / JOB_FILE
        records.write_json(
            job, {"symbols": list(symbols), "geometries": {n: flat[n].tolist() for n in todo}}
        )
        _run_workers(tools, job, out, processes, folder / "dxtb.log")
    return [_saved(out / f"{name}.json", flat[name]) for name in sorted(flat)]


def _run_workers(
    tools: Tools, job: Path, out: Path, processes: tuple[int, int], log_file: Path
) -> None:
    count, threads = processes
    environment = {**os.environ, "OMP_NUM_THREADS": str(threads), "PYTHONUNBUFFERED": "1"}
    with log_file.open("a", encoding="utf-8") as log:
        running = [
            subprocess.Popen(  # noqa: S603  a program the user named
                [
                    str(tools.dxtb_python),
                    "-I",
                    dxtb_worker.__file__,
                    "hessians",
                    str(job),
                    str(out),
                    str(shard),
                    str(count),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
            )
            for shard in range(count)
        ]
        codes = [process.wait() for process in running]
    if any(codes):
        msg = f"a dxtb worker failed (exit codes {codes}); its output is in {log_file}"
        raise FieldError(msg)
