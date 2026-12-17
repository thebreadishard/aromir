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
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, TextIO

import numpy as np

from aromir import records
from aromir.anharmonic import dxtb_worker, qff
from aromir.constants import ANGSTROM_PER_BOHR
from aromir.errors import AromirError

if TYPE_CHECKING:
    from collections.abc import Callable

    from aromir.molecule import FloatArray

XTB_VARIABLE: Final = "AROMIR_XTB"
DXTB_VARIABLE: Final = "AROMIR_DXTB_PYTHON"
XTB_ACCURACY: Final = "0.01"
"""xtb's --acc: the SCC and integral accuracy of the optimisation."""
MINIMUM_FILE: Final = "xtb_minimum.json"
DISPLACEMENTS_FILE: Final = "displacements.json"
HESSIANS_FOLDER: Final = "hessians"
JOB_FILE: Final = "job.json"
SAME_GEOMETRY_BOHR: Final = 1e-9
"""A saved Hessian belongs to a geometry when no coordinate differs by more than this."""
_TIMEOUT_S: Final = 120
_POLL_S: Final = 1.0
_STOP_S: Final = 10.0
"""How long a worker asked to stop may take before it is killed."""


class FieldError(AromirError):
    """The xtb binary or dxtb failed, or a saved step does not belong to this run."""


@dataclass(frozen=True)
class Tools:
    """The two programs the force field needs, and what they said of their versions."""

    xtb: Path
    dxtb_python: Path
    xtb_version: str
    dxtb_version: str


def _run(
    command: list[str],
    *,
    timeout: float | None = None,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a program the user named; one that cannot start or does not answer is a FieldError."""
    try:
        return subprocess.run(  # noqa: S603  a program the user named
            command, capture_output=True, text=True, check=False, timeout=timeout, cwd=cwd, env=env
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        msg = f"{command[0]} cannot be run: {error}"
        raise FieldError(msg) from error


def _version_of_xtb(xtb: Path) -> str:
    done = _run([str(xtb), "--version"], timeout=_TIMEOUT_S)
    line = next((x for x in done.stdout.splitlines() if "xtb version" in x), "")
    if done.returncode != 0 or not line:
        msg = f"{xtb} --version did not say an xtb version (exit {done.returncode})"
        raise FieldError(msg)
    return line.strip(" *")


def _version_of_dxtb(python: Path) -> str:
    done = _run([str(python), "-I", dxtb_worker.__file__, "check"], timeout=_TIMEOUT_S)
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


def _optimise(
    tools: Tools, symbols: tuple[str, ...], start: FloatArray, threads: int, log: TextIO
) -> FloatArray:
    """Return the GFN2-xTB minimum from a start geometry (bohr, N × 3)."""
    with tempfile.TemporaryDirectory(prefix="aromir_xtb_") as work:
        folder = Path(work)
        _write_xyz(folder / "in.xyz", symbols, start)
        environment = {
            **os.environ,
            "OMP_STACKSIZE": os.environ.get("OMP_STACKSIZE", "1G"),
            "OMP_NUM_THREADS": str(threads),
        }
        done = _run(
            [str(tools.xtb), "in.xyz", "--gfn", "2", "--acc", XTB_ACCURACY, "--opt", "extreme"],
            cwd=folder,
            env=environment,
        )
        log.write(done.stdout[-4000:])
        if done.returncode != 0 or "normal termination of xtb" not in done.stdout + done.stderr:
            msg = (
                f"the xtb optimisation failed (exit {done.returncode}): "
                f"{done.stderr.strip()[-300:]}"
            )
            raise FieldError(msg)
        return _read_xyz(folder / "xtbopt.xyz", symbols)


def _same_geometry(kept: FloatArray, geometry: FloatArray) -> bool:
    return bool(
        kept.shape == geometry.shape and np.abs(kept - geometry).max() <= SAME_GEOMETRY_BOHR
    )


def _saved_minimum(folder: Path, start: FloatArray, xtb_version: str) -> FloatArray | None:
    path = folder / MINIMUM_FILE
    if not path.is_file():
        return None
    saved = json.loads(path.read_text(encoding="utf-8"))
    if not _same_geometry(np.asarray(saved["from_bohr"], dtype=float), start):
        msg = f"{path} is the xtb minimum of another start geometry"
        raise FieldError(msg)
    if (saved["xtb"], saved["accuracy"]) != (xtb_version, XTB_ACCURACY):
        msg = (
            f"{path} was found by {saved['xtb']} at --acc {saved['accuracy']}, not by "
            f"{xtb_version} at --acc {XTB_ACCURACY}"
        )
        raise FieldError(msg)
    return np.asarray(saved["minimum_bohr"], dtype=float)


def minimum(
    tools: Tools,
    symbols: tuple[str, ...],
    start: FloatArray,
    folder: Path,
    threads: int,
    log: TextIO,
) -> FloatArray:
    """Return the GFN2-xTB minimum from the B3LYP one, computed once and kept in ``folder``."""
    saved = _saved_minimum(folder, start, tools.xtb_version)
    if saved is not None:
        return saved
    found = _optimise(tools, symbols, start, threads, log)
    records.write_json(
        folder / MINIMUM_FILE,
        {
            "from_bohr": start.tolist(),
            "minimum_bohr": found.tolist(),
            "xtb": tools.xtb_version,
            "accuracy": XTB_ACCURACY,
        },
    )
    return found


def fixed_geometries(
    folder: Path, reference: FloatArray, make: Callable[[], dict[str, FloatArray]]
) -> dict[str, FloatArray]:
    """Return the displaced geometries, made once and then read back from ``folder``.

    Made anew on a resumed run, the modes inside a degenerate pair would be whatever basis
    the eigensolver returns there this time, and every Hessian along them another geometry's.
    """
    path = folder / DISPLACEMENTS_FILE
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if not _same_geometry(np.asarray(saved["reference_bohr"], dtype=float), reference):
            msg = f"{path} holds the displacements around another reference geometry"
            raise FieldError(msg)
        return {name: np.asarray(x, dtype=float) for name, x in saved["geometries"].items()}
    made = make()
    records.write_json(
        path,
        {
            "reference_bohr": reference.tolist(),
            "geometries": {name: np.asarray(x).tolist() for name, x in made.items()},
        },
    )
    return made


def saved_hessians(folder: Path) -> int:
    """Return how many Hessians ``folder`` holds already."""
    return len(list((folder / HESSIANS_FOLDER).glob("*.json")))


def _saved(path: Path, geometry: FloatArray, dxtb_version: str) -> qff.HessianRecord:
    stored = json.loads(path.read_text(encoding="utf-8"))
    kept = np.asarray(stored["geometry"], dtype=float)
    if not _same_geometry(kept, geometry):
        msg = f"{path} holds the Hessian of another geometry"
        raise FieldError(msg)
    if stored["method"] != dxtb_worker.METHOD or not dxtb_version.startswith(
        f"dxtb {stored['dxtb']},"
    ):
        msg = (
            f"{path} was made by dxtb {stored['dxtb']} ({stored['method']}), not by "
            f"{dxtb_version} ({dxtb_worker.METHOD})"
        )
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
        FieldError: A worker failed, or a saved Hessian is another geometry's or another
            program's.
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
    return [_saved(out / f"{name}.json", flat[name], tools.dxtb_version) for name in sorted(flat)]


def _run_workers(
    tools: Tools, job: Path, out: Path, processes: tuple[int, int], log_file: Path
) -> None:
    count, threads = processes
    environment = {**os.environ, "OMP_NUM_THREADS": str(threads), "PYTHONUNBUFFERED": "1"}
    running: list[subprocess.Popen[bytes]] = []
    with log_file.open("a", encoding="utf-8") as log:
        try:
            for shard in range(count):
                command = [str(tools.dxtb_python), "-I", dxtb_worker.__file__, "hessians"]
                running.append(
                    subprocess.Popen(  # noqa: S603  a program the user named
                        [*command, str(job), str(out), str(shard), str(count)],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=environment,
                    )
                )
            codes = _until_done_or_failed(running)
        except OSError as error:
            msg = f"{tools.dxtb_python} cannot be run: {error}"
            raise FieldError(msg) from error
        finally:
            # a worker left running would go on writing into a folder nobody reads
            for process in running:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=_STOP_S)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
    if any(code != 0 for code in codes):
        msg = (
            f"a dxtb worker failed (exit codes {codes}; None: stopped when another failed); "
            f"its output is in {log_file}"
        )
        raise FieldError(msg)


def _until_done_or_failed(running: list[subprocess.Popen[bytes]]) -> list[int | None]:
    """Return the workers' exit codes once all have ended or one has failed."""
    while True:
        codes = [process.poll() for process in running]
        if all(code is not None for code in codes) or any(code for code in codes):
            return codes
        time.sleep(_POLL_S)
