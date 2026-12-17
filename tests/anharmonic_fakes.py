"""Stand-ins for the xtb binary and dxtb, on a model potential of formaldehyde.

The anharmonic step runs both programs as other processes, and so do these stand-ins:
``fake_tools`` writes an xtb script and a Python whose ``dxtb`` package is this module's
model, so the step, its workers and its saved parts run as they run with the programs.
The model is a Morse term on every atom pair and an out-of-plane term at the carbon, with
its minimum at ``FORMALDEHYDE``. ``FAIL_VARIABLE`` makes a stand-in fail.

    python anharmonic_fakes.py xtb <xtb's arguments>
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Final

import numpy as np
import torch

from aromir.constants import ANGSTROM_PER_BOHR

FAIL_VARIABLE: Final = "AROMIR_FAKE_FAIL"
"""Holds the names of the stand-ins that are to fail ("xtb", "dxtb")."""
SYMBOLS: Final = ("C", "O", "H", "H")
FORMALDEHYDE_ANGSTROM: Final = np.array(
    [[0.0, 0.0, 0.0], [0.0, 0.0, 1.205], [0.0, 0.943, -0.587], [0.0, -0.943, -0.587]]
)
FORMALDEHYDE_BOHR: Final = FORMALDEHYDE_ANGSTROM / ANGSTROM_PER_BOHR
MORSE_DEPTH: Final = 0.2
MORSE_WIDTH: Final = 1.0
OUT_OF_PLANE: Final = 0.0005
XTB_VERSION: Final = "xtb version 6.7.1 (stand-in)"
DXTB_VERSION: Final = "0.4.0-stand-in"


def energy(position: torch.Tensor) -> torch.Tensor:
    """Return the model's energy (hartree) at positions (bohr, N × 3)."""
    reference = torch.tensor(FORMALDEHYDE_BOHR, dtype=position.dtype)
    i, j = torch.triu_indices(len(SYMBOLS), len(SYMBOLS), 1)
    r = (position[i] - position[j]).norm(dim=1)
    r0 = (reference[i] - reference[j]).norm(dim=1)
    morse = MORSE_DEPTH * (1 - torch.exp(-MORSE_WIDTH * (r - r0))) ** 2
    # The triple product written out: torch's det has no second derivative at a singular
    # matrix, which a planar molecule's edges are.
    a, b, c = position[1:] - position[0]
    volume = torch.dot(a, torch.linalg.cross(b, c))
    return morse.sum() + OUT_OF_PLANE * volume**2


def hessian(geometry: np.ndarray) -> np.ndarray:
    """Return the model's Cartesian Hessian (hartree/bohr², 3N × 3N) at a geometry (bohr)."""
    flat = torch.tensor(np.ravel(geometry), dtype=torch.double)
    exact = torch.autograd.functional.hessian(  # type: ignore[no-untyped-call]
        lambda x: energy(x.reshape(-1, 3)), flat
    )
    return np.asarray(exact.numpy(), dtype=float)


def _fail_if_asked(program: str) -> None:
    if program in os.environ.get(FAIL_VARIABLE, "").split(","):
        sys.exit(f"{program} failed, as the test asked")


class AutogradCalculator:
    """dxtb's calculator as the worker calls it, on the model potential."""

    def __init__(self, *_arguments: object, **_options: object) -> None:
        """Take dxtb's arguments and use none of them."""

    def forces(self, position: torch.Tensor, _charge: int) -> torch.Tensor:
        """Return the model's forces at the positions (bohr, N × 3)."""
        (gradient,) = torch.autograd.grad(energy(position), position)
        return -gradient


def xtb(arguments: list[str]) -> int:
    """Answer as the xtb binary does: its version, or the minimum in ``xtbopt.xyz``."""
    _fail_if_asked("xtb")
    if arguments == ["--version"]:
        print(f"      * {XTB_VERSION}")  # noqa: T201  the stand-in's answer
        return 0
    if not Path(arguments[0]).is_file():
        return 1
    lines = [str(len(SYMBOLS)), " energy: 0.0"]
    lines += [
        f"{s} {x:.10f} {y:.10f} {z:.10f}"
        for s, (x, y, z) in zip(SYMBOLS, FORMALDEHYDE_ANGSTROM, strict=True)
    ]
    Path("xtbopt.xyz").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("   * finished run\n normal termination of xtb")  # noqa: T201  the stand-in's answer
    return 0


def fake_tools(folder: Path) -> tuple[Path, Path]:
    """Write the stand-ins into ``folder``; return the xtb script and dxtb's Python."""
    package = folder / "dxtb"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "from anharmonic_fakes import _fail_if_asked\n"
        '_fail_if_asked("dxtb")\n'
        f'__version__ = "{DXTB_VERSION}"\nGFN2_XTB = None\n',
        encoding="utf-8",
    )
    (package / "calculators.py").write_text(
        "from anharmonic_fakes import AutogradCalculator\n", encoding="utf-8"
    )
    here = Path(__file__).resolve()
    path = os.pathsep.join([str(folder), str(here.parent), *sys.path])
    xtb_script = folder / "xtb"
    xtb_script.write_text(
        f'#!/bin/sh\nPYTHONPATH="{path}" exec "{sys.executable}" "{here}" xtb "$@"\n',
        encoding="utf-8",
    )
    # The step starts dxtb's Python isolated (-I), which would ignore PYTHONPATH.
    python = folder / "python"
    python.write_text(
        f'#!/bin/sh\n[ "$1" = "-I" ] && shift\nPYTHONPATH="{path}" exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    for script in (xtb_script, python):
        script.chmod(0o755)
    return xtb_script, python


if __name__ == "__main__":
    if sys.argv[1:2] != ["xtb"]:
        sys.exit("usage: python anharmonic_fakes.py xtb <xtb's arguments>")
    sys.exit(xtb(sys.argv[2:]))
