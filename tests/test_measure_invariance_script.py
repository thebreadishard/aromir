"""scripts/measure_invariance.py reads a molecule as ``aromir spectrum`` prints it."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

from aromir import geometry, release, symmetry, vibrations

from support import SYMMETRIZED, random_hessian, write_release

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import ModuleType

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "measure_invariance.py"


@pytest.fixture(scope="module")
def script() -> Iterator[ModuleType]:
    spec = importlib.util.spec_from_file_location("measure_invariance", SCRIPT)
    if spec is None or spec.loader is None:
        msg = f"cannot load {SCRIPT}"
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        del sys.modules[spec.name]


@pytest.mark.parametrize("settings", ["computed", "symmetrized"])
def test_the_bands_are_those_of_the_printed_molecule(
    script: ModuleType, tmp_path: Path, settings: str
) -> None:
    inputs = SYMMETRIZED if settings == "symmetrized" else None
    loaded = release.load(write_release(tmp_path, inputs=inputs))
    stored = geometry.start_from_smiles("c1ccccc1")
    hessian = random_hessian(stored.n_atoms, seed=7)
    answer = loaded.corrections(stored, hessian).mean
    shown, shown_hessian = (
        symmetry.symmetrized_molecule(stored, hessian) if inputs else (stored, hessian)
    )
    expected = vibrations.vibrational_modes(shown_hessian + answer, shown).wavenumbers
    np.testing.assert_allclose(script.corrected(loaded, stored, hessian), expected, atol=1e-9)
