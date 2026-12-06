"""The invariance gate script: its record, its refusals and what it lets raise."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

from aromir import release
from aromir.molecule import Geometry
from aromir.own_spread import Change

from support import random_hessian

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import ModuleType

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "invariance_gate.py"
WATER = Geometry(
    ("O", "H", "H"),
    np.array([[0.0, 0.0, 0.2214], [0.0, 1.4304, -0.8857], [0.0, -1.4304, -0.8857]]),
)


@pytest.fixture(scope="module")
def gate_script() -> Iterator[ModuleType]:
    spec = importlib.util.spec_from_file_location("invariance_gate", SCRIPT)
    if spec is None or spec.loader is None:
        msg = f"cannot load {SCRIPT}"
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        for name in (spec.name, "measure_invariance"):
            sys.modules.pop(name, None)
        if str(SCRIPT.parent) in sys.path:
            sys.path.remove(str(SCRIPT.parent))  # the script puts its folder first


def water(gate_script: ModuleType) -> object:
    return gate_script.Molecule("water", "water", "O", WATER, random_hessian(3, seed=1))


class Refusing:
    """A gate whose networks cannot build the presented molecule."""

    def inputs(self, *_: object) -> None:
        """Refuse, as geomeTRIC or torch would."""
        msg = "no inputs"
        raise RuntimeError(msg)

    def bands(self, *_: object) -> list[np.ndarray]:
        """Return no bands."""
        return []


class Answering:
    """A gate that builds and corrects every presentation."""

    def corrected(self, *_: object) -> None:
        """Correct nothing the test looks at."""
        return

    def inputs(self, *_: object) -> None:
        """Build nothing the replaced gauge code will look at."""
        return

    def bands(self, *_: object) -> list[np.ndarray]:
        """Return no bands."""
        return []


class NanMean(Answering):
    """A gate whose seeds' mean band is not a number, after a seed band that did not move."""

    def bands(self, *_: object) -> list[np.ndarray]:
        """Return a seed band and a NaN mean."""
        return [np.array([0.0]), np.array([np.nan])]


class BrokenUndo(Answering):
    """A gate whose mapping back is faulty."""

    def bands(self, *_: object) -> list[np.ndarray]:
        """Fail as a fault in ``change.undo`` would."""
        msg = "undo broke"
        raise RuntimeError(msg)


IDENTITY = Change("identity", "rotation", np.eye(3), (0, 1, 2))


def test_the_record_names_each_seeds_tensor_hash(gate_script: ModuleType) -> None:
    loaded = release.load(release.bundled())
    record = gate_script.record_of(gate_script.Gate(loaded), [])
    assert record["tensor_sha256"] == loaded.seed_sha256
    assert all(len(sha) == 64 for sha in record["tensor_sha256"].values())


def test_a_presentation_the_networks_cannot_build_is_a_refused_row(gate_script: ModuleType) -> None:
    row = gate_script.presentation_row(Refusing(), water(gate_script), IDENTITY, {})
    assert row["refused"] == "RuntimeError: no inputs"
    assert row["passed"] is False


def test_a_fault_in_the_gauge_code_raises(
    gate_script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: object) -> None:
        msg = "shapes do not broadcast"
        raise ValueError(msg)

    monkeypatch.setattr(gate_script.invariance, "gaps", broken)
    with pytest.raises(ValueError, match="broadcast"):
        gate_script.presentation_row(Answering(), water(gate_script), IDENTITY, {"inputs": None})


def test_a_nan_band_fails(gate_script: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gate_script.invariance, "gaps", lambda *_: {})
    reference = {"inputs": None, "bands": [np.array([0.0]), np.array([0.0])]}
    row = gate_script.presentation_row(NanMean(), water(gate_script), IDENTITY, reference)
    assert row["passed"] is False


def test_a_fault_in_mapping_back_raises(
    gate_script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gate_script.invariance, "gaps", lambda *_: {})
    reference: dict[str, object] = {"inputs": None, "bands": []}
    with pytest.raises(RuntimeError, match="undo"):
        gate_script.presentation_row(BrokenUndo(), water(gate_script), IDENTITY, reference)


def test_a_molecule_without_presentations_is_refused(
    gate_script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gate_script, "graph_of", lambda *_: None)
    monkeypatch.setattr(gate_script, "skeleton_symmetries", lambda *_: [])
    monkeypatch.setattr(gate_script, "presentations", lambda *_: [])
    with pytest.raises(SystemExit, match="no presentation"):
        gate_script.check_molecule(Answering(), water(gate_script))
