"""The invariance gate script: its record, its refusals and what it lets raise."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

from aromir import geometry, lowlevel, pipeline, release, response, symmetry, vibrations
from aromir.molecule import Geometry
from aromir.own_spread import Change

from support import SYMMETRIZED, random_hessian, stored_molecule, write_release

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

    def judged(self, molecule: object) -> tuple[object, list[object]]:
        """Judge the molecule as it is, with no image."""
        return molecule, []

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


class MovedBands(Answering):
    """A gate whose every band moved by 1 cm⁻¹."""

    def bands(self, *_: object) -> list[np.ndarray]:
        """Return a seed band and a mean band, both moved."""
        return [np.array([1.0]), np.array([1.0])]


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
    row = gate_script.presentation_row(
        Refusing(), water(gate_script), water(gate_script), IDENTITY, {}
    )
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
        gate_script.presentation_row(
            Answering(), water(gate_script), water(gate_script), IDENTITY, {"inputs": None}
        )


def test_a_nan_band_fails(gate_script: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gate_script.invariance, "gaps", lambda *_: {})
    reference = {"inputs": None, "bands": [np.array([0.0]), np.array([0.0])]}
    row = gate_script.presentation_row(
        NanMean(), water(gate_script), water(gate_script), IDENTITY, reference
    )
    assert row["passed"] is False


def test_a_fault_in_mapping_back_raises(
    gate_script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gate_script.invariance, "gaps", lambda *_: {})
    reference: dict[str, object] = {"inputs": None, "bands": []}
    with pytest.raises(RuntimeError, match="undo"):
        gate_script.presentation_row(
            BrokenUndo(), water(gate_script), water(gate_script), IDENTITY, reference
        )


def test_a_molecule_without_presentations_is_refused(
    gate_script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gate_script, "graph_of", lambda *_: None)
    monkeypatch.setattr(gate_script, "skeleton_symmetries", lambda *_: [])
    monkeypatch.setattr(gate_script, "presentations", lambda *_: [])
    with pytest.raises(SystemExit, match="no presentation"):
        gate_script.check_molecule(Answering(), water(gate_script))


NOISE_BOHR = 3e-4
"""Below the symmetrization's tolerance: every symmetry of benzene is still found."""


@pytest.fixture(scope="module")
def noisy_benzene() -> Geometry:
    exact = geometry.start_from_smiles("c1ccccc1")
    noise = np.random.default_rng(3).uniform(-NOISE_BOHR, NOISE_BOHR, exact.coords_bohr.shape)
    return Geometry(exact.symbols, exact.coords_bohr + noise)


def test_an_image_is_the_same_presented_molecule(
    gate_script: ModuleType, noisy_benzene: Geometry
) -> None:
    exact, maps = symmetry.symmetrized_geometry(noisy_benzene)
    hessian = random_hessian(exact.n_atoms, seed=2)
    order = tuple(int(k) for k in np.random.default_rng(4).permutation(exact.n_atoms))
    turn = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))[0]
    change = Change("listed and turned", "listing", turn, order)
    presented, _ = change.apply(exact, hessian)
    for image in maps:
        seen, _ = gate_script.image_of(change, image).apply(exact, hessian)
        # The maps hold on the centred molecule; the inputs compare centred positions.
        gap = (seen.coords_bohr - seen.coords_bohr.mean(axis=0)) - (
            presented.coords_bohr - presented.coords_bohr.mean(axis=0)
        )
        assert np.abs(gap).max() < 1e-8


def test_inputs_that_differ_under_every_image_differ(
    gate_script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    second = (np.array([1, 0, 2]), np.eye(3))
    accepted = {(1, 0, 2)}
    monkeypatch.setattr(
        gate_script.invariance,
        "gaps",
        lambda _reference, _built, change: {} if change.order in accepted else {"wilson_b": 1.0},
    )
    reference = {"inputs": None, "images": [second]}
    assert gate_script.judged_inputs(reference, None, IDENTITY)[0::2] == ("image", [1, 0, 2])
    accepted.clear()
    verdict, found, image = gate_script.judged_inputs(reference, None, IDENTITY)
    assert (verdict, image) == ("differs", None)
    assert found == {"wilson_b": 1.0}


def test_an_image_whose_bands_moved_fails(
    gate_script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        gate_script.invariance,
        "gaps",
        lambda _reference, _built, change: {} if change.order == (1, 0, 2) else {"wilson_b": 1.0},
    )
    reference = {
        "inputs": None,
        "bands": [np.array([0.0]), np.array([0.0])],
        "images": [(np.array([1, 0, 2]), np.eye(3))],
    }
    molecule = water(gate_script)
    row = gate_script.presentation_row(MovedBands(), molecule, molecule, IDENTITY, reference)
    assert row["input_verdict"] == "image"
    assert row["passed"] is False


def test_a_release_that_reads_molecules_as_they_are_judges_them_so(
    gate_script: ModuleType,
) -> None:
    gate = gate_script.Gate(release.load(release.bundled().parent / "v1.5"))
    molecule = water(gate_script)
    judged, images = gate.judged(molecule)
    assert judged is molecule
    assert images == []


def test_a_symmetrized_release_passes_its_symmetric_copy_with_images(
    gate_script: ModuleType, noisy_benzene: Geometry, tmp_path: Path
) -> None:
    gate = gate_script.Gate(release.load(write_release(tmp_path / "symmetric", inputs=SYMMETRIZED)))
    stored = gate_script.Molecule(
        "benzene", "benzene", "c1ccccc1", noisy_benzene, random_hessian(12, seed=6)
    )
    judged, images = gate.judged(stored)
    exact, _ = symmetry.symmetrized_geometry(noisy_benzene)
    np.testing.assert_allclose(judged.geometry.coords_bohr, exact.coords_bohr, atol=1e-12)
    assert len(images) == 23
    found = gate_script.check_molecule(gate, stored)
    rows = found["presentations"]
    assert found["passed"], [row.get("failing") for row in rows if not row["passed"]]
    assert found["symmetries"] == 24
    assert any(row["input_verdict"] == "image" for row in rows)
    assert "as image)" in gate_script.table([found])


def test_the_gates_bands_are_the_ones_the_pipeline_prints(
    gate_script: ModuleType, noisy_benzene: Geometry, tmp_path: Path
) -> None:
    hessian = random_hessian(noisy_benzene.n_atoms, seed=9)
    loaded = release.load(write_release(tmp_path / "symmetric", inputs=SYMMETRIZED))
    computed = lowlevel.LowLevel(
        energy=-232.0,
        hessian=hessian,
        polar_tensor=np.random.default_rng(10).normal(size=(3, 3 * noisy_benzene.n_atoms)),
        refinement=response.Refinement(1e-9, 1e-9, 0, 0),
        sum_rule_violation=1e-7,
        seconds=1.0,
    )
    molecule, low, _, corrections = pipeline.corrected(noisy_benzene, computed, loaded)
    printed = vibrations.vibrational_modes(low.hessian + corrections.mean, molecule).wavenumbers
    gate = gate_script.Gate(loaded)
    stored = gate_script.Molecule("benzene", "benzene", "c1ccccc1", noisy_benzene, hessian)
    judged, _ = gate.judged(stored)
    judged_mean = gate.bands(judged, None, gate.corrected(stored, None))[-1]
    np.testing.assert_allclose(judged_mean, np.sort(printed), atol=1e-8)


def test_the_gate_averages_a_molecule_once_as_the_pipeline_does(
    gate_script: ModuleType, tmp_path: Path
) -> None:
    stored_biphenyl, _ = stored_molecule("biphenyl")
    noise = np.random.default_rng(1).uniform(-1e-3, 1e-3, stored_biphenyl.coords_bohr.shape)
    biphenyl = Geometry(stored_biphenyl.symbols, stored_biphenyl.coords_bohr + noise)
    hessian = random_hessian(biphenyl.n_atoms, seed=7)
    once, maps = symmetry.symmetrized_geometry(biphenyl)
    _, again = symmetry.symmetrized_geometry(once)
    assert (len(maps), len(again)) == (2, 4)  # a second search finds two maps more
    loaded = release.load(write_release(tmp_path / "symmetric", inputs=SYMMETRIZED))
    gate = gate_script.Gate(loaded)
    stored = gate_script.Molecule("biphenyl", "biphenyl", "", biphenyl, hessian)
    judged, images = gate.judged(stored)
    assert len(images) == 1
    np.testing.assert_allclose(judged.hessian, symmetry.symmetrized_hessian(hessian, maps))
    np.testing.assert_array_equal(
        gate.corrected(stored, None).mean, loaded.corrections(biphenyl, hessian).mean
    )
