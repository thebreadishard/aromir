"""Phosphorus: an element slot by the networks' recipe, and a gate by their training set."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from aromir import admission, evaluation, geometry, pipeline, release
from aromir.anharmonic import dxtb_worker
from aromir.anharmonic import step as anharmonic_step
from aromir.constants import ADMITTED_ELEMENTS, ANGSTROM_PER_BOHR, ELEMENTS
from aromir.errors import RefusedError
from aromir.molecule import Geometry
from aromir.network import graph, pattern, primitives
from aromir.network.primitives import PrimitiveSettings

from support import write_release

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

WITHOUT = PrimitiveSettings(angle_choice="canonical_spatial", dihedral_encoding="cos")
WITH = WITHOUT.model_copy(update={"phosphorus": True})
PHOSPHININE = "c1ccpcc1"


def _features(smiles: str, settings: PrimitiveSettings) -> NDArray[np.float32]:
    built = primitives.build(geometry.start_from_smiles(smiles), settings)
    force = np.eye(len(built.internals))
    return pattern.build(built, force, "f", settings).features


def _methylphosphine() -> Geometry:
    """P-C 1.86 Å: bonded only when phosphorus has its own radius."""
    symbols = ("P", "C", "H", "H", "H", "H", "H")
    angstrom = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.86, 0.0, 0.0],
            [-0.55, 1.30, 0.20],
            [-0.55, -0.65, 1.15],
            [2.25, 1.02, 0.0],
            [2.25, -0.51, 0.88],
            [2.25, -0.51, -0.88],
        ]
    )
    return Geometry(symbols, angstrom / ANGSTROM_PER_BOHR)


@pytest.mark.parametrize("encoding", ["raw", "cos", "cossin"])
def test_the_setting_adds_one_slot_to_each_half_of_a_pair(encoding: str) -> None:
    without = PrimitiveSettings.model_validate({"dihedral_encoding": encoding})
    with_slot = without.model_copy(update={"phosphorus": True})
    assert pattern.n_pair_features(with_slot) == pattern.n_pair_features(without) + 2
    assert pattern.feature_elements(without) == pattern.FEATURE_ELEMENTS
    assert pattern.feature_elements(with_slot) == (*pattern.FEATURE_ELEMENTS, "P")


def test_networks_without_the_setting_read_what_they_read_before() -> None:
    assert not PrimitiveSettings().phosphorus
    assert pattern.n_pair_features(PrimitiveSettings()) == 66
    assert pattern.n_pair_features(PrimitiveSettings(dihedral_encoding="cossin")) == 68


def test_the_slot_is_empty_and_all_else_the_same_on_a_molecule_without_phosphorus() -> None:
    before, after = (_features("Sc1ccncc1", settings) for settings in (WITHOUT, WITH))
    slot = len(primitives.PRIMITIVE_KINDS) + len(pattern.FEATURE_ELEMENTS)
    half = (after.shape[1] - pattern.N_PAIR_EXTRAS) // 2
    assert not after[:, [slot, half + slot]].any()
    np.testing.assert_array_equal(np.delete(after, [slot, half + slot], axis=1), before)


def test_phosphinine_fills_the_slot() -> None:
    built = primitives.build(geometry.start_from_smiles(PHOSPHININE), WITH)
    symbols = built.built_on.symbols
    held = pattern.build(built, np.eye(len(built.internals)), "f", WITH)
    slot = len(primitives.PRIMITIVE_KINDS) + len(pattern.FEATURE_ELEMENTS)
    half = (held.features.shape[1] - pattern.N_PAIR_EXTRAS) // 2
    count = np.array(
        [sum(symbols[a] == "P" for a in built.atoms(k)) for k in range(len(built.internals))]
    )
    first, second = count[held.pairs[:, 0]], count[held.pairs[:, 1]]
    assert count.max() == 1
    # a pair's vector: the two primitives' features summed, then their absolute difference
    np.testing.assert_array_equal(held.features[:, slot], first + second)
    np.testing.assert_array_equal(held.features[:, half + slot], np.abs(first - second))


def test_networks_without_the_slot_cannot_read_phosphorus_and_say_so() -> None:
    with pytest.raises(ValueError, match=r"element P: .*phosphorus setting"):
        _features(PHOSPHININE, WITHOUT)


def test_phosphorus_bonds_by_its_own_radius() -> None:
    assert graph.COVALENT_RADIUS_ANGSTROM["P"] == 1.07
    adjacency = graph.feature_bonds(_methylphosphine())
    assert adjacency[0] == {1, 2, 3}


def test_the_package_knows_phosphorus_and_its_scope_holds_it() -> None:
    assert ELEMENTS["P"].atomic_number == 15
    assert ELEMENTS["P"].mass_amu == pytest.approx(30.97376199842)
    assert "P" in ADMITTED_ELEMENTS
    assert admission.admit(admission.read(PHOSPHININE)).formula == "C5H5P"


def test_the_xtb_worker_numbers_every_element_as_the_package_does() -> None:
    known = {symbol: element.atomic_number for symbol, element in ELEMENTS.items()}
    assert known == dxtb_worker.ATOMIC_NUMBERS


def test_networks_trained_without_phosphorus_refuse_it_before_computing(tmp_path: Path) -> None:
    loaded = release.load(write_release(tmp_path / "release"))
    request = pipeline.Request(
        molecule=pipeline.MoleculeInput(smiles=PHOSPHININE),
        out=tmp_path / "x",
        anharmonic=anharmonic_step.Settings(enabled=False),
    )
    with pytest.raises(RefusedError, match="P outside the network's training set"):
        pipeline.run_spectrum(request, loaded)
    assert not (tmp_path / "x").exists()


def test_the_bundled_networks_have_no_phosphorus_slot_and_no_phosphorus_training() -> None:
    bundled = release.load(release.bundled())
    assert "P" not in bundled.training.elements
    assert not any(recipe.inputs.primitives.phosphorus for recipe in bundled.recipes)


def test_a_measurement_refuses_a_test_molecule_the_networks_have_no_slot_for(
    tmp_path: Path,
) -> None:
    loaded = release.load(write_release(tmp_path / "release"))
    start = geometry.start_from_smiles(PHOSPHININE)
    hessian = np.eye(3 * start.n_atoms)
    (tmp_path / "sets" / "a").mkdir(parents=True)
    reference = evaluation.Reference("phosphinine", start, hessian, hessian)
    evaluation.write(tmp_path / "sets" / "a" / "001.npz", reference)
    with pytest.raises(RefusedError, match=r"no slot for .*: a/001 \(P\)"):
        evaluation.measure(loaded, tmp_path / "sets", 3.0)
