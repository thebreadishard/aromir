"""A molecule averaged over its symmetries, and the networks that read it so."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import numpy as np
import pytest
from pydantic import ValidationError

from aromir import geometry, lowlevel, pipeline, release, response, symmetry, vibrations
from aromir.errors import RefusedError, SymmetryError
from aromir.molecule import Geometry
from aromir.network import convert, inputs, weights
from aromir.network.inputs import InputSettings

from support import (
    SMALL_ARCHITECTURE,
    SYMMETRIZED,
    random_hessian,
    random_network,
    rotation_matrix,
    stored_molecule,
    write_release,
)

if TYPE_CHECKING:
    from pathlib import Path

NOISE_BOHR = 3e-4
"""Below the tolerance: noise of this size leaves every symmetry to be found."""


def noisy(molecule: Geometry, seed: int) -> Geometry:
    """Return the molecule with every coordinate moved by seeded noise of ``NOISE_BOHR``."""
    noise = np.random.default_rng(seed).uniform(-NOISE_BOHR, NOISE_BOHR, molecule.coords_bohr.shape)
    return Geometry(molecule.symbols, molecule.coords_bohr + noise)


def low_level(molecule: Geometry, seed: int) -> lowlevel.LowLevel:
    """Return a low level of seeded random arrays: the averages do not need real ones."""
    n = molecule.n_atoms
    return lowlevel.LowLevel(
        energy=-232.0,
        hessian=random_hessian(n, seed),
        polar_tensor=np.random.default_rng(seed + 1).normal(size=(3, 3 * n)),
        refinement=response.Refinement(1e-9, 1e-9, 0, 0),
        sum_rule_violation=1e-7,
        seconds=1.0,
        analytic_hessian=random_hessian(n, seed + 2),
    )


@pytest.fixture(scope="module")
def benzene() -> Geometry:
    return noisy(geometry.start_from_smiles("c1ccccc1"), seed=0)


def test_benzene_is_averaged_over_its_24_maps_onto_an_exactly_symmetric_geometry(
    benzene: Geometry,
) -> None:
    averaged, maps = symmetry.symmetrized_geometry(benzene)
    assert len(maps) == 24  # D6h: 12 permutations, each with its plane's reflection
    y = averaged.coords_bohr - averaged.coords_bohr.mean(axis=0)
    for permutation, turn in maps:
        np.testing.assert_allclose(y @ turn.T, y[permutation], atol=symmetry.EXACT_BOHR)
    np.testing.assert_allclose(
        averaged.coords_bohr.mean(axis=0), benzene.coords_bohr.mean(axis=0), atol=1e-12
    )
    assert np.abs(averaged.coords_bohr - benzene.coords_bohr).max() < 2 * NOISE_BOHR


def test_a_symmetric_molecule_is_left_as_it_is(benzene: Geometry) -> None:
    once, maps = symmetry.symmetrized_geometry(benzene)
    twice, _ = symmetry.symmetrized_geometry(once)
    np.testing.assert_allclose(twice.coords_bohr, once.coords_bohr, atol=1e-11)
    hessian = symmetry.symmetrized_hessian(random_hessian(12, seed=3), maps)
    np.testing.assert_allclose(symmetry.symmetrized_hessian(hessian, maps), hessian, atol=1e-12)


def test_the_averages_turn_and_relist_with_the_molecule(benzene: Geometry) -> None:
    """Averaging a turned, mirrored and relisted molecule gives the average turned likewise."""
    low = low_level(benzene, seed=4)
    turn = rotation_matrix(5) @ np.diag([1.0, 1.0, -1.0])
    order = np.random.default_rng(6).permutation(benzene.n_atoms)
    columns = (3 * order[:, None] + np.arange(3)).ravel()
    block = np.kron(np.eye(benzene.n_atoms), turn)
    moved = Geometry(
        tuple(benzene.symbols[k] for k in order), benzene.coords_bohr[order] @ turn.T + 2.0
    )
    moved_low = lowlevel.LowLevel(
        energy=low.energy,
        hessian=block @ low.hessian[np.ix_(columns, columns)] @ block.T,
        polar_tensor=turn @ low.polar_tensor[:, columns] @ block.T,
        refinement=low.refinement,
        sum_rule_violation=low.sum_rule_violation,
        seconds=low.seconds,
    )
    here, here_low, _ = symmetry.symmetrized_low_level(benzene, low)
    there, there_low, _ = symmetry.symmetrized_low_level(moved, moved_low)
    np.testing.assert_allclose(
        there.coords_bohr, here.coords_bohr[order] @ turn.T + 2.0, atol=1e-10
    )
    np.testing.assert_allclose(
        there_low.hessian, block @ here_low.hessian[np.ix_(columns, columns)] @ block.T, atol=1e-10
    )
    np.testing.assert_allclose(
        there_low.polar_tensor, turn @ here_low.polar_tensor[:, columns] @ block.T, atol=1e-10
    )


def test_every_array_of_the_low_level_is_averaged_over_the_same_maps(benzene: Geometry) -> None:
    low = low_level(benzene, seed=7)
    averaged, symmetric, record = symmetry.symmetrized_low_level(benzene, low)
    _, maps = symmetry.symmetrized_geometry(benzene)
    np.testing.assert_array_equal(
        symmetric.hessian, symmetry.symmetrized_hessian(low.hessian, maps)
    )
    assert symmetric.analytic_hessian is not None
    assert low.analytic_hessian is not None
    np.testing.assert_array_equal(
        symmetric.analytic_hessian, symmetry.symmetrized_hessian(low.analytic_hessian, maps)
    )
    np.testing.assert_array_equal(
        symmetric.polar_tensor, symmetry.symmetrized_polar(low.polar_tensor, maps)
    )
    assert (symmetric.energy, symmetric.refinement) == (low.energy, low.refinement)
    assert record == symmetry.Symmetrization(
        n_maps=24,
        planar=True,
        tol_bohr=symmetry.SYMMETRIZE_TOL_BOHR,
        moved_bohr=float(np.abs(averaged.coords_bohr - benzene.coords_bohr).max()),
    )
    np.testing.assert_allclose(symmetric.hessian, symmetric.hessian.T, atol=1e-14)


def test_a_twisted_molecule_has_no_plane_and_keeps_its_twist() -> None:
    biphenyl, _hessian = stored_molecule("biphenyl")
    averaged, maps = symmetry.symmetrized_geometry(biphenyl)
    assert len(maps) == 4  # D2: no mirror plane, so no second map per permutation
    assert np.abs(averaged.coords_bohr - biphenyl.coords_bohr).max() < symmetry.SYMMETRIZE_TOL_BOHR


def test_a_linear_molecule_is_refused() -> None:
    acetylene = Geometry(
        ("C", "C", "H", "H"),
        np.array([[0.0, 0.0, -1.14], [0.0, 0.0, 1.14], [0.0, 0.0, -3.15], [0.0, 0.0, 3.15]]),
    )
    with pytest.raises(SymmetryError, match="continuous symmetry group"):
        symmetry.symmetrized_geometry(acetylene)


def test_a_recipe_symmetrized_at_another_tolerance_is_refused() -> None:
    with pytest.raises(ValidationError, match=r"this aromir symmetrizes at 0\.003 bohr"):
        InputSettings(symmetrized_at_bohr=1e-3)
    assert InputSettings().symmetrized_at_bohr is None


@pytest.mark.parametrize(
    ("record", "expected"),
    [({}, None), ({"symmetrize": True, "symmetrize_tol_bohr": 0.003}, 0.003)],
)
def test_the_conversion_reads_the_trainers_symmetrize_record(
    record: dict[str, object], expected: float | None
) -> None:
    assert convert._symmetrized_at(record) == expected  # noqa: SLF001  the record's reader


@pytest.mark.parametrize(
    "record",
    [
        {"symmetrize": False, "symmetrize_tol_bohr": 0.003},
        {"symmetrize": True},
        {"symmetrize_tol_bohr": 0.003},
    ],
)
def test_a_symmetrize_record_the_trainer_does_not_write_is_refused(
    record: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="symmetriz"):
        convert._symmetrized_at(record)  # noqa: SLF001  the record's reader


def test_a_release_whose_seeds_read_molecules_two_ways_is_refused(tmp_path: Path) -> None:
    folder = write_release(tmp_path / "mixed", inputs=SYMMETRIZED)
    recipe = weights.Recipe(
        network_version="1.3", seed=1, architecture=SMALL_ARCHITECTURE, inputs=InputSettings()
    )
    weights.save(random_network(SMALL_ARCHITECTURE, 1).state_dict(), folder, "seed-1", recipe)
    with pytest.raises(RefusedError, match="differ in architecture or input settings"):
        release.load(folder)


@pytest.fixture(scope="module")
def symmetric_release(tmp_path_factory: pytest.TempPathFactory) -> release.Release:
    return release.load(write_release(tmp_path_factory.mktemp("symmetric"), inputs=SYMMETRIZED))


def test_networks_that_read_symmetrized_molecules_correct_the_average(
    benzene: Geometry, symmetric_release: release.Release
) -> None:
    hessian = random_hessian(benzene.n_atoms, seed=8)
    averaged, average_hessian = symmetry.symmetrized_molecule(benzene, hessian)
    assert symmetric_release.reads_symmetrized
    given = symmetric_release.corrections(benzene, hessian).mean
    expected = symmetric_release.corrections(averaged, average_hessian).mean
    np.testing.assert_allclose(given, expected, atol=1e-9 * np.abs(expected).max())


def noisy_biphenyl() -> Geometry:
    """Return the stored biphenyl 1e-3 bohr off D2, where one search finds two maps of four."""
    biphenyl, _hessian = stored_molecule("biphenyl")
    noise = np.random.default_rng(1).uniform(-1e-3, 1e-3, biphenyl.coords_bohr.shape)
    return Geometry(biphenyl.symbols, biphenyl.coords_bohr + noise)


def test_the_networks_average_the_computed_molecule_once(
    symmetric_release: release.Release,
) -> None:
    computed = noisy_biphenyl()
    once, maps = symmetry.symmetrized_geometry(computed)
    _twice, more = symmetry.symmetrized_geometry(once)
    assert (len(maps), len(more)) == (2, 4), "the test needs a molecule that gains maps"
    low = low_level(computed, seed=10)
    hessian = low.analytic_hessian
    assert hessian is not None
    molecule, symmetric, record, corrections = pipeline.corrected(computed, low, symmetric_release)
    assert record is not None
    assert record.n_maps == 2
    np.testing.assert_array_equal(molecule.coords_bohr, once.coords_bohr)
    built = inputs.build(computed, hessian, symmetric_release.recipes[0].inputs)
    assert len(built.symmetry_maps) == 2
    expected = np.mean(
        [
            symmetry.symmetrized_hessian(
                weights.correction(network, built), list(built.symmetry_maps)
            )
            for network in symmetric_release.networks
        ],
        axis=0,
    )
    np.testing.assert_array_equal(corrections.mean, expected)
    again = symmetric_release.corrections(molecule, symmetric.as_trained(soft_modes_measured=False))
    assert np.abs(again.mean - expected).max() > 1e-6 * np.abs(expected).max()


def test_the_pipeline_reads_the_molecule_as_the_release_does(
    benzene: Geometry, symmetric_release: release.Release, tmp_path: Path
) -> None:
    low = low_level(benzene, seed=9)
    averaged, symmetric, record = pipeline.as_read(benzene, low, symmetric_release)
    assert record is not None
    assert record.n_maps == 24
    np.testing.assert_array_equal(
        averaged.coords_bohr, symmetry.symmetrized_geometry(benzene)[0].coords_bohr
    )
    np.testing.assert_array_equal(
        symmetric.polar_tensor, symmetry.symmetrized_low_level(benzene, low)[1].polar_tensor
    )
    as_computed = release.load(write_release(tmp_path / "as_computed"))
    assert not as_computed.reads_symmetrized
    assert pipeline.as_read(benzene, low, as_computed) == (benzene, low, None)


def test_a_closed_set_of_permutations_is_its_own_group(benzene: Geometry) -> None:
    centred = benzene.coords_bohr - benzene.coords_bohr.mean(axis=0)
    found = symmetry.distance_symmetries(benzene.symbols, centred, symmetry.SYMMETRIZE_TOL_BOHR)
    group = symmetry.generated_group(found)
    assert [p.tolist() for p in group] == [p.tolist() for p in found]


def test_a_set_that_misses_a_composition_is_completed_to_its_group() -> None:
    identity, turn = np.arange(3), np.array([1, 2, 0])
    assert sorted(p.tolist() for p in symmetry.generated_group([identity, turn])) == [
        [0, 1, 2],
        [1, 2, 0],
        [2, 0, 1],
    ]
    swaps = [np.arange(3), np.array([1, 0, 2]), np.array([0, 2, 1])]
    assert len(symmetry.generated_group(swaps)) == 6


def test_a_group_past_the_image_limit_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(symmetry, "MAX_IMAGES", 2)
    with pytest.raises(SymmetryError, match="more than 2 permutations"):
        symmetry.generated_group([np.arange(3), np.array([1, 2, 0])])


def test_an_open_set_of_symmetries_is_averaged_over_its_whole_group(
    benzene: Geometry, monkeypatch: pytest.MonkeyPatch
) -> None:
    centred = benzene.coords_bohr - benzene.coords_bohr.mean(axis=0)
    found = symmetry.distance_symmetries(benzene.symbols, centred, symmetry.SYMMETRIZE_TOL_BOHR)
    generators = next(
        [found[0], a, b]
        for a, b in itertools.combinations(found[1:], 2)
        if len(symmetry.generated_group([found[0], a, b])) == len(found)
    )
    monkeypatch.setattr(symmetry, "distance_symmetries", lambda *_args: generators)
    _averaged, maps = symmetry.symmetrized_geometry(benzene)
    assert len(maps) == 2 * len(found) == 24
    once = symmetry.symmetrized_hessian(random_hessian(benzene.n_atoms, seed=426), maps)
    np.testing.assert_allclose(
        symmetry.symmetrized_hessian(once, maps), once, atol=1e-12 * np.abs(once).max()
    )


def test_more_permutations_than_the_image_limit_are_refused_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(symmetry, "MAX_IMAGES", 2)
    given = [np.arange(3), np.array([1, 2, 0]), np.array([2, 0, 1])]
    with pytest.raises(SymmetryError, match="3 symmetries given"):
        symmetry.generated_group(given)


def test_permutations_of_another_integer_type_are_one_group() -> None:
    turn = np.array([1, 2, 0], dtype=np.int32)
    assert len(symmetry.generated_group([np.arange(3), turn])) == 3


def test_each_seeds_correction_is_symmetric_on_a_symmetric_molecule(
    benzene: Geometry, symmetric_release: release.Release
) -> None:
    hessian = random_hessian(benzene.n_atoms, seed=427)
    corrections = symmetric_release.corrections(benzene, hessian)
    _averaged, maps = symmetry.symmetrized_geometry(benzene)
    for answer in (corrections.mean, *corrections.per_seed):
        np.testing.assert_allclose(
            symmetry.symmetrized_hessian(answer, maps), answer, atol=1e-12 * np.abs(answer).max()
        )


@pytest.fixture(scope="module")
def plain_release(tmp_path_factory: pytest.TempPathFactory) -> release.Release:
    return release.load(write_release(tmp_path_factory.mktemp("plain")))


def test_networks_that_read_the_computed_molecule_keep_their_correction(
    benzene: Geometry, plain_release: release.Release
) -> None:
    assert not plain_release.reads_symmetrized
    hessian = random_hessian(benzene.n_atoms, seed=428)
    built = inputs.build(benzene, hessian, plain_release.recipes[0].inputs)
    assert built.symmetry_maps == ()
    corrections = plain_release.corrections(benzene, hessian)
    expected = [weights.correction(network, built) for network in plain_release.networks]
    for answer, seed in zip(corrections.per_seed, expected, strict=True):
        np.testing.assert_array_equal(answer, seed)


def test_the_correction_turns_and_relists_with_the_molecule(
    benzene: Geometry, symmetric_release: release.Release
) -> None:
    hessian = random_hessian(benzene.n_atoms, seed=6)
    turn = rotation_matrix(7)
    order = np.random.default_rng(8).permutation(benzene.n_atoms)
    columns = (3 * order[:, None] + np.arange(3)).ravel()
    block = np.kron(np.eye(benzene.n_atoms), turn)
    moved = Geometry(
        tuple(benzene.symbols[k] for k in order), benzene.coords_bohr[order] @ turn.T + 1.5
    )
    here = symmetric_release.corrections(benzene, hessian).mean
    there = symmetric_release.corrections(
        moved, block @ hessian[np.ix_(columns, columns)] @ block.T
    ).mean
    expected = block @ here[np.ix_(columns, columns)] @ block.T
    np.testing.assert_allclose(there, expected, atol=1e-5 * np.abs(here).max())


def test_benzenes_degenerate_pairs_print_as_one_band(
    benzene: Geometry, symmetric_release: release.Release
) -> None:
    averaged, maps = symmetry.symmetrized_geometry(benzene)
    low = symmetry.symmetrized_hessian(random_hessian(benzene.n_atoms, seed=9), maps)
    corrected = low + symmetric_release.corrections(benzene, low).mean
    wavenumbers = np.sort(vibrations.vibrational_modes(corrected, averaged).wavenumbers)
    pairs = int(np.sum(np.diff(wavenumbers) < 1e-6))
    assert pairs == 10, f"benzene has ten degenerate pairs, {pairs} print as one band"


def test_an_average_over_no_maps_is_refused(benzene: Geometry) -> None:
    with pytest.raises(ValueError, match="no symmetry maps"):
        symmetry.symmetrized_hessian(np.eye(3 * benzene.n_atoms), [])
