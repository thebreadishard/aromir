"""The ``canonical_spatial`` angle choice: graph ties broken by the atoms' distances.

Mirrors the trainer's tests of the same order (the capstone repository's
``tests/test_internal_coords.py``), on geometries this repository holds or RDKit embeds.
"""

from __future__ import annotations

from itertools import permutations
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdDistGeom

from aromir import geometry
from aromir.constants import ANGSTROM_PER_BOHR
from aromir.molecule import Geometry
from aromir.network import primitives
from aromir.network.primitives import PrimitiveSettings

DATA = Path(__file__).parent / "data" / "release"
SPATIAL = PrimitiveSettings(angle_choice="canonical_spatial")
WRITINGS = 12
TIE = primitives._TIE_DISTANCE_BOHR  # noqa: SLF001  the tolerance the tests straddle


def stored(name: str) -> Geometry:
    """Return a molecule at the B3LYP geometry stored with the release tests."""
    with np.load(DATA / f"stored_{name}.npz") as stored_file:
        symbols = tuple(str(symbol) for symbol in stored_file["symbols"])
        return Geometry(symbols, stored_file["coords_bohr"])


def twisted_diphenyl_ether() -> Geometry:
    """Return diphenyl ether embedded without symmetry, as the trainer's test embeds it.

    Each ring's two ortho carbons are equivalent in the graph and not in space.
    """
    molecule = Chem.AddHs(Chem.MolFromSmiles("c1ccc(Oc2ccccc2)cc1"))
    if rdDistGeom.EmbedMolecule(molecule, randomSeed=7) != 0:
        msg = "RDKit could not embed diphenyl ether"
        raise RuntimeError(msg)
    coords = molecule.GetConformer().GetPositions() / ANGSTROM_PER_BOHR
    return Geometry(tuple(atom.GetSymbol() for atom in molecule.GetAtoms()), coords)


def exactly_d2_biphenyl() -> Geometry:
    """Return the stored twisted biphenyl made exactly D2.

    Centred on its principal axes, each atom is averaged with its images under the three
    twofold axes (found by nearest atom), so symmetric distances differ only by rounding.
    """
    start = stored("biphenyl")
    x = start.coords_bohr - start.coords_bohr.mean(axis=0)
    _moments, axes = np.linalg.eigh(x.T @ x)
    x = x @ axes
    operations = [np.diag(d) for d in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))]
    images = [
        np.argmin(np.linalg.norm((x @ op)[:, None] - x[None], axis=-1), axis=1) for op in operations
    ]
    if any(sorted(image.tolist()) != list(range(len(x))) for image in images):
        msg = "biphenyl is not D2 to within an atom; the test geometry would not be symmetric"
        raise RuntimeError(msg)
    average = np.mean([x[im] @ op for op, im in zip(operations, images, strict=True)], axis=0)
    return Geometry(start.symbols, average)


def distances(molecule: Geometry) -> np.ndarray:
    """Return the interatomic distance matrix."""
    x = molecule.coords_bohr
    return np.linalg.norm(x[:, None] - x[None], axis=-1)


def written(molecule: Geometry, permutation: np.ndarray) -> Geometry:
    """Return the molecule with its atom ``permutation[i]`` written as atom i."""
    return molecule.reordered(permutation.tolist())


TRAINERS_ORDERS = {
    "biphenyl": (
        [17, 12, 16, 18, 13, 21, 19, 15, 14, 20, 7, 0, 6, 8, 1, 11, 5, 9, 2, 10, 4, 3],
        [12, 17, 13, 21, 16, 18, 14, 20, 15, 19, 0, 7, 1, 11, 6, 8, 2, 10, 5, 9, 3, 4],
    ),
    "diphenyl_ether": (
        [18, 13, 19, 14, 17, 22, 20, 15, 16, 21, 4, 8, 0, 9, 1, 7, 12, 6, 11, 10, 2, 5, 3],
        [13, 18, 14, 22, 17, 19, 15, 21, 16, 20, 4, 0, 8, 1, 12, 7, 9, 2, 11, 6, 10, 3, 5],
    ),
    "9_methylanthracene": (
        [
            24,
            20,
            25,
            19,
            23,
            21,
            22,
            26,
            18,
            17,
            16,
            15,
            11,
            5,
            12,
            4,
            10,
            6,
            8,
            13,
            3,
            9,
            7,
            14,
            2,
            1,
            0,
        ],
        [
            20,
            24,
            19,
            25,
            21,
            23,
            22,
            18,
            26,
            15,
            16,
            17,
            5,
            11,
            4,
            12,
            6,
            10,
            8,
            3,
            13,
            7,
            9,
            2,
            14,
            1,
            0,
        ],
    ),
}
"""The trainer's spatial and canonical orders of the stored molecules (module 05's
``internal_coords``, 17 Dec 2026): the networks were trained on the trainer's orders, so
aromir must give these, not merely orders that agree with each other."""


@pytest.mark.parametrize("name", sorted(TRAINERS_ORDERS))
def test_the_orders_are_the_trainers(name: str) -> None:
    molecule = stored(name)
    spatial, canonical = TRAINERS_ORDERS[name]
    assert primitives.spatial_order(molecule).tolist() == spatial
    assert primitives.canonical_order(molecule).tolist() == canonical


def test_the_spatial_order_lands_on_the_same_atoms_where_the_canonical_one_does_not() -> None:
    molecule = twisted_diphenyl_ether()
    spatial = primitives.spatial_order(molecule)
    canonical = primitives.canonical_order(molecule)
    rng = np.random.default_rng(0)
    canonical_moves = False
    for _ in range(WRITINGS):
        permutation = rng.permutation(molecule.n_atoms)
        other = written(molecule, permutation)
        np.testing.assert_array_equal(permutation[primitives.spatial_order(other)], spatial)
        canonical_moves |= not np.array_equal(
            permutation[primitives.canonical_order(other)], canonical
        )
    assert canonical_moves, "the canonical order should depend on the writing here"


def test_the_spatial_choice_builds_the_same_b_in_every_writing() -> None:
    molecule = twisted_diphenyl_ether()
    here = primitives.build(molecule, SPATIAL)
    for seed in range(4):
        permutation = np.random.default_rng(10 + seed).permutation(molecule.n_atoms)
        there = primitives.build(written(molecule, permutation), SPATIAL)
        columns = (3 * permutation[:, None] + np.arange(3)).ravel()
        np.testing.assert_allclose(there.wilson_b, here.wilson_b[:, columns], atol=1e-10)


def test_without_ties_the_spatial_order_is_the_canonical_one() -> None:
    molecule = geometry.start_from_smiles("Oc1ccc(F)c(Cl)c1")
    np.testing.assert_array_equal(
        primitives.spatial_order(molecule), primitives.canonical_order(molecule)
    )


@pytest.mark.parametrize("name", ["biphenyl", "diphenyl_ether", "9_methylanthracene"])
def test_another_writing_gives_a_symmetry_image_of_the_spatial_order(name: str) -> None:
    """The atoms in spatial order sit at the same distances in every writing.

    To the geometry's symmetry noise: the order is the first one or its image under a
    symmetry. Breaking every tie at once fails on the trainer's biphenyl by 2–4 bohr.
    """
    molecule = stored(name)
    first = primitives.spatial_order(molecule)
    d = distances(molecule)
    rng = np.random.default_rng(5)
    for _ in range(WRITINGS):
        permutation = rng.permutation(molecule.n_atoms)
        other = permutation[primitives.spatial_order(written(molecule, permutation))]
        np.testing.assert_allclose(d[np.ix_(other, other)], d[np.ix_(first, first)], atol=1e-3)


@pytest.mark.parametrize("name", ["biphenyl", "diphenyl_ether", "benzonitrile"])
def test_a_rotation_and_a_reflection_leave_the_spatial_order_as_it_is(name: str) -> None:
    molecule = stored(name)
    first = primitives.spatial_order(molecule)
    turn, _r = np.linalg.qr(np.random.default_rng(2).normal(size=(3, 3)))
    centred = molecule.coords_bohr - molecule.coords_bohr.mean(axis=0)
    for operation in (turn, turn @ np.diag([1.0, 1.0, -1.0])):
        moved = Geometry(molecule.symbols, centred @ operation.T + 3.0)
        np.testing.assert_array_equal(primitives.spatial_order(moved), first)


def test_an_exactly_symmetric_geometry_keeps_its_order_under_rotation_and_reflection() -> None:
    """Exact symmetry leaves distances of different parts equal but for rounding."""
    molecule = exactly_d2_biphenyl()
    first = primitives.spatial_order(molecule)
    d = distances(molecule)
    rng = np.random.default_rng(4)
    for k in range(8):
        turn, _r = np.linalg.qr(rng.normal(size=(3, 3)))
        operation = turn if k % 2 else turn @ np.diag([1.0, 1.0, -1.0])
        moved = Geometry(molecule.symbols, molecule.coords_bohr @ operation.T + 1.5)
        other = primitives.spatial_order(moved)
        np.testing.assert_allclose(d[np.ix_(other, other)], d[np.ix_(first, first)], atol=1e-9)


def test_a_chain_of_near_equal_atoms_is_split_alike_in_every_writing() -> None:
    """Three atoms of one class at 1, 1 + 0.6 tol and 1 + 1.2 tol from a fourth.

    The ends differ by more than the tolerance, the neighbours by less. A tolerance
    compared pair by pair splits them by the writing; the components keep them together.
    """
    d = np.full((4, 4), 5.0)
    np.fill_diagonal(d, 0.0)
    for atom, length in enumerate((1.0, 1.0 + 0.6 * TIE, 1.0 + 1.2 * TIE)):
        d[atom, 3] = d[3, atom] = length
    for permutation in permutations(range(4)):
        p = np.asarray(permutation)
        labels = primitives.refined_classes(np.array([0, 0, 0, 1])[p], d[np.ix_(p, p)])
        assert len({labels[k] for k in range(4) if p[k] < 3}) == 1


def test_ties_within_the_distance_tolerance_stay_tied() -> None:
    classes = np.array([0, 0, 1])
    d = np.array([[0.0, 2.0, 1.0], [2.0, 0.0, 1.0 + TIE / 2], [1.0, 1.0 + TIE / 2, 0.0]])
    assert primitives.split_by_distances(classes, d).tolist() == [0, 0, 1]
    np.testing.assert_array_equal(primitives.refined_classes(classes, d), [0, 0, 1])
    d[1, 2] = d[2, 1] = 1.0 + 2 * TIE
    np.testing.assert_array_equal(primitives.refined_classes(classes, d), [0, 1, 2])


@pytest.mark.parametrize(
    ("choice", "expected"),
    [("geometric", "identity"), ("canonical", "canonical"), ("canonical_spatial", "spatial")],
)
def test_the_build_order_follows_the_angle_choice(choice: str, expected: str) -> None:
    molecule = stored("diphenyl_ether")
    orders = {
        "identity": np.arange(molecule.n_atoms),
        "canonical": primitives.canonical_order(molecule),
        "spatial": primitives.spatial_order(molecule),
    }
    settings = PrimitiveSettings(angle_choice=choice)  # type: ignore[arg-type]
    np.testing.assert_array_equal(primitives.build_order(molecule, settings), orders[expected])
    np.testing.assert_array_equal(primitives.build(molecule, settings).order, orders[expected])
