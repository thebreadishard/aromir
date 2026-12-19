"""Start geometry: one atom order and one geometry per molecule, however it is written."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from rdkit.Chem import rdDistGeom

from aromir import admission, geometry
from aromir.constants import ANGSTROM_PER_BOHR
from aromir.errors import RefusedError

from support import (
    BENZENE_XYZ,
    SMALL_RINGS,
    ZWITTERION,
    distorted,
    proton_moved,
    training_biphenylenes,
)

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from aromir.molecule import Geometry

PHENANTHRENE_WRITINGS = ("c1ccc2c(c1)ccc1ccccc12", "C1=CC=C2C(=C1)C=CC3=CC=CC=C32")


def test_two_writings_start_from_the_same_geometry_in_the_same_order() -> None:
    starts = [
        geometry.start_from_smiles(admission.admit(admission.read(writing)).smiles)
        for writing in PHENANTHRENE_WRITINGS
    ]
    assert starts[0].symbols == starts[1].symbols
    np.testing.assert_array_equal(starts[0].coords_bohr, starts[1].coords_bohr)


def test_heavy_atoms_come_first_then_their_hydrogens() -> None:
    start = geometry.start_from_smiles("Cc1ccccc1")
    assert start.symbols == ("C",) * 7 + ("H",) * 8


def test_the_start_geometry_is_reproducible() -> None:
    first = geometry.start_from_smiles("c1ccncc1")
    second = geometry.start_from_smiles("c1ccncc1")
    np.testing.assert_array_equal(first.coords_bohr, second.coords_bohr)


def test_the_start_geometry_has_sensible_bond_lengths() -> None:
    start = geometry.start_from_smiles("c1ccccc1")
    carbons = start.coords_bohr[:6]
    ring_bonds = np.linalg.norm(carbons - np.roll(carbons, 1, axis=0), axis=1)
    np.testing.assert_allclose(ring_bonds, 2.64, atol=0.05)  # 1.40 Å in bohr


def _shuffled_xyz(tmp_path: Path, seed: int) -> Path:
    lines = BENZENE_XYZ.strip().split("\n")
    atoms = lines[2:]
    order = np.random.default_rng(seed).permutation(len(atoms))
    path = tmp_path / f"benzene_{seed}.xyz"
    path.write_text("\n".join([*lines[:2], *(atoms[k] for k in order)]) + "\n", encoding="utf-8")
    return path


def test_an_xyz_keeps_its_coordinates_and_gets_the_canonical_order(tmp_path: Path) -> None:
    start = geometry.start_from_xyz(admission.read(_shuffled_xyz(tmp_path, seed=1)).molecule)
    assert start.symbols == ("C",) * 6 + ("H",) * 6
    carbon_hydrogen = np.linalg.norm(start.coords_bohr[:6] - start.coords_bohr[6:], axis=1)
    np.testing.assert_allclose(carbon_hydrogen, 1.084 / 0.529177, atol=1e-3)


def test_the_canonical_order_follows_the_bond_graph_not_the_file(tmp_path: Path) -> None:
    ring_walks = []
    for seed in (1, 2):
        start = geometry.start_from_xyz(admission.read(_shuffled_xyz(tmp_path, seed)).molecule)
        carbons = start.coords_bohr[:6]
        ring_walks.append(np.linalg.norm(carbons[1:] - carbons[:-1], axis=1))
    # Consecutive carbons are bonded in both: the order walks the ring, whatever the file's.
    for walk in ring_walks:
        np.testing.assert_allclose(walk, 1.397 / 0.529177, atol=1e-3)


def _bonded(start: Geometry) -> NDArray[np.bool_]:
    """Return which atoms are within bonding distance of each other (3 bohr: C–C 2.64, C–H 2.05)."""
    distances = np.linalg.norm(start.coords_bohr[:, None] - start.coords_bohr[None], axis=2)
    return np.asarray((distances > 0) & (distances < 3.0))


def test_every_listing_of_benzene_gets_one_bond_graph_in_one_order(tmp_path: Path) -> None:
    # The order promises the bond graph, position by position; a walk of any ring would
    # keep consecutive carbons bonded, but not each hydrogen beside its own carbon.
    graphs = [
        _bonded(geometry.start_from_xyz(admission.read(_shuffled_xyz(tmp_path, seed)).molecule))
        for seed in range(1, 6)
    ]
    for graph in graphs[1:]:
        np.testing.assert_array_equal(graph, graphs[0])
    assert graphs[0][:6, 6:].sum(axis=1).tolist() == [1] * 6


def test_a_molecule_without_symmetry_gets_one_geometry_whatever_its_listing(tmp_path: Path) -> None:
    # 4-hydroxypyridine-2-carbonitrile: no two atoms alike in the graph but the hydrogens on
    # one atom, of which it has none twice, so every listing is put in one order exactly.
    made = geometry.start_from_smiles(admission.admit(admission.read("Oc1ccnc(C#N)c1")).smiles)
    angstrom = made.coords_bohr * ANGSTROM_PER_BOHR
    rows = [
        f"{s} {x:.8f} {y:.8f} {z:.8f}" for s, (x, y, z) in zip(made.symbols, angstrom, strict=True)
    ]
    starts = []
    for seed in range(4):
        order = np.random.default_rng(seed).permutation(len(rows))
        path = tmp_path / f"listing_{seed}.xyz"
        text = "\n".join([str(len(rows)), "listed", *(rows[k] for k in order)]) + "\n"
        path.write_text(text, encoding="utf-8")
        starts.append(geometry.start_from_xyz(admission.read(path).molecule))
    for start in starts:
        assert start.symbols == made.symbols
        np.testing.assert_allclose(start.coords_bohr, made.coords_bohr, atol=1e-7)


def test_a_lone_hydrogen_is_not_silently_dropped() -> None:
    molecule = admission.parse_smiles("[H][H]")
    with pytest.raises(ValueError, match="cannot be ordered"):
        geometry.canonical_order(molecule)


def test_random_coordinates_are_tried_when_the_first_embedding_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embed = rdDistGeom.EmbedMolecule
    attempts = []

    def fail_first(molecule: Any, **options: Any) -> int:  # noqa: ANN401  RDKit's signature
        attempts.append(options)
        return embed(molecule, **options) if "useRandomCoords" in options else -1

    monkeypatch.setattr(rdDistGeom, "EmbedMolecule", fail_first)
    start = geometry.start_from_smiles("c1ccccc1")
    assert start.n_atoms == 12
    assert [sorted(options) for options in attempts] == [
        ["randomSeed"],
        ["randomSeed", "useRandomCoords"],
    ]


def test_no_embedding_at_all_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rdDistGeom, "EmbedMolecule", lambda _molecule, **_options: -1)
    with pytest.raises(RefusedError, match="no 3D start geometry"):
        geometry.start_from_smiles("c1ccccc1")


def test_a_start_geometry_keeps_the_bonds_of_its_smiles() -> None:
    smiles = admission.admit(admission.read(ZWITTERION)).smiles
    assert geometry.changed_bonds(smiles, geometry.start_from_smiles(smiles)) == []


def test_a_proton_that_moved_is_named_by_the_bond_it_broke_and_the_one_it_formed() -> None:
    smiles = admission.admit(admission.read(ZWITTERION)).smiles
    changes = geometry.changed_bonds(smiles, proton_moved(smiles))
    assert len(changes) == 2
    assert re.fullmatch(r"the bond N\d+–H\d+ broke", changes[0])
    assert re.fullmatch(r"a bond O\d+–H\d+ formed", changes[1])


def test_a_ring_that_opened_is_named() -> None:
    start = geometry.start_from_smiles("c1ccccc1")
    coords = start.coords_bohr.copy()
    coords[0] += 1.5 * (coords[0] - coords[1]) / np.linalg.norm(coords[0] - coords[1])
    changes = geometry.changed_bonds("c1ccccc1", replace(start, coords_bohr=coords))
    assert "the bond C1–C2 broke" in changes


def test_the_diagonals_of_every_training_biphenylene_are_no_bonds_formed() -> None:
    biphenylenes = training_biphenylenes()
    assert len(biphenylenes) == 9
    for smiles in biphenylenes:
        for variant in distorted(geometry.start_from_smiles(smiles)):
            assert geometry.changed_bonds(smiles, variant) == [], smiles


@pytest.mark.parametrize("smiles", SMALL_RINGS)
def test_a_small_ring_keeps_its_bonds_and_gains_none(smiles: str) -> None:
    # A bond of the SMILES is kept whatever its neighbours: the bicyclobutanes' central
    # bond; a contact that is none, the bicyclopentane's bridgeheads, is no bond formed.
    named = admission.admit(admission.read(smiles)).smiles
    for variant in distorted(geometry.start_from_smiles(named)):
        assert geometry.changed_bonds(named, variant) == []


def test_a_geometry_of_other_atoms_is_an_error() -> None:
    with pytest.raises(ValueError, match="are not those of"):
        geometry.changed_bonds("c1ccncc1", geometry.start_from_smiles("c1ccccc1"))
