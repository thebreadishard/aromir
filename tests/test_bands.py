"""The band rule: on stored molecules with their B3LYP modes, and branch by branch by hand."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import numpy as np
import pytest

from aromir import bands, families, geometry, vibrations
from aromir.vibrations import Modes

from support import as_computed, stored_molecule

if TYPE_CHECKING:
    from aromir.molecule import Geometry


def _stored_bands(name: str) -> Counter[str]:
    molecule, hessian = stored_molecule(name)
    return Counter(bands.classify(molecule, vibrations.vibrational_modes(hessian, molecule)))


def _one_atom_band(molecule: Geometry, wavenumber: float, atom: int, direction: object) -> str:
    vector = np.zeros((molecule.n_atoms, 3))
    vector[atom] = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    return bands.classify(molecule, Modes(np.array([wavenumber]), vector.reshape(-1, 1)))[0]


def _bonded_to(molecule: Geometry, element: str, neighbour: str) -> tuple[int, int]:
    """Return the first atom of an element that has a neighbour of another, and that neighbour."""
    x = molecule.coords_bohr
    for atom, symbol in enumerate(molecule.symbols):
        if symbol != element:
            continue
        distances = np.linalg.norm(x - x[atom], axis=1)
        distances[atom] = np.inf
        nearest = int(np.argmin(distances))
        if molecule.symbols[nearest] == neighbour:
            return atom, nearest
        if element != "H":  # a heavy atom's nearest atom may be its own hydrogen
            partners = [other for other, s in enumerate(molecule.symbols) if s == neighbour]
            return atom, min(partners, key=lambda other: float(distances[other]))
    msg = f"no {element} next to a {neighbour}"
    raise AssertionError(msg)


def test_every_band_has_a_kind_and_a_rule() -> None:
    assert set(bands.RULES) == set(bands.BANDS) == set(bands.KIND_OF)
    assert len(bands.BANDS) == len(set(bands.BANDS))


def test_benzene_has_its_known_modes() -> None:
    # Six C–H stretches and six C–H out-of-plane bends (a2u, e1g, e2u, b2g); the b2g ring
    # pucker near 700 cm⁻¹ and the e2u one near 400 are not C–H bends.
    _, benzene, hessian = as_computed("benzene")
    assigned = Counter(bands.classify(benzene, vibrations.vibrational_modes(hessian, benzene)))
    assert assigned == {
        "CH-sp2-stretch": 6,
        "CC-stretch": 4,
        "CC-stretch-CH-bend": 9,
        "CH-oop": 6,
        "ring-deformation": 1,
        "skeleton-bend": 2,
        "far-infrared": 2,
    }


def test_benzonitrile_has_one_nitrile_stretch_and_a_bend_per_hydrogen() -> None:
    assigned = _stored_bands("benzonitrile")
    assert assigned["triple-bond-stretch"] == 1
    assert assigned["CH-sp2-stretch"] == 5
    assert assigned["CH-oop"] == 5


def test_a_twisted_molecule_keeps_its_out_of_plane_bends() -> None:
    # The family rule has none for biphenyl: it asks for one plane for the whole molecule.
    molecule, hessian = stored_molecule("biphenyl")
    modes = vibrations.vibrational_modes(hessian, molecule)
    assert "CH-oop" not in families.classify(molecule, modes)
    assert Counter(bands.classify(molecule, modes))["CH-oop"] == 10


def test_a_methyl_group_has_its_own_bands() -> None:
    assigned = _stored_bands("9_methylanthracene")
    assert assigned["CH-sp3-stretch"] == 3
    assert assigned["CH-sp2-stretch"] == 9
    assert assigned["CH-oop"] == 9
    assert assigned["CH-sp3-deformation"] > 0


@pytest.mark.parametrize(
    ("smiles", "element", "neighbour", "wavenumber", "expected"),
    [
        ("Oc1ccccc1", "H", "O", 3600.0, "NH-OH-stretch"),
        ("Nc1ccccc1", "H", "N", 3500.0, "NH-OH-stretch"),
        ("Sc1ccccc1", "H", "S", 2600.0, "SH-PH-stretch"),
        ("Pc1ccccc1", "H", "P", 2350.0, "SH-PH-stretch"),
        ("c1ccccc1", "H", "C", 3100.0, "CH-sp2-stretch"),
        ("Cc1ccccc1", "H", "C", 2950.0, "CH-sp3-stretch"),
        ("Oc1ccccc1", "H", "O", 350.0, "hydrogen-torsion"),
        ("Cc1ccccc1", "H", "C", 150.0, "hydrogen-torsion"),
        ("Cc1ccccc1", "H", "C", 1400.0, "CH-sp3-deformation"),
    ],
)
def test_a_hydrogen_mode_is_named_by_the_atom_it_sits_on(
    smiles: str, element: str, neighbour: str, wavenumber: float, expected: str
) -> None:
    molecule = geometry.start_from_smiles(smiles)
    hydrogen, parent = _bonded_to(molecule, element, neighbour)
    along_bond = molecule.coords_bohr[hydrogen] - molecule.coords_bohr[parent]
    assert _one_atom_band(molecule, wavenumber, hydrogen, along_bond) == expected


def test_the_hydrogen_of_a_terminal_alkyne_has_its_own_stretch() -> None:
    molecule = geometry.start_from_smiles("C#Cc1ccccc1")
    x = molecule.coords_bohr
    hydrogens = [atom for atom, symbol in enumerate(molecule.symbols) if symbol == "H"]
    carbons = [atom for atom, symbol in enumerate(molecule.symbols) if symbol == "C"]
    ring_centre = x[carbons].mean(axis=0)
    terminal = max(hydrogens, key=lambda atom: float(np.linalg.norm(x[atom] - ring_centre)))
    assert _one_atom_band(molecule, 3300.0, terminal, x[terminal] - ring_centre) == "CH-sp-stretch"


@pytest.mark.parametrize(
    ("smiles", "element", "neighbour", "wavenumber", "expected"),
    [
        ("O=Cc1ccccc1", "O", "C", 1750.0, "CO-stretch"),
        ("O=Cc1ccccc1", "O", "C", 1300.0, "CC-stretch-CH-bend"),  # below the C=O window
        ("N#Cc1ccccc1", "N", "C", 2300.0, "triple-bond-stretch"),
        ("N#Cc1ccccc1", "N", "C", 1700.0, "CC-stretch"),  # below the triple-bond window
        ("Oc1ccccc1", "O", "C", 1750.0, "CC-stretch"),  # a C–O single bond is not a C=O
    ],
)
def test_a_bond_stretch_is_named_by_its_bond_and_window(
    smiles: str, element: str, neighbour: str, wavenumber: float, expected: str
) -> None:
    molecule = geometry.start_from_smiles(smiles)
    atom, partner = _bonded_to(molecule, element, neighbour)
    along_bond = molecule.coords_bohr[atom] - molecule.coords_bohr[partner]
    assert _one_atom_band(molecule, wavenumber, atom, along_bond) == expected


@pytest.mark.parametrize(
    ("wavenumber", "expected"),
    [
        (800.0, "ring-deformation"),
        (600.0, "skeleton-bend"),
        (300.0, "far-infrared"),
        (2100.0, "other"),  # between the windows, and no triple bond stretches
        (-50.0, "other"),  # an imaginary mode
    ],
)
def test_a_carbon_mode_is_named_by_its_window(wavenumber: float, expected: str) -> None:
    _, benzene, _ = as_computed("benzene")
    carbon = benzene.symbols.index("C")
    assert _one_atom_band(benzene, wavenumber, carbon, (0.0, 0.0, 1.0)) == expected


def test_every_mode_gets_a_band_and_a_kind() -> None:
    molecule, hessian = stored_molecule("diphenyl_ether")
    assigned = bands.classify(molecule, vibrations.vibrational_modes(hessian, molecule))
    assert len(assigned) == 3 * molecule.n_atoms - 6
    assert set(assigned) <= set(bands.BANDS)
    assert set(bands.kinds(assigned)) <= set(bands.KINDS)
