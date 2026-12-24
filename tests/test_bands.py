"""The band rule: on stored molecules with their B3LYP modes, and branch by branch by hand."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import numpy as np
import pytest

from aromir import bands, families, geometry, vibrations
from aromir.molecule import Geometry
from aromir.network.graph import feature_bonds
from aromir.vibrations import Modes

from support import as_computed, rotation_matrix, stored_molecule

if TYPE_CHECKING:
    from aromir.molecule import FloatArray

STORED = ("benzonitrile", "biphenyl", "diphenyl_ether", "9_methylanthracene")
DEGENERATE_WITHIN_CM = 0.5


def _stored_modes(name: str) -> tuple[Geometry, Modes]:
    molecule, hessian = stored_molecule(name)
    return molecule, vibrations.vibrational_modes(hessian, molecule)


def _benzene_modes() -> tuple[Geometry, Modes]:
    _, benzene, hessian = as_computed("benzene")
    return benzene, vibrations.vibrational_modes(hessian, benzene)


def _band(molecule: Geometry, wavenumber: float, moves: dict[int, object]) -> str:
    """Return the band of a mode built by hand: per moved atom, its mass-weighted direction."""
    vector = np.zeros((molecule.n_atoms, 3))
    for atom, direction in moves.items():
        vector[atom] = np.asarray(direction, dtype=float)
    vector /= np.linalg.norm(vector)
    return bands.classify(molecule, Modes(np.array([wavenumber]), vector.reshape(-1, 1)))[0]


def _hydrogen_on(molecule: Geometry, element: str, n_neighbours: int) -> tuple[int, int]:
    """Return the first hydrogen on an atom of this element and neighbour count, and that atom."""
    bonds = feature_bonds(molecule)
    for atom, symbol in enumerate(molecule.symbols):
        if symbol != "H":
            continue
        (parent,) = bonds[atom]
        if molecule.symbols[parent] == element and len(bonds[parent]) == n_neighbours:
            return atom, parent
    msg = f"no hydrogen on a {element} of {n_neighbours} neighbours"
    raise AssertionError(msg)


def _bond(molecule: Geometry, element: str, partner_element: str) -> tuple[int, int]:
    """Return the first bonded pair of these two elements, in that order."""
    for atom, near in enumerate(feature_bonds(molecule)):
        for partner in sorted(near):
            if (molecule.symbols[atom], molecule.symbols[partner]) == (element, partner_element):
                return atom, partner
    msg = f"no {element} bonded to a {partner_element}"
    raise AssertionError(msg)


def _along(molecule: Geometry, atom: int, partner: int) -> FloatArray:
    step = molecule.coords_bohr[atom] - molecule.coords_bohr[partner]
    return np.asarray(step / np.linalg.norm(step), dtype=float)


def _ring_normal(molecule: Geometry, carbon: int) -> FloatArray:
    x = molecule.coords_bohr
    first, second = sorted(n for n in feature_bonds(molecule)[carbon] if molecule.symbols[n] == "C")
    normal = np.cross(x[first] - x[carbon], x[second] - x[carbon])
    return np.asarray(normal / np.linalg.norm(normal), dtype=float)


def test_every_band_has_a_kind_and_a_rule_in_the_order_they_are_tried() -> None:
    assert tuple(bands.RULES) == bands.BANDS
    assert set(bands.KIND_OF) == set(bands.BANDS)
    assert len(bands.BANDS) == len(set(bands.BANDS))


def test_benzene_has_its_known_modes() -> None:
    # Six C–H stretches; six C–H out-of-plane bends (a2u, e1g, e2u, b2g) and the b2g ring
    # pucker near 700 cm⁻¹; the e2u pucker near 400 lies below the out-of-plane window.
    benzene, modes = _benzene_modes()
    assigned = bands.classify(benzene, modes)
    assert Counter(assigned) == {
        "CH-sp2-stretch": 6,
        "CC-stretch": 4,
        "CC-stretch-CH-bend": 9,
        "CH-oop": 6,
        "oop-deformation": 1,
        "skeleton-bend": 2,
        "far-infrared": 2,
    }
    assert Counter(bands.kinds(assigned)) == {
        "H-stretch": 6,
        "stretch-bend": 13,
        "out-of-plane": 7,
        "skeleton": 4,
    }


def test_benzonitrile_has_one_nitrile_stretch_and_a_bend_per_hydrogen() -> None:
    assigned = Counter(bands.classify(*_stored_modes("benzonitrile")))
    assert assigned["triple-bond-stretch"] == 1
    assert assigned["CH-sp2-stretch"] == 5
    assert assigned["CH-oop"] == 5
    assert assigned["oop-deformation"] == 1


def test_a_twisted_molecule_keeps_its_out_of_plane_bends() -> None:
    # The family rule has none for biphenyl: it asks for one plane for the whole molecule.
    molecule, modes = _stored_modes("biphenyl")
    assert "CH-oop" not in families.classify(molecule, modes)
    assigned = Counter(bands.classify(molecule, modes))
    assert assigned["CH-oop"] == 10
    assert assigned["oop-deformation"] == 2


def test_a_wag_mixed_with_a_pucker_stays_in_its_kind() -> None:
    # Diphenyl ether has ten ring hydrogens and nine modes with half their motion on a wag:
    # the tenth is spread over ring puckers, which are out of plane all the same.
    assigned = Counter(bands.classify(*_stored_modes("diphenyl_ether")))
    assert assigned["CH-oop"] == 9
    assert assigned["oop-deformation"] == 3


def test_a_methyl_group_has_its_own_bands() -> None:
    assigned = Counter(bands.classify(*_stored_modes("9_methylanthracene")))
    assert assigned["CH-sp3-stretch"] == 3
    assert assigned["CH-sp2-stretch"] == 9
    assert assigned["CH-oop"] == 9
    assert assigned["CH-sp3-deformation"] > 0
    assert assigned["other"] == 1  # the stored geometry's imaginary methyl rotor


@pytest.mark.parametrize("name", STORED)
def test_the_bands_do_not_depend_on_frame_order_or_sign(name: str) -> None:
    molecule, modes = _stored_modes(name)
    expected = bands.classify(molecule, modes)
    per_atom = modes.vectors.reshape(molecule.n_atoms, 3, -1)
    random = np.random.default_rng(3)
    order = random.permutation(molecule.n_atoms)
    for turn in (rotation_matrix(1), np.diag([1.0, 1.0, -1.0])):
        turned = Geometry(
            tuple(molecule.symbols[i] for i in order), molecule.coords_bohr[order] @ turn.T
        )
        vectors = -np.einsum("ab,nbm->nam", turn, per_atom[order]).reshape(-1, per_atom.shape[2])
        assert bands.classify(turned, Modes(modes.wavenumbers, vectors)) == expected


def test_the_partners_of_a_degenerate_pair_share_a_band_in_any_basis() -> None:
    benzene, modes = _benzene_modes()
    expected = bands.classify(benzene, modes)
    vectors = modes.vectors.copy()
    pairs = [
        k
        for k in range(len(expected) - 1)
        if abs(modes.wavenumbers[k + 1] - modes.wavenumbers[k]) < DEGENERATE_WITHIN_CM
    ]
    assert pairs
    cosine, sine = np.cos(0.4), np.sin(0.4)
    for k in pairs:
        assert expected[k] == expected[k + 1]
        first, second = vectors[:, k].copy(), vectors[:, k + 1].copy()
        vectors[:, k], vectors[:, k + 1] = (
            cosine * first + sine * second,
            cosine * second - sine * first,
        )
    assert bands.classify(benzene, Modes(modes.wavenumbers, vectors)) == expected


def test_nitrile_stretches_of_one_pair_are_named_alike_in_any_basis() -> None:
    molecule = geometry.start_from_smiles("N#Cc1cc(C#N)cc(C#N)c1")
    bonds = feature_bonds(molecule)
    nitrogens = [atom for atom, symbol in enumerate(molecule.symbols) if symbol == "N"]
    stretches = [np.zeros((molecule.n_atoms, 3)) for _ in nitrogens]
    for stretch, nitrogen in zip(stretches, nitrogens, strict=True):
        (carbon,) = bonds[nitrogen]
        stretch[nitrogen] = _along(molecule, nitrogen, carbon)
    first = (2 * stretches[0] - stretches[1] - stretches[2]) / np.sqrt(6)
    second = (stretches[1] - stretches[2]) / np.sqrt(2)
    for angle in (0.0, 0.26, 0.52, 0.79):
        pair = np.stack(
            [
                (np.cos(angle) * first + np.sin(angle) * second).ravel(),
                (np.cos(angle) * second - np.sin(angle) * first).ravel(),
            ],
            axis=1,
        )
        assigned = bands.classify(molecule, Modes(np.array([2300.0, 2300.0]), pair))
        assert assigned == ["triple-bond-stretch", "triple-bond-stretch"]


@pytest.mark.parametrize(
    ("smiles", "element", "n_neighbours", "wavenumber", "expected"),
    [
        ("c1ccccc1", "C", 3, 3100.0, "CH-sp2-stretch"),
        ("O=Cc1ccccc1", "C", 3, 2850.0, "CH-sp2-stretch"),
        ("Cc1ccccc1", "C", 4, 2950.0, "CH-sp3-stretch"),
        ("C#Cc1ccccc1", "C", 2, 3300.0, "CH-sp-stretch"),
        ("Oc1ccccc1", "O", 2, 3600.0, "NH-OH-stretch"),
        ("Nc1ccccc1", "N", 3, 3500.0, "NH-OH-stretch"),
        ("Sc1ccccc1", "S", 2, 2600.0, "SH-PH-stretch"),
        ("Pc1ccccc1", "P", 3, 2350.0, "SH-PH-stretch"),
        ("c1ccccc1", "C", 3, 2000.0, "other"),  # the stretch window is open at 2000
        ("c1ccccc1", "C", 3, 1980.0, "other"),  # and the in-plane window closed at 1950
        ("Cc1ccccc1", "C", 4, 1400.0, "CH-sp3-deformation"),
        ("Cc1ccccc1", "C", 4, 150.0, "hydrogen-torsion"),
        ("Oc1ccccc1", "O", 2, 350.0, "hydrogen-torsion"),
        ("C#Cc1ccccc1", "C", 2, 350.0, "far-infrared"),  # an alkyne hydrogen is no rotor
    ],
)
def test_a_hydrogen_mode_is_named_by_the_atom_it_sits_on(
    smiles: str, element: str, n_neighbours: int, wavenumber: float, expected: str
) -> None:
    molecule = geometry.start_from_smiles(smiles)
    hydrogen, parent = _hydrogen_on(molecule, element, n_neighbours)
    assert _band(molecule, wavenumber, {hydrogen: _along(molecule, hydrogen, parent)}) == expected


@pytest.mark.parametrize(
    ("smiles", "element", "partner", "wavenumber", "expected"),
    [
        ("O=Cc1ccccc1", "O", "C", 1750.0, "CO-stretch"),
        ("O=Cc1ccccc1", "O", "C", 1550.0, "CC-stretch"),  # the C=O window is open at 1550
        ("O=Cc1ccccc1", "O", "C", 1300.0, "CC-stretch-CH-bend"),
        ("N#Cc1ccccc1", "N", "C", 2300.0, "triple-bond-stretch"),
        ("N#Cc1ccccc1", "N", "C", 2500.0, "triple-bond-stretch"),  # closed at 2500
        ("N#Cc1ccccc1", "N", "C", 2600.0, "other"),
        ("N#Cc1ccccc1", "N", "C", 1900.0, "CC-stretch"),  # open at 1900
        ("Oc1ccccc1", "O", "C", 1750.0, "CC-stretch"),  # a C–O single bond is not a C=O
        ("[N-]=[N+]=Nc1ccccc1", "N", "N", 2150.0, "other"),  # no carbon in the bond
    ],
)
def test_a_bond_stretch_is_named_by_its_bond_and_window(
    smiles: str, element: str, partner: str, wavenumber: float, expected: str
) -> None:
    molecule = geometry.start_from_smiles(smiles)
    atom, other = _bond(molecule, element, partner)
    assert _band(molecule, wavenumber, {atom: _along(molecule, atom, other)}) == expected


@pytest.mark.parametrize(("ring_weight", "expected"), [(0.2, "CO-stretch"), (3.0, "CC-stretch")])
def test_a_mixed_stretch_goes_to_the_bonds_that_change_most(
    ring_weight: float, expected: str
) -> None:
    molecule = geometry.start_from_smiles("O=C1C=CC(=O)C=C1")
    oxygen, carbonyl_carbon = _bond(molecule, "O", "C")
    ring = [
        atom
        for atom, symbol in enumerate(molecule.symbols)
        if symbol == "C" and atom != carbonyl_carbon
    ]
    far = max(
        ring,
        key=lambda atom: float(
            np.linalg.norm(molecule.coords_bohr[atom] - molecule.coords_bohr[oxygen])
        ),
    )
    neighbour = min(n for n in feature_bonds(molecule)[far] if molecule.symbols[n] == "C")
    moves = {
        oxygen: _along(molecule, oxygen, carbonyl_carbon),
        far: ring_weight * _along(molecule, far, neighbour),
    }
    assert _band(molecule, 1700.0, moves) == expected


@pytest.mark.parametrize(
    ("wavenumber", "hydrogen_weight", "carbon_weight", "expected"),
    [
        (800.0, 1.0, 0.0, "CH-oop"),
        (800.0, 1.1, 1.0, "CH-oop"),  # just over half on the hydrogen
        (800.0, 0.9, 1.0, "oop-deformation"),
        (800.0, 0.0, 1.0, "oop-deformation"),
        (600.0, 1.0, 0.0, "skeleton-bend"),  # the out-of-plane window is open at 600
        (1050.0, 1.0, 0.0, "CC-stretch-CH-bend"),  # and at 1050
        (550.0, 0.0, 1.0, "skeleton-bend"),
        (450.0, 1.0, 0.0, "far-infrared"),
    ],
)
def test_a_mode_out_of_the_ring_plane(
    wavenumber: float, hydrogen_weight: float, carbon_weight: float, expected: str
) -> None:
    benzene, _ = _benzene_modes()
    hydrogen, carbon = _hydrogen_on(benzene, "C", 3)
    normal = _ring_normal(benzene, carbon)
    moves = {hydrogen: hydrogen_weight * normal, carbon: carbon_weight * normal}
    assert _band(benzene, wavenumber, moves) == expected


@pytest.mark.parametrize(
    ("wavenumber", "expected"),
    [
        (1949.9, "CC-stretch"),
        (1950.0, "other"),
        (1500.0, "CC-stretch"),
        (1499.9, "CC-stretch-CH-bend"),
        (950.0, "CC-stretch-CH-bend"),
        (949.9, "ring-deformation"),
        (670.0, "ring-deformation"),
        (669.9, "skeleton-bend"),
        (500.0, "skeleton-bend"),
        (499.9, "far-infrared"),
        (2100.0, "other"),  # between the windows, and no triple bond stretches
        (0.0, "other"),
        (-50.0, "other"),  # an imaginary mode
    ],
)
def test_an_in_plane_carbon_mode_is_named_by_its_window(wavenumber: float, expected: str) -> None:
    benzene, _ = _benzene_modes()
    carbon, neighbour = _bond(benzene, "C", "C")
    assert _band(benzene, wavenumber, {carbon: _along(benzene, carbon, neighbour)}) == expected


def test_a_molecule_without_hydrogen_has_bands() -> None:
    cyanogen = Geometry.from_angstrom(
        ("N", "C", "C", "N"), [[0, 0, -1.85], [0, 0, -0.69], [0, 0, 0.69], [0, 0, 1.85]]
    )
    assert _band(cyanogen, 2300.0, {0: (0.0, 0.0, 1.0)}) == "triple-bond-stretch"
    assert _band(cyanogen, 300.0, {0: (1.0, 0.0, 0.0)}) == "far-infrared"


def test_a_hydrogen_on_an_element_without_a_band_is_refused() -> None:
    hydrogen_chloride = Geometry.from_angstrom(("H", "Cl"), [[0, 0, 0], [0, 0, 1.27]])
    with pytest.raises(ValueError, match="no band for a hydrogen on Cl"):
        _band(hydrogen_chloride, 2900.0, {0: (0.0, 0.0, 1.0)})


def test_every_mode_gets_a_band() -> None:
    molecule, modes = _stored_modes("diphenyl_ether")
    assigned = bands.classify(molecule, modes)
    assert len(assigned) == 3 * molecule.n_atoms - 6
    assert set(assigned) <= set(bands.BANDS)
