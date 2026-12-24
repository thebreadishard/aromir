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
BUILT = (
    "Nc1ccccc1",
    "c1ccc(cc1)P(c1ccccc1)c1ccccc1",
    "CS(=O)c1ccccc1",
    "Oc1ccccc1",
    "N#Cc1ccccc1",
    "C(c1ccccc1)c1ccccc1",
    "c1ccsc1",
)
SAME_MODE_WITHIN_CM = 0.05


def _stored_modes(name: str) -> tuple[Geometry, Modes]:
    molecule, hessian = stored_molecule(name)
    return molecule, vibrations.vibrational_modes(hessian, molecule)


def _benzene_modes() -> tuple[Geometry, Modes]:
    _, benzene, hessian = as_computed("benzene")
    return benzene, vibrations.vibrational_modes(hessian, benzene)


def _mode(molecule: Geometry, wavenumber: float, steps: dict[int, FloatArray]) -> Modes:
    """Return one mode built by hand: per moved atom, its Cartesian step."""
    vector = np.zeros((molecule.n_atoms, 3))
    for atom, step in steps.items():
        vector[atom] = step * np.sqrt(molecule.masses_amu[atom])
    vector /= np.linalg.norm(vector)
    return Modes(np.array([wavenumber]), vector.reshape(-1, 1))


def _band(molecule: Geometry, wavenumber: float, steps: dict[int, FloatArray]) -> str:
    return bands.classify(molecule, _mode(molecule, wavenumber, steps))[0]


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


def _ring_normal(molecule: Geometry) -> FloatArray:
    """Return the normal of the plane of the first ring carbon."""
    x = molecule.coords_bohr
    bonds = feature_bonds(molecule)
    for atom, symbol in enumerate(molecule.symbols):
        carbons = sorted(n for n in bonds[atom] if molecule.symbols[n] == "C")
        if symbol == "C" and len(bonds[atom]) == 3 and len(carbons) >= 2:
            normal = np.cross(x[carbons[0]] - x[atom], x[carbons[1]] - x[atom])
            return np.asarray(normal / np.linalg.norm(normal), dtype=float)
    msg = "no ring carbon"
    raise AssertionError(msg)


def _turned(molecule: Geometry, vectors: FloatArray, seed: int) -> tuple[Geometry, FloatArray]:
    """Return the molecule and its mode vectors relisted, rotated, mirrored, signs turned."""
    order = np.random.default_rng(seed).permutation(molecule.n_atoms)
    turn = rotation_matrix(seed) @ np.diag([1.0, 1.0, -1.0])
    per_atom = vectors.reshape(molecule.n_atoms, 3, -1)[order]
    turned = Geometry(
        tuple(molecule.symbols[i] for i in order), molecule.coords_bohr[order] @ turn.T
    )
    return turned, -np.einsum("ab,nbm->nam", turn, per_atom).reshape(-1, per_atom.shape[2])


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


def test_in_a_planar_molecule_a_mode_is_out_of_plane_or_it_is_not() -> None:
    for molecule, modes in (_benzene_modes(), _stored_modes("benzonitrile")):
        share = bands.out_of_plane(molecule, modes)
        assert np.all((share < 0.01) | (share > 0.99))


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
    turned, vectors = _turned(molecule, modes.vectors, seed=3)
    turned_modes = Modes(modes.wavenumbers, vectors)
    assert bands.classify(turned, turned_modes) == bands.classify(molecule, modes)
    assert bands.out_of_plane(turned, turned_modes) == pytest.approx(
        bands.out_of_plane(molecule, modes), abs=1e-10
    )


@pytest.mark.parametrize("smiles", BUILT)
def test_the_out_of_plane_share_of_any_motion_is_the_same_in_any_frame_and_order(
    smiles: str,
) -> None:
    # Pyramidal nitrogen, phosphorus and sulfur, a bent ring atom, a carbon between two
    # rings and a linear group: the atoms whose plane is not a planar carbon's own.
    molecule = geometry.start_from_smiles(smiles)
    vectors, _ = np.linalg.qr(np.random.default_rng(5).normal(size=(3 * molecule.n_atoms, 12)))
    wavenumbers = np.linspace(620.0, 1040.0, 12)
    share = bands.out_of_plane(molecule, Modes(wavenumbers, vectors))
    turned, turned_vectors = _turned(molecule, vectors, seed=7)
    assert bands.out_of_plane(turned, Modes(wavenumbers, turned_vectors)) == pytest.approx(
        share, abs=1e-10
    )
    assert np.all(share > 0.05)


def test_a_small_shift_of_a_linear_group_does_not_turn_the_out_of_plane_share() -> None:
    # A nitrile carbon is at 180° within the noise of a geometry: it has no plane of its own.
    molecule = geometry.start_from_smiles("N#Cc1ccccc1")
    nitrogen, carbon = _bond(molecule, "N", "C")
    normal = _ring_normal(molecule)
    steps = {nitrogen: normal, carbon: -0.9 * normal}
    in_plane = np.cross(normal, _along(molecule, nitrogen, carbon))
    coords = molecule.coords_bohr.copy()
    coords[nitrogen] += 0.005 * in_plane
    shifted = Geometry(molecule.symbols, coords)
    assert bands.out_of_plane(molecule, _mode(molecule, 650.0, steps))[0] > 0.99
    assert bands.out_of_plane(shifted, _mode(shifted, 650.0, steps))[0] > 0.99


def test_the_partners_of_a_degenerate_pair_share_a_band_in_any_basis() -> None:
    benzene, modes = _benzene_modes()
    expected = bands.classify(benzene, modes)
    share = bands.out_of_plane(benzene, modes)
    vectors = modes.vectors.copy()
    pairs = [
        k
        for k in range(len(expected) - 1)
        if abs(modes.wavenumbers[k + 1] - modes.wavenumbers[k]) < SAME_MODE_WITHIN_CM
    ]
    assert len(pairs) == 10  # benzene's e-type modes
    cosine, sine = np.cos(0.4), np.sin(0.4)
    for k in pairs:
        assert expected[k] == expected[k + 1]
        first, second = vectors[:, k].copy(), vectors[:, k + 1].copy()
        vectors[:, k] = cosine * first + sine * second
        vectors[:, k + 1] = cosine * second - sine * first
    mixed = Modes(modes.wavenumbers, vectors)
    assert bands.classify(benzene, mixed) == expected
    assert bands.out_of_plane(benzene, mixed) == pytest.approx(share, abs=1e-6)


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
        ("c1ccccc1", "C", 3, 2000.0, "CH-sp2-stretch"),  # the stretch window holds 2000
        ("c1ccccc1", "C", 3, 1999.9, "other"),  # and the in-plane window ends at 1950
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
        ("O=Cc1ccccc1", "O", "C", 1550.0, "CO-stretch"),  # the C=O window holds 1550
        ("O=Cc1ccccc1", "O", "C", 1549.9, "CC-stretch"),
        ("O=Cc1ccccc1", "O", "C", 1300.0, "CC-stretch-CH-bend"),
        ("N#Cc1ccccc1", "N", "C", 2300.0, "triple-bond-stretch"),
        ("N#Cc1ccccc1", "N", "C", 2500.0, "other"),  # the triple-bond window ends at 2500
        ("N#Cc1ccccc1", "N", "C", 1900.0, "triple-bond-stretch"),  # and holds 1900
        ("N#Cc1ccccc1", "N", "C", 1899.9, "CC-stretch"),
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


@pytest.mark.parametrize(
    ("second_carbonyl", "expected"), [(0.9, "CO-stretch"), (0.0, "CC-stretch")]
)
def test_a_mixed_stretch_goes_to_the_class_of_bonds_that_changes_most(
    second_carbonyl: float, expected: str
) -> None:
    # The one bond that changes most is a ring bond in both cases (1.1 against 1.0); the
    # two carbonyls together outweigh the ring bonds, one alone does not.
    molecule = geometry.start_from_smiles("O=C1C=CC(=O)C=C1")
    bonds = feature_bonds(molecule)
    oxygens = [atom for atom, symbol in enumerate(molecule.symbols) if symbol == "O"]
    carbonyl_carbons = [next(iter(bonds[oxygen])) for oxygen in oxygens]
    ring = next(
        atom
        for atom, symbol in enumerate(molecule.symbols)
        if symbol == "C" and atom not in carbonyl_carbons
    )
    partner = next(
        other
        for other in sorted(bonds[ring])
        if other not in carbonyl_carbons and molecule.symbols[other] == "C"
    )
    steps = {
        oxygens[0]: _along(molecule, oxygens[0], carbonyl_carbons[0]),
        oxygens[1]: second_carbonyl * _along(molecule, oxygens[1], carbonyl_carbons[1]),
        ring: 1.1 * _along(molecule, ring, partner),
    }
    assert _band(molecule, 1700.0, steps) == expected


@pytest.mark.parametrize(
    ("wavenumber", "hydrogen_step", "carbon_step", "expected"),
    [
        (800.0, 1.0, 0.0, "CH-oop"),
        (800.0, 4.0, 1.0, "CH-oop"),  # 57 % of the mass-weighted motion on the hydrogen
        (800.0, 3.0, 1.0, "oop-deformation"),  # 43 %
        (800.0, 0.0, 1.0, "oop-deformation"),
        (600.0, 1.0, 0.0, "CH-oop"),  # the out-of-plane window holds 600
        (599.9, 1.0, 0.0, "skeleton-bend"),
        (1049.9, 1.0, 0.0, "CH-oop"),
        (1050.0, 1.0, 0.0, "CC-stretch-CH-bend"),  # out of plane, and past the window
        (550.0, 0.0, 1.0, "skeleton-bend"),
        (450.0, 1.0, 0.0, "far-infrared"),
    ],
)
def test_a_mode_out_of_the_ring_plane(
    wavenumber: float, hydrogen_step: float, carbon_step: float, expected: str
) -> None:
    benzene, _ = _benzene_modes()
    hydrogen, carbon = _hydrogen_on(benzene, "C", 3)
    normal = _ring_normal(benzene)
    steps = {hydrogen: hydrogen_step * normal, carbon: carbon_step * normal}
    assert _band(benzene, wavenumber, steps) == expected


@pytest.mark.parametrize(
    ("smiles", "element", "partner", "partner_step"),
    [
        ("N#Cc1ccccc1", "N", "C", -0.9),  # a nitrile wagging out of the ring plane
        ("O=C1C=CC(=O)C=C1", "O", "C", -0.9),  # a carbonyl oxygen
        ("c1ccsc1", "S", "C", 0.0),  # a ring atom of two neighbours
    ],
)
def test_a_substituent_moving_out_of_the_ring_plane_is_out_of_plane(
    smiles: str, element: str, partner: str, partner_step: float
) -> None:
    molecule = geometry.start_from_smiles(smiles)
    atom, other = _bond(molecule, element, partner)
    normal = _ring_normal(molecule)
    steps = {atom: normal, other: partner_step * normal}
    assert _band(molecule, 780.0, steps) == "oop-deformation"
    assert bands.out_of_plane(molecule, _mode(molecule, 780.0, steps))[0] > 0.95


def test_a_hydroxyl_torsion_in_the_window_is_an_out_of_plane_deformation() -> None:
    phenol = geometry.start_from_smiles("Oc1ccccc1")
    hydrogen, _ = _hydrogen_on(phenol, "O", 2)
    assert _band(phenol, 700.0, {hydrogen: _ring_normal(phenol)}) == "oop-deformation"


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


def test_a_molecule_without_a_plane_or_a_hydrogen_has_bands() -> None:
    cyanogen = Geometry.from_angstrom(
        ("N", "C", "C", "N"), [[0, 0, -1.85], [0, 0, -0.69], [0, 0, 0.69], [0, 0, 1.85]]
    )
    along, across = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
    assert _band(cyanogen, 2300.0, {0: along}) == "triple-bond-stretch"
    assert _band(cyanogen, 700.0, {0: across}) == "ring-deformation"
    assert bands.out_of_plane(cyanogen, _mode(cyanogen, 700.0, {0: across}))[0] == 0.0


def test_a_hydrogen_on_an_element_without_a_band_is_refused() -> None:
    hydrogen_chloride = Geometry.from_angstrom(("H", "Cl"), [[0, 0, 0], [0, 0, 1.27]])
    with pytest.raises(ValueError, match="no band for a hydrogen on Cl"):
        _band(hydrogen_chloride, 2900.0, {0: np.array([0.0, 0.0, 1.0])})


def test_every_mode_gets_a_band() -> None:
    molecule, modes = _stored_modes("diphenyl_ether")
    assigned = bands.classify(molecule, modes)
    assert len(assigned) == 3 * molecule.n_atoms - 6
    assert set(assigned) <= set(bands.BANDS)
