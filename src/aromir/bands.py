"""The band of a vibrational mode, and the kind the band belongs to.

A finer rule than the four families of ``aromir.families``, which stay as they are: the
released networks' errors are measured per family. The families are windows on the
wavenumber axis, so a C=O stretch, a nitrile stretch and a ring pucker all end in
"other". A band is named by the atoms that move: which hydrogens, which bond stretches
most, and how much of the motion of the ring hydrogens points out of their own ring's
plane. The plane is local, so that a molecule with a methyl group or a twist still has
its C–H out-of-plane bends.

Two levels: five kinds, each with its bands. The bands follow the features astronomers
assign in the infrared emission of aromatic molecules (3.3, 3.4, 6.2, 7.7, 8.6, 11–14 and
15–20 µm, the far infrared) and the groups a heteroatom adds.

What the rule does not tell apart: a C≡P stretch lies far below the triple-bond window and
counts as a C–C stretch; an S=O or P=O stretch counts with the in-plane bends of its window.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

import numpy as np

from aromir.network.graph import feature_bonds

if TYPE_CHECKING:
    from aromir.molecule import FloatArray, Geometry
    from aromir.vibrations import Modes

Kind = Literal["H-stretch", "stretch-bend", "CH-oop", "skeleton", "other"]
Band = Literal[
    "CH-sp2-stretch",
    "CH-sp3-stretch",
    "CH-sp-stretch",
    "NH-OH-stretch",
    "SH-PH-stretch",
    "triple-bond-stretch",
    "CO-stretch",
    "CC-stretch",
    "CC-stretch-CH-bend",
    "CH-sp3-deformation",
    "CH-oop",
    "ring-deformation",
    "skeleton-bend",
    "far-infrared",
    "hydrogen-torsion",
    "other",
]
HydrogenClass = Literal["sp3", "sp2", "sp", "NO", "SP"]
BondClass = Literal["triple", "carbonyl", "plain", "none"]

KINDS: Final[dict[Kind, tuple[Band, ...]]] = {
    "H-stretch": (
        "CH-sp2-stretch",
        "CH-sp3-stretch",
        "CH-sp-stretch",
        "NH-OH-stretch",
        "SH-PH-stretch",
    ),
    "stretch-bend": (
        "triple-bond-stretch",
        "CO-stretch",
        "CC-stretch",
        "CC-stretch-CH-bend",
        "CH-sp3-deformation",
    ),
    "CH-oop": ("CH-oop",),
    "skeleton": ("ring-deformation", "skeleton-bend", "far-infrared", "hydrogen-torsion"),
    "other": ("other",),
}
BANDS: Final[tuple[Band, ...]] = tuple(band for bands in KINDS.values() for band in bands)
KIND_OF: Final[dict[Band, Kind]] = {band: kind for kind, bands in KINDS.items() for band in bands}

RULES: Final[dict[Band, str]] = {
    "CH-sp2-stretch": (
        "above 2000 cm⁻¹, most of its motion on hydrogens, most of that on hydrogens of a "
        "three-coordinate carbon: the aromatic and vinylic C–H stretches (3.3 µm)"
    ),
    "CH-sp3-stretch": "the same on a four-coordinate carbon: the aliphatic C–H stretches (3.4 µm)",
    "CH-sp-stretch": "the same on a two-coordinate carbon: the C–H stretch of a terminal alkyne",
    "NH-OH-stretch": "the same on nitrogen or oxygen",
    "SH-PH-stretch": "the same on sulfur or phosphorus",
    "triple-bond-stretch": (
        "between 1900 and 2500 cm⁻¹, and the bond that stretches most joins two carbons, or a "
        "carbon and a nitrogen, of at most two neighbours each: C≡C and C≡N (4.4–4.8 µm)"
    ),
    "CO-stretch": (
        "between 1550 and 1950 cm⁻¹, and the bond that stretches most is a carbon to an "
        "oxygen with no other neighbour: the C=O stretch (5.6–6.0 µm)"
    ),
    "CC-stretch": "between 1500 and 1950 cm⁻¹ and none of the above: ring C–C stretches (6.2 µm)",
    "CC-stretch-CH-bend": (
        "between 950 and 1500 cm⁻¹ and none of the above or below: C–C stretches with C–H "
        "in-plane bends (7.7 and 8.6 µm)"
    ),
    "CH-sp3-deformation": (
        "between 950 and 1950 cm⁻¹ with most of its motion on hydrogens of four-coordinate "
        "carbons: CH₃ and CH₂ deformations and rocks"
    ),
    "CH-oop": (
        "between 600 and 1050 cm⁻¹ with at least half of its motion that of hydrogens on "
        "three-coordinate carbons, along the normal of that carbon's own plane (11–14 µm)"
    ),
    "ring-deformation": "between 670 and 950 cm⁻¹ and not a C–H out-of-plane bend",
    "skeleton-bend": "between 500 and 670 cm⁻¹: bends of the carbon skeleton (15–20 µm)",
    "far-infrared": "below 500 cm⁻¹: the deformations of the whole skeleton",
    "hydrogen-torsion": (
        "below 500 cm⁻¹ with most of its motion on hydrogens that are not on a "
        "three-coordinate carbon: methyl rotors and the torsions of O–H, N–H, S–H and P–H"
    ),
    "other": "an imaginary mode, and every mode no rule above takes",
}
"""What each band's name stands for: the rule, in the words a reader of a band needs."""

_HYDROGEN_SHARE: Final = 0.5
_OUT_OF_PLANE_SHARE: Final = 0.5
_STRETCH_ABOVE: Final = 2000.0
_TRIPLE_WINDOW: Final = (1900.0, 2500.0)
_CARBONYL_WINDOW: Final = (1550.0, 1950.0)
_OOP_WINDOW: Final = (600.0, 1050.0)
_IN_PLANE_WINDOW: Final = (950.0, 1950.0)
_CC_STRETCH_FROM: Final = 1500.0
_RING_DEFORMATION_FROM: Final = 670.0
_SKELETON_BEND_FROM: Final = 500.0
_SP3_NEIGHBOURS: Final = 4
_SP2_NEIGHBOURS: Final = 3
_TRIPLE_NEIGHBOURS: Final = 2
_PLANE_NEIGHBOURS: Final = 2
_MIN_NORMAL: Final = 1e-8

_STRETCH_BANDS: Final[dict[HydrogenClass, Band]] = {
    "sp2": "CH-sp2-stretch",
    "sp3": "CH-sp3-stretch",
    "sp": "CH-sp-stretch",
    "NO": "NH-OH-stretch",
    "SP": "SH-PH-stretch",
}


@dataclass(frozen=True)
class _Motion:
    """What the rule reads of one mode.

    Attributes:
        position: The mode's wavenumber in cm⁻¹.
        on_hydrogens: The share of the mode's mass-weighted motion per class of hydrogen.
        out_of_plane: The share that is ring hydrogens moving along their own plane's normal.
        strongest_bond: The class of the heavy-atom bond whose length changes most.
    """

    position: float
    on_hydrogens: dict[HydrogenClass, float]
    out_of_plane: float
    strongest_bond: BondClass


def _hydrogen_classes(geometry: Geometry, bonds: list[set[int]]) -> dict[int, HydrogenClass]:
    """Class every hydrogen by the heavy atom nearest to it, and that atom's neighbours."""
    heavy = [atom for atom, symbol in enumerate(geometry.symbols) if symbol != "H"]
    classes: dict[int, HydrogenClass] = {}
    if not heavy:
        return classes
    x = geometry.coords_bohr
    for atom, symbol in enumerate(geometry.symbols):
        if symbol != "H":
            continue
        parent = min(heavy, key=lambda other: float(np.linalg.norm(x[atom] - x[other])))
        element, n_neighbours = geometry.symbols[parent], len(bonds[parent])
        if element != "C":
            classes[atom] = "NO" if element in {"N", "O"} else "SP"
        elif n_neighbours >= _SP3_NEIGHBOURS:
            classes[atom] = "sp3"
        else:
            classes[atom] = "sp2" if n_neighbours == _SP2_NEIGHBOURS else "sp"
    return classes


def _local_normals(
    geometry: Geometry, bonds: list[set[int]], classes: dict[int, HydrogenClass]
) -> dict[int, FloatArray]:
    """Return, per hydrogen on a three-coordinate carbon, the normal of that carbon's plane.

    The plane is the one through the carbon and its two other neighbours.
    """
    x = geometry.coords_bohr
    normals: dict[int, FloatArray] = {}
    for hydrogen, hydrogen_class in classes.items():
        carbons = [atom for atom in sorted(bonds[hydrogen]) if geometry.symbols[atom] == "C"]
        if hydrogen_class != "sp2" or not carbons:
            continue
        carbon = carbons[0]
        others = sorted(bonds[carbon] - {hydrogen})
        if len(others) < _PLANE_NEIGHBOURS:
            continue
        first, second = others[:_PLANE_NEIGHBOURS]
        normal = np.cross(x[first] - x[carbon], x[second] - x[carbon])
        length = float(np.linalg.norm(normal))
        if length > _MIN_NORMAL:
            normals[hydrogen] = normal / length
    return normals


def _bond_classes(geometry: Geometry, bonds: list[set[int]]) -> dict[tuple[int, int], BondClass]:
    """Class every bond between two heavy atoms: a triple bond, a C=O, or plain."""
    symbols = geometry.symbols
    classes: dict[tuple[int, int], BondClass] = {}
    for first, near in enumerate(bonds):
        for second in sorted(near):
            if second <= first or "H" in {symbols[first], symbols[second]}:
                continue
            elements = {symbols[first], symbols[second]}
            oxygen = first if symbols[first] == "O" else second
            if elements == {"C", "O"} and len(bonds[oxygen]) == 1:
                classes[first, second] = "carbonyl"
            elif elements <= {"C", "N"} and all(
                len(bonds[atom]) <= _TRIPLE_NEIGHBOURS for atom in (first, second)
            ):
                classes[first, second] = "triple"
            else:
                classes[first, second] = "plain"
    return classes


def _strongest_bond(
    geometry: Geometry, bond_classes: dict[tuple[int, int], BondClass], step: FloatArray
) -> BondClass:
    """Return the class of the bond whose length changes most under a Cartesian step."""
    x = geometry.coords_bohr
    largest = 0.0
    strongest: BondClass = "none"
    for (first, second), bond_class in bond_classes.items():
        axis = x[second] - x[first]
        change = abs(float((step[second] - step[first]) @ axis)) / float(np.linalg.norm(axis))
        if change > largest:
            largest, strongest = change, bond_class
    return strongest


def _stretch(motion: _Motion) -> Band | None:
    """Name a hydrogen stretch by its hydrogens, a triple-bond or C=O stretch by its bond."""
    on_hydrogens = motion.on_hydrogens
    if motion.position > _STRETCH_ABOVE and sum(on_hydrogens.values()) > _HYDROGEN_SHARE:
        return _STRETCH_BANDS[max(on_hydrogens, key=lambda name: on_hydrogens[name])]
    if _TRIPLE_WINDOW[0] < motion.position <= _TRIPLE_WINDOW[1] and (
        motion.strongest_bond == "triple"
    ):
        return "triple-bond-stretch"
    if _CARBONYL_WINDOW[0] < motion.position < _CARBONYL_WINDOW[1] and (
        motion.strongest_bond == "carbonyl"
    ):
        return "CO-stretch"
    return None


def _bend(motion: _Motion) -> Band | None:
    """Name a C–H out-of-plane bend, then the in-plane bands by their window."""
    position = motion.position
    if _OOP_WINDOW[0] < position < _OOP_WINDOW[1] and motion.out_of_plane >= _OUT_OF_PLANE_SHARE:
        return "CH-oop"
    if not _IN_PLANE_WINDOW[0] <= position < _IN_PLANE_WINDOW[1]:
        return None
    if motion.on_hydrogens["sp3"] > _HYDROGEN_SHARE:
        return "CH-sp3-deformation"
    return "CC-stretch" if position >= _CC_STRETCH_FROM else "CC-stretch-CH-bend"


def _skeleton(motion: _Motion) -> Band | None:
    """Name a mode below the in-plane window by where it lies; hydrogen torsions apart."""
    position = motion.position
    if _RING_DEFORMATION_FROM <= position < _IN_PLANE_WINDOW[0]:
        return "ring-deformation"
    if _SKELETON_BEND_FROM <= position < _RING_DEFORMATION_FROM:
        return "skeleton-bend"
    if 0.0 < position < _SKELETON_BEND_FROM:
        on_hydrogens = motion.on_hydrogens
        off_ring = on_hydrogens["sp3"] + on_hydrogens["NO"] + on_hydrogens["SP"]
        return "hydrogen-torsion" if off_ring > _HYDROGEN_SHARE else "far-infrared"
    return None


def classify(geometry: Geometry, modes: Modes) -> list[Band]:
    """Return the band of each mode of the low level, in the modes' order.

    The first rule of ``RULES`` that applies, in that order except that a C–H out-of-plane
    bend is named before the in-plane bands of the window it shares with them. An imaginary
    mode is "other".
    """
    bonds = feature_bonds(geometry)
    hydrogen_classes = _hydrogen_classes(geometry, bonds)
    normals = _local_normals(geometry, bonds, hydrogen_classes)
    bond_classes = _bond_classes(geometry, bonds)
    root_mass = np.sqrt(geometry.masses_amu)[:, None]
    assigned: list[Band] = []
    for position, vector in zip(modes.wavenumbers, modes.vectors.T, strict=True):
        per_atom = vector.reshape(geometry.n_atoms, 3)
        on_hydrogens: dict[HydrogenClass, float] = dict.fromkeys(_STRETCH_BANDS, 0.0)
        for hydrogen, hydrogen_class in hydrogen_classes.items():
            on_hydrogens[hydrogen_class] += float(per_atom[hydrogen] @ per_atom[hydrogen])
        motion = _Motion(
            position=float(position),
            on_hydrogens=on_hydrogens,
            out_of_plane=sum(float(per_atom[h] @ normal) ** 2 for h, normal in normals.items()),
            strongest_bond=_strongest_bond(geometry, bond_classes, per_atom / root_mass),
        )
        assigned.append(_stretch(motion) or _bend(motion) or _skeleton(motion) or "other")
    return assigned


def kinds(bands: list[Band]) -> list[Kind]:
    """Return the kind of each band."""
    return [KIND_OF[band] for band in bands]
