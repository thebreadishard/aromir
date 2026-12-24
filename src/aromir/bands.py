"""The band of a vibrational mode, and the kind the band belongs to.

A finer rule than the four families of ``aromir.families``, which stay as they are: the
released networks' errors are measured per family. The families are windows on the
wavenumber axis, so a C=O stretch, a nitrile stretch and a ring pucker all end in
"other". A band is named by the atoms that move: which hydrogens, which class of bond
changes length most, and how much of the motion points out of the atoms' own planes. The
plane is local — that of an atom and its neighbours — so a molecule with a methyl group
or a twist still has its out-of-plane bends.

Two levels: five kinds, each with its bands. The bands follow the features astronomers
assign in the infrared emission of aromatic molecules (3.3, 3.4, 6.2, 7.7, 8.6, 11–14 and
15–20 µm, the far infrared) and the groups a heteroatom adds. A kind's border is the
sharper one: between 600 and 1050 cm⁻¹ a mode is out of plane or it is not, while a C–H
wag and a ring pucker mix, so the same motion can sit on either side of the border between
the two out-of-plane bands in two molecules.

Every quantity the rule reads is a sum of squares over atoms or over bonds of one class,
so it does not depend on the frame, the atom order, a mode's sign, or the basis chosen
inside a degenerate pair.

What the rule does not tell apart: a C≡P stretch lies far below the triple-bond window and
counts as a C–C stretch; an S=O or P=O stretch counts with the bands of its window; the
stretch of a cumulated N=C=O counts as a triple-bond stretch when its C=N part moves most;
below 950 cm⁻¹ an in-plane wag of an N–H, O–H or CH₂ group counts with the skeleton.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

import numpy as np

from aromir.network.graph import feature_bonds

if TYPE_CHECKING:
    from aromir.molecule import FloatArray, Geometry
    from aromir.vibrations import Modes

Kind = Literal["H-stretch", "stretch-bend", "out-of-plane", "skeleton", "other"]
Band = Literal[
    "CH-sp2-stretch",
    "CH-sp3-stretch",
    "CH-sp-stretch",
    "NH-OH-stretch",
    "SH-PH-stretch",
    "triple-bond-stretch",
    "CO-stretch",
    "CH-sp3-deformation",
    "CC-stretch",
    "CC-stretch-CH-bend",
    "CH-oop",
    "oop-deformation",
    "ring-deformation",
    "skeleton-bend",
    "hydrogen-torsion",
    "far-infrared",
    "other",
]
HydrogenClass = Literal["sp3", "sp2", "sp", "NO", "SP"]
BondClass = Literal["triple", "carbonyl", "plain"]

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
        "CH-sp3-deformation",
        "CC-stretch",
        "CC-stretch-CH-bend",
    ),
    "out-of-plane": ("CH-oop", "oop-deformation"),
    "skeleton": ("ring-deformation", "skeleton-bend", "hydrogen-torsion", "far-infrared"),
    "other": ("other",),
}
BANDS: Final[tuple[Band, ...]] = tuple(band for bands in KINDS.values() for band in bands)
KIND_OF: Final[dict[Band, Kind]] = {band: kind for kind, bands in KINDS.items() for band in bands}

RULES: Final[dict[Band, str]] = {
    "CH-sp2-stretch": (
        "above 2000 cm⁻¹, more than half of its motion on hydrogens, and of the classes of "
        "hydrogen the largest part on those of a three-coordinate carbon: the aromatic, "
        "vinylic and formyl C–H stretches (3.3 µm)"
    ),
    "CH-sp3-stretch": "the same on a four-coordinate carbon: the aliphatic C–H stretches (3.4 µm)",
    "CH-sp-stretch": "the same on a two-coordinate carbon: the C–H stretch of a terminal alkyne",
    "NH-OH-stretch": "the same on nitrogen or oxygen",
    "SH-PH-stretch": "the same on sulfur or phosphorus",
    "triple-bond-stretch": (
        "between 1900 and 2500 cm⁻¹, and more than half of the squared change of bond lengths "
        "in bonds that join a carbon to a carbon or a nitrogen, both of at most two "
        "neighbours: C≡C and C≡N (4.4–4.8 µm)"
    ),
    "CO-stretch": (
        "between 1550 and 1950 cm⁻¹, and more than half of the squared change of bond lengths "
        "in bonds of a carbon to an oxygen with no other neighbour: the C=O stretch "
        "(5.6–6.0 µm)"
    ),
    "CH-sp3-deformation": (
        "between 950 and 1950 cm⁻¹, not out of plane, with more than half of its motion on "
        "hydrogens of four-coordinate carbons: the CH₃ and CH₂ deformations"
    ),
    "CC-stretch": (
        "between 1500 and 1950 cm⁻¹ and none of the above: the ring C–C stretches (6.2 µm)"
    ),
    "CC-stretch-CH-bend": (
        "between 950 and 1500 cm⁻¹ and none of the above, nor out of plane: C–C stretches "
        "with C–H in-plane bends (7.7 and 8.6 µm)"
    ),
    "CH-oop": (
        "between 600 and 1050 cm⁻¹, at least half of its motion out of the atoms' own planes, "
        "and at least half of its motion that of hydrogens on three-coordinate carbons out "
        "of that carbon's plane: the C–H out-of-plane bends (11–14 µm)"
    ),
    "oop-deformation": (
        "between 600 and 1050 cm⁻¹ and at least half of its motion out of the atoms' own "
        "planes, but less than half on those hydrogens: ring puckers, and C–H bends mixed "
        "with them"
    ),
    "ring-deformation": "between 670 and 950 cm⁻¹ and not out of plane",
    "skeleton-bend": (
        "between 500 and 670 cm⁻¹ and, from 600 on, not out of plane: bends of the carbon "
        "skeleton (15–20 µm)"
    ),
    "hydrogen-torsion": (
        "below 500 cm⁻¹ with more than half of its motion on hydrogens of a four-coordinate "
        "carbon or of nitrogen, oxygen, sulfur or phosphorus: methyl rotors and X–H torsions"
    ),
    "far-infrared": "below 500 cm⁻¹ otherwise: the deformations of the whole skeleton",
    "other": "an imaginary mode, and every mode no rule above takes",
}
"""What each band's name stands for: the rule, in the words a reader of a band needs.

A mode has the first band, in this order, whose rule it meets; the two out-of-plane bands
are tried before the other bands of the windows they share.
"""

_HALF: Final = 0.5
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
_PLANE_NEIGHBOURS: Final = (2, 3)
_MIN_NORMAL: Final = 1e-3
"""Below this sine of the angle at an atom of two neighbours, the atom has no plane."""

_STRETCH_BANDS: Final[dict[HydrogenClass, Band]] = {
    "sp2": "CH-sp2-stretch",
    "sp3": "CH-sp3-stretch",
    "sp": "CH-sp-stretch",
    "NO": "NH-OH-stretch",
    "SP": "SH-PH-stretch",
}
_HETERO_CLASS: Final[dict[str, HydrogenClass]] = {"N": "NO", "O": "NO", "S": "SP", "P": "SP"}


@dataclass(frozen=True)
class _Frame:
    """What the rule reads of a molecule, the same for every mode.

    Attributes:
        hydrogens: Per hydrogen, the heavy atom it sits on and its class.
        normals: Per atom that has a plane, the unit normal of it: a heavy atom of two or
            three neighbours, and the hydrogens on such an atom.
        bonds: Per bond between two heavy atoms, its class and the unit vector along it.
    """

    hydrogens: dict[int, tuple[int, HydrogenClass]]
    normals: dict[int, FloatArray]
    bonds: dict[tuple[int, int], tuple[BondClass, FloatArray]]


@dataclass(frozen=True)
class _Motion:
    """What the rule reads of one mode; every share is of the mode's mass-weighted motion.

    Attributes:
        position: The mode's wavenumber in cm⁻¹.
        on_hydrogens: The share on each class of hydrogen.
        out_of_plane: The share along the normals of the atoms' own planes.
        hydrogens_out_of_plane: The part of that share on hydrogens of three-coordinate carbons.
        stretched: Per class of bond, its share of the squared change of all bond lengths.
    """

    position: float
    on_hydrogens: dict[HydrogenClass, float]
    out_of_plane: float
    hydrogens_out_of_plane: float
    stretched: dict[BondClass, float]


def _hydrogens(geometry: Geometry, bonds: list[set[int]]) -> dict[int, tuple[int, HydrogenClass]]:
    """Return, per hydrogen, the heavy atom nearest to it and the class that atom gives it.

    Raises:
        ValueError: A hydrogen sits on an element the bands have no name for.
    """
    heavy = [atom for atom, symbol in enumerate(geometry.symbols) if symbol != "H"]
    found: dict[int, tuple[int, HydrogenClass]] = {}
    if not heavy:
        return found
    x = geometry.coords_bohr
    for atom, symbol in enumerate(geometry.symbols):
        if symbol != "H":
            continue
        parent = min(heavy, key=lambda other: float(np.linalg.norm(x[atom] - x[other])))
        element, n_neighbours = geometry.symbols[parent], len(bonds[parent])
        if element in _HETERO_CLASS:
            found[atom] = (parent, _HETERO_CLASS[element])
        elif element != "C":
            msg = f"no band for a hydrogen on {element} (atom {parent + 1})"
            raise ValueError(msg)
        elif n_neighbours >= _SP3_NEIGHBOURS:
            found[atom] = (parent, "sp3")
        else:
            found[atom] = (parent, "sp2" if n_neighbours == _SP2_NEIGHBOURS else "sp")
    return found


def _normals(
    geometry: Geometry, bonds: list[set[int]], hydrogens: dict[int, tuple[int, HydrogenClass]]
) -> dict[int, FloatArray]:
    """Return the unit normal of the own plane of every atom that has one.

    A heavy atom of three neighbours has the plane through those three; one of two
    neighbours the plane through itself and the two, unless the three lie on a line. A
    hydrogen has the plane of the atom it sits on. An atom of four neighbours has none.
    """
    x = geometry.coords_bohr
    normals: dict[int, FloatArray] = {}
    for atom, symbol in enumerate(geometry.symbols):
        near = sorted(bonds[atom])
        if symbol == "H" or len(near) not in _PLANE_NEIGHBOURS:
            continue
        corner = x[near[2]] if len(near) == _SP2_NEIGHBOURS else x[atom]
        first, second = x[near[0]] - corner, x[near[1]] - corner
        normal = np.cross(first, second)
        sine = float(np.linalg.norm(normal) / (np.linalg.norm(first) * np.linalg.norm(second)))
        if sine > _MIN_NORMAL:
            normals[atom] = normal / np.linalg.norm(normal)
    for hydrogen, (parent, _) in hydrogens.items():
        if parent in normals:
            normals[hydrogen] = normals[parent]
    return normals


def _bonds(
    geometry: Geometry, bonds: list[set[int]]
) -> dict[tuple[int, int], tuple[BondClass, FloatArray]]:
    """Class every bond between two heavy atoms: a triple bond, a C=O, or plain."""
    symbols, x = geometry.symbols, geometry.coords_bohr
    found: dict[tuple[int, int], tuple[BondClass, FloatArray]] = {}
    for first, near in enumerate(bonds):
        for second in sorted(near):
            if second <= first or "H" in {symbols[first], symbols[second]}:
                continue
            elements = {symbols[first], symbols[second]}
            oxygen = first if symbols[first] == "O" else second
            bond_class: BondClass = "plain"
            if elements == {"C", "O"} and len(bonds[oxygen]) == 1:
                bond_class = "carbonyl"
            elif elements in ({"C"}, {"C", "N"}) and all(
                len(bonds[atom]) <= _TRIPLE_NEIGHBOURS for atom in (first, second)
            ):
                bond_class = "triple"
            axis = x[second] - x[first]
            found[first, second] = (bond_class, axis / np.linalg.norm(axis))
    return found


def _frame(geometry: Geometry) -> _Frame:
    bonds = feature_bonds(geometry)
    hydrogens = _hydrogens(geometry, bonds)
    return _Frame(hydrogens, _normals(geometry, bonds, hydrogens), _bonds(geometry, bonds))


def _motion(position: float, per_atom: FloatArray, step: FloatArray, frame: _Frame) -> _Motion:
    """Read one mode: ``per_atom`` its mass-weighted vector, ``step`` the Cartesian one."""
    on_hydrogens: dict[HydrogenClass, float] = dict.fromkeys(_STRETCH_BANDS, 0.0)
    for hydrogen, (_, hydrogen_class) in frame.hydrogens.items():
        on_hydrogens[hydrogen_class] += float(per_atom[hydrogen] @ per_atom[hydrogen])
    along = {atom: float(per_atom[atom] @ normal) ** 2 for atom, normal in frame.normals.items()}
    stretched: dict[BondClass, float] = {"triple": 0.0, "carbonyl": 0.0, "plain": 0.0}
    for (first, second), (bond_class, axis) in frame.bonds.items():
        stretched[bond_class] += float((step[second] - step[first]) @ axis) ** 2
    total = sum(stretched.values())
    return _Motion(
        position=position,
        on_hydrogens=on_hydrogens,
        out_of_plane=sum(along.values()),
        hydrogens_out_of_plane=sum(
            share
            for atom, share in along.items()
            if atom in frame.hydrogens and frame.hydrogens[atom][1] == "sp2"
        ),
        stretched={name: value / total if total > 0 else 0.0 for name, value in stretched.items()},
    )


def _stretch(motion: _Motion) -> Band | None:
    """Name a hydrogen stretch by its hydrogens, a triple-bond or C=O stretch by its bonds."""
    on_hydrogens = motion.on_hydrogens
    if motion.position > _STRETCH_ABOVE and sum(on_hydrogens.values()) > _HALF:
        return _STRETCH_BANDS[max(on_hydrogens, key=lambda name: on_hydrogens[name])]
    if _TRIPLE_WINDOW[0] < motion.position <= _TRIPLE_WINDOW[1] and (
        motion.stretched["triple"] > _HALF
    ):
        return "triple-bond-stretch"
    if _CARBONYL_WINDOW[0] < motion.position < _CARBONYL_WINDOW[1] and (
        motion.stretched["carbonyl"] > _HALF
    ):
        return "CO-stretch"
    return None


def _bend(motion: _Motion) -> Band | None:
    """Name an out-of-plane mode of its window, then the in-plane bands by their window."""
    position = motion.position
    if _OOP_WINDOW[0] < position < _OOP_WINDOW[1] and motion.out_of_plane >= _HALF:
        return "CH-oop" if motion.hydrogens_out_of_plane >= _HALF else "oop-deformation"
    if not _IN_PLANE_WINDOW[0] <= position < _IN_PLANE_WINDOW[1]:
        return None
    if motion.on_hydrogens["sp3"] > _HALF:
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
        return "hydrogen-torsion" if off_ring > _HALF else "far-infrared"
    return None


def classify(geometry: Geometry, modes: Modes) -> list[Band]:
    """Return the band of each mode of the low level, in the modes' order.

    A mode has the first band of ``RULES`` whose rule it meets; the two out-of-plane bands
    are tried before the other bands of the windows they share. An imaginary mode is "other".

    Raises:
        ValueError: A hydrogen sits on an element the bands have no name for.
    """
    frame = _frame(geometry)
    root_mass = np.sqrt(geometry.masses_amu)[:, None]
    assigned: list[Band] = []
    for position, vector in zip(modes.wavenumbers, modes.vectors.T, strict=True):
        per_atom = vector.reshape(geometry.n_atoms, 3)
        motion = _motion(float(position), per_atom, per_atom / root_mass, frame)
        assigned.append(_stretch(motion) or _bend(motion) or _skeleton(motion) or "other")
    return assigned


def kinds(bands: list[Band]) -> list[Kind]:
    """Return the kind of each band."""
    return [KIND_OF[band] for band in bands]
