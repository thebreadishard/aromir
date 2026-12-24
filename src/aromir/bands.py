"""The band of a vibrational mode, and the kind the band belongs to.

A finer rule than the four families of ``aromir.families``, which stay as they are: the
released networks' errors are measured per family. The families are windows on the
wavenumber axis, so a C=O stretch, a nitrile stretch and a ring pucker all end in
"other". A band is named by the atoms that move: which hydrogens, whether one class of
bond takes more than half of the change of the bond lengths between heavy atoms, and how
much of the motion points out of the nearest plane. Planes are local — a planar atom of
three neighbours, or a bent one between two heavy atoms, has its own, and every other atom
takes those of the nearest such atoms along the bonds, the mean over them where several
are as near — so a molecule with a methyl group or a twist still has its out-of-plane
bends.

Two levels: five kinds, each with its bands. The bands follow the features astronomers
assign in the infrared emission of aromatic molecules (3.3, 3.4, 6.2, 7.7, 8.6, 11–14 and
15–20 µm, the far infrared) and the groups a heteroatom adds.

Where the rule is soft. In a rigid aromatic molecule a mode between 600 and 1050 cm⁻¹ is
out of plane or it is not; in a floppy one (a diaryl ether, a phosphine) a mode can be
half of each, and ``out_of_plane`` returns the share so that a reader can count such
modes. A C–H wag and a ring pucker mix in every molecule, so the border between the two
out-of-plane bands is softer than that of their kind. The plane itself is the second
soft place: an atom at the limit of planar or of bent (an amide or diarylamine nitrogen, a
cumulated N=C=S) has its own plane on one side of the limit and its ring's on the other,
which turns the share of that atom and of what hangs on it.

Every share is a sum of squares over atoms, or over bonds of one class, so it does not
depend on the frame, the atom order or a mode's sign, nor on the basis chosen inside a
pair of modes that symmetry makes degenerate. A share of exactly one half — an atom
between two perpendicular planes moving across both — is decided by rounding.

What the rule does not tell apart: a C≡P stretch lies far below the triple-bond window
and counts with the bands of its window, as an S=O or P=O stretch does; the stretch of a
cumulated N=C=O is a triple-bond stretch when its C=N part takes more than half of the
change and "other" when it does not, as a ketene's is; the single bond between two triple
bonds counts with them; an NH₂ scissor counts as the C–C stretch of its window; an
in-plane wag of an N–H, O–H or CH₂ group below 950 cm⁻¹ counts with the skeleton; and
between 600 and 1050 cm⁻¹ an X–H torsion and the rock of a methyl or CH₂ group out of the
ring plane count with the out-of-plane deformations.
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
        "at 2000 cm⁻¹ or above, more than half of its motion on hydrogens, and of the classes "
        "of hydrogen the largest part on those of a three-coordinate carbon: the aromatic, "
        "vinylic and formyl C–H stretches (3.3 µm)"
    ),
    "CH-sp3-stretch": "the same on a four-coordinate carbon: the aliphatic C–H stretches (3.4 µm)",
    "CH-sp-stretch": (
        "the same on a carbon of fewer than three neighbours: the C–H stretch of a terminal alkyne"
    ),
    "NH-OH-stretch": "the same on nitrogen or oxygen",
    "SH-PH-stretch": "the same on sulfur or phosphorus",
    "triple-bond-stretch": (
        "between 1900 and 2500 cm⁻¹, at most half of its motion on hydrogens, and more than "
        "half of the squared change of the lengths of the bonds between heavy atoms in bonds "
        "that join a carbon to a carbon or a nitrogen, both of at most two neighbours: C≡C "
        "and C≡N (4.4–4.8 µm)"
    ),
    "CO-stretch": (
        "between 1550 and 1950 cm⁻¹, at most half of its motion on hydrogens, and more than "
        "half of that change in bonds of a carbon to an oxygen with no other neighbour: the "
        "C=O stretch (5.6–6.0 µm)"
    ),
    "CH-sp3-deformation": (
        "between 950 and 1950 cm⁻¹, not one of the two out-of-plane bands, with more than half "
        "of its motion on hydrogens of four-coordinate carbons: the CH₃ and CH₂ deformations"
    ),
    "CC-stretch": (
        "between 1500 and 1950 cm⁻¹ and none of the above: the ring C–C stretches (6.2 µm)"
    ),
    "CC-stretch-CH-bend": (
        "between 950 and 1500 cm⁻¹, none of the above and not one of the two out-of-plane "
        "bands: C–C stretches with C–H in-plane bends (7.7 and 8.6 µm)"
    ),
    "CH-oop": (
        "between 600 and 1050 cm⁻¹, at least half of its motion out of plane, and at least "
        "half of its motion that of hydrogens on three-coordinate carbons out of the nearest "
        "plane: the C–H out-of-plane bends (11–14 µm)"
    ),
    "oop-deformation": (
        "between 600 and 1050 cm⁻¹ and at least half of its motion out of plane, but less "
        "than half on those hydrogens: ring puckers, C–H bends mixed with them, and the "
        "out-of-plane motion of a substituent, an X–H torsion among them"
    ),
    "ring-deformation": "between 670 and 950 cm⁻¹ and not one of the two out-of-plane bands",
    "skeleton-bend": (
        "between 500 and 670 cm⁻¹ and not one of the two out-of-plane bands: bends of the "
        "carbon skeleton (15–20 µm)"
    ),
    "hydrogen-torsion": (
        "above 0 and below 500 cm⁻¹ with more than half of its motion on hydrogens of a "
        "four-coordinate carbon or of nitrogen, oxygen, sulfur or phosphorus: methyl rotors "
        "and X–H torsions"
    ),
    "far-infrared": "above 0 and below 500 cm⁻¹ otherwise: the deformations of the whole skeleton",
    "other": "an imaginary mode, and every mode no rule above takes",
}
"""What each band's name stands for: the rule, in the words a reader of a band needs.

A mode has the first band, in this order, whose rule it meets; the two out-of-plane bands
are tried before the other bands of the windows they share. A window holds its lower edge
and not its upper one; the lowest starts above 0.
"""

_HALF: Final = 0.5
_STRETCH_FROM: Final = 2000.0
_TRIPLE_WINDOW: Final = (1900.0, 2500.0)
_CARBONYL_WINDOW: Final = (1550.0, 1950.0)
# The families' out-of-plane window, which leaves both edges out; this one holds 600.
_OOP_WINDOW: Final = (600.0, 1050.0)
_IN_PLANE_WINDOW: Final = (950.0, 1950.0)
_CC_STRETCH_FROM: Final = 1500.0
_RING_DEFORMATION_FROM: Final = 670.0
_SKELETON_BEND_FROM: Final = 500.0
_FOUR_NEIGHBOURS: Final = 4
_THREE_NEIGHBOURS: Final = 3
_TWO_NEIGHBOURS: Final = 2
_PLANAR_WITHIN_BOHR: Final = 0.2
"""A three-coordinate atom is planar when it lies this close to its neighbours' plane."""
_BENT_SINE: Final = 0.3
"""An atom between two heavy atoms has a plane of its own above this sine of its angle,
17° from straight; a nitrile or alkyne carbon, near 180°, has none."""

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
        hydrogens: Per hydrogen bonded to a heavy atom, its class.
        normals: Per atom, the unit normals of the nearest planes, shape (k, 3): one for an
            atom with a plane of its own, the planes of the nearest such atoms along the
            bonds for any other; no entry in a molecule without a plane.
        bonds: Per bond between two heavy atoms, its class and the unit vector along it.
    """

    hydrogens: dict[int, HydrogenClass]
    normals: dict[int, FloatArray]
    bonds: dict[tuple[int, int], tuple[BondClass, FloatArray]]


@dataclass(frozen=True)
class _Motion:
    """What the rule reads of one mode; every share is of the mode's mass-weighted motion.

    Attributes:
        position: The mode's wavenumber in cm⁻¹.
        on_hydrogens: The share on each class of hydrogen.
        out_of_plane: The share along the normals of the nearest planes.
        hydrogens_out_of_plane: The part of that share on hydrogens of three-coordinate carbons.
        stretched: Per class of bond, its share of the squared change of the lengths of all
            bonds between heavy atoms.
    """

    position: float
    on_hydrogens: dict[HydrogenClass, float]
    out_of_plane: float
    hydrogens_out_of_plane: float
    stretched: dict[BondClass, float]


def _hydrogens(geometry: Geometry, bonds: list[set[int]]) -> dict[int, HydrogenClass]:
    """Class every hydrogen by the heavy atom it is bonded to; the nearest, if several.

    Raises:
        ValueError: A hydrogen sits on an element the bands have no name for.
    """
    x = geometry.coords_bohr
    found: dict[int, HydrogenClass] = {}
    for atom, symbol in enumerate(geometry.symbols):
        heavy = [other for other in bonds[atom] if geometry.symbols[other] != "H"]
        if symbol != "H" or not heavy:
            continue
        parent = min(heavy, key=lambda other: float(np.linalg.norm(x[atom] - x[other])))
        element, n_neighbours = geometry.symbols[parent], len(bonds[parent])
        if element in _HETERO_CLASS:
            found[atom] = _HETERO_CLASS[element]
        elif element != "C":
            msg = f"no band for a hydrogen on {element} (atom {parent + 1})"
            raise ValueError(msg)
        elif n_neighbours >= _FOUR_NEIGHBOURS:
            found[atom] = "sp3"
        else:
            found[atom] = "sp2" if n_neighbours == _THREE_NEIGHBOURS else "sp"
    return found


def _own_plane(geometry: Geometry, bonds: list[set[int]], atom: int) -> FloatArray | None:
    """Return the unit normal of an atom's own plane, or None for an atom that has none.

    A planar atom of three neighbours has the plane through the three. An atom of two
    neighbours, both heavy, has the plane through itself and the two when its angle is bent.
    """
    x = geometry.coords_bohr
    near = sorted(bonds[atom])
    if geometry.symbols[atom] == "H":
        return None
    if len(near) == _THREE_NEIGHBOURS:
        normal = np.cross(x[near[1]] - x[near[0]], x[near[2]] - x[near[0]])
        length = float(np.linalg.norm(normal))
        if length == 0.0 or abs(float((x[atom] - x[near[0]]) @ normal)) / length > (
            _PLANAR_WITHIN_BOHR
        ):
            return None
        return np.asarray(normal / length, dtype=float)
    if len(near) == _TWO_NEIGHBOURS and all(geometry.symbols[other] != "H" for other in near):
        first, second = x[near[0]] - x[atom], x[near[1]] - x[atom]
        normal = np.cross(first, second)
        length = float(np.linalg.norm(normal))
        if length > _BENT_SINE * float(np.linalg.norm(first) * np.linalg.norm(second)):
            return np.asarray(normal / length, dtype=float)
    return None


def _nearest_planes(bonds: list[set[int]], own: dict[int, FloatArray], atom: int) -> FloatArray:
    """Return the normals of the planes nearest to an atom along the bonds, shape (k, 3)."""
    seen, shell = {atom}, {atom}
    while shell and not shell & own.keys():
        shell = {other for member in shell for other in bonds[member]} - seen
        seen |= shell
    nearest = [own[member] for member in sorted(shell & own.keys())]
    return np.array(nearest, dtype=float).reshape(-1, 3)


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
            bond_class: BondClass = "plain"
            if elements == {"C", "O"}:
                oxygen = first if symbols[first] == "O" else second
                bond_class = "carbonyl" if len(bonds[oxygen]) == 1 else "plain"
            elif elements in ({"C"}, {"C", "N"}) and all(
                len(bonds[atom]) <= _TWO_NEIGHBOURS for atom in (first, second)
            ):
                bond_class = "triple"
            axis = x[second] - x[first]
            found[first, second] = (bond_class, axis / np.linalg.norm(axis))
    return found


def _frame(geometry: Geometry) -> _Frame:
    """Read what the rule needs of a molecule."""
    bonds = feature_bonds(geometry)
    own = {
        atom: normal
        for atom in range(geometry.n_atoms)
        if (normal := _own_plane(geometry, bonds, atom)) is not None
    }
    normals = {atom: _nearest_planes(bonds, own, atom) for atom in range(geometry.n_atoms)}
    return _Frame(
        hydrogens=_hydrogens(geometry, bonds),
        normals={atom: planes for atom, planes in normals.items() if len(planes)},
        bonds=_bonds(geometry, bonds),
    )


def _motion(position: float, per_atom: FloatArray, step: FloatArray, frame: _Frame) -> _Motion:
    """Read one mode: ``per_atom`` its mass-weighted vector, ``step`` the Cartesian one."""
    on_hydrogens: dict[HydrogenClass, float] = dict.fromkeys(_STRETCH_BANDS, 0.0)
    for hydrogen, hydrogen_class in frame.hydrogens.items():
        on_hydrogens[hydrogen_class] += float(per_atom[hydrogen] @ per_atom[hydrogen])
    along = {
        atom: float(np.mean((planes @ per_atom[atom]) ** 2))
        for atom, planes in frame.normals.items()
    }
    stretched: dict[BondClass, float] = {"triple": 0.0, "carbonyl": 0.0, "plain": 0.0}
    for (first, second), (bond_class, axis) in frame.bonds.items():
        stretched[bond_class] += float((step[second] - step[first]) @ axis) ** 2
    total = sum(stretched.values())
    return _Motion(
        position=position,
        on_hydrogens=on_hydrogens,
        out_of_plane=sum(along.values()),
        hydrogens_out_of_plane=sum(
            share for atom, share in along.items() if frame.hydrogens.get(atom) == "sp2"
        ),
        stretched={name: value / total if total > 0 else 0.0 for name, value in stretched.items()},
    )


def _motions(geometry: Geometry, modes: Modes) -> list[_Motion]:
    frame = _frame(geometry)
    root_mass = np.sqrt(geometry.masses_amu)[:, None]
    read = []
    for position, vector in zip(modes.wavenumbers, modes.vectors.T, strict=True):
        per_atom = vector.reshape(geometry.n_atoms, 3)
        read.append(_motion(float(position), per_atom, per_atom / root_mass, frame))
    return read


def _stretch(motion: _Motion) -> Band | None:
    """Name a hydrogen stretch by its hydrogens, a triple-bond or C=O stretch by its bonds."""
    on_hydrogens = motion.on_hydrogens
    if sum(on_hydrogens.values()) > _HALF:
        if motion.position < _STRETCH_FROM:
            return None
        return _STRETCH_BANDS[max(on_hydrogens, key=lambda name: on_hydrogens[name])]
    if _TRIPLE_WINDOW[0] <= motion.position < _TRIPLE_WINDOW[1] and (
        motion.stretched["triple"] > _HALF
    ):
        return "triple-bond-stretch"
    if _CARBONYL_WINDOW[0] <= motion.position < _CARBONYL_WINDOW[1] and (
        motion.stretched["carbonyl"] > _HALF
    ):
        return "CO-stretch"
    return None


def _bend(motion: _Motion) -> Band | None:
    """Name an out-of-plane mode of its window, then the in-plane bands by their window."""
    position = motion.position
    if _OOP_WINDOW[0] <= position < _OOP_WINDOW[1] and motion.out_of_plane >= _HALF:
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
    return [
        _stretch(motion) or _bend(motion) or _skeleton(motion) or "other"
        for motion in _motions(geometry, modes)
    ]


def out_of_plane(geometry: Geometry, modes: Modes) -> FloatArray:
    """Return, per mode, the share of its mass-weighted motion out of the nearest planes.

    Near 0 or near 1 in a rigid aromatic molecule; a mode between 600 and 1050 cm⁻¹ is of
    the kind out of plane from one half on, so a share near one half marks a mode whose
    kind a small change of the molecule could turn.

    Raises:
        ValueError: A hydrogen sits on an element the bands have no name for.
    """
    return np.array([motion.out_of_plane for motion in _motions(geometry, modes)], dtype=float)


def kinds(bands: list[Band]) -> list[Kind]:
    """Return the kind of each band."""
    return [KIND_OF[band] for band in bands]
