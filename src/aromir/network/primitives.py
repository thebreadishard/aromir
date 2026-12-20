"""Redundant primitive internal coordinates, as geomeTRIC builds them.

The network predicts its correction in internal coordinates: bonds, angles, dihedrals and
out-of-plane bends. Their Wilson B matrix carries a correction ΔF to Cartesian
coordinates as ΔH = Bᵀ ΔF B, which is symmetric and free of translations and rotations
by construction (but for a bent linear angle, whose row holds a small share of a
rotation: 5e-4 at the start geometry of phenyl isocyanate).

geomeTRIC keeps two of the three angles at a planar centre and chooses by atom number, so
two atom orders of one molecule get different primitives. The ``canonical`` angle choice
builds the primitives on the atoms in a canonical order instead. Canonical ranks see only
the bond graph, and graph-equivalent atoms need not be equivalent in space: the two ortho
carbons of a twisted phenyl ring, one nearer the other ring. The ``canonical_spatial``
choice splits such ties by the atoms' distances first, so that what still ties is
equivalent in space too and any tie-break gives a symmetry image. A dihedral near ±π jumps
by 2π under a tiny distortion; the ``cos`` encoding gives the features cos φ, which does
not jump, and ``cossin`` adds sin φ. geomeTRIC builds a linear centre's two bends on a lab
axis, so their rows turn with the molecule's orientation; the ``molecule`` linear reference
builds them on a direction of the molecule instead, and changes nothing elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal, Self

import numpy as np
from geometric.internal import (
    Angle,
    Dihedral,
    Distance,
    LinearAngle,
    OutOfPlane,
    PrimitiveInternalCoordinates,
)
from geometric.molecule import Molecule
from pydantic import BaseModel, ConfigDict, model_validator
from rdkit import Chem
from scipy.sparse.csgraph import connected_components

from aromir.constants import ANGSTROM_PER_BOHR
from aromir.errors import InternalCoordinatesError
from aromir.network import graph
from aromir.vibrations import N_RIGID_MOTIONS

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from aromir.molecule import FloatArray, Geometry

Primitive = Any
"""One geomeTRIC primitive (geomeTRIC ships no type information)."""

PRIMITIVE_KINDS: Final = ("Distance", "Angle", "Dihedral", "OutOfPlane", "LinearAngle", "other")
BOND: Final = 0
ANGLE: Final = 1
DIHEDRAL: Final = 2
OUT_OF_PLANE: Final = 3
LINEAR_ANGLE: Final = 4
OTHER: Final = 5

_PARITY_TOLERANCE: Final = 1e-6

_AXIS_GAP: Final = 1e-2
"""A linear reference's two perpendicular second moments must differ by more than this
share of the larger. A distortion of the geometry turns the axis by about its own size over
their gap, so a centre nearly symmetric about its axis (an allene's, 4e-4) would get an axis
that jumps between near-identical geometries; it is refused instead. Over the 315 linear
centres of the networks' training corpus the smallest gap is 0.43."""

_SIGN_TIE: Final = 1e-9
"""A third moment within this share of its scale is a symmetry's zero, and the listing sets
the sign. A rotation changes it by rounding, 1e-15; over the corpus the smallest is 9e-7,
phenylacetylene's and its kin's near-symmetry, which is optimiser noise: there the sign
follows the noise, and a new optimisation can turn both bends' rows. That is a sign gauge
the head must be covariant under (TASKS 349 step 2), not something a rule can fix."""

_TIE_DISTANCE_BOHR: Final = 1e-8
"""Graph-equivalent atoms whose distance signatures agree this closely, directly or through
a chain of such atoms, count as equivalent in space. It absorbs only the rounding of a
distance between presentations of one geometry (a rotation changes one by about 1e-14
bohr); a geometry's own symmetry noise (1.8e-6 to 3.4e-3 bohr over the trainer's pin
corpus) is split by the geometry itself, the same in every writing. A looser tolerance
merges atoms that differ for real once one atom is set apart, and the tie-break then
follows the writing again: 1e-4 to 1e-2 fail the symmetry-image tests on biphenyl."""

_SMALLEST_REAL: Final = 1e-6
"""Singular value 3N − 6 of B, as a share of the largest, must lie above this. A real value
falls with the length of the molecule — 1.0e-2 at the least over the 1,240 molecules of the
networks' training corpus (60 atoms at most), 1.4e-3 for a rod of eight rings and 96 atoms
— and a value that is no direction of the primitives is rounding residue, 1e-15."""

_LARGEST_NULL: Final = 1e-3
"""Singular value 3N − 5 of B, as a share of the largest, must lie at or below this. Over
the corpus every such value is below 4e-15, but for diphenylacetylene, 3.5e-8: geomeTRIC
measures a linear angle against a fixed axis, and where two such groups share an axis that
is bent by θ rad a rotation enters B at about 0.01 θ of the largest value. Start geometries
of unsymmetrical alkynes and allenes reach 4e-4; the limit is a bend of about 0.1 rad."""

_LARGEST_NULL_OF_REAL: Final = 0.1
"""Singular value 3N − 5 of B must also lie at or below this share of value 3N − 6: the
error of dropping a rotation follows their ratio. Up to 60 atoms the largest ratio measured
is 0.064 (1,2-bis(phenylethynyl)benzene, B⁺ off by 0.5 %); a rod of twelve rings joined by
alkynes (144 atoms) has 0.2 at its start geometry, and its B⁺ would be off by 23 %."""


class PrimitiveSettings(BaseModel):
    """How the primitives are built and how a dihedral's value enters the features."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    angle_choice: Literal["geometric", "canonical", "canonical_spatial"] = "geometric"
    dihedral_encoding: Literal["raw", "cos", "cossin"] = "raw"
    linear_reference: Literal["lab", "molecule"] = "lab"
    sign_free: bool = False
    """Every value whose sign is a convention enters the pair features as its magnitude.

    So does the coupling F_ij of a pair holding a dihedral, out-of-plane, linear or other
    primitive; a pair of bonds and angles keeps its coupling's sign, which is physical.
    """
    phosphorus: bool = False
    """A primitive's features hold an element slot for phosphorus, after the others.

    Networks trained without it have no such slot and cannot read a molecule with
    phosphorus.
    """

    @model_validator(mode="after")
    def _sign_free_needs_cos(self) -> Self:
        if self.sign_free and self.dihedral_encoding != "cos":
            msg = (
                "sign_free needs dihedral_encoding 'cos', the only encoding without a sign; "
                f"got {self.dihedral_encoding!r}"
            )
            raise ValueError(msg)
        return self


@dataclass(frozen=True, eq=False)
class Primitives:
    """A molecule's primitives and the geometry they were built on.

    Attributes:
        internals: geomeTRIC's primitives, K of them.
        built_on: The geometry in the order the primitives number its atoms.
        order: ``built_on``'s atom k is the input geometry's atom ``order[k]``.
        wilson_b: The Wilson B matrix (K, 3N), columns in the input geometry's atom order.
        linear_reference: Where the linear bends' reference comes from.
    """

    internals: list[Primitive]
    built_on: Geometry
    order: NDArray[np.int64]
    wilson_b: FloatArray
    linear_reference: Literal["lab", "molecule"]

    def atoms(self, index: int) -> tuple[int, ...]:
        """Return a primitive's atoms as indices into ``built_on``."""
        primitive = self.internals[index]
        return tuple(getattr(primitive, key) for key in "abcd" if hasattr(primitive, key))

    def value(self, index: int) -> float:
        """Return a primitive's value at ``built_on`` (bohr or radians)."""
        return float(self.internals[index].value(self.built_on.coords_bohr.ravel()))


def kind(primitive: Primitive) -> int:
    """Return a primitive's index into ``PRIMITIVE_KINDS``."""
    for index, cls in enumerate((Distance, Angle, Dihedral, OutOfPlane, LinearAngle)):
        if isinstance(primitive, cls):
            return index
    return OTHER


def _feature_graph(geometry: Geometry) -> Chem.RWMol:
    """Return the element-labelled feature bond graph as an RDKit molecule (single bonds)."""
    molecule = Chem.RWMol()
    for symbol in geometry.symbols:
        molecule.AddAtom(Chem.Atom(symbol))
    for atom, neighbours in enumerate(graph.feature_bonds(geometry)):
        for neighbour in neighbours:
            if atom < neighbour:
                molecule.AddBond(atom, neighbour, Chem.BondType.SINGLE)
    molecule.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(molecule)
    return molecule


def canonical_order(geometry: Geometry) -> NDArray[np.int64]:
    """Return the atom indices in RDKit's canonical rank order on the feature bond graph.

    Position q holds the input index of the atom ranked q. RDKit breaks a tie between
    graph-equivalent atoms by the input order, so atoms that are equivalent in the graph
    but not in space get an order that depends on the writing (``spatial_order`` does not).
    """
    ranks = list(Chem.CanonicalRankAtoms(_feature_graph(geometry), breakTies=True))
    return np.argsort(ranks, kind="stable")


def spatial_order(geometry: Geometry) -> NDArray[np.int64]:
    """Return the atom indices in canonical order with graph ties broken in space.

    RDKit's graph classes are split by the atoms' distances to every class until no class
    splits further (``refined_classes``). A class that still ties is taken as equivalent in
    space: its atom first in RDKit's order is set apart and the classes are refined again,
    until every atom stands alone. Rotation, reflection and the writing leave every distance
    as it is, so the orders they give differ at most by a symmetry of the molecule. One atom
    is set apart at a time so that the later choices follow the first; breaking every tie at
    once can pair an ortho atom with the other meta atom. This rests on the refined classes
    being the molecule's symmetry orbits: distance refinement can in principle leave two
    inequivalent atoms tied, and the tie-break between them then follows the writing. None
    of the trainer's 27 pin molecules does.
    """
    molecule = _feature_graph(geometry)
    classes: NDArray[np.int64] = np.asarray(
        list(Chem.CanonicalRankAtoms(molecule, breakTies=False)), dtype=np.int64
    )
    tie_break = np.asarray(list(Chem.CanonicalRankAtoms(molecule, breakTies=True)))
    x = geometry.coords_bohr
    distances = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
    classes = refined_classes(classes, distances)
    while len(np.unique(classes)) < len(classes):
        labels, counts = np.unique(classes, return_counts=True)
        tied = np.flatnonzero(classes == labels[np.argmax(counts > 1)])
        first = tied[np.argmin(tie_break[tied])]
        apart = 2 * classes + 1
        apart[first] -= 1
        classes = refined_classes(np.unique(apart, return_inverse=True)[1], distances)
    return np.argsort(classes, kind="stable")


def refined_classes(classes: NDArray[np.int64], distances: FloatArray) -> NDArray[np.int64]:
    """Return dense class labels, each a part of one input class, refined until stable.

    Each round is ``split_by_distances``; a split keeps the input classes' order.
    """
    n_classes = 0
    while len(np.unique(classes)) != n_classes:
        n_classes = len(np.unique(classes))
        classes = split_by_distances(classes, distances)
    return classes


def distance_signatures(classes: NDArray[np.int64], distances: FloatArray) -> FloatArray:
    """Return each atom's distances to the other atoms, by class and sorted within a class.

    The result is (N, N − 1): atoms of one class get aligned blocks of equal length.
    """
    rows = []
    for atom in range(len(classes)):
        by_class = np.lexsort((distances[atom], classes))
        rows.append(distances[atom][by_class[by_class != atom]])
    return np.asarray(rows, dtype=float)


def split_by_distances(classes: NDArray[np.int64], distances: FloatArray) -> NDArray[np.int64]:
    """Return one refinement of ``classes`` by the atoms' distance signatures.

    Each class splits into the connected components of 'signatures agree to
    ``_TIE_DISTANCE_BOHR``', a relation made transitive so that no writing can decide where
    a chain of near-equal atoms breaks. The parts of a class are ordered by their smallest
    signature on a grid of a tenth of the tolerance: two parts differ beyond the tolerance
    in some entry, so the grid keeps them apart, and an exactly symmetric geometry's
    entries, equal but for a rotation's rounding, fall on one grid point.
    """
    signatures = distance_signatures(classes, distances)
    gridded = np.rint(signatures / (_TIE_DISTANCE_BOHR / 10)).astype(np.int64)
    parts = []
    for label in np.unique(classes):
        members = np.flatnonzero(classes == label)
        signature = signatures[members]
        gap = np.max(np.abs(signature[:, None, :] - signature[None, :, :]), axis=-1)
        _count, component = connected_components(gap <= _TIE_DISTANCE_BOHR, directed=False)
        for part in np.unique(component):
            atoms = members[component == part]
            smallest = min(tuple(gridded[atom].tolist()) for atom in atoms)
            parts.append((int(label), smallest, atoms))
    refined = np.empty(len(classes), dtype=np.int64)
    for new_label, (_label, _smallest, atoms) in enumerate(
        sorted(parts, key=lambda part: part[:2])
    ):
        refined[atoms] = new_label
    return refined


def build_order(geometry: Geometry, settings: PrimitiveSettings) -> NDArray[np.int64]:
    """Return the atom order the primitives are built in under ``settings.angle_choice``."""
    if settings.angle_choice == "canonical":
        return canonical_order(geometry)
    if settings.angle_choice == "canonical_spatial":
        return spatial_order(geometry)
    return np.arange(geometry.n_atoms)


def _geometric_coordinates(geometry: Geometry) -> Any:  # noqa: ANN401  a geomeTRIC object
    molecule = Molecule()
    molecule.elem = list(geometry.symbols)
    molecule.xyzs = [geometry.coords_bohr * ANGSTROM_PER_BOHR]
    return PrimitiveInternalCoordinates(molecule, build=True, connect=True, addcart=False)


def build(geometry: Geometry, settings: PrimitiveSettings) -> Primitives:
    """Build a geometry's primitives and their Wilson B matrix."""
    order = build_order(geometry, settings)
    built_on = geometry.reordered(order.tolist())
    coordinates = _geometric_coordinates(built_on)
    set_linear_references(coordinates.Internals, built_on.coords_bohr, settings.linear_reference)
    b_built = np.asarray(coordinates.wilsonB(built_on.coords_bohr.ravel()), dtype=float)
    wilson_b = np.empty_like(b_built)
    wilson_b[:, (3 * order[:, None] + np.arange(3)).ravel()] = b_built
    return Primitives(
        list(coordinates.Internals), built_on, order, wilson_b, settings.linear_reference
    )


def linear_reference(coords_bohr: FloatArray, centre: tuple[int, int, int]) -> FloatArray:
    """Return the reference direction of a linear centre a–b–c, from the atoms around it.

    geomeTRIC builds a linear centre's two bends on the lab axis least parallel to a–c, so
    their B rows turn with the molecule's orientation. This direction is the principal axis
    of the other atoms' second moment perpendicular to a–c about b, each weighted 1/r² so
    that the near ones decide. Its sign makes the weighted third moment along it positive;
    where a symmetry makes that vanish, the first atom in the listing that lies off the plane
    through the axis puts itself on the positive side. Near a symmetry the sign follows the
    geometry's small asymmetry; at an exact one the two signs are images of each other.

    Args:
        coords_bohr: (N, 3), the geometry the primitives are evaluated at.
        centre: The atom indices a, b, c, b the middle atom.

    Raises:
        InternalCoordinatesError: The atoms around the centre are symmetric about its axis,
            or there are none off it: no direction of the molecule is singled out.
    """
    a, b, c = centre
    x = np.asarray(coords_bohr, dtype=float).reshape(-1, 3)
    axis = x[c] - x[a]
    axis = axis / np.linalg.norm(axis)
    offsets = np.delete(x, b, axis=0) - x[b]
    across = offsets - np.outer(offsets @ axis, axis)
    weights = 1.0 / np.einsum("ij,ij->i", offsets, offsets)
    values, vectors = np.linalg.eigh((weights[:, None] * across).T @ across)
    if values[2] - values[1] <= _AXIS_GAP * values[2]:
        msg = (
            f"linear centre {a}-{b}-{c}: the atoms around it are symmetric about its axis "
            f"(perpendicular second moments {values[1]:.3e} and {values[2]:.3e}), so no "
            "direction of the molecule fixes the reference of its bends"
        )
        raise InternalCoordinatesError(msg)
    reference = vectors[:, 2]
    along = across @ reference
    third = float(weights @ along**3)
    if abs(third) > _SIGN_TIE * float(weights @ np.abs(along) ** 3):
        sign = np.sign(third)
    else:
        sign = np.sign(along[np.flatnonzero(np.abs(along) > _SIGN_TIE * np.abs(along).max())[0]])
    return np.asarray(sign * reference, dtype=float)


def set_linear_references(
    internals: list[Primitive],
    coords_bohr: FloatArray,
    choice: Literal["lab", "molecule"],
) -> None:
    """Give every linear bend among ``internals`` the reference ``choice`` names.

    Under ``lab`` geomeTRIC keeps its own, which it sets at its first evaluation; under
    ``molecule`` each bend gets ``linear_reference`` of its centre at ``coords_bohr``.
    """
    if choice == "lab":
        return
    for primitive in internals:
        if isinstance(primitive, LinearAngle):
            primitive.e0 = linear_reference(coords_bohr, (primitive.a, primitive.b, primitive.c))
            primitive.stored_dot2 = 0.0


def pseudo_inverse(wilson_b: FloatArray) -> FloatArray:
    """Return B⁺ from exactly the 3N − 6 largest singular values of a Wilson B matrix.

    Internal coordinates do not change under the six rigid motions, so of B's 3N columns
    3N − 6 are independent and every further singular value is rounding residue, or the
    small share of a rotation that a bent linear angle lets in. A cutoff relative to the
    largest value sits inside that residue: at ``np.linalg.pinv``'s default of 1e-15 one
    LAPACK build returns a null value of 9e-16 and drops it, another returns 7e-15 for the
    same matrix and keeps it, and B⁺ reaches 1e13. The count is known, so the count
    decides, and the values on either side of it are checked against where they belong.

    Args:
        wilson_b: (K, 3N), the derivatives of K primitives to the Cartesian coordinates of
            a non-linear molecule.

    Raises:
        InternalCoordinatesError: B is not finite, or the primitives span fewer than
            3N − 6 directions, or more.
    """
    n_primitives, n_cartesian = wilson_b.shape
    n_internal = n_cartesian - N_RIGID_MOTIONS
    if n_internal < 1 or n_primitives < n_internal:
        msg = (
            f"{n_primitives} primitives on {n_cartesian} Cartesian coordinates span fewer "
            f"than 3N − 6 = {n_internal} directions"
        )
        raise InternalCoordinatesError(msg)
    if not np.isfinite(wilson_b).all() or not wilson_b.any():
        msg = "the Wilson B matrix is zero or not finite"
        raise InternalCoordinatesError(msg)
    left, values, right = np.linalg.svd(wilson_b, full_matrices=False)
    if values[n_internal - 1] <= _SMALLEST_REAL * values[0]:
        msg = (
            f"the primitives span fewer than 3N − 6 = {n_internal} directions: singular "
            f"value {n_internal} of B is {values[n_internal - 1]:.1e}, the largest "
            f"{values[0]:.1e}"
        )
        raise InternalCoordinatesError(msg)
    if len(values) > n_internal and values[n_internal] > _LARGEST_NULL * values[0]:
        msg = (
            f"the primitives span more than 3N − 6 = {n_internal} directions: singular "
            f"value {n_internal + 1} of B is {values[n_internal]:.1e}, the largest "
            f"{values[0]:.1e}; a linear molecule, or a linear group (an alkyne between two "
            "groups, an allene) bent by more than about 6°, whose angles' rows then hold "
            "a rotation"
        )
        raise InternalCoordinatesError(msg)
    if (
        len(values) > n_internal
        and values[n_internal] > _LARGEST_NULL_OF_REAL * values[n_internal - 1]
    ):
        msg = (
            f"singular values {n_internal} and {n_internal + 1} of B, "
            f"{values[n_internal - 1]:.1e} and {values[n_internal]:.1e}, are too close to "
            "tell the last internal direction from a rotation that bent linear groups let "
            "in (a long molecule with several alkynes or allenes)"
        )
        raise InternalCoordinatesError(msg)
    kept = (right[:n_internal].T / values[:n_internal]) @ left[:, :n_internal].T
    return np.asarray(kept, dtype=float)


def internal_force_constants(hessian: FloatArray, wilson_b: FloatArray) -> FloatArray:
    """Return F = B⁺ᵀ H B⁺, the minimum-norm internal form of a Cartesian Hessian."""
    inverse = pseudo_inverse(wilson_b)
    return np.asarray(inverse.T @ hessian @ inverse, dtype=float)


def parities(primitives: Primitives) -> tuple[NDArray[np.bool_], FloatArray]:
    """Return which primitives change sign under a reflection, and sin(value) of those.

    Decided numerically, not by kind: each B row at the geometry mirrored through z = 0 is
    compared with the mirrored B row. sin(value) is the pseudo-scalar an odd primitive
    carries; it is zero for the even ones and for a planar molecule.

    Raises:
        ValueError: A primitive is neither even nor odd, which no primitive should be.
    """
    coordinates = _geometric_coordinates(primitives.built_on)
    x = primitives.built_on.coords_bohr
    mirror = np.diag([1.0, 1.0, -1.0])
    set_linear_references(coordinates.Internals, x, primitives.linear_reference)
    b_here = np.asarray(coordinates.wilsonB(x.ravel()))
    # the molecule's reference is mirrored with it
    set_linear_references(coordinates.Internals, x @ mirror, primitives.linear_reference)
    b_mirrored = np.asarray(coordinates.wilsonB((x @ mirror).ravel()))
    expected = (b_here.reshape(len(b_here), -1, 3) @ mirror).reshape(len(b_here), -1)
    norms = np.linalg.norm(b_mirrored, axis=1) * np.linalg.norm(expected, axis=1) + 1e-300
    cosine = (b_mirrored * expected).sum(axis=1) / norms
    worst = float(np.abs(np.abs(cosine) - 1.0).max())
    if worst > _PARITY_TOLERANCE:
        msg = f"a primitive is neither even nor odd under a reflection (|cos| off by {worst:.1e})"
        raise ValueError(msg)
    odd = cosine < 0
    sines = np.array(
        [np.sin(primitives.value(k)) if odd[k] else 0.0 for k in range(len(odd))], dtype=float
    )
    return odd, sines
