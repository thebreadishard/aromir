"""A molecule's point-group operations and the normal-mode pairs they make degenerate.

Degeneracy that the anharmonic constants are averaged over is a property of the point
group, so it is read from the group and not from a gap in frequency: a gap of 0.5 cm⁻¹
paired accidental neighbours of asymmetric tops and missed a pair of coronene that the
quadrature split by 0.70 cm⁻¹.

Operations come from the geometry alone: candidate orthogonal maps send three
non-collinear reference atoms onto same-element atoms with the same pairwise distances
(Kabsch); a candidate is kept when it maps every atom onto a same-element atom within the
tolerance; for a planar molecule the reflection through the plane and its products are
added; the set is closed under products. No character tables.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np

if TYPE_CHECKING:
    from aromir.molecule import FloatArray

ORTHONORMAL_TOL: Final = 1e-8
"""The largest |qᵀq − I| accepted for the mode columns."""
PAIR_GAP_REL: Final = 1e-9
"""Relative eigenvalue gap of the symmetrised mode operator below which two directions are
one plane: exact by symmetry."""
SYMMETRIZE_PASSES: Final = 5
"""Symmetrising passes before a geometry that does not settle is refused."""
IRREDUCIBLE_TOL: Final = 1e-6
"""An operation's 2 × 2 action differs from its transpose, or two actions fail to commute,
by more than this."""
PAIR_WEIGHT_MIN: Final = 0.5
"""A mode carries a plane when at least this much of its norm lies in it."""
COLLINEAR_MIN: Final = 1e-3
"""|(b − a) × (c − a)| (bohr²) above which three atoms fix an orientation."""
PLANAR_REL: Final = 1e-6
"""Smallest second moment over the largest below which the molecule is planar."""
SEARCH_TOL_BOHR: Final = 0.02
"""How far an atom's image may lie from a same-element atom while the group is searched."""
EXACT_TOL_BOHR: Final = 1e-6
"""The same, on the symmetrised geometry."""
_TRIPLE: Final = 3

Operation = tuple["FloatArray", list[int]]


def _kabsch(a: FloatArray, b: FloatArray) -> FloatArray:
    """Return the orthogonal R (proper or improper) minimising |R a − b| for centred 3 × m sets."""
    left, _, right = np.linalg.svd(b @ a.T)
    return np.asarray(left @ right, dtype=float)


def _kabsch_both(a: FloatArray, b: FloatArray) -> list[FloatArray]:
    """Return Kabsch's solution and the one with the weakest singular direction flipped.

    For three atoms nearly coplanar with the centre that direction is undetermined, so a
    proper operation can come out improper or the reverse: both are tried.
    """
    left, _, right = np.linalg.svd(b @ a.T)
    return [left @ right, left @ np.diag([1.0, 1.0, -1.0]) @ right]


@dataclass(frozen=True, eq=False)
class _Frame:
    """The centred coordinates, the elements, the plane's normal (None when not planar)."""

    x: FloatArray
    symbols: tuple[str, ...]
    normal: FloatArray | None
    tol: float

    @classmethod
    def build(cls, symbols: tuple[str, ...], coords_bohr: FloatArray, tol: float) -> _Frame:
        x = np.asarray(coords_bohr, dtype=float)
        x = x - x.mean(axis=0)
        moments, axes = np.linalg.eigh(x.T @ x)
        normal = axes[:, 0] if moments[0] < PLANAR_REL * max(moments[-1], 1.0) else None
        return cls(x, symbols, normal, tol)

    def reflection(self) -> FloatArray:
        if self.normal is None:
            msg = "a molecule that is not planar has no molecular plane to reflect through"
            raise ValueError(msg)
        return np.eye(3) - 2 * np.outer(self.normal, self.normal)


def _permutation(frame: _Frame, rotation: FloatArray) -> list[int] | None:
    """Return the atom permutation a map induces, or None when it is not a symmetry."""
    x, symbols = frame.x, frame.symbols
    image = x @ rotation.T
    permutation = []
    for i in range(len(x)):
        distance = np.linalg.norm(x - image[i], axis=1)
        j = int(np.argmin(distance))
        if distance[j] > frame.tol or symbols[j] != symbols[i]:
            return None
        permutation.append(j)
    return permutation if len(set(permutation)) == len(permutation) else None


def _refit(frame: _Frame, permutation: list[int], *, improper: bool) -> FloatArray | None:
    """Return the map of the given handedness fitted over all atoms, or None if it misses one."""
    fitted = _kabsch(frame.x.T, frame.x[permutation].T)
    if (np.linalg.det(fitted) < 0) != improper:
        if frame.normal is None:
            return None
        fitted = frame.reflection() @ fitted
    if np.abs(frame.x @ fitted.T - frame.x[permutation]).max() > frame.tol:
        return None
    return fitted


def _reference_triple(frame: _Frame) -> tuple[int, int, int]:
    """Return three non-collinear atoms, heavy atoms and atoms far from the centre first."""
    x, symbols = frame.x, frame.symbols
    order = sorted(range(len(x)), key=lambda i: (symbols[i] == "H", -np.linalg.norm(x[i])))
    for a, b, c in itertools.combinations(order, _TRIPLE):
        if np.linalg.norm(np.cross(x[b] - x[a], x[c] - x[a])) > COLLINEAR_MIN:
            return a, b, c
    msg = "no three non-collinear atoms: a linear molecule has no such point group here"
    raise ValueError(msg)


def _image_triples(frame: _Frame, reference: tuple[int, int, int]) -> list[tuple[int, ...]]:
    """Return every ordered same-element triple with the reference triple's distances."""
    x, symbols, tol = frame.x, frame.symbols, frame.tol
    a, b, c = reference
    want = (np.linalg.norm(x[a] - x[b]), np.linalg.norm(x[a] - x[c]), np.linalg.norm(x[b] - x[c]))
    elements = (symbols[a], symbols[b], symbols[c])
    out: list[tuple[int, ...]] = []
    for triple in itertools.permutations(range(len(x)), _TRIPLE):
        if tuple(symbols[i] for i in triple) != elements:
            continue
        p, r, s = triple
        have = (
            np.linalg.norm(x[p] - x[r]),
            np.linalg.norm(x[p] - x[s]),
            np.linalg.norm(x[r] - x[s]),
        )
        if all(abs(h - w) <= tol for h, w in zip(have, want, strict=True)):
            out.append(triple)
    return out


def _candidates(frame: _Frame) -> list[FloatArray]:
    """Return maps of the reference triple onto each image triple, and their plane partners."""
    reference = _reference_triple(frame)
    a = frame.x[list(reference)].T
    out = []
    for image in _image_triples(frame, reference):
        for rotation in _kabsch_both(a, frame.x[list(image)].T):
            out.append(rotation)
            if frame.normal is not None:
                mirror = frame.reflection()
                out += [mirror @ rotation, rotation @ mirror]
    return out


def point_group_ops(
    symbols: tuple[str, ...], coords_bohr: FloatArray, tol: float = SEARCH_TOL_BOHR
) -> list[Operation]:
    """Return every operation (R, permutation) of the molecule within ``tol`` bohr.

    ``R x_i ≈ x_perm[i]`` for atoms of one element, about the coordinates' mean; the
    identity is included. An operation is identified by its permutation and handedness and
    refitted over all atoms.
    """
    frame = _Frame.build(symbols, coords_bohr, tol)
    operations: list[Operation] = []
    keys: set[tuple[tuple[int, ...], bool]] = set()

    def accept(rotation: FloatArray) -> bool:
        permutation = _permutation(frame, rotation)
        if permutation is None:
            return False
        improper = bool(np.linalg.det(rotation) < 0)
        key = (tuple(permutation), improper)
        if key in keys:
            return False
        fitted = _refit(frame, permutation, improper=improper)
        if fitted is None:
            return False
        keys.add(key)
        operations.append((fitted, permutation))
        return True

    for rotation in _candidates(frame):
        if np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6):
            accept(rotation)
    changed = True
    while changed:  # closed under products; the groups here are small
        changed = False
        for (first, _), (second, _) in list(itertools.product(operations, operations)):
            changed |= accept(first @ second)
    return operations


def _representation(operations: list[Operation], n: int) -> list[FloatArray]:
    """Return the 3n × 3n Cartesian representation matrix of every operation."""
    out = []
    for rotation, permutation in operations:
        matrix = np.zeros((3 * n, 3 * n))
        for i in range(n):
            matrix[3 * permutation[i] : 3 * permutation[i] + 3, 3 * i : 3 * i + 3] = rotation
        out.append(matrix)
    return out


def _check_group(operations: list[Operation]) -> None:
    """Refuse operations whose permutations are not closed under composition.

    A geometry too far from its symmetry gives a subset of the group, and pairs read from it
    would be lost without notice.
    """
    keys = {tuple(p) for _, p in operations}
    for (_, first), (_, second) in itertools.product(operations, operations):
        if tuple(first[k] for k in second) not in keys:
            msg = (
                f"the {len(operations)} operations found are not a closed group: the "
                "geometry is too far from its symmetry for the tolerance"
            )
            raise ValueError(msg)


def _symmetrized(symbols: tuple[str, ...], coords_bohr: FloatArray) -> FloatArray:
    """Return the geometry about its mean, averaged over its group."""
    x = np.asarray(coords_bohr, dtype=float)
    x = x - x.mean(axis=0)
    operations = point_group_ops(symbols, x)
    _check_group(operations)
    images = [
        np.array([rotation.T @ x[permutation[i]] for i in range(len(x))])
        for rotation, permutation in operations
    ]
    return np.asarray(np.mean(images, axis=0), dtype=float)


def _exact_operations(symbols: tuple[str, ...], coords_bohr: FloatArray) -> list[Operation]:
    """Return the group's operations on the geometry symmetrised to a fixed point.

    Averaging with refitted operations leaves a small asymmetry, so the geometry is
    symmetrised again until the exact tolerance finds as many operations as the search.
    """
    x = np.asarray(coords_bohr, dtype=float)
    found: list[Operation] = []
    exact: list[Operation] = []
    for _ in range(SYMMETRIZE_PASSES):
        x = _symmetrized(symbols, x)
        found = point_group_ops(symbols, x)
        exact = point_group_ops(symbols, x, tol=EXACT_TOL_BOHR)
        if len(exact) == len(found):
            _check_group(exact)
            return exact
    msg = (
        f"{len(exact)} operations at the exact tolerance against {len(found)} after "
        f"{SYMMETRIZE_PASSES} symmetrising passes: the geometry does not settle on its symmetry"
    )
    raise ValueError(msg)


def _irreducible(plane: FloatArray, representation: list[FloatArray]) -> bool:
    """Tell whether the group acts irreducibly on a plane (3n × 2, orthonormal columns).

    A real two-dimensional representation splits into two one-dimensional ones exactly
    when every operation acts on it as a symmetric matrix and all of them commute.
    """
    actions = [plane.T @ d @ plane for d in representation]
    asymmetric = any(np.abs(r - r.T).max() > IRREDUCIBLE_TOL for r in actions)
    noncommuting = any(
        np.abs(r @ s - s @ r).max() > IRREDUCIBLE_TOL
        for r, s in itertools.product(actions, actions)
    )
    return asymmetric or noncommuting


def _carriers(plane: FloatArray, at_cm: float) -> tuple[int, int]:
    """Return the two modes with the largest weight in a plane given in mode coordinates.

    A plane's weights sum to two, so two carriers of at least a half leave every other mode
    below them.
    """
    weight = (plane**2).sum(axis=1)
    a, b = (int(k) for k in np.argsort(weight)[::-1][:2])
    if weight[b] < PAIR_WEIGHT_MIN:
        msg = f"the plane at {at_cm:.3f} cm⁻¹ is not carried clearly by two modes"
        raise ValueError(msg)
    return min(a, b), max(a, b)


def degenerate_pairs(
    symbols: tuple[str, ...], coords_bohr: FloatArray, q: FloatArray, omega_cm: FloatArray
) -> list[tuple[int, int]]:
    """Return the mode pairs (a, b), a < b, that carry a two-dimensional irreducible representation.

    ``q`` holds the orthonormal mass-weighted normal modes in columns. The mode operator
    Σ ω_i q_i q_iᵀ averaged over the group is the symmetrised Hessian: its eigenspaces are
    pure representations whatever noise mixed the modes, and a two-dimensional one appears
    as an exactly equal eigenvalue pair. Each such plane is carried by the two modes with
    the largest weight in it. An equal pair on which the group acts reducibly is an
    accidental degeneracy and no pair.

    Raises:
        ValueError: q is not orthonormal, the operations are not a closed group or change
            between the two tolerances, a multiplet exceeds two, or a plane is not carried
            clearly by two modes.
    """
    q = np.asarray(q, dtype=float)
    if np.abs(q.T @ q - np.eye(q.shape[1])).max() > ORTHONORMAL_TOL:
        msg = "the modes are not orthonormal columns"
        raise ValueError(msg)
    representation = _representation(_exact_operations(symbols, coords_bohr), len(symbols))
    operator = q @ np.diag(np.asarray(omega_cm, dtype=float)) @ q.T
    averaged = sum(d @ operator @ d.T for d in representation) / len(representation)
    values, vectors = np.linalg.eigh(q.T @ averaged @ q)
    scale = np.abs(values).max()
    pairs: list[tuple[int, int]] = []
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and abs(values[j] - values[i]) < PAIR_GAP_REL * scale:
            j += 1
        if j - i > 2:
            msg = f"a multiplet of {j - i} at {values[i]:.3f} cm⁻¹: above dimension two"
            raise ValueError(msg)
        if j - i == 2 and _irreducible(q @ vectors[:, i:j], representation):
            pairs.append(_carriers(vectors[:, i:j], float(values[i])))
        i = j
    used = [k for pair in pairs for k in pair]
    if len(used) != len(set(used)):
        msg = f"a mode carries two planes: {sorted(pairs)}"
        raise ValueError(msg)
    return sorted(pairs)
