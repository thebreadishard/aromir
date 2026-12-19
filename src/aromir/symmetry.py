"""A molecule made exactly symmetric before the network reads it.

A computed molecule is symmetric only to its computation's precision: a geometry to about
1e-3 bohr, a Hessian to about 3e-4 relative. A tie between symmetric atoms is then broken
either by the listing or by that noise, and both change the primitives the network reads
(release v1.6, seed 0: benzene's bands moved 0.454 cm⁻¹ with the decimals its geometry was
written in). Averaged over its symmetries, a molecule has exact ties, so any writing of it
gives the same inputs or a symmetry image of them. Networks trained on molecules averaged
this way (``InputSettings.symmetrized_at_bohr``) read every molecule averaged the same way.

A symmetry here is a permutation s of like atoms with an orthogonal map R, x[s] = x Rᵀ in
centred coordinates, that keeps every interatomic distance to a tolerance. A planar
molecule has two maps per permutation, R and R σ with σ the reflection through its plane,
and both are taken, and the permutations found are completed to the group they
generate: the set is then a group, which an average needs to be exactly invariant.
The geometry, the Hessian and the dipole derivatives are averaged over the same
maps; the energy and the response's checks are the computation's and stay as they are.

The same arithmetic as the trainer's (module 05's ``molecular_symmetry``), so that a
molecule averaged here is the one the networks were trained on.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from aromir.errors import SymmetryError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from aromir.lowlevel import LowLevel
    from aromir.molecule import FloatArray, Geometry

SYMMETRIZE_TOL_BOHR: Final = 3e-3
"""The symmetries a molecule is averaged over keep every distance to this. Wide enough for
the asymmetry a converged optimisation leaves (the trainer's invariance gate needs just
over 1.5e-3 bohr for 2-methylnaphthalene; 1e-3 loses a mirror of one of its eleven
molecules) and no wider, since beyond it a molecule would be averaged over a
near-symmetry its computation did not have. A release names the tolerance its training
molecules were averaged at, and is refused under another."""

MAX_IMAGES: Final = 1024
"""A molecule with more symmetries than this is refused rather than searched without end."""

CONVERGED_BOHR: Final = 1e-12
"""The average is repeated, the maps refitted each time, until no atom moves by more."""

MAX_SWEEPS: Final = 500
"""How many averages are tried before the symmetrization is refused as unsettled."""

EXACT_BOHR: Final = 1e-9
"""Every map must carry the averaged geometry onto itself to this."""

Map = tuple["NDArray[np.int64]", "FloatArray"]
"""A symmetry: the permutation s and the orthogonal R with x[s] = x Rᵀ (centred)."""


@dataclass(frozen=True)
class Symmetrization:
    """What averaging a molecule over its symmetries did, as the certificate records it.

    Attributes:
        n_maps: How many maps were averaged over, the identity included.
        planar: Whether the molecule lies in a plane, which doubles the maps.
        tol_bohr: The tolerance the symmetries were found at.
        moved_bohr: The furthest any atom moved.
    """

    n_maps: int
    planar: bool
    tol_bohr: float
    moved_bohr: float


def distance_symmetries(
    symbols: tuple[str, ...], coords_bohr: FloatArray, tol: float
) -> list[NDArray[np.int64]]:
    """Return every permutation of like atoms that keeps all distances to ``tol``.

    The identity is included. The search is depth-first, each atom's candidates narrowed
    to like atoms whose sorted distances agree to ``tol``. Like atoms have like masses:
    aromir knows one mass per element.

    Raises:
        SymmetryError: There are more than ``MAX_IMAGES`` such permutations.
    """
    x = np.asarray(coords_bohr, dtype=float)
    n_atoms = len(x)
    d = np.linalg.norm(x[:, None] - x[None], axis=-1)
    rows = np.sort(d, axis=1)
    kinds = np.asarray(symbols)
    candidates = [
        np.flatnonzero((kinds == kinds[i]) & (np.abs(rows - rows[i]).max(axis=1) <= tol))
        for i in range(n_atoms)
    ]
    found: list[NDArray[np.int64]] = []
    permutation = np.full(n_atoms, -1, dtype=np.int64)
    used = np.zeros(n_atoms, dtype=bool)

    def extend(atom: int) -> None:
        if atom == n_atoms:
            if len(found) >= MAX_IMAGES:
                msg = f"more than {MAX_IMAGES} symmetries within {tol} bohr: not searched further"
                raise SymmetryError(msg)
            found.append(permutation.copy())
            return
        for image in candidates[atom]:
            if used[image] or (
                atom and np.abs(d[atom, :atom] - d[image, permutation[:atom]]).max() > tol
            ):
                continue
            permutation[atom], used[image] = image, True
            extend(atom + 1)
            used[image] = False
        permutation[atom] = -1

    extend(0)
    return found


def generated_group(
    permutations: Sequence[NDArray[np.integer[Any]]],
) -> list[NDArray[np.int64]]:
    """Return the permutations with every composition of them added: the group they generate.

    A search to a tolerance can keep s and t and lose their composition, whose distances
    may miss by more than the tolerance (up to the sum of its factors' misses). An
    average over a set that is not a group is not a projection: a Hessian averaged twice
    over it would change again. The geometry is averaged until it stops moving and lands
    on the group's symmetric geometry either way; the Hessian and the dipole derivatives
    are averaged once, and need the group. The given permutations come first, in their
    order, as int64; a closed set is returned as it is.

    Raises:
        SymmetryError: The group has more than ``MAX_IMAGES`` elements.
    """
    generators = [np.asarray(p, dtype=np.int64) for p in permutations]
    if len(generators) > MAX_IMAGES:
        msg = f"{len(generators)} symmetries given, more than {MAX_IMAGES}: not searched further"
        raise SymmetryError(msg)
    group = list(generators)
    seen = {p.tobytes() for p in group}
    for member in group:  # the list grows while it is read: each new member is composed in turn
        for generator in generators:
            product = member[generator]
            if product.tobytes() in seen:
                continue
            if len(group) >= MAX_IMAGES:
                msg = (
                    f"the symmetries generate more than {MAX_IMAGES} permutations: "
                    "not searched further"
                )
                raise SymmetryError(msg)
            seen.add(product.tobytes())
            group.append(product)
    return group


def orthogonal_map(x: FloatArray, permutation: NDArray[np.int64]) -> FloatArray:
    """Return the least-squares orthogonal R with x[s] ≈ x Rᵀ (x centred)."""
    left, _values, right = np.linalg.svd(x.T @ x[permutation])
    return np.asarray((left @ right).T, dtype=float)


def plane_reflection(x: FloatArray, tol: float) -> FloatArray | None:
    """Return the reflection through the plane of a centred planar geometry, else None.

    Planar means every atom within ``tol`` of the plane.

    Raises:
        SymmetryError: The geometry is linear: its maps form a continuous group, which an
            average over a list cannot represent.
    """
    _left, values, right = np.linalg.svd(x, full_matrices=True)
    values = np.pad(values, (0, 3 - len(values)))
    if values[1] <= tol:
        msg = "a linear geometry has a continuous symmetry group: it is not symmetrized"
        raise SymmetryError(msg)
    if np.abs(x @ right[2]).max() > tol:
        return None
    return np.asarray(np.eye(3) - 2.0 * np.outer(right[2], right[2]), dtype=float)


def group_maps(x: FloatArray, permutations: list[NDArray[np.int64]], tol: float) -> list[Map]:
    """Return every (s, R) of the permutations on the centred x; both maps when planar."""
    sigma = plane_reflection(x, tol)
    maps: list[Map] = []
    for permutation in permutations:
        turn = orthogonal_map(x, permutation)
        maps.append((permutation, turn))
        if sigma is not None:
            maps.append((permutation, turn @ sigma))
    return maps


def symmetrized_geometry(
    geometry: Geometry, tol: float = SYMMETRIZE_TOL_BOHR
) -> tuple[Geometry, list[Map]]:
    """Return the geometry averaged over its symmetries, centroid kept, and the maps on it.

    The permutations are found once, on the given geometry; the average is repeated with
    their orthogonal maps refitted on each result until it no longer moves, since maps
    fitted on a noisy geometry are not quite a group.

    Raises:
        SymmetryError: The average did not settle, or a final map misses the averaged
            geometry by more than ``EXACT_BOHR``, or the geometry is linear.
    """
    x = geometry.coords_bohr
    centre = x.mean(axis=0)
    y = x - centre
    permutations = generated_group(distance_symmetries(geometry.symbols, y, tol))
    moved = np.inf
    for _sweep in range(MAX_SWEEPS):
        averaged = np.mean([y[s] @ turn for s, turn in group_maps(y, permutations, tol)], axis=0)
        moved = float(np.abs(averaged - y).max())
        y = averaged
        if moved <= CONVERGED_BOHR:
            break
    else:
        msg = (
            f"the symmetrization did not settle in {MAX_SWEEPS} sweeps (last step {moved:.1e} bohr)"
        )
        raise SymmetryError(msg)
    maps = group_maps(y, permutations, tol)
    worst = max(float(np.abs(y @ turn.T - y[s]).max()) for s, turn in maps)
    if worst > EXACT_BOHR:
        msg = f"the symmetrized geometry is not symmetric: a map misses it by {worst:.1e} bohr"
        raise SymmetryError(msg)
    return type(geometry)(geometry.symbols, y + centre), maps


def _require_maps(maps: Sequence[Map]) -> None:
    if not maps:
        msg = "an average over no symmetry maps is not defined; the identity is always one"
        raise ValueError(msg)


def _cartesian_index(permutation: NDArray[np.int64]) -> NDArray[np.int64]:
    """Return the Cartesian coordinate indices of the atoms in the order of a permutation."""
    return (3 * permutation[:, None] + np.arange(3)[None, :]).ravel()


def symmetrized_hessian(hessian: FloatArray, maps: Sequence[Map]) -> FloatArray:
    """Return a Cartesian Hessian (3N, 3N) averaged over the maps.

    Each term is the Hessian read in an image's atom labels and turned back.

    Raises:
        ValueError: No maps are given: an average over none is not defined.
    """
    _require_maps(maps)
    n_atoms = hessian.shape[0] // 3
    terms = []
    for permutation, turn in maps:
        block = np.kron(np.eye(n_atoms), turn)
        index = _cartesian_index(permutation)
        terms.append(block.T @ hessian[np.ix_(index, index)] @ block)
    return np.asarray(np.mean(terms, axis=0), dtype=float)


def symmetrized_polar(polar_tensor: FloatArray, maps: Sequence[Map]) -> FloatArray:
    """Return an atomic polar tensor (3, 3N), dμ/dx, averaged over the maps.

    The dipole turns with R as a coordinate does.

    Raises:
        ValueError: No maps are given: an average over none is not defined.
    """
    _require_maps(maps)
    n_atoms = polar_tensor.shape[1] // 3
    terms = []
    for permutation, turn in maps:
        block = np.kron(np.eye(n_atoms), turn)
        terms.append(turn.T @ polar_tensor[:, _cartesian_index(permutation)] @ block)
    return np.asarray(np.mean(terms, axis=0), dtype=float)


def symmetrized_molecule(geometry: Geometry, hessian: FloatArray) -> tuple[Geometry, FloatArray]:
    """Return a geometry and a Hessian on it, both averaged over the geometry's symmetries.

    What a network trained on symmetrized molecules reads.
    """
    averaged, maps = symmetrized_geometry(geometry)
    return averaged, symmetrized_hessian(hessian, maps)


def symmetrized_low_level(
    geometry: Geometry, low: LowLevel
) -> tuple[Geometry, LowLevel, Symmetrization]:
    """Return a molecule's geometry and low level averaged over its symmetries.

    Every Hessian the low level holds and its dipole derivatives are averaged over the
    same maps; its energy, timings and checks are the computation's and stay.

    Raises:
        SymmetryError: The molecule cannot be symmetrized (``symmetrized_geometry``).
    """
    averaged, maps = symmetrized_geometry(geometry)
    centred = averaged.coords_bohr - averaged.coords_bohr.mean(axis=0)
    record = Symmetrization(
        n_maps=len(maps),
        planar=plane_reflection(centred, SYMMETRIZE_TOL_BOHR) is not None,
        tol_bohr=SYMMETRIZE_TOL_BOHR,
        moved_bohr=float(np.abs(averaged.coords_bohr - geometry.coords_bohr).max()),
    )
    analytic = low.analytic_hessian
    symmetric = replace(
        low,
        hessian=symmetrized_hessian(low.hessian, maps),
        polar_tensor=symmetrized_polar(low.polar_tensor, maps),
        analytic_hessian=None if analytic is None else symmetrized_hessian(analytic, maps),
    )
    return averaged, symmetric, record
