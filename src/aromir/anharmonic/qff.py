"""A quartic force field from Hessians displaced along the normal modes.

Conventions: atomic units in the assembly, cm⁻¹ at the end. ``F = M^-1/2 H M^-1/2`` with
masses in electron masses; ``q_i`` its orthonormal eigenvectors after translations and
rotations are projected out, ``ω_i²`` its eigenvalues. A reduced dimensionless normal
coordinate ``Q_i`` moves the atoms by ``A[:, i] = M^-1/2 q_i / sqrt(ω_i)`` per unit, so
``Aᵀ H A`` has the diagonal ``ω_i`` at the reference geometry. The cubic constants
``φ_ijk`` and the semi-diagonal quartic constants ``φ_iijj`` are central differences of
that reduced Hessian along one mode at a time.

Noise guard. Every off-diagonal ``φ_iijj`` has two finite-difference routes — displace
``j`` and read ``H_ii``, or displace ``i`` and read ``H_jj`` — and every ``φ_ijk`` three.
Their disagreement measures the numerical error of the field at no extra cost, and a field
whose routes disagree by more than ``ROUTE_NOISE_LIMIT_CM`` is refused: Hessians from
exact derivatives at a step of 0.10 pass by far (benzene with analytic B3LYP Hessians:
quartic 0.4, cubic 0.4 cm⁻¹), numerical ones at a small step do not (1264.5 at 0.05).

Degenerate subspaces. Inside an exactly degenerate pair any orthonormal basis is a mode
basis, so the analysis basis is rotated onto the directions the displaced geometries were
made along before each Hessian is assigned to its mode and sign.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np

from aromir.anharmonic import pointgroup
from aromir.constants import ELECTRON_MASSES_PER_AMU, ELEMENTS, WAVENUMBERS_PER_HARTREE

if TYPE_CHECKING:
    from aromir.molecule import FloatArray

ROUTE_NOISE_LIMIT_CM: Final = 10.0
"""The largest quartic route disagreement and cubic route spread a field may show, cm⁻¹."""

DEGENERACY_CM: Final = 0.5
"""Modes closer than this have no fixed eigenvectors: the basis is aligned inside them."""

STEP: Final = 0.10
"""The displacement along each mode, in reduced dimensionless normal coordinates."""

REFERENCE_NAME: Final = "ref"
"""The name of the undisplaced geometry among the field's geometries."""

_ZERO_EIGENVALUE: Final = 1e-8
_RIGID_RANK: Final = 6


class NoisyForceFieldError(ValueError):
    """The finite-difference routes to the same constants disagree beyond the limit."""


@dataclass(frozen=True, eq=False)
class HessianRecord:
    """One Cartesian Hessian (hartree/bohr², 3N × 3N) at one geometry (bohr, flat 3N)."""

    name: str
    geometry: FloatArray
    hessian: FloatArray


@dataclass(frozen=True, eq=False)
class Harmonic:
    """The harmonic analysis of a reference Hessian.

    Attributes:
        omega: Harmonic frequencies in hartree, ascending.
        q: Mass-weighted normal modes as columns, shape (3N, 3N − 6).
        displacement: Cartesian displacement per unit reduced coordinate, same shape.
    """

    omega: FloatArray
    q: FloatArray
    displacement: FloatArray

    @property
    def omega_cm(self) -> FloatArray:
        """The harmonic frequencies in cm⁻¹."""
        return self.omega * WAVENUMBERS_PER_HARTREE


@dataclass(frozen=True, eq=False)
class ForceField:
    """A quartic force field in cm⁻¹ with the spread of its finite-difference routes.

    Attributes:
        omega_cm: Harmonic frequencies, shape (n,).
        phi3: Cubic constants φ_ijk, the mean of three routes, shape (n, n, n).
        cubic_spread: The largest minus the smallest of the three routes.
        phi4: Semi-diagonal quartic constants φ_iijj, off the diagonal the mean of two routes.
        quartic_disagreement: |route a − route b| for every i < j, flat.
    """

    omega_cm: FloatArray
    phi3: FloatArray
    cubic_spread: FloatArray
    phi4: FloatArray
    quartic_disagreement: FloatArray

    @property
    def worst_quartic_cm(self) -> float:
        """The largest quartic route disagreement, cm⁻¹ (0 for a single mode)."""
        return float(np.max(self.quartic_disagreement)) if self.quartic_disagreement.size else 0.0

    @property
    def worst_cubic_cm(self) -> float:
        """The largest cubic route spread, cm⁻¹."""
        return float(np.max(self.cubic_spread))


def masses_amu(symbols: tuple[str, ...]) -> FloatArray:
    """Return each atom's mass in atomic mass units."""
    return np.array([ELEMENTS[s].mass_amu for s in symbols])


def _rigid_projector(geometry: FloatArray, masses_me: FloatArray) -> FloatArray:
    """Return the projector onto the complement of the six mass-weighted rigid motions."""
    x = geometry.reshape(-1, 3)
    centred = x - (masses_me[:, None] * x).sum(axis=0) / masses_me.sum()
    n = len(masses_me)
    root = np.sqrt(masses_me)
    vectors = []
    for axis in range(3):
        v = np.zeros((n, 3))
        v[:, axis] = root
        vectors.append(v.ravel())
    for axis in range(3):
        unit = np.zeros(3)
        unit[axis] = 1.0
        vectors.append((np.cross(np.tile(unit, (n, 1)), centred) * root[:, None]).ravel())
    rigid = np.array(vectors).T
    if np.linalg.matrix_rank(rigid, tol=_ZERO_EIGENVALUE) < _RIGID_RANK:
        msg = "a linear molecule has five rigid motions; the force field needs six"
        raise ValueError(msg)
    basis, _ = np.linalg.qr(rigid)
    return np.asarray(np.eye(3 * n) - basis @ basis.T, dtype=float)


def fix_mode_signs(q: FloatArray) -> FloatArray:
    """Turn every mode so that its largest-magnitude component is positive.

    ``eigh`` leaves the sign to the linear-algebra backend, and a cubic constant carries one
    sign per index: without a convention one input gives different φ_ijk on two machines.
    """
    out = q.copy()
    for j in range(out.shape[1]):
        if out[np.argmax(np.abs(out[:, j])), j] < 0:
            out[:, j] *= -1
    return out


def harmonic(hessian: FloatArray, symbols: tuple[str, ...], geometry: FloatArray) -> Harmonic:
    """Return the harmonic analysis of a Cartesian Hessian at its geometry.

    Raises:
        ValueError: The geometry is no minimum, or a mode is too soft to be told apart from
            a rigid motion (below about 22 cm⁻¹), so it would be dropped without notice.
    """
    masses_me = masses_amu(symbols) * ELECTRON_MASSES_PER_AMU
    inverse_root = np.repeat(1.0 / np.sqrt(masses_me), 3)
    weighted = inverse_root[:, None] * hessian * inverse_root[None, :]
    projector = _rigid_projector(np.asarray(geometry, dtype=float).ravel(), masses_me)
    eigenvalues, vectors = np.linalg.eigh(projector @ weighted @ projector)
    order = np.argsort(eigenvalues)
    eigenvalues, vectors = eigenvalues[order], vectors[:, order]
    if (eigenvalues < -_ZERO_EIGENVALUE).any():
        msg = f"imaginary mode(s): eigenvalue(s) {eigenvalues[eigenvalues < -_ZERO_EIGENVALUE]}"
        raise ValueError(msg)
    vibrating = eigenvalues > _ZERO_EIGENVALUE
    expected = 3 * len(symbols) - _RIGID_RANK
    if vibrating.sum() != expected:
        msg = f"{vibrating.sum()} vibrational modes, expected {expected}"
        raise ValueError(msg)
    omega = np.sqrt(eigenvalues[vibrating])
    q = fix_mode_signs(vectors[:, vibrating])
    return Harmonic(omega, q, (inverse_root[:, None] * q) / np.sqrt(omega)[None, :])


def displaced_geometries(reference: Harmonic, geometry: FloatArray) -> dict[str, FloatArray]:
    """Return the geometries the field needs, by name: the reference and ±STEP per mode."""
    x = np.asarray(geometry, dtype=float).ravel()
    out = {REFERENCE_NAME: x.copy()}
    for i in range(reference.displacement.shape[1]):
        for sign, tag in ((1.0, "p"), (-1.0, "m")):
            out[f"mode{i:02d}_{tag}"] = x + sign * STEP * reference.displacement[:, i]
    return out


def _reference_index(records: list[HessianRecord]) -> int:
    """Return the record closest to the mean geometry: the displacements are symmetric ±."""
    geometries = np.array([r.geometry for r in records])
    return int(np.argmin(np.linalg.norm(geometries - geometries.mean(axis=0), axis=1)))


def _degenerate_groups(omega_cm: FloatArray) -> list[list[int]]:
    """Return runs of consecutive modes within ``DEGENERACY_CM`` of each other."""
    groups: list[list[int]] = []
    for i in range(len(omega_cm)):
        if groups and abs(omega_cm[i] - omega_cm[groups[-1][-1]]) < DEGENERACY_CM:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


@dataclass(frozen=True, eq=False)
class _Assigned:
    """Which mode and sign a displaced record lies along, and its reduced displacement."""

    mode: int
    sign: float
    reduced: FloatArray


def _assign(
    records: list[HessianRecord], reference: int, displacement: FloatArray
) -> dict[int, _Assigned]:
    """Return, for every record but the reference, the mode and sign it was displaced along."""
    inverse = np.linalg.pinv(displacement)
    origin = records[reference].geometry
    out = {}
    for k, record in enumerate(records):
        if k == reference:
            continue
        reduced = inverse @ (record.geometry - origin)
        mode = int(np.argmax(np.abs(reduced)))
        out[k] = _Assigned(mode, float(np.sign(reduced[mode])), reduced)
    return out


def _aligned(
    analysis: Harmonic, records: list[HessianRecord], reference: int
) -> tuple[Harmonic, dict[int, _Assigned]]:
    """Rotate the basis inside each degenerate subspace onto the measured displacements.

    A subspace is aligned only when exactly one '+' record is found per direction. Inside
    it, the sign convention holds as everywhere and the modes are ordered by the name of
    their '+' record, so the result does not depend on the backend's starting basis.
    """
    displacement, q = analysis.displacement.copy(), analysis.q.copy()
    assigned = _assign(records, reference, displacement)
    for group in [g for g in _degenerate_groups(analysis.omega_cm) if len(g) > 1]:
        found = [a.reduced[group] for a in assigned.values() if a.mode in group and a.sign > 0]
        if len(found) != len(group):
            continue
        measured = np.array([v / np.linalg.norm(v) for v in found]).T
        left, _, right = np.linalg.svd(measured)
        rotation = left @ right
        displacement[:, group] = displacement[:, group] @ rotation
        q[:, group] = q[:, group] @ rotation
        signs = np.array([1.0 if q[np.argmax(np.abs(q[:, i])), i] > 0 else -1.0 for i in group])
        q[:, group] *= signs
        displacement[:, group] *= signs
        plus: dict[int, str] = {}
        for k, a in _assign(records, reference, displacement).items():
            if a.mode in group and a.sign > 0:
                plus[a.mode] = min(records[k].name, plus.get(a.mode, records[k].name))
        order = sorted(group, key=lambda i: plus.get(i, ""))
        displacement[:, group] = displacement[:, order]
        q[:, group] = q[:, order]
        assigned = _assign(records, reference, displacement)
    return Harmonic(analysis.omega, q, displacement), assigned


def assemble(
    omega_cm: FloatArray,
    reference: FloatArray,
    plus: list[FloatArray],
    minus: list[FloatArray],
) -> ForceField:
    """Return the force field of reduced Hessians (hartree per unit Q²) at 0 and ±STEP.

    ``plus[i]`` and ``minus[i]`` are the reduced Hessians with mode i displaced.
    """
    n = len(omega_cm)
    hp, hm = np.array(plus), np.array(minus)
    first = (hp - hm) / (2 * STEP)  # first[i, j, k]: displace i, read H_jk
    # the three routes to φ_ijk: displace i and read H_jk, displace j and read H_ki,
    # displace k and read H_ij
    routes = np.stack([first, first.transpose(2, 0, 1), first.transpose(1, 2, 0)])
    second = (hp + hm - 2 * reference[None, :, :]) / STEP**2  # second[k, i, j]: displace k
    diagonals = np.einsum("kii->ki", second)  # diagonals[k, i]: displace k, read H_ii
    route_a = diagonals.T  # route_a[i, j]: displace j, read H_ii
    route_b = diagonals  # route_b[i, j]: displace i, read H_jj
    phi4 = 0.5 * (route_a + route_b)
    np.fill_diagonal(phi4, np.diag(diagonals))
    return ForceField(
        np.asarray(omega_cm, dtype=float),
        routes.mean(axis=0) * WAVENUMBERS_PER_HARTREE,
        (routes.max(axis=0) - routes.min(axis=0)) * WAVENUMBERS_PER_HARTREE,
        phi4 * WAVENUMBERS_PER_HARTREE,
        np.abs(route_a - route_b)[np.triu_indices(n, 1)] * WAVENUMBERS_PER_HARTREE,
    )


@dataclass(frozen=True, eq=False)
class Field:
    """A molecule's force field with its harmonic analysis and symmetry pairs.

    Attributes:
        force_field: The constants in cm⁻¹.
        analysis: The harmonic analysis of the reference Hessian, aligned inside degenerate
            subspaces: the modes the constants are indexed by.
        reference: The reference record.
        unaligned_q: The reference's modes as the harmonic analysis gives them, before that
            alignment. The step matches these to the B3LYP modes, and the symmetry pairs
            and Coriolis constants are read from them, as the stored fields' reads did.
        pairs: The point group's degenerate mode pairs.
    """

    force_field: ForceField
    analysis: Harmonic
    reference: HessianRecord
    unaligned_q: FloatArray
    pairs: list[tuple[int, int]]


def _reduced_hessians(
    records: list[HessianRecord], assigned: dict[int, _Assigned], n: int
) -> tuple[list[FloatArray], list[FloatArray]]:
    """Return the Cartesian Hessians at +STEP and at −STEP along each mode, in mode order."""
    plus: dict[int, FloatArray] = {}
    minus: dict[int, FloatArray] = {}
    for k, a in assigned.items():
        slot = plus if a.sign > 0 else minus
        if a.sign == 0 or a.mode in slot:
            msg = f"{records[k].name}: no displacement of its own along mode {a.mode}"
            raise ValueError(msg)
        slot[a.mode] = records[k].hessian
    missing = [i for i in range(n) if i not in plus or i not in minus]
    if missing:
        msg = f"modes without a ± pair of Hessians: {missing}"
        raise ValueError(msg)
    return [plus[i] for i in range(n)], [minus[i] for i in range(n)]


def from_records(records: list[HessianRecord], symbols: tuple[str, ...]) -> Field:
    """Return the force field of displaced Hessians: reference, alignment, assembly, guard.

    Raises:
        NoisyForceFieldError: Its routes disagree by more than ``ROUTE_NOISE_LIMIT_CM``, or
            a constant is not finite.
        ValueError: The records are not one reference and a ± pair along every mode.
    """
    index = _reference_index(records)
    reference = records[index]
    first = harmonic(reference.hessian, symbols, reference.geometry)
    analysis, assigned = _aligned(first, records, index)
    plus, minus = _reduced_hessians(records, assigned, len(analysis.omega))
    d = analysis.displacement
    field = assemble(
        analysis.omega_cm,
        d.T @ reference.hessian @ d,
        [d.T @ h @ d for h in plus],
        [d.T @ h @ d for h in minus],
    )
    quartic, cubic = field.worst_quartic_cm, field.worst_cubic_cm
    # `not (x <= limit)`: a NaN anywhere in the Hessians stops the field too
    if not (quartic <= ROUTE_NOISE_LIMIT_CM and cubic <= ROUTE_NOISE_LIMIT_CM):
        msg = (
            f"the force field's finite-difference routes disagree: quartic {quartic:.1f}, "
            f"cubic {cubic:.1f} cm⁻¹ (limit {ROUTE_NOISE_LIMIT_CM:g})"
        )
        raise NoisyForceFieldError(msg)
    coords = reference.geometry.reshape(-1, 3)
    pairs = pointgroup.degenerate_pairs(symbols, coords, first.q, first.omega_cm)
    return Field(field, analysis, reference, first.q, pairs)
