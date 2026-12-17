"""Anharmonic fundamentals of a quartic force field: VPT2, then its Fermi polyads solved.

χ_ij and the fundamentals follow Mills (1972), the expressions pyVPT2 implements, with the
resonant denominators deperturbed inside a window of 200 cm⁻¹ and a strength of 1 cm⁻¹
(Martin et al. 1995; pyVPT2's defaults). The resonances are then diagonalised in polyads
(GVPT2) by pyVPT2's solver (``_fermi_solver``). The semi-diagonal quartic constants are
averaged over the point group's degenerate pairs, and a resonance that touches a pair's
mode is left deperturbed: pyVPT2 handles degeneracy for linear molecules only.

A fundamental outside perturbation theory's domain is marked: one whose whole correction
|ν − ω| or largest single coupling max_{j≠i} |χ_ij| exceeds a tenth of ω. On the 2,028
modes of 36 force fields these lines separated sound anharmonicity (strain at most 0.056,
on the C–H stretches) from breakdown (0.166 and above) with a wide margin.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np

from aromir.anharmonic import _fermi_solver
from aromir.anharmonic.qff import masses_amu
from aromir.constants import ANGSTROM_PER_BOHR

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from aromir.anharmonic.qff import Field
    from aromir.molecule import FloatArray

    BoolArray = NDArray[np.bool_]

ROTATIONAL_CONSTANT_AMU_A2_CM: Final = 16.857629206
"""h/(8π²c) in amu Å² cm⁻¹: B = this / I."""
FERMI_WINDOW_CM: Final = 200.0
"""A resonance's detuning |ω_i + ω_j − ω_k| below which it is deperturbed."""
FERMI_MIN_K_CM: Final = 1.0
"""A resonance's strength K above which it is deperturbed."""
STRAIN_MAX: Final = 0.10
"""|ν − ω| / ω above which a fundamental is outside perturbation theory's domain."""
PARTNER_MAX: Final = 0.10
"""max_{j≠i} |χ_ij| / ω_i above which a fundamental is outside it."""
OMEGA_FLOOR_CM: Final = 1.0
"""A frequency below this is no denominator: such a mode is marked outright."""


def _principal_axes(
    geometry: FloatArray, symbols: tuple[str, ...]
) -> tuple[FloatArray, FloatArray]:
    """Return the principal moments (amu Å², ascending) and the axes as columns."""
    masses = masses_amu(symbols)
    x = geometry.reshape(-1, 3) * ANGSTROM_PER_BOHR
    x = x - (masses[:, None] * x).sum(axis=0) / masses.sum()
    inertia = np.zeros((3, 3))
    for mass, r in zip(masses, x, strict=True):
        inertia += mass * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
    moments, axes = np.linalg.eigh(inertia)
    return moments, axes


def rotational_constants(geometry: FloatArray, symbols: tuple[str, ...]) -> FloatArray:
    """Return the equilibrium rotational constants in cm⁻¹, descending."""
    return ROTATIONAL_CONSTANT_AMU_A2_CM / _principal_axes(geometry, symbols)[0]


def coriolis_zeta(q: FloatArray, symbols: tuple[str, ...], geometry: FloatArray) -> FloatArray:
    """Return the Coriolis constants ζ^a_ij about the principal axes, shape (3, n, n)."""
    n = q.shape[1]
    axes = _principal_axes(geometry, symbols)[1]
    rotated = np.einsum("kxi,xa->kai", q.reshape(len(symbols), 3, n), axes)
    zeta = np.zeros((3, n, n))
    for a, (b, c) in enumerate(((1, 2), (2, 0), (0, 1))):
        zeta[a] = np.einsum("ki,kj->ij", rotated[:, b, :], rotated[:, c, :]) - np.einsum(
            "ki,kj->ij", rotated[:, c, :], rotated[:, b, :]
        )
    return zeta


def symmetry_average(phi4: FloatArray, pairs: list[tuple[int, int]]) -> FloatArray:
    """Return φ_iijj with φ_aa,jj and φ_bb,jj (and φ_aaaa, φ_bbbb) averaged per pair (a, b)."""
    out = phi4.copy()
    for a, b in pairs:
        for j in range(len(phi4)):
            if j in (a, b):
                continue
            mean = 0.5 * (phi4[a, j] + phi4[b, j])
            out[a, j] = out[j, a] = out[b, j] = out[j, b] = mean
        out[a, a] = out[b, b] = 0.5 * (phi4[a, a] + phi4[b, b])
    return out


def fermi_resonances(w: FloatArray, phi3: FloatArray) -> list[_fermi_solver.Resonance]:
    """Return the resonances (k, (i, j)) inside the window and above the strength."""
    n = len(w)
    out: list[_fermi_solver.Resonance] = []
    for i in range(n):
        for k in range(n):
            detuning = 2 * w[i] - w[k]
            if (
                i != k
                and abs(detuning) < FERMI_WINDOW_CM
                and detuning != 0
                and phi3[i, i, k] ** 4 / (256 * abs(detuning) ** 3) >= FERMI_MIN_K_CM
            ):
                out.append((k, (i, i)))
        for j, k in itertools.product(range(i + 1, n), range(n)):
            detuning = w[i] + w[j] - w[k]
            if (
                k not in (i, j)
                and abs(detuning) < FERMI_WINDOW_CM
                and phi3[i, j, k] ** 4 / (64 * abs(detuning) ** 3) >= FERMI_MIN_K_CM
            ):
                out.append((k, (i, j)))
    return out


def _diagonal_chi(
    i: int, w: FloatArray, phi3: FloatArray, phi4: FloatArray, listed: set[_fermi_solver.Resonance]
) -> float:
    total = phi4[i, i] / 16.0
    for k in range(len(w)):
        if (k, (i, i)) in listed:
            total -= phi3[i, i, k] ** 2 / 32.0 * (1.0 / (2 * w[i] + w[k]) + 4.0 / w[k])
        else:
            total -= (
                phi3[i, i, k] ** 2
                * (8 * w[i] ** 2 - 3 * w[k] ** 2)
                / (16 * w[k] * (4 * w[i] ** 2 - w[k] ** 2))
            )
    return float(total)


def _denominator(
    i: int, j: int, k: int, w: FloatArray, listed: set[_fermi_solver.Resonance]
) -> float:
    """Return the cubic term's denominator factor of χ_ij for mode k, deperturbed where resonant."""
    a, b, c = w[i], w[j], w[k]
    if (k, (i, j)) in listed or (k, (j, i)) in listed:
        return float((1 / (a + b + c) + 1 / (-a + b + c) + 1 / (a - b + c)) / -2)
    if (i, (j, k)) in listed or (i, (k, j)) in listed:
        return float((1 / (a + b + c) - 1 / (a + b - c) + 1 / (a - b + c)) / -2)
    if (j, (i, k)) in listed or (j, (k, i)) in listed:
        return float((1 / (a + b + c) - 1 / (a + b - c) + 1 / (-a + b + c)) / -2)
    product = (a + b - c) * (a + b + c) * (a - b + c) * (a - b - c)
    return float(2 * c * (a**2 + b**2 - c**2) / product)


@dataclass(frozen=True, eq=False)
class Constants:
    """What VPT2 reads besides the force constants, all in cm⁻¹.

    Attributes:
        b: Rotational constants, shape (3,).
        zeta: Coriolis constants about the same axes, shape (3, n, n).
    """

    b: FloatArray
    zeta: FloatArray


def vpt2(
    w: FloatArray, phi3: FloatArray, phi4: FloatArray, constants: Constants
) -> tuple[FloatArray, FloatArray, list[_fermi_solver.Resonance]]:
    """Return the deperturbed fundamentals ν, the anharmonic constants χ and the resonances."""
    n = len(w)
    resonances = fermi_resonances(w, phi3)
    listed = set(resonances)
    chi = np.zeros((n, n))
    for i in range(n):
        chi[i, i] = _diagonal_chi(i, w, phi3, phi4, listed)
        for j in range(n):
            if j == i:
                continue
            coriolis = sum(constants.b[a] * constants.zeta[a, i, j] ** 2 for a in range(3))
            total = phi4[i, j] / 4.0 + coriolis * (w[i] / w[j] + w[j] / w[i])
            for k in range(n):
                total -= phi3[i, i, k] * phi3[j, j, k] / (4 * w[k])
                total += phi3[i, j, k] ** 2 * _denominator(i, j, k, w, listed) / 4.0
            chi[i, j] = total
    nu = np.array(
        [w[i] + 2 * chi[i, i] + 0.5 * sum(chi[i, j] for j in range(n) if j != i) for i in range(n)]
    )
    return nu, chi, resonances


def overtones_and_bands(w: FloatArray, chi: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return the first overtones and combination bands, as pyVPT2's process_vpt2 forms them."""
    n = len(w)
    diagonal = np.diag(chi)
    off = chi.sum(axis=1) - diagonal
    overtone = 2 * w + 6 * diagonal + off
    band = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            rest = 0.5 * (off[i] - chi[i, j] + off[j] - chi[j, i])
            band[i, j] = band[j, i] = (
                w[i] + w[j] + 2 * diagonal[i] + 2 * diagonal[j] + 2 * chi[i, j] + rest
            )
    return overtone, band


def marked(omega_cm: FloatArray, nu_cm: FloatArray, chi_cm: FloatArray) -> BoolArray:
    """Return, per mode, whether its fundamental lies outside perturbation theory's domain."""
    denominator = np.maximum(np.abs(omega_cm), OMEGA_FLOOR_CM)
    strain = np.abs(nu_cm - omega_cm) / denominator
    off_diagonal = chi_cm - np.diag(np.diag(chi_cm))
    share = (np.abs(off_diagonal) / denominator[:, None]).max(axis=1)
    return np.asarray(
        (omega_cm < OMEGA_FLOOR_CM) | (strain > STRAIN_MAX) | (share > PARTNER_MAX), dtype=bool
    )


@dataclass(frozen=True, eq=False)
class Label:
    """A force field's GVPT2 fundamentals.

    Attributes:
        nu_dvpt2: The deperturbed fundamentals, cm⁻¹.
        nu_gvpt2: The fundamentals after the polyads are solved, cm⁻¹.
        marked: Per mode, whether it lies outside perturbation theory's domain.
        moved: The modes the polyads moved.
        resonances: The resonances found.
        skipped_degenerate: The resonances left deperturbed because they touch a pair.
    """

    nu_dvpt2: FloatArray
    nu_gvpt2: FloatArray
    marked: BoolArray
    moved: list[int]
    resonances: list[_fermi_solver.Resonance]
    skipped_degenerate: list[_fermi_solver.Resonance]


def gvpt2(field: Field, symbols: tuple[str, ...]) -> Label:
    """Return the GVPT2 fundamentals of a force field.

    The rotational and Coriolis constants are read from the reference's modes as the
    harmonic analysis gives them (``Field.unaligned_q``), as the stored fields' labels were.
    """
    ff = field.force_field
    w = ff.omega_cm
    geometry = field.reference.geometry
    constants = Constants(
        rotational_constants(geometry, symbols), coriolis_zeta(field.unaligned_q, symbols, geometry)
    )
    nu_dep, chi, resonances = vpt2(w, ff.phi3, symmetry_average(ff.phi4, field.pairs), constants)
    degenerate = {i for pair in field.pairs for i in pair}
    kept = [(k, pair) for k, pair in resonances if not ({k, *pair} & degenerate)]
    nu = nu_dep.copy()
    moved: list[int] = []
    if kept:
        overtone, band = overtones_and_bands(w, chi)
        nu, moved = _fermi_solver.fundamentals(kept, nu_dep.copy(), overtone, band, ff.phi3)
    return Label(
        nu_dvpt2=nu_dep,
        nu_gvpt2=nu,
        marked=marked(w, nu, chi),
        moved=sorted(moved),
        resonances=resonances,
        skipped_degenerate=[r for r in resonances if r not in kept],
    )
