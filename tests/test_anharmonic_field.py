"""The force field and its GVPT2 fundamentals: assembly, perturbation theory, polyads, pairs."""

from __future__ import annotations

import itertools
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import anharmonic_fakes as fakes
from aromir.anharmonic import _fermi_solver, pointgroup, qff, vpt2
from aromir.constants import ELECTRON_MASSES_PER_AMU, WAVENUMBERS_PER_HARTREE

OMEGA = np.array([0.004, 0.006, 0.006, 0.009, 0.012, 0.015])
"""A model's harmonic frequencies, hartree; modes 1 and 2 exactly degenerate."""
PAIR = [1, 2]
SYMBOLS = ("C", "N", "O", "H")


def _rigid_free_basis(
    geometry: np.ndarray, masses: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Return orthonormal mass-weighted vectors orthogonal to translations and rotations."""
    root = np.sqrt(np.repeat(masses, 3))
    centred = geometry - masses @ geometry / masses.sum()
    rigid = [np.tile(np.eye(3)[k], len(masses)) * root for k in range(3)]
    for k in range(3):
        axis = np.eye(3)[k]
        rigid.append(np.cross(axis, centred).ravel() * root)
    basis, _ = np.linalg.qr(np.column_stack([*rigid, rng.standard_normal((3 * len(masses), 6))]))
    return basis[:, 6:]


def _model_records(
    theta: float,
) -> tuple[list[qff.HessianRecord], np.ndarray, np.ndarray, np.ndarray]:
    """Return the records of a quartic model potential, displaced in a turned pair basis.

    V = Σ½ω_iQ_i² + (1/6)Σφ_ijkQ_iQ_jQ_k + (1/24)Σφ_iiiiQ_i⁴ + (1/4)Σ_{i≠j}φ_iijjQ_i²Q_j²/2 in the
    reduced coordinates Q; central differences are exact on it.
    """
    rng = np.random.default_rng(7)
    geometry = rng.uniform(-2.0, 2.0, size=(4, 3))
    masses = qff.masses_amu(SYMBOLS) * ELECTRON_MASSES_PER_AMU
    q = _rigid_free_basis(geometry, masses, rng)
    turn = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    q[:, PAIR] = q[:, PAIR] @ turn
    n = len(OMEGA)
    phi3 = rng.uniform(-5e-4, 5e-4, size=(n, n, n))
    phi3 = np.mean([phi3.transpose(p) for p in itertools.permutations(range(3))], axis=0)
    phi4 = rng.uniform(-2e-4, 2e-4, size=(n, n))
    phi4 = 0.5 * (phi4 + phi4.T)
    root = np.repeat(np.sqrt(masses), 3)
    displacement = (q / root[:, None]) / np.sqrt(OMEGA)[None, :]

    def record(name: str, coordinates: np.ndarray) -> qff.HessianRecord:
        reduced = np.diag(OMEGA) + np.einsum("abk,k->ab", phi3, coordinates)
        squares = coordinates**2
        reduced += np.diag(
            0.5 * np.diag(phi4) * squares + 0.5 * (phi4 @ squares - np.diag(phi4) * squares)
        )
        off = phi4 * np.outer(coordinates, coordinates)
        np.fill_diagonal(off, 0.0)
        reduced += off
        scale = np.diag(np.sqrt(OMEGA))
        cartesian = root[:, None] * (q @ scale @ reduced @ scale @ q.T) * root[None, :]
        return qff.HessianRecord(name, (geometry.ravel() + displacement @ coordinates), cartesian)

    out = [record(qff.REFERENCE_NAME, np.zeros(n))]
    for j in range(n):
        for sign, tag in ((1, "p"), (-1, "m")):
            coordinates = np.zeros(n)
            coordinates[j] = sign * qff.STEP
            out.append(record(f"mode{j:02d}_{tag}", coordinates))
    rng.shuffle(out)
    return out, displacement, phi3, phi4


@pytest.mark.parametrize("theta", [0.0, 0.7, np.pi / 3])
def test_the_constants_of_a_quartic_model_are_recovered_whatever_the_pair_basis(
    theta: float,
) -> None:
    records, displacement, phi3, phi4 = _model_records(theta)
    built = qff.from_records(records, SYMBOLS)
    # the analysis basis is the displacement basis up to a sign per mode and the pair's order
    signed = np.linalg.pinv(displacement) @ built.analysis.displacement
    permutation = np.rint(signed)
    np.testing.assert_allclose(signed, permutation, atol=1e-8)
    expected3 = np.einsum("abc,ai,bj,ck->ijk", phi3, *(permutation,) * 3) * WAVENUMBERS_PER_HARTREE
    expected4 = (
        np.einsum("ab,ai,bj->ij", phi4, permutation**2, permutation**2) * WAVENUMBERS_PER_HARTREE
    )
    field = built.force_field
    np.testing.assert_allclose(field.phi3, expected3, atol=1e-6)
    np.testing.assert_allclose(field.phi4, expected4, atol=1e-6)
    assert field.worst_cubic_cm < 1e-6
    assert field.worst_quartic_cm < 1e-6
    np.testing.assert_allclose(field.omega_cm, OMEGA * WAVENUMBERS_PER_HARTREE, rtol=1e-10)
    # a C1 molecule: its exact degeneracy is accidental and no symmetry pair
    assert built.pairs == []


def test_a_field_whose_routes_disagree_is_refused() -> None:
    records, *_ = _model_records(0.0)
    noisy = [
        replace(r, hessian=r.hessian * (1.05 if r.name == "mode03_p" else 1.0)) for r in records
    ]
    with pytest.raises(qff.NoisyForceFieldError, match="routes disagree"):
        qff.from_records(noisy, SYMBOLS)


def test_records_without_a_pair_along_every_mode_are_refused() -> None:
    records, *_ = _model_records(0.0)
    with pytest.raises(ValueError, match="without a ± pair of Hessians: \\[3\\]"):
        qff.from_records([r for r in records if r.name != "mode03_m"], SYMBOLS)


def _morse(depth: float, width: float, mass: float) -> tuple[float, float, float]:
    """Return ω and the reduced cubic and quartic constants of D(1 − e^{−ax})², hartree."""
    omega = width * np.sqrt(2 * depth / mass)
    return (
        omega,
        -6 * depth * width**3 / (mass * omega) ** 1.5,
        14 * depth * width**4 / (mass * omega) ** 2,
    )


def test_vpt2_is_exact_on_a_morse_oscillator() -> None:
    depth, width, mass = 0.17, 0.988, 1785.7
    omega, phi3, phi4 = (x * WAVENUMBERS_PER_HARTREE for x in _morse(depth, width, mass))
    constants = vpt2.Constants(np.zeros(3), np.zeros((3, 1, 1)))
    nu, chi, resonances = vpt2.vpt2(
        np.array([omega]), np.full((1, 1, 1), phi3), np.full((1, 1), phi4), constants
    )
    depth_cm = depth * WAVENUMBERS_PER_HARTREE
    assert resonances == []
    assert chi[0, 0] == pytest.approx(-(omega**2) / (4 * depth_cm), rel=1e-10)
    assert nu[0] == pytest.approx(omega - omega**2 / (2 * depth_cm), rel=1e-10)


def test_a_fundamental_outside_perturbation_theory_is_marked() -> None:
    omega = np.array([0.5, 1000.0, 1500.0, 2000.0])
    nu = np.array([0.4, 850.0, 1490.0, 1990.0])
    chi = np.zeros((4, 4))
    chi[3, 2] = chi[2, 3] = 250.0
    assert vpt2.marked(omega, nu, chi).tolist() == [True, True, True, True]
    assert vpt2.marked(omega[1:], omega[1:] - 5.0, np.zeros((3, 3))).tolist() == [False] * 3


def test_a_two_state_polyad_is_solved_and_moves_its_fundamental() -> None:
    nu = np.array([500.0, 1010.0])
    overtone = np.array([995.0, 2020.0])
    phi3 = np.zeros((2, 2, 2))
    phi3[1, 0, 0] = phi3[0, 1, 0] = phi3[0, 0, 1] = 40.0
    out, moved = _fermi_solver.fundamentals([(1, (0, 0))], nu, overtone, np.zeros((2, 2)), phi3)
    # [[1010, 10], [10, 995]]: 1002.5 ± 12.5, the fundamental the upper state
    assert out[1] == pytest.approx(1015.0)
    assert out[0] == 500.0
    assert moved == [1]


def test_a_combination_polyad_uses_its_own_element() -> None:
    nu = np.array([400.0, 600.0, 1005.0])
    band = np.zeros((3, 3))
    band[0, 1] = band[1, 0] = 1000.0
    phi3 = np.zeros((3, 3, 3))
    for i, j, k in ((2, 0, 1), (2, 1, 0), (0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0)):
        phi3[i, j, k] = 20.0
    out, _ = _fermi_solver.fundamentals([(2, (0, 1))], nu, np.zeros(3), band, phi3)
    element = 20.0 / (2 * np.sqrt(2))
    assert out[2] == pytest.approx(1002.5 + np.hypot(2.5, element))


def _formaldehyde_field() -> qff.Field:
    reference = qff.HessianRecord(
        qff.REFERENCE_NAME, fakes.FORMALDEHYDE_BOHR.ravel(), fakes.hessian(fakes.FORMALDEHYDE_BOHR)
    )
    analysis = qff.harmonic(reference.hessian, fakes.SYMBOLS, fakes.FORMALDEHYDE_BOHR)
    displaced = qff.displaced_geometries(analysis, fakes.FORMALDEHYDE_BOHR)
    records = [
        qff.HessianRecord(name, np.ravel(x), fakes.hessian(x))
        for name, x in sorted(displaced.items())
    ]
    return qff.from_records(records, fakes.SYMBOLS)


def test_gvpt2_leaves_a_resonance_touching_a_pair_deperturbed() -> None:
    field = _formaldehyde_field()
    assert field.pairs == []
    label = vpt2.gvpt2(field, fakes.SYMBOLS)
    assert label.resonances
    assert label.skipped_degenerate == []
    assert label.moved
    unmoved = [i for i in range(len(label.nu_gvpt2)) if i not in label.moved]
    np.testing.assert_array_equal(label.nu_gvpt2[unmoved], label.nu_dvpt2[unmoved])
    k, (i, _) = label.resonances[0]
    paired = vpt2.gvpt2(replace(field, pairs=[(min(i, k), max(i, k))]), fakes.SYMBOLS)
    assert label.resonances[0] in paired.skipped_degenerate


def test_benzene_has_ten_degenerate_pairs_and_formaldehyde_none() -> None:
    with np.load(Path(__file__).parent / "data" / "anharmonic_benzene.npz") as stored:
        symbols = tuple(str(s) for s in stored["symbols"])
        coords, low = stored["coords_bohr"], stored["low_hessian"]
    analysis = qff.harmonic(low, symbols, coords)
    pairs = pointgroup.degenerate_pairs(symbols, coords, analysis.q, analysis.omega_cm)
    assert len(pairs) == 10
    for a, b in pairs:
        assert abs(analysis.omega_cm[a] - analysis.omega_cm[b]) < 0.5
    planar = qff.harmonic(
        fakes.hessian(fakes.FORMALDEHYDE_BOHR), fakes.SYMBOLS, fakes.FORMALDEHYDE_BOHR
    )
    assert (
        pointgroup.degenerate_pairs(
            fakes.SYMBOLS, fakes.FORMALDEHYDE_BOHR, planar.q, planar.omega_cm
        )
        == []
    )


def test_symmetry_average_makes_a_pair_alike() -> None:
    phi4 = np.arange(16.0).reshape(4, 4)
    phi4 = phi4 + phi4.T
    averaged = vpt2.symmetry_average(phi4, [(1, 2)])
    assert averaged[1, 1] == averaged[2, 2] == pytest.approx(0.5 * (phi4[1, 1] + phi4[2, 2]))
    assert averaged[1, 3] == averaged[2, 3] == averaged[3, 1]
    assert averaged[0, 3] == phi4[0, 3]
