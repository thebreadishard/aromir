"""The invariance gate's comparison of two presentations' network inputs.

On synthetic inputs a correct presentation passes and each way of breaking the gauge fails
with its own name; on water, built by ``inputs.build``, a rotation, the mirror image and
the swap of the hydrogens pass.
"""

from __future__ import annotations

import dataclasses
from dataclasses import replace

import numpy as np
import pytest
import torch

from aromir.molecule import Geometry
from aromir.network import inputs, invariance
from aromir.network.model import force_constant_inputs
from aromir.own_spread import MIRROR, Change, random_rotation

from support import random_hessian

N_ATOMS, N_PRIMITIVES = 4, 5
SIGNS = np.array([1.0, -1.0, 1.0, -1.0, -1.0])
SIGNED = {"parity_odd": False, "sign_carrier": False}
"""A head that reads every F_pq signed."""
WATER = Geometry(
    ("O", "H", "H"),
    np.array([[0.0, 0.0, 0.2214], [0.0, 1.4304, -0.8857], [0.0, -1.4304, -0.8857]]),
)


def symmetric(rng: np.random.Generator, size: int) -> np.ndarray:
    matrix = rng.normal(size=(size, size))
    return matrix + matrix.T


def triple(force: np.ndarray, pairs: np.ndarray, *, unsigned: bool) -> np.ndarray:
    """The head's (F_pq, F_pp, F_qq); ``unsigned`` stands in for a head that reads |F_pq|."""
    p, q = pairs[:, 0], pairs[:, 1]
    low = np.stack([force[p, q], force[p, p], force[q, q]], -1)
    if unsigned:
        low[:, 0] = np.abs(low[:, 0])
    return low


def synthetic(rng: np.random.Generator, *, unsigned: bool) -> invariance.Inputs:
    """A molecule's inputs: odd primitives with distinct B rows, every pair i ≤ j."""
    pairs = np.array([(i, j) for i in range(N_PRIMITIVES) for j in range(i, N_PRIMITIVES)])
    force = symmetric(rng, N_PRIMITIVES)
    return invariance.Inputs(
        atomic_numbers=rng.integers(1, 9, N_ATOMS).astype(float),
        positions=rng.normal(size=(N_ATOMS, 3)),
        hessian=symmetric(rng, 3 * N_ATOMS),
        hinge_classes=rng.integers(0, 3, N_ATOMS).astype(float),
        wilson_b=rng.normal(size=(N_PRIMITIVES, 3 * N_ATOMS)),
        force_constants=force,
        pairs=pairs,
        pair_classes=rng.integers(0, 3, len(pairs)).astype(float),
        pair_features=rng.normal(size=(len(pairs), 3)),
        pool=rng.random((N_PRIMITIVES, N_ATOMS)),
        odd=np.ones(N_PRIMITIVES, dtype=bool),
        sines=rng.normal(size=N_PRIMITIVES),
        parity_odd=unsigned,
        low=triple(force, pairs, unsigned=unsigned),
        sign_carrier=False,
        sign_rows=np.zeros(N_PRIMITIVES, dtype=bool),
    )


def presented(
    molecule: invariance.Inputs,
    change: Change,
    order: np.ndarray,
    signs: np.ndarray,
    *,
    unsigned: bool,
) -> invariance.Inputs:
    """Return the molecule as a correct builder gives it under ``change``.

    Primitives in ``order``, rows and sines signed, F in the gauge, each pair listed i ≤ j
    in the new numbering.
    """
    atoms = np.array(change.order)
    blocks = np.kron(np.eye(N_ATOMS), change.matrix)
    index = (3 * atoms[:, None] + np.arange(3)).ravel()
    inverse = np.argsort(order)
    force = (np.outer(signs, signs) * molecule.force_constants)[np.ix_(order, order)]
    pairs = np.array([sorted((inverse[i], inverse[j])) for i, j in molecule.pairs])
    return invariance.Inputs(
        atomic_numbers=molecule.atomic_numbers[atoms],
        positions=molecule.positions[atoms] @ change.matrix.T,
        hessian=blocks @ molecule.hessian[np.ix_(index, index)] @ blocks.T,
        hinge_classes=molecule.hinge_classes[atoms],
        wilson_b=(signs[:, None] * invariance.as_presented(molecule.wilson_b, change))[order],
        force_constants=force,
        pairs=pairs,
        pair_classes=molecule.pair_classes.copy(),
        pair_features=molecule.pair_features.copy(),
        pool=molecule.pool[order][:, atoms],
        odd=molecule.odd[order],
        sines=(signs * molecule.sines)[order],
        parity_odd=unsigned,
        low=triple(force, pairs, unsigned=unsigned),
        sign_carrier=molecule.sign_carrier,
        sign_rows=molecule.sign_rows[order],
    )


def a_change(rng: np.random.Generator) -> Change:
    order = tuple(int(atom) for atom in rng.permutation(N_ATOMS))
    return Change("a test", "listing", MIRROR @ random_rotation(rng), order)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(7)


def test_the_declared_gauge_passes(rng: np.random.Generator) -> None:
    molecule, change = synthetic(rng, unsigned=True), a_change(rng)
    other = presented(molecule, change, np.arange(N_PRIMITIVES), SIGNS, unsigned=True)
    found = invariance.gaps(molecule, other, change)
    assert invariance.failing(found) == []
    assert found["rows_turned"] == 3
    assert found["force_constants_raw"] > invariance.INPUT_TOLERANCE


def test_primitives_are_matched_in_any_order(rng: np.random.Generator) -> None:
    molecule, change = synthetic(rng, unsigned=True), a_change(rng)
    order = rng.permutation(N_PRIMITIVES)
    other = presented(molecule, change, order, SIGNS, unsigned=True)
    match = invariance.match_primitives(
        invariance.as_presented(molecule.wilson_b, change), other.wilson_b
    )
    np.testing.assert_array_equal(match.index, np.argsort(order))
    np.testing.assert_array_equal(match.sign, SIGNS)


def test_a_sine_that_ignores_its_turned_row_fails(rng: np.random.Generator) -> None:
    molecule, change = synthetic(rng, unsigned=True), a_change(rng)
    other = presented(molecule, change, np.arange(N_PRIMITIVES), SIGNS, unsigned=True)
    wrong = dataclasses.replace(other, sines=molecule.sines.copy())
    assert invariance.failing(invariance.gaps(molecule, wrong, change)) == ["sines"]


def test_a_signed_f_pq_fails_when_a_row_turns(rng: np.random.Generator) -> None:
    molecule, change = synthetic(rng, unsigned=False), a_change(rng)
    other = presented(molecule, change, np.arange(N_PRIMITIVES), SIGNS, unsigned=False)
    found = invariance.failing(invariance.gaps(molecule, other, change))
    assert found == ["pair_force_constants"]


def test_a_turned_row_the_signed_inputs_cannot_show_is_left_to_the_bands(
    rng: np.random.Generator,
) -> None:
    """Pass the inputs of a turned row whose couplings are all zero (the stated limit)."""
    molecule, change = synthetic(rng, unsigned=False), a_change(rng)
    molecule.force_constants[:] = np.diag(np.diag(molecule.force_constants))
    molecule.low[:] = triple(molecule.force_constants, molecule.pairs, unsigned=False)
    other = presented(molecule, change, np.arange(N_PRIMITIVES), SIGNS, unsigned=False)
    found = invariance.failing(invariance.gaps(molecule, other, change))
    assert found == []


def test_a_reversed_pair_fails_on_the_head_force_constants_only(rng: np.random.Generator) -> None:
    molecule, change = synthetic(rng, unsigned=True), a_change(rng)
    reversed_order = np.arange(N_PRIMITIVES)[::-1]
    other = presented(molecule, change, reversed_order, np.ones(N_PRIMITIVES), unsigned=True)
    found = invariance.gaps(molecule, other, change)
    assert found["pairs_reversed"] > 0
    assert invariance.failing(found) == ["pair_force_constants"]


def test_force_constants_outside_the_gauge_fail(rng: np.random.Generator) -> None:
    molecule, change = synthetic(rng, unsigned=True), a_change(rng)
    other = presented(molecule, change, np.arange(N_PRIMITIVES), SIGNS, unsigned=True)
    wrong = dataclasses.replace(other, force_constants=molecule.force_constants.copy())
    assert "force_constants" in invariance.failing(invariance.gaps(molecule, wrong, change))


def test_an_even_primitive_whose_row_turns_fails(rng: np.random.Generator) -> None:
    molecule, change = synthetic(rng, unsigned=True), a_change(rng)
    even = dataclasses.replace(molecule, odd=np.array([True, False, True, True, True]))
    other = presented(even, change, np.arange(N_PRIMITIVES), SIGNS, unsigned=True)
    assert invariance.failing(invariance.gaps(even, other, change)) == ["even_rows_turned"]


def carrier(molecule: invariance.Inputs, rows: list[bool]) -> invariance.Inputs:
    """Return ``molecule`` as a sign-carrier head reads it, with ``rows`` its sign rows."""
    return dataclasses.replace(
        molecule, parity_odd=False, sign_carrier=True, sign_rows=np.array(rows)
    )


@pytest.mark.parametrize(
    ("rows", "failing"),
    [([True] * N_PRIMITIVES, []), ([True, False, True, True, True], ["other_rows_turned"])],
    ids=["every row a sign row", "a turned bond"],
)
def test_under_the_sign_carrier_only_a_sign_row_may_turn(
    rng: np.random.Generator, rows: list[bool], failing: list[str]
) -> None:
    molecule, change = synthetic(rng, unsigned=True), a_change(rng)
    stored = carrier(molecule, rows)
    turned = presented(stored, change, np.arange(N_PRIMITIVES), SIGNS, unsigned=True)
    other = carrier(turned, rows)
    assert invariance.failing(invariance.gaps(stored, other, change)) == failing


def test_sign_rows_that_differ_between_presentations_fail(rng: np.random.Generator) -> None:
    molecule, change = synthetic(rng, unsigned=True), a_change(rng)
    stored = carrier(molecule, [True] * N_PRIMITIVES)
    other = carrier(
        presented(stored, change, np.arange(N_PRIMITIVES), np.ones(N_PRIMITIVES), unsigned=True),
        [True, True, False, True, True],
    )
    assert invariance.failing(invariance.gaps(stored, other, change)) == ["sign_rows"]


def test_presentations_read_by_different_heads_are_refused(rng: np.random.Generator) -> None:
    molecule, change = synthetic(rng, unsigned=True), a_change(rng)
    other = presented(molecule, change, np.arange(N_PRIMITIVES), SIGNS, unsigned=True)
    with pytest.raises(ValueError, match="different heads"):
        invariance.gaps(carrier(molecule, [True] * N_PRIMITIVES), other, change)


def test_an_unmatched_primitive_does_not_hide_the_others(rng: np.random.Generator) -> None:
    molecule, change = synthetic(rng, unsigned=True), a_change(rng)
    other = presented(molecule, change, np.arange(N_PRIMITIVES), SIGNS, unsigned=True)
    other.wilson_b[0] = np.random.default_rng(3).normal(size=other.wilson_b.shape[1])
    other.pool[1, 0] += 1.0
    found = invariance.gaps(molecule, other, change)
    assert found["primitives_unmatched"] == 1
    assert set(invariance.failing(found)) == {"primitives_unmatched", "pool"}


def test_a_parallel_row_of_another_length_is_another_primitive(rng: np.random.Generator) -> None:
    molecule, change = synthetic(rng, unsigned=True), a_change(rng)
    other = presented(molecule, change, np.arange(N_PRIMITIVES), SIGNS, unsigned=True)
    other.wilson_b[2] *= 1.5
    found = invariance.gaps(molecule, other, change)
    assert found["primitives_unmatched"] == 1
    assert found["wilson_b"] < 1e-12


def test_a_shared_row_is_counted(rng: np.random.Generator) -> None:
    molecule, change = synthetic(rng, unsigned=True), a_change(rng)
    molecule.wilson_b[1] = -molecule.wilson_b[0]
    other = presented(
        molecule, change, np.arange(N_PRIMITIVES), np.ones(N_PRIMITIVES), unsigned=True
    )
    found = invariance.gaps(molecule, other, change)
    assert found["primitives_ambiguous"] >= 2
    assert "primitives_ambiguous" in invariance.failing(found)


def test_a_pair_on_one_side_fails(rng: np.random.Generator) -> None:
    molecule, change = synthetic(rng, unsigned=True), a_change(rng)
    other = presented(molecule, change, np.arange(N_PRIMITIVES), SIGNS, unsigned=True)
    fewer = invariance.Inputs(
        **(
            vars(other)
            | {k: getattr(other, k)[1:] for k in ("pairs", "pair_classes", "pair_features", "low")}
        )
    )
    found = invariance.gaps(molecule, fewer, change)
    assert found["pairs_one_side"] == 1
    assert "pairs_one_side" in invariance.failing(found)


def test_a_pair_listed_twice_fails(rng: np.random.Generator) -> None:
    molecule, change = synthetic(rng, unsigned=True), a_change(rng)
    other = presented(molecule, change, np.arange(N_PRIMITIVES), SIGNS, unsigned=True)

    def doubled(column: np.ndarray) -> np.ndarray:
        return np.concatenate([column[:1] + 1, column])

    twice = dataclasses.replace(
        other,
        pairs=doubled(other.pairs),
        pair_classes=doubled(other.pair_classes),
        pair_features=doubled(other.pair_features),
        low=doubled(other.low),
    )
    twice.pairs[0] = other.pairs[0][::-1]
    found = invariance.gaps(molecule, twice, change)
    assert found["pairs_listed_twice"] == 1
    assert "pairs_listed_twice" in invariance.failing(found)


@pytest.mark.parametrize("name", ["force_constants", "pair_features", "sines", "pool", "hessian"])
def test_a_nan_input_fails(rng: np.random.Generator, name: str) -> None:
    molecule, change = synthetic(rng, unsigned=True), a_change(rng)
    other = presented(molecule, change, np.arange(N_PRIMITIVES), SIGNS, unsigned=True)
    getattr(other, name).flat[0] = np.nan
    assert name in invariance.failing(invariance.gaps(molecule, other, change))


def test_an_atom_input_left_in_the_old_listing_fails(rng: np.random.Generator) -> None:
    molecule, change = synthetic(rng, unsigned=True), a_change(rng)
    other = presented(molecule, change, np.arange(N_PRIMITIVES), SIGNS, unsigned=True)
    assert max(invariance.atom_gaps(molecule, other, change).values()) < 1e-12
    wrong = dataclasses.replace(other, atomic_numbers=molecule.atomic_numbers.copy())
    assert (
        invariance.atom_gaps(molecule, wrong, change)["atomic_numbers"] > invariance.INPUT_TOLERANCE
    )


def test_force_constant_inputs_unsign_only_mixed_pairs() -> None:
    built = inputs.build(WATER, random_hessian(3, seed=1), inputs.InputSettings(parity=True))
    odd = torch.tensor([True, False, False])
    force = torch.tensor([[1.0, -2.0, -3.0], [-2.0, 4.0, -5.0], [-3.0, -5.0, 6.0]])
    pairs = torch.tensor([[0, 1], [0, 2], [1, 2]])
    fake = replace(built, odd=odd, force_constants=force, pairs=pairs)
    signed = force_constant_inputs(fake, parity_odd=False)[:, 0].numpy()
    unsigned = force_constant_inputs(fake, parity_odd=True)[:, 0].numpy()
    np.testing.assert_array_equal(signed, [-2.0, -3.0, -5.0])
    np.testing.assert_array_equal(unsigned, [2.0, 3.0, -5.0])  # (1, 2) is even-even


def test_a_parity_odd_head_without_parities_is_refused() -> None:
    built = inputs.build(WATER, random_hessian(3, seed=1), inputs.InputSettings())
    with pytest.raises(ValueError, match="parity=True"):
        invariance.as_arrays(built, parity_odd=True, sign_carrier=False)


def test_a_head_without_the_parity_factor_judges_turned_rows_not_parities() -> None:
    hessian, change = random_hessian(3, seed=1), Change("mirror", "mirror image", MIRROR, (0, 1, 2))
    settings = inputs.InputSettings()
    here = invariance.as_arrays(inputs.build(WATER, hessian, settings), **SIGNED)
    there = invariance.as_arrays(inputs.build(*change.apply(WATER, hessian), settings), **SIGNED)
    found = invariance.gaps(here, there, change)
    assert not {"sines", "odd", "even_rows_turned"} & found.keys()
    assert invariance.failing(found) == []


def water_gaps(change: Change) -> dict[str, float]:
    """Return water's input gaps under ``change``, built on a random Hessian."""
    hessian = random_hessian(3, seed=1)
    settings = inputs.InputSettings(parity=True)
    here = invariance.as_arrays(inputs.build(WATER, hessian, settings), **SIGNED)
    there = invariance.as_arrays(inputs.build(*change.apply(WATER, hessian), settings), **SIGNED)
    return invariance.gaps(here, there, change)


@pytest.mark.parametrize(
    "change",
    [
        Change("rotation", "rotation", random_rotation(np.random.default_rng(2)), (0, 1, 2)),
        Change("mirror", "mirror image", MIRROR, (0, 1, 2)),
    ],
    ids=["rotation", "mirror"],
)
def test_water_turned_or_mirrored_passes_on_the_real_builder(change: Change) -> None:
    assert invariance.failing(water_gaps(change)) == []


def test_water_with_its_hydrogens_swapped_reverses_a_pair() -> None:
    """Name the reversed pair of water's two O–H bonds after its hydrogens are swapped.

    The builder lists each pair in the new numbering, so the head reads that pair's F_pp
    where it read F_qq (a random Hessian makes them differ).
    """
    found = water_gaps(Change("swap", "swap", np.eye(3), (0, 2, 1)))
    assert found["pairs_reversed"] >= 1
    assert invariance.failing(found) == ["pair_force_constants"]
