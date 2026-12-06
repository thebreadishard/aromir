"""The sign carrier: every input sign-free, an off-diagonal ΔF_pq that turns with F_pq."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from aromir import geometry
from aromir.molecule import FloatArray, Geometry
from aromir.network import convert, inputs, pattern, primitives, weights
from aromir.network.inputs import InputSettings
from aromir.network.model import Architecture
from aromir.network.primitives import OUT_OF_PLANE, PrimitiveSettings
from test_network_weights import _trainer_checkpoint

from support import random_hessian, random_network, rotation_matrix

if TYPE_CHECKING:
    from pathlib import Path

SMALL = Architecture(n_features=16, n_blocks=2, hidden=24)
CARRIER = SMALL.model_copy(update={"sign_carrier": True})
SIGNED = PrimitiveSettings(dihedral_encoding="cos")
SIGN_FREE = PrimitiveSettings(dihedral_encoding="cos", sign_free=True)
TOLERANCE = 1e-4
"""Relative to the largest element of ΔH; the network computes in single precision."""


@pytest.fixture(scope="module")
def biphenyl() -> Geometry:
    """Twisted: its dihedrals turn sign in a mirror image."""
    return geometry.start_from_smiles("c1ccc(cc1)-c1ccccc1")


@pytest.fixture(scope="module")
def pyramidal() -> Geometry:
    """Formaldehyde with its carbon out of plane: a wag with a negative value."""
    return Geometry(
        ("C", "O", "H", "H"),
        np.array([[0.0, 0.0, -0.25], [0.0, 0.0, -2.53], [1.77, 0.0, 0.80], [-1.77, 0.3, 0.80]]),
    )


def _correction(
    architecture: Architecture, molecule: Geometry, hessian: FloatArray, settings: PrimitiveSettings
) -> FloatArray:
    built = inputs.build(molecule, hessian, inputs.InputSettings(primitives=settings))
    return weights.correction(random_network(architecture, seed=0), built)


def _mirrored(molecule: Geometry, hessian: FloatArray) -> tuple[Geometry, FloatArray, FloatArray]:
    """Return the mirror image (a reflection and a rotation), its Hessian, and the 3N map."""
    mirror = rotation_matrix(seed=4) @ np.diag([1.0, 1.0, -1.0])
    block: FloatArray = np.kron(np.eye(molecule.n_atoms), mirror).astype(np.float64)
    moved: FloatArray = (block @ hessian @ block.T).astype(np.float64)
    return Geometry(molecule.symbols, molecule.coords_bohr @ mirror.T), moved, block


@pytest.mark.parametrize("molecule_name", ["biphenyl", "pyramidal"])
def test_the_carrier_turns_with_a_mirror_image(
    molecule_name: str, request: pytest.FixtureRequest
) -> None:
    molecule = request.getfixturevalue(molecule_name)
    hessian = random_hessian(molecule.n_atoms, seed=1)
    image, image_hessian, block = _mirrored(molecule, hessian)
    cases = ((CARRIER, SIGN_FREE, True), (CARRIER, SIGNED, False), (SMALL, SIGNED, False))
    for architecture, settings, follows in cases:
        here = _correction(architecture, molecule, hessian, settings)
        there = _correction(architecture, image, image_hessian, settings)
        gap = np.abs(there - block @ here @ block.T).max() / np.abs(here).max()
        assert (gap <= TOLERANCE) == follows


def test_the_carrier_follows_every_row_sign_convention(biphenyl: Geometry) -> None:
    hessian = random_hessian(biphenyl.n_atoms, seed=1)
    built = inputs.build(biphenyl, hessian, inputs.InputSettings(primitives=SIGN_FREE))
    signs = torch.as_tensor(
        np.random.default_rng(3).choice([-1.0, 1.0], size=built.wilson_b.shape[0]),
        dtype=built.wilson_b.dtype,
    )
    turned = dataclasses.replace(
        built,
        wilson_b=signs[:, None] * built.wilson_b,
        force_constants=signs[:, None] * built.force_constants * signs[None, :],
    )
    for architecture, follows in ((CARRIER, True), (SMALL, False)):
        network = random_network(architecture, seed=0)
        here, there = (weights.correction(network, b) for b in (built, turned))
        assert (np.abs(there - here).max() / np.abs(here).max() <= TOLERANCE) == follows


def test_a_wag_s_value_enters_as_its_magnitude(pyramidal: Geometry) -> None:
    built = primitives.build(pyramidal, SIGNED)
    wags = [k for k, p in enumerate(built.internals) if primitives.kind(p) == OUT_OF_PLANE]
    assert wags, "the stand-in must hold an out-of-plane coordinate"
    values = np.array([built.value(k) for k in wags])
    assert values.max() < -1e-3
    force = np.eye(len(built.internals))
    signed, unsigned = (pattern.build(built, force, "c", s) for s in (SIGNED, SIGN_FREE))
    diagonal = [n for n, (i, j) in enumerate(signed.pairs.tolist()) if i == j and i in wags]
    slot = pattern._VALUE_SLOT  # noqa: SLF001  the slot's place is the module's own business
    # a diagonal pair's vector holds the primitive's features twice (their sum)
    np.testing.assert_allclose(signed.features[diagonal, slot] / 2, values, rtol=1e-5)
    np.testing.assert_allclose(unsigned.features[diagonal, slot] / 2, np.abs(values), rtol=1e-5)


def test_sign_free_features_need_the_cos_encoding() -> None:
    for encoding in ("raw", "cossin"):
        with pytest.raises(ValidationError, match="sign_free needs dihedral_encoding"):
            PrimitiveSettings(dihedral_encoding=encoding, sign_free=True)


def test_the_carrier_and_the_parity_odd_factor_are_not_combined() -> None:
    with pytest.raises(ValidationError, match="parity_odd with sign_carrier"):
        Architecture(n_pair_features=0, parity_odd=True, sign_carrier=True)


def test_a_checkpoint_s_sign_carrier_and_sign_free_features_are_read() -> None:
    checkpoint = _trainer_checkpoint()
    old_architecture, old_inputs = convert.settings(checkpoint)
    assert not old_architecture.sign_carrier
    assert not old_inputs.primitives.sign_free
    carried = {**checkpoint, "ctor": {**checkpoint["ctor"], "sign_carrier": True}}
    carried |= SIGN_FREE.model_dump()
    architecture, settings = convert.settings(carried)
    assert architecture.sign_carrier
    assert settings.primitives == SIGN_FREE


def test_a_checkpoint_with_sign_free_but_no_linear_reference_is_refused() -> None:
    keys = {"angle_choice": "geometric", "dihedral_encoding": "cos", "sign_free": True}
    with pytest.raises(ValueError, match="without the other primitive settings"):
        convert.settings({**_trainer_checkpoint(), **keys})


def test_a_carrier_on_signed_pair_features_is_refused() -> None:
    with pytest.raises(ValidationError, match="sign-free pair features"):
        weights.Recipe(
            network_version="1.6",
            seed=0,
            architecture=CARRIER,
            inputs=InputSettings(primitives=SIGNED),
        )


def test_a_carrier_recipe_survives_saving(tmp_path: Path, biphenyl: Geometry) -> None:
    recipe = weights.Recipe(
        network_version="1.6",
        seed=0,
        architecture=CARRIER,
        inputs=InputSettings(primitives=SIGN_FREE),
    )
    weights.save(random_network(CARRIER, seed=0).state_dict(), tmp_path, "network", recipe)
    loaded, read_back = weights.load(tmp_path / "network.json")
    assert read_back == recipe
    built = inputs.build(biphenyl, random_hessian(biphenyl.n_atoms, seed=1), recipe.inputs)
    np.testing.assert_array_equal(
        weights.correction(loaded, built),
        weights.correction(random_network(CARRIER, seed=0), built),
    )
