"""A linear bend's reference from the molecule: its rows turn with the molecule, not the rest."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from pydantic import ValidationError

from aromir import release
from aromir.errors import InternalCoordinatesError
from aromir.molecule import Geometry
from aromir.network import convert, inputs, primitives
from aromir.network.primitives import PrimitiveSettings
from test_network_weights import _trainer_checkpoint

from support import rotation_matrix, stored_molecule

if TYPE_CHECKING:
    from aromir.molecule import FloatArray

LAB = PrimitiveSettings()
MOLECULE = PrimitiveSettings(linear_reference="molecule")
ORDER_FREE_MOLECULE = PrimitiveSettings(
    angle_choice="canonical", dihedral_encoding="cos", linear_reference="molecule"
)
ROTATIONS = (1, 2, 3)
# the network's tensors are float32; the lab reference moves them by 1e-2
FLOAT32_RTOL = 1e-5
FLOAT32_ATOL = 1e-6


def turned(geometry: Geometry, hessian: FloatArray, seed: int) -> tuple[Geometry, FloatArray, Any]:
    """Return the molecule and its Hessian in a frame turned by a seeded rotation."""
    rotation = rotation_matrix(seed)
    block = np.kron(np.eye(geometry.n_atoms), rotation)
    moved = Geometry(geometry.symbols, geometry.coords_bohr @ rotation.T)
    return moved, block @ hessian @ block.T, rotation


def turned_rows(wilson_b: FloatArray, rotation: FloatArray) -> FloatArray:
    """Return B's rows as they read in the turned frame: each atom's columns turn with it."""
    return np.asarray((wilson_b.reshape(len(wilson_b), -1, 3) @ rotation.T).reshape(wilson_b.shape))


def linear_rows(built: primitives.Primitives) -> np.ndarray:
    """Return which primitives are linear bends."""
    return np.array([primitives.kind(p) == primitives.LINEAR_ANGLE for p in built.internals])


@pytest.mark.parametrize(
    "settings", [MOLECULE, ORDER_FREE_MOLECULE], ids=["geometric", "canonical"]
)
def test_the_molecule_reference_turns_the_inputs_with_the_molecule(
    settings: PrimitiveSettings,
) -> None:
    geometry, hessian = stored_molecule("benzonitrile")
    chosen = inputs.InputSettings(primitives=settings, parity=True)
    here = inputs.build(geometry, hessian, chosen)
    wilson_b = primitives.build(geometry, settings).wilson_b
    for seed in ROTATIONS:
        moved, moved_hessian, rotation = turned(geometry, hessian, seed)
        there = inputs.build(moved, moved_hessian, chosen)
        expected = turned_rows(wilson_b, rotation)
        np.testing.assert_allclose(primitives.build(moved, settings).wilson_b, expected, atol=1e-10)
        for field in ("force_constants", "pair_features", "sines"):
            got, want = getattr(there, field).numpy(), getattr(here, field).numpy()
            np.testing.assert_allclose(
                got, want, rtol=FLOAT32_RTOL, atol=FLOAT32_ATOL, err_msg=field
            )
        np.testing.assert_array_equal(there.odd.numpy(), here.odd.numpy())


def test_the_lab_reference_does_not_turn_with_the_molecule() -> None:
    """The defect the setting repairs, so that the test above proves something."""
    geometry, hessian = stored_molecule("benzonitrile")
    built = primitives.build(geometry, LAB)
    moved, _, rotation = turned(geometry, hessian, ROTATIONS[0])
    gap = np.abs(primitives.build(moved, LAB).wilson_b - turned_rows(built.wilson_b, rotation))
    linear = linear_rows(built)
    assert linear.sum() == 2
    assert gap.max(axis=1)[linear].min() > 1e-2
    assert gap.max(axis=1)[~linear].max() < 1e-10


def test_only_the_linear_rows_change() -> None:
    geometry, _ = stored_molecule("benzonitrile")
    lab, molecule = primitives.build(geometry, LAB), primitives.build(geometry, MOLECULE)
    linear = linear_rows(lab)
    np.testing.assert_array_equal(molecule.wilson_b[~linear], lab.wilson_b[~linear])
    assert not np.allclose(molecule.wilson_b[linear], lab.wilson_b[linear])


@pytest.mark.parametrize(
    "settings", [MOLECULE, ORDER_FREE_MOLECULE], ids=["geometric", "canonical"]
)
def test_without_a_linear_centre_nothing_changes(settings: PrimitiveSettings) -> None:
    geometry, hessian = stored_molecule("biphenyl")
    lab = settings.model_copy(update={"linear_reference": "lab"})
    built = inputs.build(geometry, hessian, inputs.InputSettings(primitives=settings, parity=True))
    carried = inputs.build(geometry, hessian, inputs.InputSettings(primitives=lab, parity=True))
    for field in ("wilson_b", "force_constants", "pairs", "pair_features", "odd", "sines"):
        np.testing.assert_array_equal(
            getattr(built, field).numpy(), getattr(carried, field).numpy(), err_msg=field
        )


def test_the_parities_are_classified_with_the_mirrored_reference() -> None:
    """A reference left in place under the reflection would make a bend neither even nor odd."""
    geometry, _ = stored_molecule("benzonitrile")
    molecule, lab = primitives.build(geometry, MOLECULE), primitives.build(geometry, LAB)
    odd, sines = primitives.parities(molecule)
    lab_odd, lab_sines = primitives.parities(lab)
    linear = linear_rows(lab)
    assert sorted(odd[linear].tolist()) == [False, True]  # one bend in the plane, one out
    np.testing.assert_array_equal(odd[~linear], lab_odd[~linear])
    np.testing.assert_array_equal(sines[~linear], lab_sines[~linear])


def around_an_axis(*others: tuple[float, float, float]) -> FloatArray:
    """Return a linear centre 0-1-2 along z with the atoms ``others`` around it (bohr)."""
    return np.array([(0.0, 0.0, -2.0), (0.0, 0.0, 0.0), (0.0, 0.0, 2.0), *others])


def test_the_third_moment_sets_the_sign_and_turns_with_a_reflection() -> None:
    coords = around_an_axis((1.0, 0.0, 3.0), (-0.5, 0.0, 3.0))
    np.testing.assert_allclose(
        primitives.linear_reference(coords, (0, 1, 2)), [1, 0, 0], atol=1e-12
    )
    mirrored = coords * np.array([-1.0, 1.0, 1.0])
    np.testing.assert_allclose(
        primitives.linear_reference(mirrored, (0, 1, 2)), [-1, 0, 0], atol=1e-12
    )


def test_at_a_symmetry_the_first_listed_atom_sets_the_sign() -> None:
    coords = around_an_axis((1.0, 0.0, 3.0), (-1.0, 0.0, -3.0))  # an inversion centre
    np.testing.assert_allclose(
        primitives.linear_reference(coords, (0, 1, 2)), [1, 0, 0], atol=1e-12
    )
    swapped = coords[[0, 1, 2, 4, 3]]
    np.testing.assert_allclose(
        primitives.linear_reference(swapped, (0, 1, 2)), [-1, 0, 0], atol=1e-12
    )


def test_atoms_symmetric_about_the_axis_are_refused() -> None:
    angles = 2 * np.pi * np.arange(3) / 3
    ring = around_an_axis(*[(np.cos(t), np.sin(t), 3.0) for t in angles])
    with pytest.raises(InternalCoordinatesError, match="symmetric about its axis"):
        primitives.linear_reference(ring, (0, 1, 2))


def test_a_linear_molecule_is_refused() -> None:
    with pytest.raises(InternalCoordinatesError, match="symmetric about its axis"):
        primitives.linear_reference(around_an_axis((0.0, 0.0, 4.0)), (0, 1, 2))


def test_an_unknown_linear_reference_is_refused() -> None:
    with pytest.raises(ValidationError, match="linear_reference"):
        PrimitiveSettings(linear_reference="principal")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("version", "reference"),
    [("v1.3", "lab"), ("v1.4", "lab"), ("v1.5", "lab"), ("v1.8", "molecule")],
)
def test_each_shipped_release_names_its_linear_reference(version: str, reference: str) -> None:
    for recipe in release.load(release.bundled().parent / version).recipes:
        assert recipe.inputs.primitives.linear_reference == reference


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        ({}, LAB),
        (
            {"angle_choice": "canonical", "dihedral_encoding": "cos"},
            ORDER_FREE_MOLECULE.model_copy(update={"linear_reference": "lab"}),
        ),
        (
            {
                "angle_choice": "canonical",
                "dihedral_encoding": "cos",
                "linear_reference": "molecule",
            },
            ORDER_FREE_MOLECULE,
        ),
        (ORDER_FREE_MOLECULE.model_dump(), ORDER_FREE_MOLECULE),
    ],
    ids=["carried", "before-the-reference", "before-sign-free", "repaired"],
)
def test_a_checkpoint_s_primitive_settings_are_read(
    keys: dict[str, str], expected: PrimitiveSettings
) -> None:
    _, settings = convert.settings({**_trainer_checkpoint(), **keys})
    assert settings.primitives == expected


def test_a_checkpoint_with_the_linear_reference_alone_is_refused() -> None:
    with pytest.raises(ValueError, match="without the other primitive settings"):
        convert.settings({**_trainer_checkpoint(), "linear_reference": "molecule"})
