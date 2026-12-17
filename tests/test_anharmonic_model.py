"""The model x2*: its artefact's checks, its matches, and module 08's steps on benzene."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from aromir import families, vibrations
from aromir.anharmonic import model, qff, step
from aromir.molecule import Geometry

DATA = Path(__file__).parent / "data"
AMENDED = {6.21: 9.15}
"""Module 08's benzene run printed the CH-stretch bar the targets gave (6.21 cm⁻¹); aromir
carries the artefact with amendment 2, which pools it over every molecule (9.15)."""


@pytest.fixture(scope="module")
def artefact() -> model.Artefact:
    return model.load()


@pytest.fixture(scope="module")
def raw() -> dict[str, Any]:
    text = (Path(model.__file__).parent / model.ARTEFACT_FILE).read_text(encoding="utf-8")
    loaded: dict[str, Any] = json.loads(text)
    return loaded


def test_the_shipped_artefact_reproduces_its_probes_and_prints_the_amended_bar(
    artefact: model.Artefact,
) -> None:
    record = artefact.record()
    assert record["bars_cm"]["CH-stretch"] == 9.15
    assert model.registered_bars_of(record)["CH-stretch"] == 6.21
    assert artefact.elements == frozenset({"C", "H", "N", "O"})
    assert set(artefact.bars()) == set(model.FEATURE_FAMILIES)


def _broken(raw: dict[str, Any], change: str) -> dict[str, Any]:
    out = copy.deepcopy(raw)
    if change == "superseded":
        out["format"] = 2
    elif change == "model":
        out["model"] = "x2"
    elif change == "untraced":
        del out["probes"]
    elif change == "probe":
        out["probes"][0]["shift_cm"] += 1e-3
    elif change == "few probes":
        out["probes"] = out["probes"][:3]
    elif change == "amendment":
        out[model.AMENDMENTS][0]["printed_cm"] = -1.0
    elif change == "no amendments":
        del out[model.AMENDMENTS]
    elif change == "amended twice":
        out[model.AMENDMENTS] *= 2
    elif change == "short column":
        first = next(iter(out["windows"].values()))
        first["table"]["omega"] = first["table"]["omega"][:-1]
    return out


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ("superseded", "format 2 is superseded"),
        ("model", "aromir reads 3 of x2"),
        ("untraced", "not traced to a read: missing \\['probes'\\]"),
        ("probe", "this code or its libraries are not the fit's"),
        ("few probes", "too few, or not every family"),
        ("amendment", "not a positive number"),
        ("no amendments", "an artefact with only registered bars states an empty one"),
        ("amended twice", "each must name one modelled family once"),
        ("short column", "columns are empty or differ in length"),
    ],
)
def test_an_artefact_that_is_not_the_fit_is_refused(
    raw: dict[str, Any], change: str, said: str
) -> None:
    with pytest.raises(model.ArtefactError, match=said):
        model.check(_broken(raw, change))


def test_printed_bars_that_are_not_the_amendments_are_refused(artefact: model.Artefact) -> None:
    record = artefact.record()
    record["bars_cm"] = {**record["bars_cm"], "CH-stretch": 6.21}
    with pytest.raises(model.ArtefactError, match="not its amendments'"):
        model.registered_bars_of(record)


def _benzene() -> tuple[Geometry, dict[str, np.ndarray]]:
    with np.load(DATA / "anharmonic_benzene.npz") as stored:
        arrays = {k: stored[k] for k in stored.files}
    return Geometry(tuple(str(s) for s in arrays["symbols"]), arrays["coords_bohr"]), arrays


def _amended(recorded: dict[str, Any]) -> dict[str, Any]:
    return recorded | {"bar_cm": AMENDED.get(recorded["bar_cm"], recorded["bar_cm"])}


def _same(here: dict[str, Any], there: dict[str, Any], keys: tuple[str, ...]) -> None:
    for key in keys:
        if isinstance(there[key], float):
            # A band's overlap comes from aromir's harmonic analysis of the corrected Hessian
            # and module 08's from its own, which project the rigid motions otherwise: about
            # 1e-5 apart (benzene 7e-6), far under the match's lines of 0.5 and 0.8.
            tolerance = 1e-4 if key == "overlap" else 1e-6
            assert here[key] == pytest.approx(there[key], abs=tolerance), key
        else:
            assert here[key] == there[key], key


def test_the_model_gives_module_08s_steps_on_benzene(artefact: model.Artefact) -> None:
    geometry, arrays = _benzene()
    expected = json.loads((DATA / "anharmonic_benzene_module08.json").read_text(encoding="utf-8"))
    low = arrays["low_hessian"]
    analysis = qff.harmonic(low, geometry.symbols, geometry.coords_bohr)
    modes = model.StepModes(geometry.symbols, geometry.coords_bohr, analysis.omega_cm, analysis.q)
    xtb = model.XtbModes(arrays["xtb_delta_cm"], arrays["xtb_marked"], arrays["xtb_q"])
    certified = families.classify(geometry, vibrations.vibrational_modes(low, geometry))
    steps = model.agree_on_family(model.mode_steps(modes, xtb, artefact), list(certified))
    for here, there in zip(steps, expected["modes"], strict=True):
        _same(here.as_record(), _amended(there), tuple(there))
    corrected = vibrations.vibrational_modes(low + arrays["correction"], geometry)
    bands = model.carry_to_bands(corrected.wavenumbers, corrected.vectors, modes.q, steps)
    for band, omega, there in zip(bands, corrected.wavenumbers, expected["bands"], strict=True):
        _same(
            band.as_record(),
            _amended(there),
            tuple(k for k in there if k not in ("omega_cm", "nu_cm")),
        )
        printed = step.band_entry(round(float(omega), 1), band)
        assert printed["position_cm"] == (there["nu_cm"] or round(float(omega), 1))
    stepped = sum(b.reason is None for b in bands)
    assert stepped == 28


def _step(mode: int, family: str = "ring-ip", **changes: object) -> model.ModeStep:
    plain: dict[str, Any] = {
        "mode": mode,
        "omega_cm": 1000.0 + mode,
        "family": family,
        "h": 0.1,
        "o": 0.0,
        "xtb_overlap": 0.99,
        "delta_anh_cm": -10.0 - mode,
        "reason": None,
        "bar_cm": 3.37,
        "error_not_measured": False,
        "window": "mid",
    }
    return model.ModeStep(**cast("dict[str, Any]", plain | changes))


def _turned() -> np.ndarray:
    """Return modes whose first two are a degenerate pair turned by 45° and leaking a little.

    Each overlaps each mode of the pair at 0.494 squared, under the one-to-one line, and the
    pair's plane at 0.989: benzene's pair at 1655 cm⁻¹ read 0.498 and 0.487 against a fresh
    field.
    """
    leaking = np.array([[1.0, 1.0], [1.0, -1.0], [0.15, 0.0], [0.0, 0.15]])
    q, _ = np.linalg.qr(np.column_stack([leaking, np.eye(4)[:, 2:]]))
    signed: np.ndarray = q * np.sign(np.diag(q.T @ np.column_stack([leaking, np.eye(4)[:, 2:]])))
    return signed


def test_a_turned_degenerate_pair_is_matched_as_a_set_and_carries_its_mean() -> None:
    omega = np.array([500.0, 500.2, 900.0, 1500.0])
    match = model.match_sets(omega, _turned(), np.eye(4))
    assert match.set_wise.tolist() == [True, True, False, False]
    assert set(match.partner[:2].tolist()) == {0, 1}
    assert match.partner[2:].tolist() == [2, 3]
    np.testing.assert_allclose(match.carry(np.array([-10.0, -12.0, -3.0, 5.0])), [-11, -11, -3, 5])
    bands = model.carry_to_bands(omega, _turned(), np.eye(4), [_step(k) for k in range(4)])
    assert bands[0].delta_anh_cm == pytest.approx(-10.5)
    assert bands[0].set_wise
    assert bands[2].delta_anh_cm == -12.0


def test_a_set_with_a_member_without_a_step_or_of_two_families_carries_none() -> None:
    omega = np.array([500.0, 500.2, 900.0, 1500.0])
    q = _turned()
    without = [_step(0), _step(1, delta_anh_cm=None, reason=model.UNMEASURED), _step(2), _step(3)]
    assert model.carry_to_bands(omega, q, np.eye(4), without)[0].reason == model.UNMEASURED
    two = [_step(0), _step(1, family="CH-oop"), _step(2), _step(3)]
    assert model.carry_to_bands(omega, q, np.eye(4), two)[1].reason == model.MIXED_SET
    flagged = [_step(0, error_not_measured=True, bar_cm=None), *(_step(k) for k in (1, 2, 3))]
    band = model.carry_to_bands(omega, q, np.eye(4), flagged)[0]
    assert band.error_not_measured
    assert band.bar_cm is None


def test_a_band_spread_over_modes_far_apart_has_no_partner() -> None:
    omega = np.array([500.0, 900.0, 1500.0])
    q = np.eye(3)
    q[:, 0] = np.full(3, 1 / np.sqrt(3))
    q, _ = np.linalg.qr(q)
    bands = model.carry_to_bands(omega, q, np.eye(3), [_step(k) for k in range(3)])
    assert any(b.reason == model.MIXED_BAND and b.mode is None for b in bands)


def test_a_family_the_certificate_names_otherwise_is_withheld() -> None:
    steps = model.agree_on_family([_step(0), _step(1)], ["ring-ip", "CH-oop"])
    assert steps[0].delta_anh_cm == -10.0
    assert steps[1].reason == model.FAMILY_MISMATCH
    assert steps[1].delta_anh_cm is None
    with pytest.raises(ValueError, match="1 families for 2 steps"):
        model.agree_on_family([_step(0), _step(1)], ["ring-ip"])


def test_matching_refuses_arrays_that_do_not_fit() -> None:
    with pytest.raises(ValueError, match="modes"):
        model.match_sets(np.zeros(3), np.eye(4)[:, :3], np.eye(3))
    with pytest.raises(ValueError, match="2 steps for 3 B3LYP modes"):
        model.carry_to_bands(np.zeros(3), np.eye(3), np.eye(3), [_step(0), _step(1)])
