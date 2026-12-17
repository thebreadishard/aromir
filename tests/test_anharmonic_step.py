"""The anharmonic step: its switches, its refusals, and a whole run through stand-in programs."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
from pydantic import ValidationError

import anharmonic_fakes as fakes
from aromir import vibrations
from aromir.anharmonic import field, model, qff, step
from aromir.dft import Resources
from aromir.errors import RefusedError
from aromir.molecule import Geometry

if TYPE_CHECKING:
    import subprocess

    from aromir.molecule import FloatArray

stand_ins = pytest.mark.skipif(sys.platform == "win32", reason="the stand-ins are shell scripts")
FORMALDEHYDE = Geometry(fakes.SYMBOLS, fakes.FORMALDEHYDE_BOHR)


@pytest.fixture
def programs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Put the stand-in xtb and dxtb where the step looks for them."""
    xtb, python = fakes.fake_tools(tmp_path / "programs")
    monkeypatch.setenv(field.XTB_VARIABLE, str(xtb))
    monkeypatch.setenv(field.DXTB_VARIABLE, str(python))
    monkeypatch.delenv(fakes.FAIL_VARIABLE, raising=False)
    return tmp_path / "programs"


def _molecule(geometry: Geometry = FORMALDEHYDE) -> step.Molecule:
    low = fakes.hessian(geometry.coords_bohr)
    return step.Molecule("C=O", geometry, low, low * 1.01)


def _prepared() -> step.Prepared:
    prepared = step.prepare(step.Settings(processes=2), Resources(threads=4))
    assert prepared is not None
    return prepared


def _run(prepared: step.Prepared, molecule: step.Molecule, folder: Path) -> step.Outcome:
    with (folder / "anharmonic.log").open("a", encoding="utf-8") as log:
        return step.run(prepared, molecule, folder, log)


@stand_ins
@pytest.mark.usefixtures("programs")
def test_prepare_asks_both_programs_for_their_versions() -> None:
    prepared = _prepared()
    assert prepared.processes == (2, 2)
    assert fakes.XTB_VERSION in prepared.tools.xtb_version
    assert fakes.DXTB_VERSION in prepared.tools.dxtb_version
    assert prepared.artefact.record()["bars_cm"]["CH-stretch"] == pytest.approx(9.15)


@stand_ins
def test_a_run_prints_its_steps_and_takes_up_its_saved_parts(
    programs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del programs
    prepared, folder = _prepared(), tmp_path / "result"
    folder.mkdir()
    outcome = _run(prepared, _molecule(), folder)
    assert outcome.applied
    assert outcome.bands is not None
    assert len(outcome.bands) == 6
    assert outcome.omega_cm is not None
    work = folder / step.FOLDER
    assert len(list((work / field.HESSIANS_FOLDER).glob("*.json"))) == 13
    assert (work / field.DISPLACEMENTS_FILE).is_file()
    assert not list(work.rglob("*.tmp"))
    molecule = _molecule()
    spectrum = vibrations.vibrational_modes(molecule.corrected_hessian, molecule.geometry)
    assert step.steps_for(outcome, spectrum.wavenumbers) == list(outcome.bands)
    written = json.loads((folder / step.RECORD_FILE).read_text(encoding="utf-8"))
    assert written["summary"] == json.loads(json.dumps(outcome.summary))
    assert len(written["modes"]) == len(written["bands"]) == 6
    counts = outcome.summary["bands"]
    assert counts["stepped"] + sum(counts["no_step"].values()) == 6
    run = outcome.summary["field"]
    assert run["processes"] == 2
    assert run["threads_each"] == 2
    assert run["quartic_route_disagreement_max_cm"] < 1.0
    assert fakes.DXTB_VERSION in run["dxtb"]
    assert run["hessians_saved_before_this_run"] == 0
    # Taken up again, the run computes nothing: both stand-ins would fail if they ran.
    log = (work / "dxtb.log").read_text(encoding="utf-8")
    monkeypatch.setenv(fakes.FAIL_VARIABLE, "xtb,dxtb")
    again = _run(prepared, _molecule(), folder)
    assert (work / "dxtb.log").read_text(encoding="utf-8") == log
    assert again.bands == outcome.bands
    assert {**again.summary, "field": None} == {**outcome.summary, "field": None}
    assert again.summary["field"]["hessians_saved_before_this_run"] == 13
    # Saved parts of other programs' versions stop the run rather than mixing two fields.
    other_xtb = replace(prepared, tools=replace(prepared.tools, xtb_version="xtb version 9.9"))
    with pytest.raises(field.FieldError, match=r"was found by .* not by xtb version 9\.9"):
        _run(other_xtb, _molecule(), folder)
    other_dxtb = replace(prepared, tools=replace(prepared.tools, dxtb_version="dxtb 9.9, torch"))
    with pytest.raises(field.FieldError, match=r"was made by dxtb 0\.4\.0"):
        _run(other_dxtb, _molecule(), folder)
    # Displacements around another reference are not taken up.
    with pytest.raises(field.FieldError, match="around another reference geometry"):
        field.fixed_geometries(work, fakes.FORMALDEHYDE_BOHR + 0.01, dict)
    # A saved minimum is another start's: the run stops rather than mixing two runs.
    moved = Geometry(fakes.SYMBOLS, fakes.FORMALDEHYDE_BOHR + 0.01)
    with pytest.raises(field.FieldError, match="minimum of another start geometry"):
        _run(prepared, _molecule(moved), folder)


@stand_ins
@pytest.mark.parametrize(
    ("failing", "said"),
    [("xtb", "the xtb optimisation failed"), ("dxtb", "a dxtb worker failed")],
)
def test_a_program_that_fails_stops_the_run(
    failing: str, said: str, programs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del programs
    prepared, folder = _prepared(), tmp_path / "result"
    folder.mkdir()
    monkeypatch.setenv(fakes.FAIL_VARIABLE, failing)
    with pytest.raises(field.FieldError, match=said):
        _run(prepared, _molecule(), folder)


@stand_ins
def test_a_saved_hessian_of_another_geometry_stops_the_run(programs: Path, tmp_path: Path) -> None:
    del programs
    tools = field.tools()
    geometry = {"ref": fakes.FORMALDEHYDE_BOHR}
    (record,) = field.hessians(tools, fakes.SYMBOLS, geometry, tmp_path, (1, 1))
    np.testing.assert_allclose(record.hessian, fakes.hessian(fakes.FORMALDEHYDE_BOHR), atol=1e-6)
    moved = {"ref": fakes.FORMALDEHYDE_BOHR + 1e-3}
    with pytest.raises(field.FieldError, match="the Hessian of another geometry"):
        field.hessians(tools, fakes.SYMBOLS, moved, tmp_path, (1, 1))


def test_without_the_programs_the_step_is_refused_naming_the_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(field.XTB_VARIABLE, raising=False)
    monkeypatch.delenv(field.DXTB_VARIABLE, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(RefusedError) as refused:
        step.prepare(step.Settings(), Resources())
    (reason,) = refused.value.reasons
    assert field.XTB_VARIABLE in reason
    assert field.DXTB_VARIABLE in reason
    assert "--no-anharmonic gives the harmonic spectrum" in reason


@stand_ins
def test_a_program_that_does_not_answer_is_refused(
    programs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    silent = programs / "silent"
    silent.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    silent.chmod(0o755)
    monkeypatch.setenv(field.XTB_VARIABLE, str(silent))
    with pytest.raises(RefusedError, match="did not say an xtb version"):
        step.prepare(step.Settings(), Resources())
    monkeypatch.setenv(field.XTB_VARIABLE, str(programs / "nowhere"))
    with pytest.raises(RefusedError, match=r"nowhere cannot be run.*--no-anharmonic"):
        step.prepare(step.Settings(), Resources())
    monkeypatch.setenv(fakes.FAIL_VARIABLE, "dxtb")
    monkeypatch.setenv(field.XTB_VARIABLE, str(programs / "xtb"))
    with pytest.raises(RefusedError, match="cannot run dxtb"):
        step.prepare(step.Settings(), Resources())


def test_more_processes_than_threads_is_refused() -> None:
    with pytest.raises(RefusedError, match="8 force-field processes on 4 threads"):
        step.prepare(step.Settings(processes=8), Resources(threads=4))


def test_switched_off_the_step_prepares_nothing_and_says_so() -> None:
    assert step.prepare(step.Settings(enabled=False), Resources()) is None
    assert step.OFF.summary["status"] == step.SWITCHED_OFF
    assert not step.OFF.applied
    assert "--no-anharmonic" in step.positions_note(step.OFF.summary)
    assert step.exception_sentence(step.OFF.summary, 30).startswith("Its positions are harmonic")


@pytest.mark.parametrize("processes", [0, 65])
def test_the_number_of_processes_is_checked(processes: int) -> None:
    with pytest.raises(ValidationError):
        step.Settings(processes=processes)


def _never_called() -> step.Prepared:
    tools = field.Tools(Path("no xtb"), Path("no python"), "", "")
    return step.Prepared(tools, model.load(), (1, 1))


def test_an_element_the_model_was_not_trained_on_keeps_the_harmonic_positions(
    tmp_path: Path,
) -> None:
    chlorinated = Geometry(("C", "Cl", "H", "H"), fakes.FORMALDEHYDE_BOHR)
    outcome = _run(_never_called(), _molecule(chlorinated), tmp_path)
    assert outcome.summary["status"] == step.NOT_APPLIED
    assert (
        "Cl outside the anharmonic model's training table (C, H, N, O)"
        in (outcome.summary["reason"])
    )
    assert outcome.bands is None


def test_b3lyp_modes_the_field_cannot_use_keep_the_harmonic_positions(tmp_path: Path) -> None:
    unstable = _molecule()
    unstable = step.Molecule("C=O", FORMALDEHYDE, -unstable.low_hessian, unstable.low_hessian)
    outcome = _run(_never_called(), unstable, tmp_path)
    assert "the B3LYP modes are not the 3N−6" in outcome.summary["reason"]


def _model_records(geometries: dict[str, FloatArray], noise: float) -> list[qff.HessianRecord]:
    rng = np.random.default_rng(0)
    out = []
    for name in sorted(geometries):
        x = np.ravel(geometries[name])
        h = fakes.hessian(x)
        if name != qff.REFERENCE_NAME:
            h = h + noise * rng.standard_normal(h.shape)
        out.append(qff.HessianRecord(name, x, 0.5 * (h + h.T)))
    return out


def test_a_noisy_force_field_keeps_the_harmonic_positions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def minimum(*_arguments: object) -> FloatArray:
        return np.asarray(fakes.FORMALDEHYDE_BOHR)

    def noisy(
        _tools: field.Tools,
        _symbols: tuple[str, ...],
        geometries: dict[str, FloatArray],
        _folder: Path,
        _processes: tuple[int, int],
    ) -> list[qff.HessianRecord]:
        return _model_records(geometries, 1e-3)

    monkeypatch.setattr(field, "minimum", minimum)
    monkeypatch.setattr(field, "hessians", noisy)
    outcome = _run(_never_called(), _molecule(), tmp_path)
    assert "the GFN2-xTB force field cannot be used" in outcome.summary["reason"]
    assert "routes disagree" in outcome.summary["reason"]


def test_bands_of_another_spectrum_are_refused() -> None:
    applied = step.Outcome({"status": step.APPLIED}, (), (1000.0, 2000.0))
    with pytest.raises(ValueError, match="not this spectrum's"):
        step.steps_for(applied, np.array([1000.0, 2000.5]))
    assert step.steps_for(step.OFF, np.array([1.0, 2.0])) == [None, None]


def _band(**changes: object) -> model.BandStep:
    plain = {
        "mode": 3,
        "overlap": 0.99,
        "delta_anh_cm": -12.06,
        "reason": None,
        "bar_cm": 3.37,
        "error_not_measured": False,
        "set_wise": False,
    }
    return model.BandStep(**cast("dict[str, Any]", plain | changes))


def test_a_band_prints_its_position_as_the_sum_of_what_it_prints() -> None:
    assert step.band_entry(1000.0, _band()) == {
        "position_cm": 987.9,
        "anharmonic_shift_cm": -12.1,
        "anharmonic_bar_cm": 3.37,
        "anharmonic_note": "",
    }
    unmeasured = step.band_entry(400.0, _band(bar_cm=None, error_not_measured=True))
    assert unmeasured["anharmonic_bar_cm"] is None
    assert unmeasured["anharmonic_note"] == model.NOT_MEASURED_TEXT
    withheld = step.band_entry(3100.0, _band(delta_anh_cm=None, reason=model.UNMEASURED))
    assert withheld["position_cm"] == 3100.0
    assert withheld["anharmonic_shift_cm"] is None
    assert withheld["anharmonic_note"] == f"harmonic: {model.REASON_TEXT[model.UNMEASURED]}"
    assert step.band_entry(3100.0, None)["anharmonic_note"] == ""


def test_the_statement_names_the_unlicensed_step_and_every_bar() -> None:
    artefact = model.load().record()
    summary = {
        "status": step.APPLIED,
        "model": model.MODEL,
        "artefact": artefact,
        "bands": {"stepped": 28, "error_not_measured": 1, "no_step": {model.UNMEASURED: 2}},
    }
    sentence = step.exception_sentence(summary, 30)
    assert "for 28 of 30 bands" in sentence
    assert "carried without a licence" in sentence
    assert "the licence that follows is on the harmonic positions ω" in sentence
    assert "CH-stretch 9.15 cm⁻¹ (pooled over" in sentence
    for family, bar in artefact["bars_cm"].items():
        assert f"{family} {bar:g} cm⁻¹" in sentence
    note = step.positions_note(summary)
    assert "for 28 of 30 bands; for 1 of them the step's error is not measured" in note
    assert step.NU_ERROR in note
    assert step.LICENCE_SCOPE in note


class _Worker:
    """A stand-in for a worker process: the exit codes poll() gives, one per call."""

    def __init__(self, *codes: int | None) -> None:
        self.codes = list(codes)

    def poll(self) -> int | None:
        return self.codes.pop(0) if len(self.codes) > 1 else self.codes[0]


def test_the_first_failed_worker_ends_the_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(field, "_POLL_S", 0.0)
    slow, failed = _Worker(None, None, None, 0), _Worker(None, 1)
    workers = cast("list[subprocess.Popen[bytes]]", [slow, failed])
    assert field._until_done_or_failed(workers) == [None, 1]  # noqa: SLF001  the wait itself
    done = cast("list[subprocess.Popen[bytes]]", [_Worker(None, 0), _Worker(0)])
    assert field._until_done_or_failed(done) == [0, 0]  # noqa: SLF001
