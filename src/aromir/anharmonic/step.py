"""The anharmonic step: each band's anharmonic position ν = ω + Δ_anh.

Δ_anh comes from the model x2* (``model``) on the molecule's GFN2-xTB quartic force field
(``field``, ``qff``) and that field's GVPT2 fundamentals (``vpt2``). The step reads the
B3LYP modes, as the model was trained, and carries each mode's shift to the corrected
band that moves most like it, by overlap and never by rank.

The step is carried without a licence. No family's step reaches the licence line on its
targets, and the registered decision is to print the best estimate — the anharmonic
position, whose error is a fraction of the harmonic position's — with its error bar as
measured, and to claim no licence for it. The bar beside a step is the step's own error
against its VPT2 label, not an error of ν, which carries ω's error too.

A molecule the step cannot serve keeps its harmonic positions, and the certificate says
why: an element the model was not trained on, B3LYP modes the force field cannot use, a
force field whose finite-difference routes disagree. A program that fails is an error and
stops the run; the folder keeps every finished part and the same command takes it up.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, TextIO

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from aromir import families, records, vibrations
from aromir.anharmonic import field, model, qff, vpt2
from aromir.errors import RefusedError

if TYPE_CHECKING:
    from pathlib import Path

    from aromir.dft import Resources
    from aromir.molecule import FloatArray, Geometry

FOLDER: Final = "anharmonic"
RECORD_FILE: Final = "anharmonic.json"
APPLIED: Final = "applied"
NOT_APPLIED: Final = "not applied"
SWITCHED_OFF: Final = "switched off"
OFF_REASON: Final = "the run was asked for harmonic positions (--no-anharmonic)"
FAMILY_TOLERANCE_CM: Final = 1.0
BAND_TOLERANCE_CM: Final = 0.01
"""The step's and the certificate's corrected bands are eigenvalues of one Hessian."""
"""The step's and the certificate's B3LYP modes are the same modes: their ω differ by the
two analyses' round-off only."""
SOFTWARE: Final = (
    "GFN2-xTB: the minimum by the xtb binary, the Hessians by dxtb (central differences of "
    "its forces) at ±0.10 along every mode; VPT2 with Fermi polyads solved by pyVPT2's "
    "solver; the model x2*"
)
LICENCE_SCOPE: Final = (
    "the licence is on the harmonic position ω; it says nothing about the anharmonic "
    "position ν, for which no licence is claimed"
)
NU_ERROR: Final = (
    "the bar beside a step is the step's error alone — the rms of Δ_anh against its B3LYP "
    "VPT2 label — and not the error of ν: ν carries ω's error too, and neither is an error "
    "against experiment"
)


MAX_PROCESSES: Final = 64


class Settings(BaseModel):
    """Whether a run takes the anharmonic step, and the processes its force field uses."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = True
    processes: int = Field(default=2, ge=1, le=MAX_PROCESSES)
    """dxtb worker processes; the run's threads are shared out over them."""


@dataclass(frozen=True, eq=False)
class Prepared:
    """What a run that takes the step has checked before its first computation."""

    tools: field.Tools
    artefact: model.Artefact
    processes: tuple[int, int]


def prepare(settings: Settings, resources: Resources) -> Prepared | None:
    """Check, before any computation, that the step can run here; None when it is off.

    The artefact is loaded and its probe rows predicted, and xtb and dxtb are asked for
    their versions.

    Raises:
        RefusedError: More processes than threads, a program missing or not running, or an
            artefact this machine does not reproduce; each reason names --no-anharmonic.
    """
    if not settings.enabled:
        return None
    off = "(--no-anharmonic gives the harmonic spectrum)"
    if settings.processes > resources.threads:
        reason = f"{settings.processes} force-field processes on {resources.threads} threads"
        raise RefusedError([f"the anharmonic step cannot run: {reason} {off}"])
    try:
        found = field.tools()
        artefact = model.load()
    except (field.FieldError, model.ArtefactError) as error:
        raise RefusedError([f"the anharmonic step cannot run here: {error} {off}"]) from error
    threads = max(1, resources.threads // settings.processes)
    return Prepared(found, artefact, (settings.processes, threads))


@dataclass(frozen=True, eq=False)
class Outcome:
    """The step's result for one molecule.

    Attributes:
        summary: Its status, the reason where it was not applied, and what it rests on.
        bands: Each corrected band's step, in ascending order of the bands; None where the
            step was not applied.
        omega_cm: The corrected bands' harmonic positions the steps belong to, unrounded;
            None where the step was not applied.
    """

    summary: dict[str, Any]
    bands: tuple[model.BandStep, ...] | None
    omega_cm: tuple[float, ...] | None

    @property
    def applied(self) -> bool:
        """Tell whether the step gave the bands their anharmonic positions."""
        return self.bands is not None


def not_applied(reason: str, status: str = NOT_APPLIED) -> Outcome:
    """Return the outcome of a molecule that keeps its harmonic positions, with the reason."""
    return Outcome({"status": status, "reason": reason, "model": model.MODEL}, None, None)


OFF: Final = not_applied(OFF_REASON, SWITCHED_OFF)


class _NotAppliedError(Exception):
    """The step cannot serve this molecule; the message is what the certificate says."""


@dataclass(frozen=True, eq=False)
class Molecule:
    """What the step reads of a computed molecule.

    Attributes:
        smiles: Its SMILES as admission writes it.
        geometry: The molecule as the networks read it.
        low_hessian: Its B3LYP Hessian there.
        corrected_hessian: The low-level Hessian plus the networks' mean correction.
    """

    smiles: str
    geometry: Geometry
    low_hessian: FloatArray
    corrected_hessian: FloatArray


def _b3lyp_modes(molecule: Molecule, artefact: model.Artefact) -> model.StepModes:
    symbols = molecule.geometry.symbols
    unseen = sorted(set(symbols) - artefact.elements)
    if unseen:
        known = ", ".join(sorted(artefact.elements))
        msg = (
            f"element(s) {', '.join(unseen)} outside the anharmonic model's "
            f"training table ({known})"
        )
        raise _NotAppliedError(msg)
    coords = molecule.geometry.coords_bohr
    try:
        analysis = qff.harmonic(molecule.low_hessian, symbols, coords)
    except ValueError as error:
        msg = f"the B3LYP modes are not the 3N−6 the force field needs: {error}"
        raise _NotAppliedError(msg) from error
    return model.StepModes(symbols, coords, analysis.omega_cm, analysis.q)


def _force_field(
    prepared: Prepared, modes: model.StepModes, folder: Path, log: TextIO
) -> tuple[qff.Field, vpt2.Label]:
    symbols = modes.symbols
    tools = prepared.tools
    count, threads = prepared.processes
    minimum = field.minimum(tools, symbols, modes.coords_bohr, folder, count * threads, log)
    (reference,) = field.hessians(
        tools, symbols, {qff.REFERENCE_NAME: minimum}, folder, prepared.processes
    )
    try:
        displaced = field.fixed_geometries(
            folder,
            minimum,
            lambda: qff.displaced_geometries(
                qff.harmonic(reference.hessian, symbols, minimum), minimum
            ),
        )
        displaced_records = field.hessians(tools, symbols, displaced, folder, prepared.processes)
        built = qff.from_records(displaced_records, symbols)
        return built, vpt2.gvpt2(built, symbols)
    except ValueError as error:  # NoisyForceFieldError is one
        msg = f"the GFN2-xTB force field cannot be used: {error}"
        raise _NotAppliedError(msg) from error


def _certified_families(molecule: Molecule, omega_cm: FloatArray) -> list[str]:
    """Return each B3LYP mode's family by the certificate's own analysis, in the step's order."""
    low = vibrations.vibrational_modes(molecule.low_hessian, molecule.geometry)
    if low.wavenumbers.shape != omega_cm.shape or (
        np.abs(low.wavenumbers - omega_cm).max() > FAMILY_TOLERANCE_CM
    ):
        msg = "the certificate's B3LYP modes and the anharmonic step's are not the same modes"
        raise ValueError(msg)
    return list(families.classify(molecule.geometry, low))


def _counts(bands: list[model.BandStep]) -> dict[str, Any]:
    no_step: dict[str, int] = {}
    for band in bands:
        if band.reason is not None:
            no_step[band.reason] = no_step.get(band.reason, 0) + 1
    return {
        "stepped": sum(b.reason is None for b in bands),
        "error_not_measured": sum(b.error_not_measured for b in bands),
        "no_step": no_step,
    }


def _field_record(
    built: qff.Field, label: vpt2.Label, prepared: Prepared, seconds: float, saved_before: int
) -> dict[str, Any]:
    # time and memory are this run's: a resumed run computed only what was not saved
    return {
        "seconds": round(seconds, 1),
        "peak_memory_mb_of_a_program": field.children_peak_mb(),
        "hessians_saved_before_this_run": saved_before,
        "processes": prepared.processes[0],
        "threads_each": prepared.processes[1],
        "xtb": prepared.tools.xtb_version,
        "dxtb": prepared.tools.dxtb_version,
        "software": SOFTWARE,
        "quartic_route_disagreement_max_cm": built.force_field.worst_quartic_cm,
        "cubic_route_spread_max_cm": built.force_field.worst_cubic_cm,
        "symmetry_pairs": [list(p) for p in built.pairs],
        "resonances": len(label.resonances),
        "moved_by_polyads": label.moved,
        "marked": [int(i) for i in np.flatnonzero(label.marked)],
    }


def run(prepared: Prepared, molecule: Molecule, folder: Path, log: TextIO) -> Outcome:
    """Return the step's outcome for one molecule, its records kept under ``folder``.

    Raises:
        FieldError: The xtb binary or dxtb failed, or a saved step is another run's: another
            start geometry, another reference, or another version of xtb or dxtb.
    """
    started = time.monotonic()
    work = folder / FOLDER
    work.mkdir(exist_ok=True)
    saved_before = field.saved_hessians(work)
    try:
        modes = _b3lyp_modes(molecule, prepared.artefact)
        built, label = _force_field(prepared, modes, work, log)
    except _NotAppliedError as error:
        log.write(f"anharmonic step not applied: {error}\n")
        return not_applied(str(error))
    xtb = model.XtbModes(
        label.nu_gvpt2 - built.force_field.omega_cm, label.marked, built.unaligned_q
    )
    steps = model.agree_on_family(
        model.mode_steps(modes, xtb, prepared.artefact),
        _certified_families(molecule, modes.omega_cm),
    )
    corrected = vibrations.vibrational_modes(molecule.corrected_hessian, molecule.geometry)
    bands = model.carry_to_bands(corrected.wavenumbers, corrected.vectors, modes.q, steps)
    summary = {
        "status": APPLIED,
        "reason": None,
        "model": model.MODEL,
        "artefact": prepared.artefact.record(),
        "bands": _counts(bands),
        "seen": prepared.artefact.seen(molecule.smiles),
        "composition": prepared.artefact.composition(molecule.geometry.symbols),
        "field": _field_record(built, label, prepared, time.monotonic() - started, saved_before),
    }
    records.write_json(
        folder / RECORD_FILE,
        {
            "summary": summary,
            "modes": [s.as_record() for s in steps],
            "bands": [
                {"omega_cm": float(w), **b.as_record()}
                for w, b in zip(corrected.wavenumbers, bands, strict=True)
            ],
        },
    )
    return Outcome(summary, tuple(bands), tuple(float(w) for w in corrected.wavenumbers))


def band_entry(omega_cm: float, band: model.BandStep | None) -> dict[str, Any]:
    """Return what the certificate prints of one band's step, rounded as positions are.

    ν is the printed ω plus the printed Δ_anh, so the three numbers add up as read.
    """
    if band is None:
        return {"position_cm": omega_cm, "anharmonic_shift_cm": None, "anharmonic_bar_cm": None,
                "anharmonic_note": ""}  # fmt: skip
    if band.delta_anh_cm is None:
        reason = model.REASON_TEXT[band.reason] if band.reason else ""
        return {"position_cm": omega_cm, "anharmonic_shift_cm": None, "anharmonic_bar_cm": None,
                "anharmonic_note": f"harmonic: {reason}"}  # fmt: skip
    shift = round(band.delta_anh_cm, 1)
    return {
        "position_cm": round(omega_cm + shift, 1),
        "anharmonic_shift_cm": shift,
        "anharmonic_bar_cm": band.bar_cm,
        "anharmonic_note": model.NOT_MEASURED_TEXT if band.error_not_measured else "",
    }


def steps_for(outcome: Outcome, omega_cm: FloatArray) -> list[model.BandStep | None]:
    """Return each band's step for the spectrum with harmonic positions ``omega_cm``.

    Raises:
        ValueError: The step's bands are not this spectrum's.
    """
    if outcome.bands is None or outcome.omega_cm is None:
        return [None] * len(omega_cm)
    if len(outcome.omega_cm) != len(omega_cm) or (
        np.abs(np.asarray(outcome.omega_cm) - omega_cm).max() > BAND_TOLERANCE_CM
    ):
        msg = "the anharmonic step's bands are not this spectrum's"
        raise ValueError(msg)
    return list(outcome.bands)


def _bars_text(artefact: dict[str, Any]) -> str:
    amended = {a["family"]: a for a in artefact[model.AMENDMENTS]}
    parts = []
    for family, bar in artefact["bars_cm"].items():
        a = amended.get(family)
        if a is None:
            parts.append(
                f"{family} {bar:g} cm⁻¹ (on {len(artefact['target_composition'])} target molecules)"
            )
        else:
            parts.append(
                f"{family} {bar:g} cm⁻¹ (pooled over {a['molecules']} molecules and {a['modes']} "
                f"modes by an amendment of the registration; the targets' bar was "
                f"{a['registered_cm']:g}, and on {a['larger_on']['molecule']} the step's error "
                f"was {a['larger_on']['rms_cm']:g})"
            )
    return "; ".join(parts)


def exception_sentence(summary: dict[str, Any], n_bands: int) -> str:
    """Return the statement's sentence on the positions: the unlicensed step named up front."""
    if summary["status"] != APPLIED:
        return (
            f"Its positions are harmonic: the anharmonic step was {summary['status']} — "
            f"{summary['reason']}. "
        )
    counts = summary["bands"]
    return (
        f"Its positions are anharmonic where the anharmonic step applies — ν = ω + Δ_anh for "
        f"{counts['stepped']} of {n_bands} bands, Δ_anh from the model {summary['model']} on "
        "the molecule's GFN2-xTB force field — and that step is carried without a licence: "
        "no family's step reaches the licence line, so it is printed as the best estimate "
        "with its error bar as measured against its VPT2 label, "
        f"{_bars_text(summary['artefact'])}; the licence that follows is on the harmonic "
        "positions ω. "
    )


def positions_note(summary: dict[str, Any]) -> str:
    """Return the sentence on the printed positions under the band table."""
    if summary["status"] != APPLIED:
        return (
            f"positions are harmonic (ω): the anharmonic step was {summary['status']} — "
            f"{summary['reason']}"
        )
    counts = summary["bands"]
    total = counts["stepped"] + sum(counts["no_step"].values())
    flagged = (
        f"; for {counts['error_not_measured']} of them the step's error is not measured for "
        "that kind of mode, and no bar is printed"
        if counts["error_not_measured"]
        else ""
    )
    return (
        "each band is printed at its best estimate — the anharmonic position ν = ω + Δ_anh "
        f"for {counts['stepped']} of {total} bands{flagged}, the harmonic position ω for the "
        f"other {total - counts['stepped']}, each with its reason; ω stands beside every ν; "
        f"{NU_ERROR}; {LICENCE_SCOPE}"
    )
