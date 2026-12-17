"""From one molecule to its spectrum, written to a result folder.

A molecule outside the domain is refused before the first computation, and a result is
never overwritten. Each step is saved when it ends — the optimised geometry, the Hessian,
the measured soft modes — so that a failure after hours of quantum chemistry loses none of
them: the same request into the same folder takes up where the run stopped.

A saved step is one file, written through a temporary file and moved into place, that
says of itself which attempt and which geometry it belongs to. No two files have to agree
for a step to count, so a run killed between two writes resumes from a step that is
whole or not there.
"""

from __future__ import annotations

import hashlib
import json
import math
import tokenize
import zipfile
import zlib
from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Self, TextIO

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from aromir import (
    __version__,
    admission,
    certificate,
    geometry,
    lowlevel,
    optimisation,
    records,
    repair,
    response,
    spectrum,
    symmetry,
    vibrations,
)
from aromir.anharmonic import step as anharmonic_step
from aromir.constants import WAVENUMBERS_PER_HARTREE
from aromir.dft import BASIS, FUNCTIONAL, GRID, Resources
from aromir.errors import AnotherMoleculeError, AromirError, NotAMinimumError, RefusedError
from aromir.molecule import Geometry

if TYPE_CHECKING:
    from aromir.release import Corrections, Release

GEOMETRY_FILE: Final = "geometry.json"
LOW_LEVEL_FILE: Final = "lowlevel.npz"
CORRECTION_FILE: Final = "correction.npz"
BASELINE_FILE: Final = "baseline.json"
CERTIFICATE_FILE: Final = "certificate.json"
CERTIFICATE_TEXT_FILE: Final = "certificate.md"
ANHARMONIC_LOG: Final = "anharmonic.log"
QUANTUM_LOG_FILE: Final = "pyscf.log"
RUN_FILE: Final = "run.json"
"""What the run was asked, the aromir version that started it, and whether it has stepped
off a saddle point."""
SADDLE_POINT_PREFIX: Final = "saddle_point_"
"""The name a saddle point's geometry and Hessian are kept under."""

PROGRESS_FILE: Final = "optimisation_progress.json"
"""Where an optimisation stands after its last gradient; gone once its geometry is saved."""

SADDLE_ENERGY_LOWERING_HARTREE: Final = 1e-5
"""What the step off a saddle point lowers the energy by in the harmonic picture, ½·|k|·q²
along the imaginary mode, where ``LARGEST_STEP_OFF_BOHR`` allows a step that long: ten
times geomeTRIC's energy criterion. A chosen value."""

LARGEST_STEP_OFF_BOHR: Final = 0.3
"""The most the atom that moves most is moved by that step: a chosen value. A soft imaginary
mode is the top of a shallow double well, not of a parabola, and the harmonic picture
can ask for more than the well is wide. Where the cap binds depends on what moves: a
soft mode carried by one or two hydrogens reaches it, a collective one of the same
wavenumber gets a shorter step."""

_LEFTOVERS: Final = (QUANTUM_LOG_FILE, f"{RUN_FILE}.tmp")
"""What a run killed before its first step leaves behind: no reason to refuse the folder."""
_UNREADABLE: Final = (
    OSError,
    ValueError,
    KeyError,
    TypeError,
    EOFError,
    RuntimeError,
    zipfile.BadZipFile,
    zlib.error,
    tokenize.TokenError,
)
"""What reading a damaged step file raises, as measured by flipping every byte of one:
the archive's own errors, zlib's, a header numpy cannot parse (TokenError), a zip
version or an encryption flag that is not there (NotImplementedError, RuntimeError), JSON
that does not parse (ValueError), a field that is missing (KeyError) or of another type
(TypeError), and the checks of the reading itself (ValueError). Only the reading is
guarded: the objects are built from what was read outside it, so an error of the code (a
field this version names otherwise) is raised as itself, not reported as a damaged run.
A file changed in a way its archive's checksum and these checks do not see is read as it
stands."""


class MoleculeInput(BaseModel):
    """A molecule as the user gives it: a SMILES string or an xyz file, never both."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    smiles: str | None = None
    xyz: Path | None = None

    @model_validator(mode="after")
    def _exactly_one(self) -> Self:
        if (self.smiles is None) == (self.xyz is None):
            msg = "give exactly one of a SMILES and an xyz file"
            raise ValueError(msg)
        return self


class Request(BaseModel):
    """One molecule to compute, and where its result goes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    molecule: MoleculeInput
    out: Path
    resources: Resources = Resources()
    outside_training_sizes: bool = False
    """Compute a corrected spectrum although no band of it can be licensed."""
    anharmonic: anharmonic_step.Settings = anharmonic_step.Settings()
    """Whether a spectrum takes the anharmonic step, and its processes; ``baseline`` is
    harmonic and does not read it."""


class _SaddlePoint(BaseModel):
    """The saddle point a run has stepped off, and where its second optimisation starts."""

    model_config = ConfigDict(extra="forbid")

    imaginary_cm: float
    step_bohr: float
    restart: list[list[float]]


class _Run(BaseModel):
    """The state of a run that is not in its step files: the request, its version, the saddle step.

    Attributes:
        asked: What identifies the request (``_asked``).
        started_by: The aromir version that started the run; None in a ``run.json`` written
            before aromir recorded it. Only that version takes the run up: no step is known
            to be read alike by another.
        left_saddle_point: The step off a saddle point, once taken.
    """

    model_config = ConfigDict(extra="forbid")

    asked: dict[str, Any]
    started_by: str | None = None
    left_saddle_point: _SaddlePoint | None = None

    @property
    def attempt(self) -> int:
        """1 for the optimisation from the start geometry, 2 for the one off a saddle."""
        return 1 if self.left_saddle_point is None else 2

    def save(self, folder: Path) -> None:
        records.write_json(folder / RUN_FILE, self.model_dump(mode="json"))


def admit(molecule: MoleculeInput) -> tuple[admission.Admission, Geometry]:
    """Parse and check a molecule, and build its start geometry in the canonical order.

    Raises:
        RefusedError: The molecule is outside the supported domain, or does not parse.
    """
    if molecule.smiles is not None:
        admitted = admission.admit(admission.read(molecule.smiles))
        return admitted, geometry.start_from_smiles(admitted.smiles)
    if molecule.xyz is None or not molecule.xyz.is_file():
        raise RefusedError([f"{molecule.xyz}: no such xyz file"])
    reading = admission.read(molecule.xyz)
    return admission.admit(reading), geometry.start_from_xyz(reading.molecule)


def _asked(
    command: str,
    admitted: admission.Admission,
    start: Geometry,
    anharmonic: anharmonic_step.Settings | None = None,
) -> dict[str, Any]:
    """Return what identifies a run: the command, the molecule, its start and the level.

    A spectrum is identified by whether it takes the anharmonic step too: a run taken up
    with the other choice would print other positions than it was started for.
    """
    # Adding 0.0 turns a rounded -0.0 into 0.0: the two differ in their bytes only.
    coordinates = (np.round(start.coords_bohr, 6) + 0.0).tobytes()
    start_hash = hashlib.sha256(" ".join(start.symbols).encode() + coordinates).hexdigest()
    return {
        "command": command,
        "smiles": admitted.smiles,
        "start_geometry_sha256": start_hash,
        "level": {"functional": FUNCTIONAL, "basis": BASIS, "grid": list(GRID)},
    } | ({} if anharmonic is None else {"anharmonic": anharmonic.enabled})


def _a_record(made_with: object) -> dict[str, Any]:
    """Return what a step file says made it; anything but a record is a damaged file."""
    if not isinstance(made_with, dict):
        msg = f"what made it is {made_with!r}, not a record"
        raise ValueError(msg)  # noqa: TRY004  a damaged file, not a caller's mistake
    return made_with


def _damaged(folder: Path, what: str, error: Exception) -> RefusedError:
    reason = (
        f"{what} in {folder} cannot be read ({type(error).__name__}: {error}): the folder "
        "holds a damaged run; delete it to start over"
    )
    return RefusedError([reason])


def _restandardised(held: dict[str, Any], asked: dict[str, Any]) -> bool:
    """Tell whether a held run is this request written in an older standard form."""
    old = held.get("smiles")
    if (
        not isinstance(old, str)
        or old == asked["smiles"]
        or held.get("command") != asked["command"]
    ):
        return False
    try:
        return bool(admission.standard_smiles(old) == asked["smiles"])
    except ValueError:
        return False


def _open_folder(out: Path, asked: dict[str, Any]) -> tuple[Path, _Run]:
    """Return the result folder and the state of the run it holds, new or to be resumed.

    Raises:
        RefusedError: The folder holds a result, another request's run, a damaged run or
            other files.
    """
    folder = out.resolve()
    if folder.exists() and not folder.is_dir():
        raise RefusedError([f"{folder} is a file: --out names a folder"])
    held = [] if not folder.exists() else [path.name for path in folder.iterdir()]
    if all(name in _LEFTOVERS for name in held):
        return folder, _Run(asked=asked, started_by=__version__)
    if BASELINE_FILE in held or CERTIFICATE_FILE in held:
        raise RefusedError([f"{folder} holds a result: a result is never overwritten"])
    if RUN_FILE not in held:
        raise RefusedError([f"{folder} is not empty: a result is never overwritten"])
    try:
        state = _Run.model_validate_json((folder / RUN_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError, ValidationError) as error:
        raise _damaged(folder, RUN_FILE, error) from error
    if state.asked != asked:
        if _restandardised(state.asked, asked):
            reason = (
                f"{folder} holds the unfinished run of {state.asked['smiles']}, which this "
                f"version of aromir reads in another standard form ({asked['smiles']}): "
                "delete the folder to start over, or finish the run with the version that "
                "started it"
            )
            raise RefusedError([reason])
        differing = sorted(key for key in asked if state.asked.get(key) != asked[key])
        reason = (
            f"{folder} holds the unfinished run of another request "
            f"({state.asked.get('command')} {state.asked.get('smiles')}; it differs in "
            f"{', '.join(differing)}): only the same command on the same molecule, start "
            "geometry and level takes it up"
        )
        raise RefusedError([reason])
    if state.started_by != __version__:
        raise RefusedError([_another_version(folder, state.started_by)])
    return folder, state


def _another_version(folder: Path, started_by: str | None) -> str:
    """Say why a run started by another aromir version is not taken up, and what to do."""
    started = (
        "an aromir that did not record its version"
        if started_by is None
        else f"aromir {started_by}"
    )
    finish = "" if started_by is None else f"finish it with aromir {started_by}, or "
    return (
        f"{folder} holds an unfinished run started by {started}, and this is aromir "
        f"{__version__}: a run is taken up only by the version that started it, for no saved "
        f"step is known to be read alike by another; {finish}delete the folder to start over"
    )


def _saved_progress(folder: Path, state: _Run, start: Geometry) -> optimisation.Progress | None:
    """Return this attempt's unfinished optimisation, or None when there is none."""
    path = folder / PROGRESS_FILE
    if not path.is_file():
        return None
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored["attempt"] != state.attempt:
            return None
        coords = np.array(stored["coords_bohr"], dtype=float)
        n_steps = int(stored["n_steps"])
        if coords.shape != start.coords_bohr.shape or not np.isfinite(coords).all():
            msg = f"coordinates of shape {coords.shape}, or not numbers"
            raise ValueError(msg)
        if n_steps < 1:
            msg = f"{n_steps} gradients taken"
            raise ValueError(msg)
    except _UNREADABLE as error:
        raise _damaged(folder, PROGRESS_FILE, error) from error
    return optimisation.Progress(coords.tolist(), n_steps)


def _saved_geometry(folder: Path, state: _Run) -> dict[str, Any] | None:
    """Return this attempt's saved optimisation as stored; None when there is none."""
    path = folder / GEOMETRY_FILE
    if not path.is_file():
        return None
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored["attempt"] != state.attempt:
            return None
        # A step that does not name its run cannot go into a record: said now, before the
        # next step is computed on top of it.
        _a_record(stored["made_with"])
        coords = np.array(stored["coords_bohr"], dtype=float)
        if coords.shape != (len(stored["symbols"]), 3) or not isinstance(
            stored["optimisation"], dict
        ):
            msg = f"coordinates of shape {coords.shape}, or no record of the optimisation"
            raise ValueError(msg)
    except _UNREADABLE as error:
        raise _damaged(folder, GEOMETRY_FILE, error) from error
    return {
        "symbols": tuple(stored["symbols"]),
        "coords_bohr": coords,
        "optimisation": stored["optimisation"],
    }


def _optimised(
    start: Geometry, folder: Path, state: _Run, resources: Resources, log: TextIO
) -> optimisation.Optimisation:
    """Return the optimised geometry: the saved one of this attempt, or a new one, saved."""
    saved = _saved_geometry(folder, state)
    if saved is not None:
        minimum = Geometry(saved["symbols"], saved["coords_bohr"])
        return optimisation.Optimisation(minimum, **saved["optimisation"])
    progress = folder / PROGRESS_FILE

    def keep(reached: optimisation.Progress) -> None:
        records.write_json(progress, {"attempt": state.attempt, **asdict(reached)})

    optimised = optimisation.optimise(
        start, resources, log, taken_up=_saved_progress(folder, state, start), keep=keep
    )
    record = optimised.geometry.to_dict() | {
        "made_with": records.provenance(),
        "optimisation": {
            "energy": optimised.energy,
            "max_force": optimised.max_force,
            "n_steps": optimised.n_steps,
            "criteria": optimised.criteria,
            "last_step": optimised.last_step,
            "gradients_without_displacement": optimised.gradients_without_displacement,
        },
        "attempt": state.attempt,
    }
    records.write_json(folder / GEOMETRY_FILE, record)
    progress.unlink(missing_ok=True)
    return optimised


def _save_low_level(
    folder: Path,
    minimum: Geometry,
    attempt: int,
    low: lowlevel.LowLevel,
    made_with: dict[str, Any],
) -> None:
    """Write the whole low-level step as one file: arrays, checks, and whose it is.

    ``made_with`` names the run that computed the analytic Hessian and, once the soft
    modes are measured, the run that measured them.
    """
    measured = "soft modes" in made_with
    arrays: dict[str, Any] = {
        "hessian": low.hessian,
        "polar_tensor": low.polar_tensor,
        "coords_bohr": minimum.coords_bohr,
        "attempt": np.array(attempt),
        "soft_modes_measured": np.array(measured),
        "energy": np.array(low.energy),
        "refinement": np.array(list(asdict(low.refinement).values()), dtype=float),
        "sum_rule_violation": np.array(low.sum_rule_violation),
        "seconds": np.array(low.seconds),
        "made_with": np.array(json.dumps(made_with)),
    }
    if low.analytic_hessian is not None:
        arrays["analytic_hessian"] = low.analytic_hessian
    if low.soft_modes is not None:
        arrays["soft_modes"] = np.array(list(asdict(low.soft_modes).values()), dtype=float)
    records.write_arrays(folder / LOW_LEVEL_FILE, arrays)


def _saved_low_level(
    folder: Path, minimum: Geometry, attempt: int
) -> tuple[lowlevel.LowLevel, dict[str, Any]] | None:
    """Return this attempt's saved low level of this geometry and what made it.

    None when there is none: no file, another attempt's, or another geometry's.
    """
    path = folder / LOW_LEVEL_FILE
    if not path.is_file():
        return None
    try:
        with np.load(path) as arrays:
            saved = {name: np.array(arrays[name]) for name in arrays.files}
        if int(saved["attempt"]) != attempt or not np.array_equal(
            saved["coords_bohr"], minimum.coords_bohr
        ):
            return None
        made_with = _a_record(json.loads(str(saved["made_with"])))
        expected = (3 * minimum.n_atoms, 3 * minimum.n_atoms)
        hessian, polar_tensor = saved["hessian"], saved["polar_tensor"]
        if hessian.shape != expected or polar_tensor.shape != (3, expected[0]):
            msg = f"arrays of shape {hessian.shape} and {polar_tensor.shape}"
            raise ValueError(msg)
        missing = sorted({"energy", "refinement", "seconds", "sum_rule_violation"} - set(saved))
        if missing or saved["refinement"].shape != (len(fields(response.Refinement)),):
            msg = f"fields {missing} missing, or a refinement that is not one"
            raise ValueError(msg)
        if "low level" not in made_with:
            msg = "it does not name the run that computed it"
            raise ValueError(msg)
        if bool(saved["soft_modes_measured"]) != ("soft modes" in made_with):
            msg = "its record of the soft-mode step contradicts itself"
            raise ValueError(msg)
    except _UNREADABLE as error:
        raise _damaged(folder, LOW_LEVEL_FILE, error) from error
    return _built_low_level(saved), made_with


def _built_low_level(saved: dict[str, Any]) -> lowlevel.LowLevel:
    """Build the low level from the arrays of a step file that has been read and checked."""
    before, after, rounds, columns = saved["refinement"].tolist()
    soft_modes = None
    if "soft_modes" in saved:
        n_directions, *positions = saved["soft_modes"].tolist()
        soft_modes = repair.Repair(int(n_directions), *positions)
    return lowlevel.LowLevel(
        energy=float(saved["energy"]),
        hessian=saved["hessian"],
        polar_tensor=saved["polar_tensor"],
        refinement=response.Refinement(before, after, int(rounds), int(columns)),
        sum_rule_violation=float(saved["sum_rule_violation"]),
        seconds=float(saved["seconds"]),
        soft_modes=soft_modes,
        analytic_hessian=saved.get("analytic_hessian"),
    )


def _low_level(
    minimum: Geometry, folder: Path, state: _Run, resources: Resources, log: TextIO
) -> lowlevel.LowLevel:
    """Return the low level with its soft modes measured, saving each of the two steps.

    The analytic Hessian is on disk before the repair starts, so a repair that fails —
    for want of memory, say — costs the repair alone.
    """
    saved = _saved_low_level(folder, minimum, state.attempt)
    if saved is None:
        low = lowlevel.compute(minimum, resources, log)
        made_with = {"low level": records.provenance()}
        _save_low_level(folder, minimum, state.attempt, low, made_with)
    else:
        low, made_with = saved
    if "soft modes" not in made_with:
        repaired, record = repair.repair(minimum, low.hessian, resources, log)
        if record is not None:
            low = replace(low, hessian=repaired, analytic_hessian=low.hessian, soft_modes=record)
        made_with |= {"soft modes": records.provenance()}
        _save_low_level(folder, minimum, state.attempt, low, made_with)
    return low


def _same_molecule(smiles: str, optimised: Geometry, folder: Path) -> None:
    """Refuse an optimised geometry whose bonds are not the admitted molecule's.

    Raises:
        AnotherMoleculeError: A bond formed or broke in the optimisation.
    """
    changes = geometry.changed_bonds(smiles, optimised)
    if changes:
        msg = (
            f"the optimised geometry is another molecule than {smiles}: {'; '.join(changes)} "
            "(atoms numbered in the canonical order). Its spectrum would be named after a "
            f"molecule it is not. The geometry is kept in {folder / GEOMETRY_FILE}: the same "
            "request into the same folder takes up the run from it and is refused again"
        )
        raise AnotherMoleculeError(msg)


def _attempt(
    smiles: str,
    start: Geometry,
    folder: Path,
    state: _Run,
    resources: Resources,
    log: TextIO,
) -> tuple[optimisation.Optimisation, lowlevel.LowLevel, vibrations.Modes]:
    """Optimise from the start or off the saddle point, check the bonds, compute the low level."""
    left = state.left_saddle_point
    begin = start if left is None else Geometry(start.symbols, np.array(left.restart))
    optimised = _optimised(begin, folder, state, resources, log)
    _same_molecule(smiles, optimised.geometry, folder)
    low = _low_level(optimised.geometry, folder, state, resources, log)
    return optimised, low, vibrations.vibrational_modes(low.hessian, optimised.geometry)


def _step_off_bohr(modes: vibrations.Modes, saddle: Geometry) -> float:
    """Return how far the atom that moves most is moved along the lowest, imaginary mode.

    The step is sized from the mode's measured curvature to lower the energy by
    ``SADDLE_ENERGY_LOWERING_HARTREE`` in the harmonic picture, and is at most
    ``LARGEST_STEP_OFF_BOHR``: a stiff saddle point gets a short step, a flat one the cap.
    """
    curvature = (float(modes.wavenumbers[0]) / WAVENUMBERS_PER_HARTREE) ** 2
    wanted = math.sqrt(2 * SADDLE_ENERGY_LOWERING_HARTREE / curvature)
    _, length_per_bohr = vibrations.displacement(modes.vectors[:, 0], saddle.masses_amu, 1.0)
    return min(wanted / length_per_bohr, LARGEST_STEP_OFF_BOHR)


def _step_off(folder: Path, state: _Run, saddle: Geometry, modes: vibrations.Modes) -> None:
    """Keep the saddle point's files under another name and record where to start again.

    The copies are made first and the state is written last: until then a resumed run
    finds the first attempt whole, and after it the first attempt's files no longer count,
    because they say they are of attempt 1.
    """
    for name in (GEOMETRY_FILE, LOW_LEVEL_FILE):
        (folder / f"{SADDLE_POINT_PREFIX}{name}").write_bytes((folder / name).read_bytes())
    step_bohr = _step_off_bohr(modes, saddle)
    step, _ = vibrations.displacement(modes.vectors[:, 0], saddle.masses_amu, step_bohr)
    state.left_saddle_point = _SaddlePoint(
        imaginary_cm=float(modes.wavenumbers[0]),
        step_bohr=step_bohr,
        restart=(saddle.coords_bohr + step).tolist(),
    )
    state.save(folder)


def _compute(
    smiles: str, start: Geometry, folder: Path, state: _Run, resources: Resources
) -> tuple[optimisation.Optimisation, lowlevel.LowLevel]:
    """Optimise and compute the low level, each step saved; step off a saddle point once.

    Each optimised geometry must keep the bonds of the admitted molecule ``smiles``
    before its Hessian is computed (``_same_molecule``). Whether the geometry is a minimum
    is read from the Hessian with its soft modes measured: the analytic one can make a
    soft mode imaginary that is not. From a saddle
    point the optimisation, the Hessian and the repair are run a second time, which
    doubles the cost and can still end without a minimum. A geometry whose only
    imaginary modes are then softer than the soft-mode line is returned as it is: the
    molecule is flat along them, and the spectrum is printed with those bands named.

    Raises:
        AnotherMoleculeError: An optimisation formed or broke a bond.
        NotAMinimumError: After one step along an imaginary mode and a second optimisation
            the geometry still has an imaginary mode at or beyond the soft-mode line.
    """
    folder.mkdir(parents=True, exist_ok=True)
    state.save(folder)
    if state.left_saddle_point is not None:
        # The saddle point's files go into the record: read now, before a second
        # optimisation and Hessian are paid for and end at a file that cannot be read.
        _steps_of(folder, SADDLE_POINT_PREFIX)
    with (folder / QUANTUM_LOG_FILE).open("a", encoding="utf-8") as log:
        optimised, low, modes = _attempt(smiles, start, folder, state, resources, log)
        if modes.n_imaginary and state.left_saddle_point is None:
            _step_off(folder, state, optimised.geometry, modes)
            optimised, low, modes = _attempt(smiles, start, folder, state, resources, log)
    if modes.wavenumbers[0] <= -repair.SOFT_BELOW_CM:
        msg = (
            f"{modes.n_imaginary} imaginary mode(s), the lowest at {modes.wavenumbers[0]:.0f} "
            "cm⁻¹, also after one step along it and a second optimisation: no minimum was "
            f"found. The geometries and the Hessians are kept in {folder}"
        )
        raise NotAMinimumError(msg)
    return optimised, low


def _steps_of(folder: Path, prefix: str) -> dict[str, Any]:
    """Return what made the steps saved under a prefix, each named with its attempt."""
    geometry_name, low_level_name = f"{prefix}{GEOMETRY_FILE}", f"{prefix}{LOW_LEVEL_FILE}"
    try:
        stored = json.loads((folder / geometry_name).read_text(encoding="utf-8"))
        attempt = stored["attempt"]
        steps = {f"optimisation {attempt}": _a_record(stored["made_with"])}
        with np.load(folder / low_level_name) as arrays:
            made_with = _a_record(json.loads(str(arrays["made_with"])))
    except _UNREADABLE as error:
        raise _damaged(folder, f"{geometry_name} or {low_level_name}", error) from error
    return steps | {f"{name} {attempt}": made for name, made in made_with.items()}


def _made_with(folder: Path, state: _Run) -> dict[str, Any]:
    """Return what made each saved step of a finished run, read from the step files."""
    saddle_point: dict[str, Any] = {}
    if state.left_saddle_point is not None:
        saddle_point = _steps_of(folder, SADDLE_POINT_PREFIX)
    return saddle_point | _steps_of(folder, "")


def _computation_record(
    optimised: optimisation.Optimisation, low: lowlevel.LowLevel, state: _Run, folder: Path
) -> dict[str, Any]:
    left = state.left_saddle_point
    return {
        "level": {"functional": FUNCTIONAL, "basis": BASIS, "grid": list(GRID)},
        "optimisation": {
            "energy_hartree": optimised.energy,
            "max_force_hartree_per_bohr": optimised.max_force,
            "n_steps": optimised.n_steps,
            "converged_on": optimised.criteria,
            "last_step": optimised.last_step,
            "gradients_without_displacement": optimised.gradients_without_displacement,
            "left_saddle_point_at_cm": None if left is None else left.imaginary_cm,
        },
        "checks": {
            "response_residual_before": low.refinement.residual_before,
            "response_residual_after": low.refinement.residual_after,
            "response_batched_rounds": low.refinement.batched_rounds,
            "response_single_columns": low.refinement.single_columns,
            "sum_rule_violation_e": low.sum_rule_violation,
        },
        "soft_mode_repair": None if low.soft_modes is None else asdict(low.soft_modes),
        "seconds_low_level": round(low.seconds, 1),
        "steps": _made_with(folder, state),
    }


def _bands_record(bands: spectrum.Bands) -> list[dict[str, float | bool]]:
    """Return the bands, each marked where it lies on a flat coordinate: no band position."""
    return [
        {
            "wavenumber_cm": round(float(position), 2),
            "intensity_km_mol": round(float(height), 3),
            "flat_coordinate": bool(position < 0),
        }
        for position, height in zip(bands.wavenumbers, bands.intensities, strict=True)
    ]


def run_baseline(request: Request) -> dict[str, Any]:
    """Compute a molecule's low-level spectrum and write its result folder.

    Returns:
        The record written to ``baseline.json``.

    Raises:
        RefusedError: The molecule is outside the domain, or the folder holds a result or
            another request's unfinished run.
        ConvergenceError: The SCF or the optimisation did not converge.
        AnotherMoleculeError: The optimisation formed or broke a bond.
        NotAMinimumError: No minimum was found.
        ResponseError: The dipole derivatives failed their checks.
    """
    admitted, start = admit(request.molecule)
    folder, state = _open_folder(request.out, _asked("baseline", admitted, start))
    launched = records.provenance()
    optimised, low = _compute(admitted.smiles, start, folder, state, request.resources)
    bands = spectrum.harmonic_bands(low.hessian, optimised.geometry, low.polar_tensor)
    record = {
        "molecule": {
            "smiles": admitted.smiles,
            "formula": admitted.formula,
            "n_atoms": admitted.n_atoms,
        },
        **_computation_record(optimised, low, state, folder),
        "harmonic": {
            "note": "B3LYP harmonic positions, uncorrected",
            "bands": _bands_record(bands),
        },
        "scaled": {
            "note": "baseline: harmonic positions times the scale factor of each region",
            "region_edges_cm": list(spectrum.SCALING_REGION_EDGES),
            "factors": list(spectrum.SCALING_FACTORS),
            "bands": _bands_record(spectrum.scaled(bands)),
        },
        "notes": [
            *_flat_note(low, optimised.geometry),
            *_saddle_note(state),
            *_convergence_note(optimised),
        ],
        "provenance": launched,
    }
    records.write_json(folder / BASELINE_FILE, record)
    return record


def _untrained_elements(start: Geometry, release: Release) -> list[str]:
    unseen = sorted(set(start.symbols) - set(release.training.elements))
    if not unseen:
        return []
    trained = ", ".join(sorted(release.training.elements))
    return [f"element(s) {', '.join(unseen)} outside the network's training set ({trained})"]


def untrained_size(start: Geometry, release: Release) -> list[str]:
    """Say why a molecule lies outside the release's training sizes; nothing when inside."""
    training = release.training
    if training.min_atoms <= start.n_atoms <= training.max_atoms:
        return []
    reason = (
        f"{start.n_atoms} atoms: the network was trained on {training.min_atoms} to "
        f"{training.max_atoms}, so no band of this molecule would be licensed; "
        "--outside-training-sizes computes it all the same"
    )
    return [reason]


def _no_network_inputs(start: Geometry, release: Release) -> list[str]:
    """Name why the network could not read the molecule, found on its start geometry.

    The internal coordinates and their pseudo-inverse need no Hessian to fail, so they are
    built once on the start geometry, before hours of quantum chemistry are spent on a
    molecule the network would then refuse.
    """
    try:
        release.corrections(start, np.eye(3 * start.n_atoms))
    except (AromirError, ValueError) as error:
        reason = (
            f"the network cannot read this molecule's start geometry: {error}. If a linear "
            "group is bent only in this start geometry, straighten it or give the SMILES"
        )
        return [reason]
    return []


def _saddle_note(state: _Run) -> list[str]:
    left = state.left_saddle_point
    if left is None:
        return []
    note = (
        f"the start geometry led to a saddle point (a mode at {left.imaginary_cm:.0f} cm⁻¹): "
        f"the atoms were moved up to {left.step_bohr:.2g} bohr along that mode and optimised "
        "again, so the structure computed is the one that step led to, one of two"
    )
    return [note]


def _convergence_note(optimised: optimisation.Optimisation) -> list[str]:
    """Say when the geometry is converged on energy and forces alone, with the numbers."""
    if optimised.criteria != optimisation.ENERGY_AND_FORCES:
        return []
    last = optimised.last_step
    if last is None:
        msg = "an optimisation converged on energy and forces holds no record of its last step"
        raise ValueError(msg)
    # One step without the displacement criterion means the energy and the forces had
    # converged where the displacement had not: that is a flat coordinate. More steps
    # mean the optimisation was simply not done, and the note does not call it flat.
    further = optimised.gradients_without_displacement
    one_step = 2
    how = (
        "not met on a flat coordinate"
        if further == one_step
        else f"not met, and {further} more gradients were needed for the energy and the forces"
    )
    note = (
        "the geometry is converged on energy and forces; the displacement criterion was "
        f"{how} in {optimisation.MAX_STEPS} steps and was not applied "
        f"after them ({optimised.n_steps} gradients in all; geomeTRIC's "
        f"{optimisation.CONVERGENCE_SET} thresholds for the energy change and for the rms and "
        "the largest force were met; between the last two gradients the energy changed by "
        f"{last['energy_change_hartree']:.1e} hartree and the atoms moved by "
        f"{last['rms_displacement_angstrom']:.1e} rms and "
        f"{last['max_displacement_angstrom']:.1e} Å at most, with forces of "
        f"{last['rms_force_hartree_per_bohr']:.1e} rms and "
        f"{last['max_force_hartree_per_bohr']:.1e} hartree/bohr at most at the end)"
    )
    return [note]


def _flat_note(low: lowlevel.LowLevel, minimum: Geometry) -> list[str]:
    """Name the coordinates along which the geometry is no minimum of the low level."""
    positions = vibrations.vibrational_modes(low.hessian, minimum).wavenumbers
    flat = [f"{position:.1f}" for position in positions if position < 0]
    if not flat:
        return []
    note = (
        f"the molecule is flat along {len(flat)} coordinate(s): the mode(s) at "
        f"{', '.join(flat)} cm⁻¹ are imaginary and softer than {repair.SOFT_BELOW_CM:g} cm⁻¹ "
        "after a step off the saddle point and a second optimisation. A harmonic position "
        "means nothing there: the number printed for it is no band position"
    )
    return [note]


def admit_for_spectrum(
    molecule: MoleculeInput, release: Release, *, outside_training_sizes: bool
) -> tuple[admission.Admission, Geometry]:
    """Pass a molecule through every gate ``spectrum`` sets before its quantum chemistry.

    ``aromir check`` and ``aromir spectrum`` both call this, so a molecule the first
    admits is one the second computes: admission, the network's training elements, its
    training sizes (unless ``outside_training_sizes``) and whether the network can read
    the start geometry.

    Raises:
        RefusedError: With the reasons of the first gate the molecule fails.
    """
    admitted, start = admit(molecule)
    reasons = _untrained_elements(start, release)
    if not outside_training_sizes:
        reasons += untrained_size(start, release)
    if reasons:
        raise RefusedError(reasons)
    reasons = _no_network_inputs(start, release)
    if reasons:
        raise RefusedError(reasons)
    return admitted, start


def as_read(
    minimum: Geometry, low: lowlevel.LowLevel, release: Release
) -> tuple[Geometry, lowlevel.LowLevel, symmetry.Symmetrization | None]:
    """Return the molecule as the release's networks read it, between low level and network.

    Under networks trained on symmetrized molecules the geometry, every Hessian and the
    dipole derivatives are averaged over the molecule's symmetries, so that the network,
    the spectrum and the own-spread check all read one molecule; the record says what the
    average did. Under other networks the molecule is the one computed, and no record.

    Raises:
        SymmetryError: The networks read symmetrized molecules and this one cannot be
            symmetrized.
    """
    if not release.reads_symmetrized:
        return minimum, low, None
    return symmetry.symmetrized_low_level(minimum, low)


def corrected(
    minimum: Geometry, computed: lowlevel.LowLevel, release: Release
) -> tuple[Geometry, lowlevel.LowLevel, symmetry.Symmetrization | None, Corrections]:
    """Return the molecule as the networks read it (``as_read``) and their correction of it.

    The networks are given the computed molecule, which they average themselves
    (``inputs.build``): once, over the same maps as ``as_read``, as the trainer and module
    08 average a molecule once. Given the averaged molecule they would average it again,
    and on a noisy geometry the second search can find symmetries the first did not (a
    biphenyl 1e-3 bohr off D2: two maps, then four), so they would read another molecule.

    Raises:
        SymmetryError: The networks read symmetrized molecules and this one cannot be
            symmetrized.
    """
    molecule, low, symmetrization = as_read(minimum, computed, release)
    as_trained = computed.as_trained(soft_modes_measured=release.training.soft_mode_repair)
    return molecule, low, symmetrization, release.corrections(minimum, as_trained)


def _anharmonic(
    prepared: anharmonic_step.Prepared,
    smiles: str,
    molecule: Geometry,
    low: lowlevel.LowLevel,
    corrections: Corrections,
    folder: Path,
) -> anharmonic_step.Outcome:
    """Return the anharmonic step's outcome, its log in ``anharmonic.log``."""
    taken = anharmonic_step.Molecule(smiles, molecule, low.hessian, low.hessian + corrections.mean)
    with (folder / ANHARMONIC_LOG).open("a", encoding="utf-8") as log:
        return anharmonic_step.run(prepared, taken, folder, log)


def run_spectrum(request: Request, release: Release) -> dict[str, Any]:
    """Compute a molecule's corrected spectrum and certificate and write its result folder.

    The network reads the kind of Hessian it was trained on: with its soft modes measured
    when the release says so, pyscf's analytic one otherwise. Its correction is added to
    the Hessian with the soft modes measured, which is also the one that says whether the
    geometry is a minimum. Networks trained on symmetrized molecules read the molecule
    symmetrized (``as_read``), and its spectrum is that molecule's.

    Returns:
        The record written to ``certificate.json``.

    Raises:
        RefusedError: The molecule is outside the domain, the network's training elements
            or sizes, the network cannot read it, the folder holds a result or another
            request's unfinished run, or the anharmonic step is asked for and cannot run
            here.
        ConvergenceError: The SCF or the optimisation did not converge.
        FieldError: The anharmonic step's xtb or dxtb failed.
        AnotherMoleculeError: The optimisation formed or broke a bond.
        NotAMinimumError: No minimum was found.
        ResponseError: The dipole derivatives failed their checks.
        SymmetryError: The networks read symmetrized molecules and this one cannot be
            symmetrized.
    """
    # pyscf is told its threads by the resources; torch takes every core unless told too.
    # The setting is torch's own, for the whole process, and stays after this call.
    torch.set_num_threads(request.resources.threads)
    admitted, start = admit_for_spectrum(
        request.molecule, release, outside_training_sizes=request.outside_training_sizes
    )
    prepared = anharmonic_step.prepare(request.anharmonic, request.resources)
    folder, state = _open_folder(
        request.out, _asked("spectrum", admitted, start, request.anharmonic)
    )
    launched = records.provenance()
    optimised, computed = _compute(admitted.smiles, start, folder, state, request.resources)
    molecule, low, symmetrization, corrections = corrected(optimised.geometry, computed, release)
    records.write_arrays(
        folder / CORRECTION_FILE,
        {"mean": corrections.mean, "per_seed": np.stack(corrections.per_seed)},
    )
    outcome = (
        anharmonic_step.OFF
        if prepared is None
        else _anharmonic(prepared, admitted.smiles, molecule, low, corrections, folder)
    )
    record = certificate.build(admitted, molecule, low, corrections, release, anharmonic=outcome)
    record["not_in_the_error"] += _saddle_note(state) + _convergence_note(optimised)
    record |= {
        "computation": _computation_record(optimised, low, state, folder)
        | {"symmetrized": None if symmetrization is None else asdict(symmetrization)},
        "provenance": launched,
    }
    # The record is written last: it is what makes the folder a result, and a run killed
    # before it is taken up again and writes both files.
    records.write_text(folder / CERTIFICATE_TEXT_FILE, certificate.to_markdown(record))
    records.write_json(folder / CERTIFICATE_FILE, record)
    return record
