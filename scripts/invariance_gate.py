"""Hold a release's networks to the invariance gate: same molecule, same inputs, same bands.

    python scripts/invariance_gate.py <corpus molecules folder> <manifest.csv> <record.json>
        [--table <table.md>] [--release <release folder>]

The registered set below, on its stored B3LYP/6-31G* geometries and analytic Hessians from
the training corpus (public in thebreadishard/capstone-data, the folders
``measure_invariance.py`` reads), is put in aromir's canonical atom order, as every
molecule the pipeline computes is, and given in every way the own-spread check tries
(``own_spread.changes``): rotations, the mirror image, swaps of equivalent atoms and other
listings put into canonical order. For each presentation the network's inputs are compared
with the molecule's under the declared gauge (``aromir.network.invariance``), and every
seed's corrected bands and the seeds' mean are compared, mapped back, to 0.01 cm⁻¹. A
presentation passes when both hold; the gate passes when every presentation of every
molecule does, and the script exits 1 otherwise. No quantum chemistry is run.
"""

from __future__ import annotations

import argparse
import csv
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import torch

from aromir import admission, records, release, vibrations
from aromir import geometry as geo
from aromir.constants import ANGSTROM_PER_BOHR
from aromir.network import inputs, invariance
from aromir.own_spread import UNBUILT, graph_of, reordered, skeleton_symmetries
from aromir.own_spread import changes as presentations

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_invariance import HESSIAN_FILE, _git, stored_molecule

if TYPE_CHECKING:
    from aromir.molecule import FloatArray, Geometry
    from aromir.own_spread import Change

BAND_TOLERANCE_CM: Final = 0.01
"""The printed precision of a band position."""
MOLECULES: Final = {
    "A_3100da3761": "benzonitrile",
    "A_014f8519af": "diphenylacetylene",
    "A_78896cfe24": "9-methylanthracene",
    "A_5a75c6c39e": "diphenyl ether",
    "B_00d49961e3": "2-F-benzotrifluoride",
    "A_fdc27f1bd1": "biphenyl",
    "A2_19eaf39036": "nitrophenanthrene",
    "A_69789470db": "2-methylnaphthalene",
    "A_ea73419366": "1-methylnaphthalene",
    "A_8448043181": "benzene",
    "B_0774d4b03f": "thiazole-5-carbaldehyde",
}
"""The registered set (capstone TASKS 349): linear groups, out-of-plane coordinates,
symmetric molecules, equivalent atoms, and a control without equivalent atoms."""


@dataclass(frozen=True, eq=False)
class Molecule:
    """A registered molecule in canonical order, with its SMILES as admission writes it."""

    corpus_id: str
    name: str
    smiles: str
    geometry: Geometry
    hessian: FloatArray


def manifest_smiles(manifest: Path) -> dict[str, str]:
    """Return the SMILES of each registered corpus id."""
    with manifest.open(encoding="utf-8", newline="") as rows:
        found = {row["id"]: row["smiles"] for row in csv.DictReader(rows) if row["id"] in MOLECULES}
    missing = sorted(set(MOLECULES) - set(found))
    if missing:
        msg = f"the manifest has no row for {missing}"
        raise SystemExit(msg)
    return found


def canonical(
    geometry: Geometry, hessian: FloatArray, scratch: Path
) -> tuple[Geometry, FloatArray]:
    """Return the molecule in aromir's canonical order, read as an xyz file would be."""
    path = scratch / "stored.xyz"
    lines = [str(geometry.n_atoms), "a stored corpus geometry"]
    for symbol, (x, y, z) in zip(
        geometry.symbols, geometry.coords_bohr * ANGSTROM_PER_BOHR, strict=True
    ):
        lines.append(f"{symbol} {x:.10f} {y:.10f} {z:.10f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    order = geo.canonical_order(admission.read(path).molecule)
    return reordered(geometry, hessian, tuple(order))


def registered(corpus: Path, manifest: Path, scratch: Path) -> list[Molecule]:
    """Return the registered molecules, each in canonical order."""
    smiles = manifest_smiles(manifest)
    found = []
    for corpus_id, name in MOLECULES.items():
        if not (corpus / corpus_id / HESSIAN_FILE).is_file():
            msg = f"no {HESSIAN_FILE} for {corpus_id} ({name}) in {corpus}"
            raise SystemExit(msg)
        geometry, hessian = canonical(*stored_molecule(corpus / corpus_id), scratch)
        standard = admission.standard_smiles(smiles[corpus_id])
        found.append(Molecule(corpus_id, name, standard, geometry, hessian))
    return found


class Gate:
    """A release's networks, the inputs they read, and the comparison of two presentations."""

    def __init__(self, loaded: release.Release) -> None:
        """Hold ``loaded`` to the gate; refuse seeds that build or read their inputs apart."""
        settings = {recipe.inputs for recipe in loaded.recipes}
        if any(network.architecture.sign_carrier for network in loaded.networks):
            msg = "a sign-carrier head: the gate judges turned rows by parity and does not know it"
            raise SystemExit(msg)
        flags = {network.architecture.parity_odd for network in loaded.networks}
        if len(settings) != 1 or len(flags) != 1:
            msg = "the release's seeds build or read their inputs in more than one way"
            raise SystemExit(msg)
        self.loaded = loaded
        self.settings = settings.pop()
        self.parity_odd = flags.pop()

    def inputs(self, geometry: Geometry, hessian: FloatArray) -> invariance.Inputs:
        """Return the inputs, built as the release's networks read them."""
        built = inputs.build(geometry, hessian, self.settings)
        return invariance.as_arrays(built, parity_odd=self.parity_odd)

    def corrected(self, molecule: Molecule, change: Change | None) -> release.Corrections:
        """Return the networks' corrections of the molecule as ``change`` presents it."""
        geometry, hessian = molecule.geometry, molecule.hessian
        presented = (geometry, hessian) if change is None else change.apply(geometry, hessian)
        return self.loaded.corrections(*presented)

    def bands(
        self, molecule: Molecule, change: Change | None, found: release.Corrections
    ) -> list[FloatArray]:
        """Return each seed's corrected bands and then the seeds' mean, in the molecule's frame."""
        geometry, hessian = molecule.geometry, molecule.hessian
        back = [
            delta if change is None else change.undo(delta)
            for delta in (*found.per_seed, found.mean)
        ]
        return [
            np.sort(vibrations.vibrational_modes(hessian + delta, geometry).wavenumbers)
            for delta in back
        ]


def presentation_row(
    gate: Gate, molecule: Molecule, change: Change, reference: dict[str, Any]
) -> dict[str, Any]:
    """Return one presentation's input gaps, band changes and verdict."""
    row: dict[str, Any] = change.record()
    # Only building and correcting may refuse, as in the own-spread check; a fault in the
    # gauge code must raise, not pass for a molecule the networks declined.
    try:
        built = gate.inputs(*change.apply(molecule.geometry, molecule.hessian))
        corrected = gate.corrected(molecule, change)
    except UNBUILT as error:
        return row | {"refused": f"{type(error).__name__}: {error}", "passed": False}
    found = invariance.gaps(reference["inputs"], built, change)
    bands = gate.bands(molecule, change, corrected)
    moved = [
        float(np.abs(here - there).max())
        for here, there in zip(bands, reference["bands"], strict=True)
    ]
    failing = invariance.failing(found)
    return row | {
        "inputs": found,
        "failing": failing,
        "seed_max_cm": max(moved[:-1]),
        "seed_mean_cm": moved[-1],
        "passed": not failing and all(m <= BAND_TOLERANCE_CM for m in moved),  # NaN fails
    }


def check_molecule(gate: Gate, molecule: Molecule) -> dict[str, Any]:
    """Return every presentation of one molecule, judged."""
    graph = graph_of(molecule.smiles, molecule.geometry)
    reference = {
        "inputs": gate.inputs(molecule.geometry, molecule.hessian),
        "bands": gate.bands(molecule, None, gate.corrected(molecule, None)),
    }
    rows = [
        presentation_row(gate, molecule, change, reference)
        for change in presentations(graph, skeleton_symmetries(graph))
    ]
    if not rows:
        msg = f"{molecule.corpus_id} ({molecule.name}) has no presentation to judge"
        raise SystemExit(msg)
    return {
        "id": molecule.corpus_id,
        "name": molecule.name,
        "smiles": molecule.smiles,
        "passed": all(row["passed"] for row in rows),
        "presentations": rows,
    }


def table(molecules: list[dict[str, Any]]) -> str:
    """Return one line per molecule and kind of presentation."""
    lines = [
        (
            "| molecule | presentation | passed | seed mean (cm⁻¹) | any seed (cm⁻¹) "
            "| inputs that differ |"
        ),
        "|---|---|---|---|---|---|",
    ]
    for found in molecules:
        for kind in ("rotation", "mirror image", "swap", "listing"):
            rows = [row for row in found["presentations"] if row["kind"] == kind]
            if not rows:
                continue
            measured = [row for row in rows if "refused" not in row]
            mean = max((row["seed_mean_cm"] for row in measured), default=float("nan"))
            seed = max((row["seed_max_cm"] for row in measured), default=float("nan"))
            names = sorted({name for row in measured for name in row["failing"]})
            names += ["refused"] if len(measured) < len(rows) else []
            passed = f"{sum(row['passed'] for row in rows)}/{len(rows)}"
            lines.append(
                f"| {found['name']} ({found['id']}) | {kind} | {passed}"
                f" | {mean:.3f} | {seed:.3f} | {', '.join(names) or '—'} |"
            )
    return "\n".join(lines) + "\n"


def commit() -> str:
    """Return the commit the script runs at, marked when the tree differs from it."""
    changed = _git("status", "--porcelain", "--", "src", "scripts").strip()
    return _git("rev-parse", "HEAD").strip() + (" with changes" if changed else "")


def record_of(gate: Gate, found: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the record: the verdict, what was judged, and every molecule's rows."""
    return {
        "passed": all(molecule["passed"] for molecule in found),
        "network_version": gate.loaded.network_version,
        "tensor_sha256": dict(gate.loaded.seed_sha256),
        "input_tolerance": invariance.INPUT_TOLERANCE,
        "band_tolerance_cm": BAND_TOLERANCE_CM,
        "commit": commit(),
        "molecules": found,
    }


def main() -> None:
    """Judge every registered molecule and write the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus", type=Path, help="the corpus's molecules folder")
    parser.add_argument("manifest", type=Path, help="the corpus's manifest.csv")
    parser.add_argument("out", type=Path, help="where the record is written")
    parser.add_argument("--table", type=Path)
    parser.add_argument("--release", type=Path, default=release.bundled())
    arguments = parser.parse_args()
    missing = [
        str(p.parent)
        for p in (arguments.out, arguments.table)
        if p is not None and not p.parent.is_dir()
    ]
    if missing:
        parser.error(f"no folder {missing} for the record")
    torch.set_num_threads(2)
    gate = Gate(release.load(arguments.release))
    found = []
    with tempfile.TemporaryDirectory() as scratch:
        for molecule in registered(arguments.corpus, arguments.manifest, Path(scratch)):
            found.append(check_molecule(gate, molecule))
            verdict = "PASS" if found[-1]["passed"] else "FAIL"
            print(f"{molecule.corpus_id} {molecule.name}: {verdict}", flush=True)
    record = record_of(gate, found)
    records.write_json(arguments.out, record)
    text = table(found)
    if arguments.table is not None:
        tmp = arguments.table.with_name(arguments.table.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(arguments.table)
    print(text + f"gate: {'PASS' if record['passed'] else 'FAIL'}", flush=True)
    sys.exit(0 if record["passed"] else 1)


if __name__ == "__main__":
    main()
