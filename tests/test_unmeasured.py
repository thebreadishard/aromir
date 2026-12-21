"""Networks whose error has not been measured yet: what loads, and how they are measured."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from aromir import evaluation, geometry, release
from aromir import vibrations as vib
from aromir.errors import RefusedError

from support import random_hessian, write_release

if TYPE_CHECKING:
    from pathlib import Path

SMILES = ("c1ccccc1", "Oc1ccccc1")


def _unmeasured_folder(folder: Path, seeds: tuple[int, ...] = (0, 1), version: str = "1.3") -> Path:
    """Write a release folder and take its evaluation record away."""
    write_release(folder, seeds=seeds, version=version)
    (folder / release.EVALUATION_FILE).unlink()
    return folder


def _test_sets(folder: Path, networks: release.Networks) -> Path:
    """Write one test set whose references are the seeds' mean answer plus a small extra."""
    (folder / "new").mkdir(parents=True)
    for number, smiles in enumerate(SMILES):
        start = geometry.start_from_smiles(smiles)
        hessian = vib.project_rigid_motions(random_hessian(start.n_atoms, len(smiles)) + 0.0, start)
        extra = vib.project_rigid_motions(0.01 * np.eye(len(hessian)), start)
        reference = hessian + networks.corrections(start, hessian).mean + extra
        evaluation.write(
            folder / "new" / f"{number:03d}.npz",
            evaluation.Reference(smiles, start, hessian, reference),
        )
    return folder


def test_unmeasured_networks_load_without_an_evaluation_record(tmp_path: Path) -> None:
    folder = _unmeasured_folder(tmp_path / "networks")
    loaded = release.load_unmeasured(folder)
    assert loaded.network_version == "1.3"
    assert len(loaded.networks) == len(loaded.recipes) == len(loaded.tensor_sha256) == 2
    assert loaded.folder == folder.resolve()
    assert list(loaded.seed_sha256) == ["seed-0", "seed-1"]
    with pytest.raises(RefusedError, match=r"no evaluation\.json"):
        release.load(folder)


def test_they_are_measured_as_a_release_of_the_same_seeds_is(tmp_path: Path) -> None:
    as_release = release.load(write_release(tmp_path / "release"))
    unmeasured = release.load_unmeasured(_unmeasured_folder(tmp_path / "networks"))
    sets = _test_sets(tmp_path / "sets", unmeasured)
    line = as_release.evaluation.licence_line_cm
    measured = evaluation.measure(unmeasured, sets, line)
    assert list(measured) == ["new"]
    assert measured["new"]["n_molecules"] == len(SMILES)
    assert measured == evaluation.evaluate(as_release, sets)
    assert json.loads(json.dumps(measured)) == measured


def test_the_line_decides_the_share_of_resamples_within_it(tmp_path: Path) -> None:
    unmeasured = release.load_unmeasured(_unmeasured_folder(tmp_path / "networks"))
    sets = _test_sets(tmp_path / "sets", unmeasured)
    shares = {
        line: [
            entry["share_of_resamples_within_line"]
            for entry in evaluation.measure(unmeasured, sets, line)["new"][
                "band_error_seed_mean"
            ].values()
            if entry["n_modes"]
        ]
        for line in (1e-6, 1e6)
    }
    assert shares[1e-6]
    assert set(shares[1e-6]) == {0.0}
    assert set(shares[1e6]) == {1.0}


@pytest.mark.parametrize("line", [0.0, -2.0, float("nan"), float("inf")])
def test_a_line_that_is_no_positive_number_is_refused(tmp_path: Path, line: float) -> None:
    unmeasured = release.load_unmeasured(_unmeasured_folder(tmp_path / "networks"))
    with pytest.raises(ValueError, match="positive, finite"):
        evaluation.measure(unmeasured, tmp_path, line)


def test_a_measured_folder_is_not_loaded_as_unmeasured(tmp_path: Path) -> None:
    folder = write_release(tmp_path / "release")
    with pytest.raises(RefusedError, match=r"it holds evaluation\.json"):
        release.load_unmeasured(folder)
    (folder / release.EVALUATION_FILE).unlink()
    for name in (release.RELEASE_FILE, release.MEASUREMENT_FILE):
        (folder / name).write_text("{}", encoding="utf-8")
        with pytest.raises(RefusedError, match=f"it holds {name.replace('.', '[.]')}"):
            release.load_unmeasured(folder)
        (folder / name).unlink()
    assert release.load_unmeasured(folder).network_version == "1.3"


@pytest.mark.parametrize(
    ("seeds", "version", "said"),
    [
        ((0,), "1.3", "1 seed"),
        ((0, 1), "1.4", "different network versions"),
    ],
)
def test_seeds_that_are_not_one_version_with_their_record_are_refused(
    tmp_path: Path, seeds: tuple[int, ...], version: str, said: str
) -> None:
    folder = _unmeasured_folder(tmp_path / "networks", seeds=seeds, version=version)
    with pytest.raises(RefusedError, match=said):
        release.load_unmeasured(folder)


def test_a_held_out_molecule_among_the_trained_ones_is_refused(tmp_path: Path) -> None:
    folder = _unmeasured_folder(tmp_path / "networks")
    path = folder / release.TRAINING_FILE
    record = json.loads(path.read_text(encoding="utf-8"))
    record["trained_smiles"].append("C1=CC=CC=C1")  # benzene, held out in (a), written otherwise
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(RefusedError, match=r"1 held-out molecule.* among the trained ones"):
        release.load_unmeasured(folder)


def test_a_folder_without_seeds_is_refused(tmp_path: Path) -> None:
    folder = _unmeasured_folder(tmp_path / "networks")
    for path in folder.glob("seed-*"):
        path.unlink()
    with pytest.raises(RefusedError, match="0 seed"):
        release.load_unmeasured(folder)


def test_a_folder_without_its_training_record_is_refused(tmp_path: Path) -> None:
    folder = _unmeasured_folder(tmp_path / "networks")
    (folder / release.TRAINING_FILE).unlink()
    with pytest.raises(RefusedError, match=r"no training\.json"):
        release.load_unmeasured(folder)
