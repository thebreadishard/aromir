"""The release inside the package: it loads, is the version named, and its card is its own."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

import aromir
from aromir import admission, card, certificate, cli, geometry, lowlevel, release, response
from aromir.anharmonic import step as anharmonic_step
from aromir.errors import RefusedError
from aromir.molecule import Geometry

from support import random_hessian

N_SEEDS = 3
PINS = Path(__file__).parent / "data" / "release"
PLATFORM_PINS = (
    ("1.3", "delta_h_biphenyl_cn_v1.3.npz", "delta_h_windows"),
    ("1.4", "delta_h_biphenyl_cn_v1.4.npz", "delta_h_linux"),
    ("1.5", "delta_h_biphenyl_cn_v1.5.npz", "delta_h_linux"),
    ("1.8", "delta_h_biphenyl_cn_v1.8.npz", "delta_h_linux"),
)
"""Each shipped release's ΔH for 4-cyanobiphenyl, computed on the platform the key names."""
RELEASE_CHECKPOINTS = {
    "E7_rungC_v18_c07_release_model_n1253_seed0.pt": "99a55778e1c6e367",
    "E7_rungC_v18_c07_release_model_n1253_seed1.pt": "8c8c750c490fe54d",
    "E7_rungC_v18_c07_release_model_n1253_seed2.pt": "47d81a7da3e587f1",
}
MEASUREMENT_CHECKPOINTS = {
    "E7_rungC_v18_c07_model_n1196_seed0.pt": "1c9fe155d82a1983",
    "E7_rungC_v18_c07_model_n1196_seed1.pt": "5959bb30b9eb77b5",
    "E7_rungC_v18_c07_model_n1196_seed2.pt": "454a4be2fb8a79c7",
}
"""The training checkpoints v1.8 was converted from, as the training project's release checks
of 15 December 2026 name them."""
DELTA_H_TOLERANCE = 1e-6
"""hartree/bohr². Single-precision arithmetic on another build: Linux and Windows differ by
7e-9 for this molecule, whose largest ΔH element is 0.040, and by 2.4e-7 at most over 76
molecules of the training corpus."""


def test_the_bundled_release_loads_as_the_version_the_package_names() -> None:
    loaded = release.load(release.bundled())
    assert loaded.network_version == release.BUNDLED_VERSION
    assert [recipe.seed for recipe in loaded.recipes] == list(range(N_SEEDS))
    assert loaded.training.network_version == release.BUNDLED_VERSION


def test_each_weight_file_is_the_one_its_recipe_records() -> None:
    loaded = release.load(release.bundled())
    for seed, recorded in zip(range(N_SEEDS), loaded.tensor_sha256, strict=True):
        tensors = release.bundled() / f"seed-{seed}.safetensors"
        assert hashlib.sha256(tensors.read_bytes()).hexdigest() == recorded


def test_the_card_command_without_a_release_prints_the_shipped_card(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["card"]) == cli.EXIT_DONE
    shipped = (release.bundled() / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert capsys.readouterr().out == shipped


@pytest.mark.parametrize("version", ["1.3", "1.4", "1.5", "1.8"])
def test_each_shipped_model_card_is_the_one_its_release_writes(version: str) -> None:
    folder = release.bundled().parent / f"v{version}"
    shipped = (folder / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert shipped == card.to_markdown(release.load(folder))


@pytest.mark.parametrize(("version", "name", "key"), PLATFORM_PINS)
def test_each_release_corrects_a_twisted_biphenyl_alike_on_every_platform(
    version: str, name: str, key: str
) -> None:
    # The pin is the Windows build's ΔH for 4-cyanobiphenyl. Before
    # `primitives.pseudo_inverse` this failed on numpy 2.5.4's Linux wheels: a null singular
    # value of this molecule's B matrix came back above `np.linalg.pinv`'s default cutoff
    # and every seed's ΔH was 1e29. A numerical step that depends on the platform shows
    # here as a difference above single-precision noise.
    with np.load(PINS / name) as pin:
        molecule = Geometry(tuple(str(symbol) for symbol in pin["symbols"]), pin["coords_bohr"])
        hessian, pinned = pin["hessian"], pin[key]
    folder = release.bundled().parent / f"v{version}"
    corrections = release.load(folder).corrections(molecule, hessian)
    assert len(corrections.per_seed) == len(pinned) == N_SEEDS
    for ours, theirs in zip(corrections.per_seed, pinned, strict=True):
        assert 0.03 < float(np.abs(theirs).max()) < 0.05
        assert float(np.abs(ours - theirs).max()) <= DELTA_H_TOLERANCE


def test_the_bundled_release_ships_release_networks_and_names_both_kinds() -> None:
    loaded = release.load(release.bundled())
    assert loaded.shipped is not None
    assert loaded.measurement is not None
    assert loaded.shipped.release_checkpoints == RELEASE_CHECKPOINTS
    assert loaded.shipped.measurement_checkpoints == MEASUREMENT_CHECKPOINTS
    assert loaded.shipped.n_entries == 1253
    seeds = {
        f"seed-{recipe.seed}": sha
        for recipe, sha in zip(loaded.recipes, loaded.tensor_sha256, strict=True)
    }
    assert loaded.shipped.seed_sha256 == seeds == loaded.seed_sha256
    assert loaded.inside_package
    assert loaded.release_name == "aromir/releases/v1.8"
    v13 = release.load(release.bundled().parent / "v1.3")
    assert v13.inside_package
    assert v13.release_name == "aromir/releases/v1.3"
    assert loaded.shipped.fitted_share == 0.85
    assert set(loaded.shipped.checks) == {
        "same_recipe",
        "pool_agreement",
        "holdouts_learnt",
        "early_stopping",
        "benzene",
    }
    held_out = {s for smiles in loaded.measurement.held_out_smiles.values() for s in smiles}
    assert held_out <= set(loaded.training.trained_smiles)
    assert set(loaded.measurement.trained_smiles) <= set(loaded.training.trained_smiles)


def test_v15_binds_its_invariance_record_by_content_and_v14_does_not() -> None:
    v15 = release.load(release.bundled().parent / "v1.5").shipped
    v14 = release.load(release.bundled().parent / "v1.4").shipped
    assert v15 is not None
    assert v14 is not None
    assert (v15.record_format, v14.record_format) == (2, 1)
    assert release.INVARIANCE_FILE in v15.record_sha256
    assert release.INVARIANCE_FILE not in v14.record_sha256


def test_an_invariance_record_changed_after_v15_was_written_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "v1.5"
    shutil.copytree(release.bundled().parent / "v1.5", folder)
    path = folder / release.INVARIANCE_FILE
    record = json.loads(path.read_text(encoding="utf-8"))
    record["source"] += " (edited)"
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    with pytest.raises(RefusedError, match=r"invariance\.json is not the record release\.json"):
        release.load(folder)
    path.unlink()
    with pytest.raises(RefusedError, match=r"invariance\.json, which release\.json binds by hash"):
        release.load(folder)


def test_the_bundled_release_networks_have_no_error_of_their_own(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "a").mkdir()
    assert cli.main(["evaluate", str(tmp_path)]) == cli.EXIT_REFUSED
    assert "their error there is no measurement" in capsys.readouterr().err


def test_v14s_caveats_count_the_molecules_with_a_ch_oop_band() -> None:
    caveats = release.load(release.bundled().parent / "v1.4").evaluation.caveats()
    assert any(
        caveat.startswith("'CH-oop' is within the licence line on test set (a) at ")
        and "on 5 of the test set's 8 molecules (the others have no 'CH-oop' band): " in caveat
        for caveat in caveats
    )


def test_v15s_one_caveat_is_other_on_test_set_a() -> None:
    caveats = release.load(release.bundled().parent / "v1.5").evaluation.caveats()
    assert len(caveats) == 1
    assert caveats[0].startswith(
        "'other' is within the licence line on test set (a) at 2.33 cm⁻¹, on 8 molecules"
    )


def test_v18s_one_caveat_is_other_on_test_set_a() -> None:
    caveats = release.load(release.bundled()).evaluation.caveats()
    assert len(caveats) == 1
    assert caveats[0].startswith(
        "'other' is within the licence line on test set (a) at 2.36 cm⁻¹, on 8 molecules"
    )


def test_the_evaluation_record_is_the_measurement_that_ships_beside_it() -> None:
    folder = release.bundled()
    measured = json.loads((folder / release.MEASURED_FILE).read_text(encoding="utf-8"))
    recorded = release.load(folder).evaluation.model_dump(mode="json")
    for field, table in release.record_tables(measured).items():
        assert recorded[field] == table
    for name, holdout in measured.items():
        assert recorded["holdouts"][name]["n_molecules"] == holdout["n_molecules"]


@pytest.mark.parametrize("version", ["1.3", "1.4", "1.5", "1.8"])
def test_every_smiles_a_shipped_release_lists_is_in_the_form_admission_writes(
    version: str,
) -> None:
    # The loader reads the lists as the running RDKit writes them. Standardising a shipped
    # entry leaves the molecule as it is, and no two entries of a list become one: the
    # counts the card states are the record's on every RDKit the bounds allow.
    folder = release.bundled().parent / f"v{version}"
    listed = []
    for name in (release.TRAINING_FILE, release.MEASUREMENT_FILE):
        if not (folder / name).is_file():
            continue
        record = json.loads((folder / name).read_text(encoding="utf-8"))
        lists = [record["trained_smiles"], *record["held_out_smiles"].values()]
        lists += [record.get("cation_parent_smiles") or []]
        loaded = release.Training.model_validate(record)
        read = [loaded.trained_smiles, *loaded.held_out_smiles.values()]
        read += [loaded.cation_parent_smiles or []]
        for stored, standard in zip(lists, read, strict=True):
            assert len(set(standard)) == len(set(stored))
            assert standard == [str(Chem.MolToSmiles(Chem.MolFromSmiles(s))) for s in stored]
        listed += [s for smiles in lists for s in smiles]
    assert len(listed) > 700
    # The 'seen' look-up's second key must name one entry: no two molecules share one.
    distinct = set(listed)
    keys = {admission.fixed_h_key(s) for s in distinct}
    assert None not in keys
    assert len(keys) == len(distinct)


def test_a_mapped_writing_of_a_trained_molecule_is_said_to_be_trained() -> None:
    loaded = release.load(release.bundled())
    admitted = admission.admit(admission.read("[cH:1]1ccccc1"))
    seen = certificate.acquaintance(admitted.smiles, loaded.training, loaded.measurement)
    assert seen == certificate.RELEASE_TRAINED


def test_a_certificate_names_the_bundled_release_and_its_weights() -> None:
    loaded = release.load(release.bundled())
    benzene = geometry.start_from_smiles("c1ccccc1")
    low = lowlevel.LowLevel(
        energy=-232.0,
        hessian=random_hessian(benzene.n_atoms, seed=0),
        polar_tensor=np.random.default_rng(1).normal(size=(3, 3 * benzene.n_atoms)),
        refinement=response.Refinement(1e-9, 1e-9, 0, 0),
        sum_rule_violation=1e-7,
        seconds=1.0,
    )
    admitted = admission.admit(admission.read("c1ccccc1"))
    corrections = loaded.corrections(benzene, low.hessian)
    record = certificate.build(
        admitted, benzene, low, corrections, loaded, anharmonic=anharmonic_step.OFF
    )
    assert loaded.shipped is not None
    assert record["network"]["tensor_sha256"] == loaded.shipped.seed_sha256
    assert record["network"]["release"] == "aromir/releases/v1.8"
    assert record["network"]["inside_package"] is True
    text = certificate.to_markdown(record)
    assert "record 1.8, `aromir/releases/v1.8` (inside the package); the seeds'" in text
    named = f"c1ccccc1: the infrared spectrum of the ΔH network of aromir {aromir.__version__} ("
    assert record["statement"].startswith(named)
    assert "v1.8" not in record["statement"]
    assert "## Spectrum, band by band (seeds 0, 1, 2)\n" in text
    assert str(release.bundled().parent) not in json.dumps(record) + text
    for sha256 in loaded.shipped.seed_sha256.values():
        assert f"`{sha256}`" in text


def test_only_the_network_aromir_uses_by_itself_carries_its_version() -> None:
    own = release.load(release.bundled())
    assert own.reader_name == f"the ΔH network of aromir {aromir.__version__}"
    earlier = release.load(release.bundled().parent / "v1.5")
    assert earlier.reader_name == "another ΔH network in the package, record 1.5"


def test_a_copy_of_the_bundled_folder_is_not_the_packages_network(tmp_path: Path) -> None:
    copy = tmp_path / "v1.8"
    shutil.copytree(release.bundled(), copy)
    assert release.load(copy).reader_name == "a ΔH network from outside the package, record 1.8"


def test_the_help_names_the_packages_version_not_the_networks_record() -> None:
    assert f"the network of aromir {aromir.__version__}, inside the package" in cli.RELEASE_HELP
    assert release.BUNDLED_VERSION not in cli.RELEASE_HELP.replace(aromir.__version__, "")
