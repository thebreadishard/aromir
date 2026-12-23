# aromir

Infrared spectra of aromatic molecules: a cheap DFT Hessian, a learned correction to it,
and a certificate that says how far each band can be trusted.

> **Status: pre-alpha (0.1.0.dev0).** The whole chain is in the package: the low level,
> the network, the corrected spectrum and its certificate. Each step is tested on its
> own; the test suite does not run the full chain (a real molecule takes minutes of
> quantum chemistry). The full chain has been run by hand with an earlier network on benzene,
> benzonitrile, a methoxypicoline and 3-vinylfuran (16 November 2026; the records are
> in `probes/results_m1` of thebreadishard/udacity-capstone-plan). The trained
> weights ship inside the package. Positions are anharmonic where
> the anharmonic step applies, and that step is carried without a licence; see
> [the anharmonic step's programs](#the-anharmonic-steps-programs).

## The idea

A harmonic infrared spectrum needs a Hessian (band positions) and dipole derivatives
(band heights). An accurate Hessian is expensive, and a cheap one puts bands tens of
cm⁻¹ away from where they belong. aromir computes the cheap one, B3LYP/6-31G*, and
corrects it with a neural network trained on the difference to ωB97X/6-31G*, a more
expensive functional (the "DFT proxy" of the model card: the level the network is taught
to reach, standing in for a still better one that is too expensive to train on):

```
SMILES or xyz
  → atom order from the bond graph, start geometry (RDKit)
  → geometry optimisation                       (pyscf + geomeTRIC)
  → analytic Hessian and dipole derivatives     (pyscf)
  → the molecule averaged over its symmetries   (where the release's recipe says so)
  → ΔH, the learned correction to the Hessian   (the network inside the package)
  → band positions and heights
  → certificate: what each band rests on
```

**What the numbers mean.** A corrected position aims at the harmonic position
ωB97X/6-31G* would give, not at a measured spectrum, and every error aromir prints is
against that calculation. Measured bands lie, for nearly all modes, below harmonic ones,
by most for the CH stretches (the scaled baseline's factors say as much: 0.960 above
2500 cm⁻¹, 0.979 below 1111 cm⁻¹). aromir adds that shift with its anharmonic step,
whose error is measured but carries no licence: the licence is on ω. The scaled B3LYP position
printed beside each band is the conventional estimate of a measured position, and is
there as the baseline; band heights are computed on the corrected modes with B3LYP's
dipole derivatives, which are not corrected, and carry no error bar. The errors are
measured on two test sets of molecules the networks the error is measured on never saw:
*test set (a): unseen molecules*, molecules set aside before any network was trained, and
*test set (b): held-out scaffolds*, the substituted molecules of two ring scaffolds,
fluorene and fluoranthene, set aside as a whole (the model card says what the training
set holds of them). In code and records these are the hold-outs: never trained on in
any form — a twin or another charge state included. A band is
*licensed* — a word for "passes the accuracy test", not the software licence — when its
family's error is at most the release's line (3 cm⁻¹ for every shipped release) on both test sets,
and the band meets the other conditions listed under
[What works today](#what-works-today).

aromir accepts neutral, closed-shell aromatic molecules of H, C, N, O, P and S, the scope the
project agreed on, and of those the elements its networks were trained on: the shipped
networks have seen no phosphorus, so `aromir check` and `aromir spectrum` refuse a molecule
with phosphorus until networks trained on it ship (`aromir baseline`, which uses no network,
computes it). The network's training corpus also holds F and Cl molecules and the radical
cations of 50 molecules; aromir does not answer for fluorine
or chlorine and refuses them. A molecule outside that domain is refused with the reasons,
not answered badly:
so is an isotope label, a SMILES with anything after it, and, for `aromir spectrum`, a
molecule smaller or larger than the training molecules unless
`--outside-training-sizes` asks for it. `aromir check` runs every gate `aromir spectrum`
sets before its quantum chemistry, the release's and the anharmonic step's programs
included (`--no-anharmonic` without them), and computes nothing else. The command's exit code is 0 for a result, 2
for a refusal, 1 for a failure, and 3 for a corrected spectrum that was written but
holds an imaginary band (a band named a flat coordinate, see below, is no band position
and does not count there). A failure is one line; with `AROMIR_TRACEBACK=1` in the
environment an unforeseen one keeps its traceback, for a bug report.

## What works today

`aromir baseline` runs the pipeline up to and including the low level and writes the
B3LYP harmonic spectrum, with the conventional scaled-B3LYP positions beside it (the
three scale factors of Bauschlicher et al. 2018 for B3LYP/6-31G*). That
scaled spectrum is the baseline the certificate prints beside every corrected band.

```console
$ aromir check "c1ccc2ccccc2c1" --no-anharmonic
admitted: c1ccc2ccccc2c1 (C10H8, 18 atoms)

$ aromir baseline "c1ccccc1" --out results/benzene --threads 4
```

The result folder holds `geometry.json` (the optimised geometry), `lowlevel.npz` (the
Hessian and the polar tensor), `baseline.json` (bands, checks and provenance) and
`pyscf.log` (the quantum-chemistry log, written as the calculation runs).

`aromir spectrum` adds the learned correction and the certificate, with the network that
ships inside the package (in `src/aromir/releases/v1.8`, with its
[model card](src/aromir/releases/v1.8/MODEL_CARD.md)):

```console
$ aromir spectrum "c1ccccc1" --out results/benzene
```

aromir has one version number, the package's: the certificate and the model card call
this network the ΔH network of that version. The number in a release folder's name
(`v1.8`) is the network's record number. It says which weights, it stands in the record
files and in the certificate's network line beside the tensor hashes, and the sections
below use it to tell the networks in `src/aromir/releases` apart: `v1.8` is the one aromir
uses by itself, `v1.5`, `v1.4` and `v1.3` are earlier ones, kept for `--release`.

`--release <folder>` names another release. A release is a folder with one weight file
and recipe per seed, `evaluation.json` (the
version's measured error per mode family and test set), `training.json` (the elements,
sizes and molecules it was trained on) and, where it was measured, `invariance.json`
(how far the answer moves when the same molecule is turned, mirrored or listed in
another atom order).

A version can be a pair of networks trained on one recipe. Its *measurement networks* are
trained without the test sets' molecules, and every error and the licence are read on them;
its *release networks* are trained on the labelled entries of their training pool, the
test sets' molecules included, and are what the folder ships. v1.4, v1.5 and v1.8 are such pairs. Such a folder holds the release networks'
seeds and `training.json`, the measurement networks' training record as
`measurement.json`, and `release.json`: the hashes of the shipped seeds' tensor files
(a folder whose seeds are other ones is refused), the SHA-256 of the content of the
records beside it — four for v1.4, five for v1.5 and v1.8, whose `invariance.json` is among them (the content as Python's JSON reader gives it, so 1 and 1.0 differ; a
record changed afterwards is refused: a guard against an accidental
change, not a signature, and `release.json`'s own fields are bound by nothing), the
checkpoints of both kinds by hash and the
checks the release networks passed before they were shipped (the same recipe, agreement
with the measurement networks on the pool, the test sets learnt, early stopping off the
cap, and benzene by name). The certificate and the card say in one sentence that the
spectrum is made by the release networks and that its error bars are the measurement
networks', and a molecule the release networks trained on is said to be in their
training data, where the error bar is not its out-of-sample error.

The result folder then also holds
`correction.npz` (each seed's ΔH and their mean) and the certificate, as
`certificate.json` and `certificate.md`. The certificate lists every band with

- its corrected position and height, and how far the seeds disagree about the position;
- the uncorrected B3LYP band that moves most like it, plain and scaled;
- its family (CH-stretch; CH-oop, a CH out-of-plane bend; ring-ip, a ring in-plane mode;
  or other: the evaluation's names for rules on a
  mode's position and motion, which the certificate spells out) and the error measured
  for that family on molecules the network never saw (for release networks: that the
  measurement networks never saw);
- whether the band is licensed: the family's error is within the licence line on both
  test sets, the molecule lies inside the training sizes and the training chemistry (no
  charged atom of a kind and no ring of aromatic atoms of a size the release's training
  molecules lack: with v1.4, v1.5 and v1.8, whose charged training molecules are nitro compounds and one
  N-oxide and whose rings of aromatic atoms have 4 to 7 atoms, a zwitterion, an azide or
  a sulfoxide is printed, named as outside it, and not licensed), its low-level mode is real, the band is real for the seeds'
  mean and for every seed, the band's own position moved by no more than the licence line
  when this molecule was turned, mirrored or listed in another atom order, and a CH-stretch
  or CH-oop band moves carbon-bound
  hydrogens (an O–H stretch
  falls under the CH-stretch rule and is not licensed), with the reason where it is not;
- its own spread: how far its position lay from print in those presentations, and which one moved it
  most;

and says whether the molecule lies inside the sizes the network was trained on, whether
the network has seen it, and what the measured error does not cover: how far the
positions move when the same molecule is turned, mirrored or listed in another atom
order. Nothing it states about the network is typed into the
package: every number comes from the release's records.

The error printed for a family is the error of the corrected band positions of the seeds'
mean against the reference, on molecules the networks never trained on: for v1.3 the error
of what aromir delivers, for v1.4, v1.5 and v1.8 that of their measurement networks, the error bar of what
their release networks deliver. `aromir evaluate <folder>` measures it for a release on a folder of test-set
molecules with stored Hessians (the format is in `aromir.evaluation`), together with the
first-order error of each seed that a training run reports, which is a different and
larger number. It refuses release networks, which trained on the test sets: v1.8's errors
were measured with it on the version's measurement networks (whose weights are not
shipped), and agree to 0.005 cm⁻¹ with a second read by aromir's code on the training
project's stored Hessians in the same atom order and to 0.01 cm⁻¹ with the training
project's own read in its corpus atom order (v1.5, whose network was not order-free:
0.02). For v1.8 all four families are within the licence line; on test set (a), of eight
molecules, the resampling interval of 'other' crosses it (so on v1.5; v1.4: CH-oop and
'other'), and the card and the certificate say what that is worth.

The licence also reads how far the same molecule's positions move when it is turned,
mirrored or listed in another order, measured on the molecule itself (`aromir.own_spread`):
the networks correct it again in other presentations — 8 random rotations, the mirror
image and a rotated mirror image, swaps of atoms its bond graph cannot tell apart (every
one where there are at most 12; of more, 12 symmetries of the heavy-atom skeleton and 6
exchanges of hydrogens on their own atoms) and 4 random listings of its atoms put into
aromir's canonical order — and every band is paired with itself by its motion; two bands
whose motion a presentation shares out anew are also compared as a pair, and each takes
the larger of the two distances. A band's spread is the
furthest its position lay from the printed one in any presentation: its distance from the
printed presentation, not the range between presentations, and a sample, not a bound. A
band whose spread, unrounded, is more than the licence line is not licensed; its corrected
position is printed all the same, with the spread and the presentation that gave it.
Where the check cannot run, or the networks cannot correct one presentation, no band is
licensed and the certificate says which. `certificate.json` records every presentation
tried (a rotation's matrix, an order's atoms), the seed and the RDKit version, which
decides how a listing's ties fall. It runs no quantum chemistry: about half a second per
presentation on a laptop for a molecule of 27 atoms, some 12 seconds for 21 of them. A
release's `invariance.json` records the same kind of spread on a few fixed molecules
(v1.8: up to 0.07 cm⁻¹ between listings of one geometry and 0.00 under a rotation or the
mirror image; v1.5: up to 7.39 cm⁻¹ with a linear group, a nitrile or an alkyne, whose
angle it measures against a fixed axis in space, and 2.61 without); the card and the certificate
state it as context, and it decides no licence: a molecule outside those few can move
further, and one with a linear group can move less. On v1.8 no band of the molecules
`tests/test_own_spread.py` measures moves by more than 0.36 cm⁻¹ (benzene; the others by
less than 0.005), and every band but 9-methylanthracene's methyl torsion is licensed. On
v1.5 diphenyl ether, which has no
linear group, moves a band by 5.88 cm⁻¹, more than the record's 2.61, and 4 of its 63
bands are not licensed; benzonitrile, which has one, moves by 4.51 at most, and 32 of its
33 bands are licensed. On v1.4 the two moved by 1.40 and 2.78 with every band licensed,
and 9-methylanthracene's methyl torsion by 9.95 under a swap of its equivalent atoms; on
v1.5 no band of 9-methylanthracene moves by more than 1.20, and 74 of its 75 bands are
licensed, as on v1.4.

`aromir card` writes the release's model card the same way: what
the network is, what it was trained on, its measured error per family, and where it
stops being known.

Three checks and a repair guard every result:

- **The optimised geometry is the molecule admitted.** Its bonds, perceived from the
  interatomic distances, must be those of the admitted SMILES; a proton that moved (a
  gas-phase zwitterion becomes its neutral acid), a ring that opened or two atoms that
  joined end the run before the Hessian, with the bonds named and the geometry kept.
- **The geometry is a minimum.** A geometry with an imaginary mode has no harmonic
  spectrum. aromir steps along the mode once and optimises again, which costs the
  optimisation and the Hessian a second time; if an imaginary mode remains, no spectrum
  is written, and the geometries and the Hessians stay in the folder.
- **The dipole derivatives satisfy their own equations.** pyscf's response solver can
  stop early ([pyscf#2702](https://github.com/pyscf/pyscf/issues/2702)), which a Hessian
  barely feels and a band height does. aromir checks the response against the
  coupled-perturbed equations, corrects it, and refuses the result if the residual stays
  above 1e-6 or the translation sum rule is violated by more than 5e-4 e.
- **Soft modes are measured.** pyscf's analytic DFT Hessian leaves out the response of
  the integration grid, which can move a mode below 20 cm⁻¹ by several cm⁻¹ or make it
  imaginary. For those modes aromir replaces the Hessian's columns by central
  differences of gradients that include the grid's response. Whether the geometry is a
  minimum is read from the measured Hessian, and the positions are printed from it. A
  network must be given what it was trained on, so a release trained on analytic
  Hessians (v1.3) reads the analytic one; its correction is added to the measured one.

Each step is saved when it ends: `geometry.json`, then `lowlevel.npz`, each naming the
run that made it, with `run.json` recording what was asked and the aromir version that
started the run. After a step off a saddle point the saddle's two files are kept as
`saddle_point_geometry.json` and `saddle_point_lowlevel.npz`. A run that fails after
hours of quantum chemistry, or is stopped, is taken up by the same command into the same
folder; an optimisation is taken up at its last gradient (`optimisation_progress.json`).
Only the version that started a run takes it up: another one refuses the folder and
names both.

A molecule with a nearly free torsion can have no minimum the optimiser's displacement
criterion accepts, or none at all at this level. aromir then says what it did instead
of ending without a spectrum: a geometry that meets geomeTRIC's tight thresholds for the
energy and the forces but not, in 100 steps, the one for the displacement is named so
on the certificate with the last step's numbers, and a band whose low-level mode is
still imaginary and softer than 20 cm⁻¹ after one step off the saddle point is printed
as a flat coordinate — no band position, never licensed.

## The network

`aromir.network` holds the ΔH network: the internal coordinates and the pair pattern it
predicts on, the equivariant encoder, the pair head, and weights stored as safetensors
with a JSON recipe. It is a rewrite of the code the weights are trained with, and
regression pins hold the two to the same output: 16 molecule-and-configuration pairs
agree to 3e-7 relative in ΔH, with every integer input identical.

The encoder follows PaiNN: K. T. Schütt, O. T. Unke and M. Gastegger, "Equivariant message
passing for the prediction of tensorial properties and molecular spectra", Proceedings of
the 38th International Conference on Machine Learning, PMLR 139, 9377–9388 (2021),
<https://proceedings.mlr.press/v139/schutt21a.html>. From the paper it takes the scalar
and vector features per atom and the two halves of an interaction: the message from the
neighbouring atoms through a filter, and the update that mixes the vectors and feeds their
norms and scalar products back into the scalars. The main differences: the filter reads the
low-level Hessian of each atom pair as rotation-invariant scalars beside the distance, and
an atom starts from its element and the invariants of its own Hessian block; and the
read-out is the pair head described above, an entry of ΔF per pair of internal
coordinates, where the paper reads properties out per atom.

The correction is symmetric and free of translations by construction. It is free of
rotations and turns with the molecule where the internal coordinates hold no linear
angle; the tests check that on biphenyl with random networks. A nitrile or an alkyne
has linear angles, which releases v1.3 to v1.5 measure against a fixed axis in space:
when three such molecules were turned, release v1.3 moved their bands by up to 5.34 cm⁻¹,
v1.4 by up to 11.20 cm⁻¹ and v1.5 by up to 7.39 cm⁻¹ (diphenylacetylene, measured by
`scripts/measure_invariance.py`); v1.8 measures them in the molecule's own frame and moved
none. Each release's model card and every certificate state the measured spreads. With
the `canonical_spatial` angle choice (atoms the bond graph cannot tell apart are told
apart by their distances to the others), `cos`-encoded dihedrals and every molecule
averaged over its symmetries before the network reads it (`aromir.symmetry`), the network
gives one answer for every atom order of a molecule, up to the molecule's own symmetries;
each seed's correction is then averaged over those symmetries too, so the printed answer
is the same for every listing and degenerate modes print as one band.
Release v1.8 is trained so, and `scripts/invariance_gate.py` passes it: on eleven
registered molecules, every rotation, mirror image and swap of equivalent atoms (another
listing, put into canonical order, is one of these) gives the same inputs, or those of a
symmetry image, and the same bands to 0.01 cm⁻¹.
v1.3, v1.4 and v1.5 were not trained with those settings.

A checkpoint of the training code becomes weight files with

```console
$ python -m aromir.network.convert checkpoint.pt weights/ v1.3-seed0 --network-version 1.3
```

## Install

Linux and macOS are tested in CI. Native Windows is not: there the two commands below
install aromir with pyscf's Windows wheel (pyscf 2.15.0 on Python 3.14, 18 November 2026,
where water's B3LYP/6-31G* energy and frequencies equal Linux's in every printed digit), but
no full `aromir spectrum` has been checked there, so WSL 2 (Ubuntu 26.04 was used) is the
tested route on Windows. On Windows, make the environment in a short folder (for example
`C:\Users\<you>\aromir`): torch's files have paths longer than Windows' default limit of 260
characters, and in a deep folder its installation fails. pyscf's macOS wheels run on one
thread, whatever `--threads` says.

```console
$ pip install torch --index-url https://download.pytorch.org/whl/cpu   # every platform; see below
$ pip install git+https://github.com/thebreadishard/aromir
```

The network runs on the CPU. On Linux, PyPI's default torch wheel bundles CUDA (a few
GB); installing the CPU wheel first, as above, avoids it. The second command needs git
and builds the package with hatchling, which pip fetches from PyPI; everything aromir
imports is declared and installed with it, and the weights of the bundled release are
inside the package.

The tests run on Linux and macOS with RDKit 2026.9, geomeTRIC 1.1, pyscf 2.15.0 (2.15.1
cannot be installed on Apple silicon yet, so the bound is 2.15.0 itself) and torch
2.15 (2.14 on the development machine); on Python 3.12 and 3.13 with numpy 2.5 and scipy
1.18, on Python 3.11 with numpy 2.4 and scipy 1.17, the last series that support it. The
upper bounds in `pyproject.toml` are those series; the lower bounds are not tested, except
RDKit's: a job in CI loads both releases, admits molecules and checks the atom-order
pins with RDKit 2024.9.1, the lowest allowed, and with the newest 2026.9 (older RDKit
series are built against numpy 1 and are not allowed). RDKit
decides the atom order and geomeTRIC the internal coordinates, and the releases' answers
depend on both, so a newer series of either is allowed only after the pins in
`tests/test_order_pins.py` pass with it. Those pins hold seven molecules' internal
coordinates atom by atom; they are no proof for a molecule that is not among them. The
versions are what pip chose in CI on 16 November 2026, not pins; each CI job lists its own.

### The anharmonic step's programs

`aromir spectrum` prints each band at ν = ω + Δ_anh: the corrected harmonic position plus
an anharmonic shift learned from a GFN2-xTB force field (the model x2*). The force field
needs two programs that are not aromir's dependencies and that pip does not install:
[xtb](https://github.com/grimme-lab/xtb) 6.7.1, which finds the GFN2-xTB minimum, and
[dxtb](https://github.com/grimme-lab/dxtb) 0.4.0, which computes the Hessians there and
at ±0.10 reduced displacements along every mode. dxtb runs in its own Python, so its torch
and numpy need not be aromir's:

```console
$ conda create -n xtb -c conda-forge xtb=6.7.1
$ conda create -n dxtb -c conda-forge python=3.12 && conda run -n dxtb pip install dxtb==0.4.0
$ export AROMIR_XTB="$(conda run -n xtb which xtb)"           # or xtb on the path
$ export AROMIR_DXTB_PYTHON="$(conda run -n dxtb which python)"
$ aromir check "c1ccccc1"     # names both programs' versions when the step will run
```

dxtb's Python is started isolated (`python -I`), so a dxtb it finds only through
`PYTHONPATH` or a `--user` installation is not found: install dxtb into that Python's own
environment. Without the programs `aromir check` and `aromir spectrum` refuse before any
computation and name `--no-anharmonic`, which prints harmonic positions instead.
`--anharmonic-processes` (default 2) sets how many Hessians are computed at once; the
threads are shared among them, and xtb's optimisation uses them all. The step's minimum,
displacements and Hessians are saved in the result folder, so a stopped run takes up where
it was; a saved part from another start geometry or another version of xtb or dxtb stops
the run instead of being mixed in. A molecule the step cannot serve (an element outside the anharmonic
model's training molecules, an imaginary xtb mode, a force field whose two routes disagree)
keeps its harmonic positions, and the certificate says why.

## Develop

```console
$ git clone https://github.com/thebreadishard/aromir && cd aromir
$ pip install -e ".[dev]"
$ pre-commit install
$ pytest                      # everything, including seconds of quantum chemistry on water
$ pytest -m "not quantum"     # the linear algebra and the chemistry-free checks only
$ ruff check . && ruff format --check . && mypy
```

[CONTRIBUTING.md](CONTRIBUTING.md) states the rules the code is held to.

## Roadmap

| version | what it adds |
|---|---|
| 0.1 (this version) | the network's trained weights as a release, and its model card; anharmonic band positions, a learned shift per band from a GFN2-xTB force field with its measured error, carried without a licence |
| 1.0 | an answer that does not depend on the atom order, the training code, releases on PyPI and conda-forge |

Open, not scheduled: the weights on the Hugging Face Hub as well, with a revision-pinned
download for machines that install aromir without the weights (parked on 18 November
2026). Until then the weights ship only inside the package, and nothing in it refers to
the Hub.

## Licence

Code: [MIT](LICENSE). The weights and records of a network release
(`src/aromir/releases/`): [CC BY 4.0](src/aromir/releases/LICENSE.md).
