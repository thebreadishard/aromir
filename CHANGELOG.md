# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions
follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `aromir.bands`: a mode's band and the kind the band belongs to, beside the four families
  and without changing them. A band is named by the atoms that move — which hydrogens,
  whether one class of bond takes most of the change of bond lengths, how much points out of the nearest
  plane — so a C=O stretch, a nitrile stretch and an N–H stretch are told apart, and a
  twisted molecule or one with a methyl group keeps its C–H out-of-plane bends: the stored
  biphenyl has ten by this rule and none by the family rule. Five kinds, seventeen bands
  with the rest; a C–H wag and a ring pucker mix, so the border between those two bands is
  soft, and both are of the kind out of plane. `bands.out_of_plane` returns the share a
  mode has out of plane, for counting the modes near one half. Nothing reads the bands
  yet — the evaluation and the certificate still go by family.
- Phosphorus is in the agreed scope (H, C, N, O, P, S) and is a network input by the
  networks' recipe: the primitive setting `phosphorus` adds an element slot for P to each
  half of a pair's features. Networks without the setting, the bundled ones among them,
  read exactly what they read before, have no such slot, and refuse a molecule with
  phosphorus before anything is computed, since their training set holds none. The
  package knows the element (mass, covalent radius 1.07 Å, the xtb worker's atomic
  number); the anharmonic step still leaves a molecule with phosphorus uncorrected and
  says so, as its model was trained without it.
- Networks whose error has not been measured yet can be loaded and measured:
  `release.load_unmeasured` reads a folder of seeds with `training.json` and no
  `evaluation.json`, and `evaluation.measure` measures them on a folder of test sets
  against a stated line. Until now a folder loaded only with an evaluation record, which
  for a new set of networks exists only after the measurement. This is the Python
  interface; `evaluation.evaluate` and the command `aromir evaluate` are unchanged and take
  a release.
- The anharmonic step (`aromir.anharmonic`): each band is printed at ν = ω + Δ_anh, the
  corrected harmonic position plus an anharmonic shift. The shift comes from a GFN2-xTB
  quartic force field (the xtb program's minimum, dxtb's Hessians by central differences of
  its forces at ±0.10 reduced displacements), GVPT2 with Fermi polyads, and the learned
  model x2*, carried to the corrected modes one to one or, for modes that mix, set to set.
  It is the training project's module 08 step 6, ported: on module 08's own Hessians of
  benzene and benzonitrile every mode's step and every printed band agree to 1e-6 cm⁻¹.
  The step is carried without a licence, with the training project's bars (CH stretch
  9.15 cm⁻¹, pooled over 39 molecules; ring in-plane 3.37, CH out-of-plane 8.38, other
  3.84), and the certificate says so in its own sentence before the licence, which stays on
  the harmonic positions ω. The certificate's table gains the position, the harmonic ω and
  Δ_anh with its bar; `certificate.json` gains `positions` and `anharmonic`.
- `--no-anharmonic` (check, spectrum) and `--anharmonic-processes` (spectrum). The step is
  on by default; without xtb and dxtb (`AROMIR_XTB`, `AROMIR_DXTB_PYTHON`) `aromir check`
  and `aromir spectrum` refuse before any computation. `aromir check` names the programs
  when the step will run. The model card says the network's positions are harmonic and
  that `aromir spectrum` adds the step.
- `src/aromir/anharmonic/_fermi_solver.py`: pyVPT2's polyad solver (BSD-3-Clause, upstream
  commit 1ccd185), vendored until pyVPT2 is released with it.
- The `canonical_spatial` angle choice (`aromir.network.primitives`): atoms the bond graph
  cannot tell apart are told apart by their distances to the others, refined until no class
  splits, so a molecule's internal coordinates do not depend on how its atoms are listed,
  up to its own symmetries. The training project's orders of three stored molecules are
  pinned.
- `aromir.symmetry`: a molecule averaged over its symmetries (permutations of like atoms
  that keep every distance to 0.003 bohr, with the orthogonal map that carries the molecule
  onto itself; a planar molecule also by its plane's reflection), the geometry until it no
  longer moves, then the Hessian and the polar tensor over the same maps. `aromir spectrum`
  runs it between the low level and the network where the release's recipe says so
  (`InputSettings.symmetrized_at_bohr`, from the training checkpoint's `symmetrize`), records
  it in the computation record, and prints the averaged molecule's spectrum; a release whose
  seeds read molecules both ways is refused, and so is a recipe at another tolerance.
- `scripts/invariance_gate.py` judges a release whose networks read symmetrized molecules
  on each molecule's symmetric copy, and accepts a presentation whose inputs are the copy's
  under one of its symmetries (`image`), as the training project's gate does.
- Release networks beside measurement networks: a release folder may ship networks trained
  on their whole training pool, hold-outs included, with `release.json` (the shipped
  seeds' tensor hashes, the checkpoints of both kinds by hash and the release checks, all
  passed) and `measurement.json` (the training record of the measurement networks its
  errors belong to). Such a folder is refused when one record comes without the other, a
  check failed, the seeds are not the ones `release.json` names, the release networks lack
  a molecule the measurement networks trained on or a hold-out molecule, or they list
  hold-outs; or when the two training records give another domain (elements, sizes, the
  soft-mode repair, the cation test, cations the release lacks), `release.json` counts
  fewer entries than the molecules and cations it trained on, names other checks than the
  five, or names measurement checkpoints the evaluation's sources do not, or a record is
  not the one `release.json` binds by the SHA-256 of its content (a guard against an
  accidental change; `release.json`'s own fields are not bound). The certificate and the card
  say which networks made the spectrum and which ones the error bars are of; a molecule in
  the release networks' training data is said to be there; a neutral molecule whose
  radical cation the networks trained on, but not the molecule itself, gets the measured
  cation test as a clause. `aromir evaluate` refuses release networks.
- Network v1.4 ships inside the package as its release networks (1132 labelled entries:
  1078 distinct neutral molecules and the radical cations of 50), with the errors and
  licence of its measurement networks, measured with `aromir evaluate`; v1.3's folder stays
  in the package for `--release`.
- The evaluation record's format 3: each family's band error counts the hold-out molecules
  that have a band of the family, and a caveat says "on 5 of the hold-out's 8 molecules"
  where it said "on 8". A record of format 2 is refused with the reason; v1.3's and
  v1.4's records are measured again with `aromir evaluate` (every number unchanged).
- The loader refuses an evaluation record whose rms lies outside its own resampling
  interval, whose share of resamples within the line contradicts the interval, that counts
  more molecules with a band than bands, or whose tables or hold-out sizes differ from the
  `measured.json` beside it.
- v1.4 ships `invariance.json`, measured on its release networks by
  `scripts/measure_invariance.py` with v1.3's molecules and trials (the script gives v1.3's
  record to the last digit): with / without a nitrile or an alkyne, 11.20 / 0.00 cm⁻¹ under
  a rotation, 4.46 / 2.67 cm⁻¹ for the mirror image, 11.03 / 2.85 cm⁻¹ between listings of
  one xyz geometry; the largest with a linear group is diphenylacetylene's. The certificate
  and the card state these numbers where they said "not measured for this release"; the
  card names the records `release.json` binds, which do not include `invariance.json`. The
  strict invariance xfails cover v1.4 beside v1.3, and each release's largest change on the
  stored molecules is pinned.

- Admission: a molecule is parsed from a SMILES or an xyz file and refused, with every
  reason, unless it is one neutral, closed-shell aromatic molecule of H, C, N, O and S;
  F and Cl, though in the training corpus, are refused as outside the agreed scope.
- A start geometry with the atoms ordered by the bond graph: one order for every SMILES
  of a molecule; atoms the graph cannot tell apart keep the order of an xyz file.
- Geometry optimisation at B3LYP/6-31G* with pyscf and geomeTRIC.
- The analytic B3LYP Hessian and the atomic polar tensor from one orbital response, with
  the response checked against its own equations and the polar tensor against the
  translation sum rule.
- Harmonic bands with double-harmonic intensities and the scaled-B3LYP baseline.
- The repair of soft modes: a Hessian's modes below 20 cm⁻¹ measured from gradients that
  include the grid's response, for the baseline and for a release trained that way.
- `aromir check` and `aromir baseline`.
- The ΔH network (`aromir.network`): its inputs, the model, weights as safetensors with
  a recipe, and the conversion of a training checkpoint.
- The family of every mode (CH stretch, CH out-of-plane, ring in-plane, other).
- A network release (seeds, measured errors, training set) and `aromir spectrum`: the
  corrected spectrum with each seed's ΔH and a certificate, in JSON and Markdown, that
  states each band's family, licence, measured error and spread over the seeds.
- `aromir card`: a release's model card, written from the release's own files.
- The trained weights of network v1.3 (three seeds) with their evaluation and training
  records and model card, inside the package under CC BY 4.0; `aromir spectrum` and
  `aromir card` use that release unless `--release` names another.

### Changed

- A reader meets one version number, the package's. The certificate's statement and the
  model card's title name the networks aromir uses by itself as "the ΔH network of aromir
  <version>"; any other folder is "another ΔH network in the package" or "a ΔH network
  from outside the package", with its record number. A network's own number (1.8 for the bundled one)
  is its record number: unchanged in the record files and the folders' names, and printed
  in the certificate's network line ("record 1.8", where it said "release v1.8") and the
  card's last line. The band table's heading no longer repeats it, the sentence on release
  networks no longer names it, and a cation test made with another recipe says "the recipe
  of network record 1.4". The help of `--release` names the package's version, and
  `aromir evaluate` refuses "the release networks of record 1.8". Text a record file
  holds is printed as it stands, so a note in `evaluation.json` can still say "v1.8".
  `certificate.json` keeps `network.version`. The four model
  cards are written again; the bundled one names the package's version, so `aromir card`
  writes it again when that version changes (CI compares them).
- `aromir evaluate`, `scripts/measure_invariance.py` and the certificate's own-spread check
  read a molecule as `aromir spectrum` prints it. Under networks that read symmetrized
  molecules the bands are those of the molecule averaged over its symmetries (in
  `evaluate` the reference Hessian is averaged over the same maps, as the trainer
  averages its references), and every presentation of the own-spread check is made of
  the molecule the networks were given (`Corrections.given_geometry`), not of the
  averaged one, which a second average could change. `evaluate` refuses a test set that
  holds a molecule outside the agreed scope, and a molecule whose computed or averaged low
  level has an imaginary mode. The errors v1.8 records were measured before this reading
  (on the stored molecule, with F and Cl molecules in test set b) and are measured again
  for 0.1.0.
- Under a release that reads symmetrized molecules, each seed's ΔH is averaged over the
  molecule's symmetry maps (`Release.corrections`; the maps on `NetworkInputs.symmetry_maps`),
  and the maps are completed to the group they generate (`symmetry.generated_group`).
  Degenerate modes now print as one band: benzene's pairs under v1.8 were up to 0.36 cm⁻¹
  apart. The release's error and invariance records predate this and are made again for
  0.1.0.
- Network v1.8 replaces v1.5 inside the package (`release.BUNDLED_VERSION`), again as its
  release networks (1253 labelled entries, those of v1.5) with the errors and licence of its
  measurement networks (1196 entries), measured with `aromir evaluate` on the same two test
  sets; v1.5, v1.4 and v1.3 stay in the package for `--release`. Its recipe reads every
  molecule averaged over its symmetries, on the `canonical_spatial` angle choice, dihedrals
  by their cosine, linear angles in the molecule's own frame and the sign carrier. The
  measurement networks' band error of the seeds' mean, in cm⁻¹, v1.5 → v1.8:

  | family | test set (a) | test set (b) |
  |---|---|---|
  | ring-ip | 1.11 → 0.76 [0.54–1.00] | 1.36 → 0.91 [0.80–1.01] |
  | CH-stretch | 0.84 → 0.85 [0.35–1.36] | 1.60 → 1.66 [1.37–1.94] |
  | CH-oop | 1.17 → 1.21 [0.79–1.66] | 1.00 → 0.85 [0.70–1.02] |
  | other | 2.33 → 2.36 [1.21–3.46] | 1.74 → 1.85 [1.61–2.09] |

  The interval is v1.8's. Ring-ip improves on both test sets and CH-oop on (b); CH-stretch
  and 'other' on (b) are slightly worse. All four families stay licensed; on test set (a)
  'other' is still on thin ground (13 % of the resamples above the line; v1.5: 8 %). The
  domain and the training chemistry are v1.5's, and the cation clause still states v1.4's
  measurement. v1.8 ships `invariance.json` (same molecules and trials): 0.00 cm⁻¹ under a
  rotation or the mirror image with and without a linear group (v1.5: 7.39 / 0.00 and
  2.69 / 1.09), 0.07 / 0.04 between listings of one xyz geometry (6.24 / 2.61); its largest
  changes on the stored molecules are pinned (turned benzonitrile and mirrored biphenyl
  0.00, listed biphenyl 0.0001 cm⁻¹), and the three cases that were expected to fail pass on
  v1.8. Of the molecules `tests/test_own_spread.py` measures, none moves a band by more than
  0.36 cm⁻¹ on v1.8 (benzene), and every band but 9-methylanthracene's methyl torsion is
  licensed. Its ΔH for 4-cyanobiphenyl is pinned for CI. The README and the shipped model
  card are v1.8's. aromir does not run the training project's anharmonic step, which is off
  by default there.
- Network v1.5 replaces v1.4 inside the package (`release.BUNDLED_VERSION`), again as its
  release networks (1253 labelled entries: 1203 neutral entries, which hold 1199 distinct
  molecules, and the radical cations of 50) with the errors and licence of its measurement networks, measured with
  `aromir evaluate` on v1.4's two test sets; v1.4 and v1.3 stay in the package for
  `--release`. The training project's search chose its recipe on a selection set of its own,
  and the recipe was promoted over v1.4 on those test sets; its measurement networks
  trained on 1196 entries, v1.4's on 1075. The measurement networks' band error of the
  seeds' mean, the error bar of what aromir prints, in cm⁻¹, v1.4 → v1.5:

  | family | test set (a) | test set (b) |
  |---|---|---|
  | ring-ip | 1.17 → 1.11 [0.74–1.52] | 1.22 → 1.36 [1.17–1.52] |
  | CH-stretch | 0.80 → 0.84 [0.37–1.33] | 1.67 → 1.60 [1.30–1.86] |
  | CH-oop | 1.88 → 1.17 [0.63–1.91] | 1.26 → 1.00 [0.73–1.26] |
  | other | 2.38 → 2.33 [1.22–3.26] | 2.10 → 1.74 [1.57–1.91] |

  Test set (a) has 8 molecules, (b) 40 (CH-oop bands: 5 and 8 of them). The interval is
  v1.5's, from resampling the test set's molecules. CH-oop on test set (a)
  and CH-oop and 'other' on test set (b) improve the most; ring-ip on test set (b) is
  worse. All four families stay licensed; on test set (a) only 'other' is still on thin
  ground (8 % of the resamples above the line), CH-oop no longer. The domain is v1.4's: the same elements, 8 to 40 atoms, the
  same training chemistry (nitro groups and an aromatic N-oxide as the only charged sites,
  rings of aromatic atoms of 4 to 7 atoms). The cation clause states v1.4's measurement,
  which was not repeated for v1.5, and the certificate says it was made with v1.4's recipe.
- A cation test may name the network version whose recipe it was made with
  (`recipe_version`), when it is not the version of the record that carries it; the
  certificate's clause then says "in a test made with v1.4's recipe". The version is
  numbers and dots; a record that names its own version there is refused.
- `release.json` has a record format: format 2 (`"record_format": 2`, from v1.5) binds
  `invariance.json` by the SHA-256 of its content beside the four records format 1 binds;
  a record without the field is format 1, so v1.4's loads unchanged. The model card names
  the records its format binds. `RECORDED_FILES` is now `RECORDED_FILES_BY_FORMAT`. An
  older aromir refuses a format-2 folder such as v1.5's: it does not know the field.
- A band's own spread withholds more licences on v1.5 than on v1.4 for some molecules and
  fewer for others. Of the molecules `tests/test_own_spread.py` measures, diphenyl ether
  moves a band by up to 5.88 cm⁻¹ (v1.4: 1.40) and 4 of its 63 bands are not licensed
  (v1.4: none), benzonitrile by 4.51 (2.78) with 32 of 33 licensed (33), and
  9-methylanthracene no band by more than 1.20 (its methyl torsion by 9.95 on v1.4), 74 of
  75 licensed on both; benzene and biphenyl move less.
  The tests' pins of these spreads stay on v1.4, which they were measured with.
- v1.5 ships its own `invariance.json` (`scripts/measure_invariance.py`, the same molecules
  and trials): with / without a nitrile or an alkyne, 7.39 / 0.00 cm⁻¹ under a rotation
  (v1.4: 11.20 / 0.00), 2.69 / 1.09 for the mirror image (4.46 / 2.67) and 6.24 / 2.61
  between listings of one xyz geometry (11.03 / 2.85). Its largest changes on the stored
  molecules are pinned beside v1.3's and v1.4's (turned benzonitrile 1.53, mirrored
  biphenyl 1.09, listed biphenyl 2.59 cm⁻¹), and so is its ΔH for 4-cyanobiphenyl, which
  CI checks on every platform. The README and the shipped model card are v1.5's.
- The certificate names the weights and the release it was made with: `certificate.json`
  records each seed's tensor SHA-256 by seed name (as `release.json` binds them) and the
  release, named without the machine's paths: `aromir/releases/v1.4` for a release inside
  the package (`inside_package`), the folder's name for any other; `certificate.md` says
  the same in one line under the band table.
- `invariance.json` names the tensor SHA-256 of each seed it was measured on
  (`tensor_sha256`, written by `scripts/measure_invariance.py`), and the loader refuses a
  record without it or of other weights than the seeds beside it, and a folder whose
  model card names `invariance.json` without the file. v1.3's and v1.4's records carry
  their seeds' hashes, added by the script's own code without measuring again (the spreads
  and sources are unchanged; the seeds have not changed since either was measured), and
  both cards say so. CONTRIBUTING says how the next release binds the record in
  `release.json`.
- RDKit's lower bound is 2024.9 (was 2023.9): older series are built against numpy 1
  and do not import under numpy 2, which the numpy bound allows. A job in CI runs the
  release loading, the admission tests and the atom-order pins on 2024.9.1 and on the
  newest 2026.9.
- A double bond that can have no E/Z configuration — one with a terminal atom, or with
  a carbon or a nitrogen that carries a second double bond, as in an azide, an allene or
  a ketene (a sulfur with two double bonds is bent, and its bonds are kept) — is never
  named as an unassigned double bond. RDKit before 2026.9.2 offers phenyl
  azide's N=N bonds as potential stereo bonds, and the certificate would have named
  one; with 2026.9.2 nothing changes for any molecule of the releases' lists.
- A release record's SMILES lists are compared by molecule, not by spelling: each entry
  is read in the standard form the running RDKit writes, which must be that RDKit's own
  canonical SMILES of the entry (an entry admission would write otherwise, such as one
  with atom-map numbers, is not in the standard form), and every
  comparison with the lists — whether a molecule was seen, the counts, the checks of a
  release pair — uses those forms. RDKit 2024.9 spells stilbene's bond directions
  otherwise than 2026.9, which wrote v1.3's list, and a comparison of strings refused v1.3
  there. An entry that is empty or holds more than a SMILES, that does not parse, that
  is not in the standard form, that is listed twice, or that is one molecule with
  another entry of its list is refused; where RDKit decides, with the version that
  read it.
- `run.json` records the aromir version that started a run, and only that version takes
  the run up: another one, or a `run.json` without a version, is refused with both
  versions named and what to do (finish with the version that started it, or delete the
  folder).
- An optimised geometry whose bonds, perceived from its interatomic distances with RDKit's
  `DetermineConnectivity`, are not those of the admitted SMILES ends the run before its
  Hessian (`AnotherMoleculeError`, exit 1), with the bonds that broke and formed named and
  the geometry kept: a gas-phase zwitterion whose proton moves back was computed and
  named as the zwitterion; a re-run into the same folder takes up the kept geometry and is
  refused again. A contact that is no bond of the SMILES is not called a bond formed when
  its two atoms share two neighbours in the SMILES (a biphenylene's four-membered ring,
  whose diagonals lie at 1.969 to 1.973 Å in the start geometries of v1.4's nine
  training biphenylenes against a limit of 1.97 Å; a bicyclo[1.1.1]pentane's
  bridgeheads); a bond of the SMILES is judged by distance alone (a bicyclo[1.1.0]butane's
  central bond). None of v1.4's 1078 training molecules' start geometries is refused,
  nor, in the tests, the nine biphenylenes' and four small-ring molecules' start
  geometries as they are, scaled by 0.995 or with 0.02 Å of noise.
- A molecule outside the training chemistry is computed, printed and named as outside it,
  and none of its bands is licensed, as for one outside the training sizes: a charged atom
  whose element, charge, aromaticity, hydrogens and bonded neighbours no training
  molecule's charged atom shares, or a ring of aromatic atoms of a size no training
  molecule has. Both are read from the release's training list (`aromir.domain`), not from
  a hand-kept one. v1.4's list holds nitro groups and one aromatic N-oxide as its only
  charged atoms, and rings of 4 (biphenylenes), 5, 6 and 7 (azulenes) aromatic atoms, so a
  zwitterion (`[NH3+]c1ccccc1C(=O)[O-]`), phenyl azide and a sulfoxide are no longer
  licensed, and tropone keeps its licence; no molecule of the shipped lists is outside
  them. The certificate names each kind, `aromir check` says it, and the card
  states the condition.
- A band is licensed only while its own spread is within the licence line: the
  certificate measures, for the molecule itself, how far each band's position lies from the
  printed one when the networks correct the same molecule in other presentations: turned
  (8 random rotations), mirrored (the mirror image and a rotated one), with atoms the bond
  graph cannot tell apart swapped (every such order where there are at most 12; of more, 12
  symmetries of the heavy-atom skeleton, enumerated whole, and 6 exchanges of hydrogens)
  and listed anew (4 random listings put into the canonical order), with a generator seeded
  7. Each band is paired with itself by its motion, and two bands whose motion a
  presentation shares out anew are also compared as a pair, each taking the larger of the
  pair's distance and its own partner's. The spread is the distance from the
  printed presentation, not the range between presentations; the line is held against it
  unrounded, and a spread of 3.004 is printed as 3.004. Each band states its spread and the
  presentation that gave it, a band beyond the line says so in its licence column, the
  statement says how the licence was decided, and where the check cannot run (a geometry
  not in the canonical order of its SMILES, a presentation the networks cannot correct) no
  band is licensed and the statement says why and which. `certificate.json` records every
  presentation tried, the seed and the RDKit version. The corrected positions are printed
  unchanged. This replaces the rule by the group's spread in `invariance.json` (2.85 cm⁻¹
  without a linear group, from four molecules), under which 9-methylanthracene's methyl
  torsion, at a real 40 cm⁻¹, was licensed while it moves by 5.16 cm⁻¹ under a swap of
  equivalent atoms; the record's numbers stay on the card and in the certificate as context.
  On v1.4's stored molecules: benzene 0.88, biphenyl 2.85, diphenyl ether 1.40 cm⁻¹ at
  most, every band licensed; 9-methylanthracene's largest, 9.95 cm⁻¹, is its stored
  torsion, imaginary and never licensed. The card states the rule.
  `scripts/measure_invariance.py` and the stored-Hessian tests take their rotation, mirror
  image and reordering from `aromir.own_spread`.
- A molecule with a linear group (a nitrile, an alkyne) can now be licensed: the group rule
  withheld every band of every such molecule on v1.4, and the own spread withholds only the
  bands that move. Benzonitrile's largest is 2.78 cm⁻¹ over the certificate's 8 rotations
  (1.75 over the first 3, 2.78 over 24, and at most 2.78 over 200 further random
  rotations), so its 33 bands are licensed, 0.22 cm⁻¹ inside the line; diphenylacetylene
  moves by up to 13.54 cm⁻¹ and loses the bands that do. The rotations are a sample of the
  orientations a linear angle's fixed axis can take, not a bound.
- CI's RDKit-range job runs `tests/test_own_spread.py` on RDKit 2024.9.1 and the newest
  2026.9: the listings' ties depend on the RDKit version, and no pin rests on them.
- 'Seen' follows one stereo rule, the training project's: a row without stereo labels
  stands for both mirror images of a molecule whose one stereo element is one tetrahedral
  centre (an xyz sulfoxide that names its configuration is in the training set when the
  row leaves it open), and for nothing else; any other stereoisomer of a trained or a
  test-set molecule, and a request that leaves open what a row names, is said to be one,
  in a sentence of its own for a test set, never unseen. Before, a labelled request
  against a stereo-free row was called a stereoisomer, and a stereoisomer of a test-set
  molecule was called unseen.
- A molecule charged only in nitro groups is not enumerated for resonance structures: its
  own structure is the preferred one, and the enumeration found writing-dependent counts
  on both sides of the 256 cap (1,5-dinitronaphthalene 208 to 295 over ten writings;
  1,3,6-trinitropyrene up to 9897). The 719 di- and tri-nitro isomers of twelve PAH
  parents up to 40 atoms now get one name from ten writings each, in milliseconds.
- Readers are told of test sets: the README, the model cards, the certificate and
  `aromir evaluate --help` say "test set (a): unseen molecules" and "test set (b): held-out
  scaffolds" at first use and "test set (a)" / "(b)" after, where they said "hold-out".
  Code, record fields and the `evaluate` folder layout keep the hold-outs; record text
  (a licence basis, the sources) is quoted as recorded. Both shipped cards are written
  again by `aromir card`; `release.json` binds the records and the seeds, not the card.
- The certificate's statement says that the errors are against the higher level, not
  against experiment, and that a measured spectrum is compared with the scaled B3LYP
  positions; it said only that those were a baseline.
- The certificate and the card say what a band height is: computed on the corrected modes
  with B3LYP's dipole derivatives, which are not corrected. They said the heights were
  B3LYP's, but the correction moves them through the modes.

- **The licence is read on the error of what the release delivers** (decided on 16
  November 2026, after both quantities were measured on both hold-outs). That is the
  band error of the seeds' mean: the mean ΔH added to the Hessian, the sum
  diagonalised, each corrected band paired with its reference band. Until now the
  record held, unnamed, the first-order error of each seed averaged over the seeds,
  the number a training run reports. It is the larger number here for two reasons:
  averaging the seeds removes part of each seed's error, and a first-order shift is
  not the shift of the diagonalised Hessian (for 'other' the first-order error of the
  seeds' mean is still 3.00 / 3.02 cm⁻¹, measured outside the package). For v1.3 the
  band error is 1.43 / 0.95 / 1.64 / 2.78 cm⁻¹
  on hold-out (a) and 1.91 / 2.19 / 1.88 / 2.77 on (b) (ring-ip, CH-stretch, CH-oop,
  other), where the record printed 1.77 / 1.19 / 2.17 / 3.62 and 2.12 / 2.50 / 2.70 /
  3.89 from the training runs' own records. All four families are now within the 3 cm⁻¹ line, 'other' included. On
  hold-out (a) 'other' rests on eight molecules: resampling them puts its error
  between 1.68 and 3.76 cm⁻¹, and the card and every certificate say so in their
  first paragraph.
- `evaluation.json` has a second format (`record_version: 2`) that names both
  quantities: `band_error_seed_mean_cm`, with the number of bands and the resampling
  interval per family and hold-out, and `first_order_error_per_seed_cm` with its
  mean. v1.3's record is rewritten in it, every number from `aromir evaluate`; its
  first-order numbers differ from the training runs' by up to 0.08 cm⁻¹ (CH-oop on
  hold-out (b): 2.46 / 2.93 / 2.80 against 2.44 / 2.95 / 2.72). Its weights and its
  network version are unchanged. A record of the first format is refused with the reason: read silently,
  its numbers would be printed under the name of a quantity they are not.
- `aromir evaluate <folder>` measures a release on hold-out molecules with stored
  Hessians (`aromir.evaluation` gives the file format) and writes both quantities:
  the one implementation of the numbers a record of format 2 holds, to two decimals,
  on which the licence is read. On v1.3's two hold-outs its band errors reproduce the
  measurement made outside the package to the second decimal.

- A band is licensed for the molecule it belongs to, not for its family alone: the
  family's error must be within the licence line on every hold-out, the molecule inside
  the training sizes, the band real for the seeds' mean and for every seed, and a
  CH-stretch or CH-oop band must move carbon-bound hydrogens (at most 10 % of its
  hydrogen motion on N–H, O–H or S–H). An O–H or N–H stretch, which the family rule
  counts as CH-stretch, a band of a molecule outside the training sizes and an
  imaginary band are printed as `no` with the reason (`licence_note` in
  `certificate.json`). A ring-ip band is licensed as the rule takes it.
- The certificate states what the measured error does not cover: how far the positions
  move for another atom order, a rotation, the mirror image and another listing of an
  xyz file, each marked where it exceeds the licence line; that the heights are
  B3LYP's; that one conformer was computed, and which stereo the SMILES left open; and
  each family's rule in words. A stereoisomer of a training molecule is no longer
  reported as never seen.
- A release can hold `invariance.json`, the measured spreads under a rotation, a
  reflection and another atom listing; v1.3's is measured and shipped, the largest seen
  on three molecules with a nitrile or an alkyne and on four without: 5.34 / 0.00 cm⁻¹
  under a rotation, 5.22 / 2.60 cm⁻¹ for the mirror image, 5.27 / 3.07 cm⁻¹ between
  listings of one xyz geometry. The model card and the README no longer say that the correction turns with
  the molecule by construction, or that every input gets one canonical atom order.

- Refused with a reason, before anything is computed: an isotope label (the masses are
  those of the most abundant isotopes), a SMILES followed by a blank, a name or a
  non-ASCII character (RDKit reads only up to the blank), an input without atoms, and,
  for `aromir spectrum`, a molecule outside the release's training sizes unless
  `--outside-training-sizes` is given.
- No failure a user can cause ends in a traceback: no 3D start geometry, `--out` naming
  a file, a release record that is not UTF-8, a missing, truncated or damaged weight
  file, weights that do not fit their recipe and a recipe under another seed's name
  are refusals (exit 2); any other file or numerical error is one line with its kind
  (exit 1), or its traceback when `AROMIR_TRACEBACK` is set to anything but 0. An xyz file whose comment
  line is not UTF-8 is read, and so is the xyz file of an imine or an amidine, whose
  N–H hydrogen RDKit keeps as a stereo mark.
- `aromir card --out` refuses an existing file and a missing folder.
- A run no longer loses its quantum chemistry to a failure that comes after it. The
  optimised geometry, the analytic Hessian and the measured soft modes are each saved
  when they end, with `run.json` saying what was asked; the same command into the same
  folder takes the run up. Each saved step is one file that names its own attempt and
  geometry, so a run killed between two writes resumes from a step that is whole or
  absent; a damaged file is refused in words. A Hessian with an imaginary mode is
  kept, not discarded.
- A folder left by a failed run no longer blocks the next one: it is resumed by the
  same request and refused, with the request it holds, for another.
- `aromir spectrum` with a release trained on analytic Hessians (v1.3) no longer skips
  the soft-mode repair and then refuses the molecule for a mode the repair would have
  measured (an audit counted 41 of 1,154 molecules of the training corpus with an
  imaginary lowest mode in the analytic Hessian). The soft modes are always measured; the minimum is decided
  and the positions are printed from the measured Hessian; the network reads the kind
  it was trained on; the certificate says so. From a real saddle point aromir steps
  along the mode and optimises once more (tested with the quantum chemistry
  itself on planar hydrogen peroxide). That runs the optimisation, the Hessian and the
  repair a second time and can still end without a minimum; the certificate says when
  the structure is one off a saddle point.
- What the network cannot read is found on the start geometry, before the quantum
  chemistry, not after it.
- The scaled-B3LYP baseline uses the scale factors of the basis set the Hessian is
  computed with. Bauschlicher et al. (2018, ApJS 234, 32) fit them per basis set
  (Table 2): 0.979, 0.969 and 0.960 for 6-31G*. aromir used the row of 4-31G (0.956,
  0.952, 0.960), which put every baseline band below 1111 cm⁻¹ 2.3 % too low (20.7 cm⁻¹
  at 900 cm⁻¹) and those up to 2500 cm⁻¹ 1.7 % too low. The region edge is 1111.1 cm⁻¹
  (9 µm), not 1111.0.
- A band's printed position lies inside its printed range: the range is over the seeds
  and their mean, whose position is an eigenvalue of its own and can lie outside the
  seeds'.
- `--threads` also bounds the network's threads (torch took every core); the help says
  what `--max-memory-mb` is.
- `aromir spectrum` exits with 3, not 0, when a corrected band is imaginary for the
  seeds' mean; the result is still written. A band imaginary for one seed only is
  not licensed and named in a warning.
- A release is refused when its records disagree or cannot be true: an error that is
  negative or not finite, an element the package does not know, a smallest molecule
  larger than the largest, hold-outs named differently in the two records, or a
  hold-out count that the training record's list does not explain. A record's
  validation error names its file.

### Fixed

- An xyz file is read the same whatever order it lists its atoms in. RDKit's
  `DetermineBonds` keeps the first structure of a maximum matching that follows the atom
  order, and refused a nitro compound in some listings (7 of 20 of one nitrobenzene
  geometry; 469 of 21,700 listings over 84 of the shipped training molecules). The bonds
  are now perceived from the distances alone, the atoms put in RDKit's canonical ranking
  of that bond graph, and the bond orders sought in that order and, while none is found,
  in its rotations by one atom (at most 16; the training molecules needed at most 8),
  then mapped back onto the file's atoms. The tests read 20 listings each of seven
  molecules (four nitro compounds, phenyl azide, pyridine N-oxide, benzonitrile) under
  their SMILES's name; outside the tests, 20 listings of the force-field geometry of each
  of the 1085 molecules of v1.4's training list and those seven all got theirs. A ring's
  diagonal is no bond: a contact between two atoms that share two bonded neighbours and
  is more than 1.1 times as long as each bond from them to those neighbours is dropped,
  the longest first and the neighbours counted again after each. Read as a bond, a
  diagonal gave 1-methoxybiphenylene's force-field geometry the name
  `COC1=C2C34C=C[CH+]C=C3C24C=C[CH-]1`; the nine training biphenylenes, phenylcubane,
  phenylbicyclo[1.1.1]pentane and two phenylbicyclo[1.1.0]butanes, whose central bond is
  kept, are read right as they are, scaled by 0.995 and with 0.02 Å of noise.
- `aromir check` runs the gates `aromir spectrum` sets before its quantum chemistry, through
  one function both call: a molecule larger or smaller than the release's training
  molecules, with an element the release never trained on, or whose start geometry the
  network cannot read is refused by `check` as by `spectrum`, where `check` said
  "admitted". `check` takes `--release` and `--outside-training-sizes`; with the flag it
  says that no band will be licensed.
- Resuming a run reads a step file inside the guard and builds the step outside it: an
  error of the code, such as a field another version wrote, is raised as itself and no
  longer reported as "the folder holds a damaged run; delete it to start over".
- An absolute intensity is pinned: a stretch between two point charges of ±1 e on C and
  O gives 974.88 km/mol / μ = 142.19 km/mol, derived by hand in the test.

- `aromir.dft` said the training Hessians were psi4's at psi4's minima. They are pyscf's
  analytic B3LYP/6-31G* Hessians at grid (99, 590), computed at geometries psi4 optimised
  (density-fitted, grid (75, 302)).
- Phenyl azide read from an xyz file is no longer said to leave a double bond unassigned:
  bond perception gave some listings the quinoid structure `N#[N+]N=c1cccc[cH-]1`, whose
  exocyclic N=C is a potential E/Z bond; the resonance step now gives every listing the
  azide's own structure, and a test holds it in eight listings.
- A molecule's name and atom order no longer depend on atom-map numbers in a SMILES, or
  on whether a group is written hypervalent or charge-separated or in another resonance
  structure; ties between resonance structures are resolved by the canonical SMILES.
  Before, atom-map numbers entered the canonical SMILES, so `[CH3:5]c1ccc(O)cc1Cl` was
  numbered as another molecule than `Cc1ccc(O)cc1Cl` (the network is not order-free:
  bands moved by up to 2.85 cm⁻¹ between orders) and `[cH:1]1ccccc1` was called unseen
  although benzene is in the training data; bond perception from an xyz file placed the
  charges of an azide or a sulfoxide otherwise than the SMILES did. Both routes now read
  the input into one standard form (`admission.read`): map numbers are cleared and the
  certificate and `aromir check` say so; RDKit's Normalizer writes a hypervalent
  sulfoxide or nitro group charge-separated; a molecule that still carries charges takes
  its preferred resonance structure (`[N-]=[N+]=N` for an azide, `[CH2-][n+]1ccccc1` for
  a pyridinium ylide, one writing for both of a sydnone's), keeping its own where it is
  one of the preferred (a nitro group keeps its charge where it was given). No step may
  change the formula, an atom's hydrogens or its aromatic count. A molecule with more
  than 8 charged atoms, or more than 256 resonance structures, keeps the structure it was
  given. The 'seen' look-up matches the standard SMILES and then InChI's fixed-hydrogen
  key, the same for every resonance structure. A release whose training lists hold an
  entry admission would write otherwise is refused; every SMILES the shipped releases
  list is already in that form and no two share a key, so their records and hashes are
  unchanged. A run started by an earlier version from such a request is refused with
  that reason. Not yet the same from an xyz file: a betaine, which bond perception reads
  as its uncharged quinoid form and admission refuses for want of an aromatic ring, and
  nitro compounds, for about a third of whose atom listings RDKit finds no bond orders.
- A molecule with a flat coordinate — a nearly free torsion — gets its spectrum. On
  3-vinylfuran the run found a saddle point at -12 cm⁻¹, stepped 0.1 bohr off it, and
  the second optimisation ended after 100 steps with the energy and the forces
  converged and the displacement not: no spectrum after 67 minutes, and nothing of the
  second attempt kept. Four changes, which hold for every molecule:
  - an optimisation saves where it stands after every gradient
    (`optimisation_progress.json`), and the same command takes it up there;
  - one that does not converge on energy, forces and displacement in 100 steps goes on
    for at most 20 under geomeTRIC's same test with the same thresholds for the energy
    change and the rms and largest force, and the two displacement thresholds set so
    that any step meets them (geomeTRIC's own `convergence_drms` / `convergence_dmax`).
    The certificate then says 'converged on energy and forces; the displacement
    criterion was not met on a flat coordinate', with the last step's numbers, when
    one step without the criterion was enough; when more were needed it says how many
    and does not call the coordinate flat;
  - the step off a saddle point is sized from the imaginary mode's measured curvature,
    to lower the energy by 1e-5 hartree in the harmonic picture, and moves no atom by
    more than 0.3 bohr; it was 0.1 bohr for every saddle point. Both numbers are
    chosen;
  - a geometry that after that one step and a second optimisation still has an
    imaginary mode softer than 20 cm⁻¹ is printed, with that band named a flat
    coordinate, never licensed and named in the statement. An imaginary mode beyond
    20 cm⁻¹ still ends the run as not a minimum. `aromir spectrum` says on its last line
    how many bands lie on a flat coordinate, and `baseline.json` marks each such band.
- The tests of the atom order hold what it promises: every listing of benzene gets one
  bond graph position by position, and every listing of a molecule without symmetry
  one geometry exactly (a walk of any ring passed the earlier test).
- The dependencies have upper bounds, the series the package is tested with; the
  internal coordinates of seven molecules are pinned atom by atom (a digest of
  geomeTRIC's own description of every primitive), so a new RDKit or geomeTRIC that
  numbers or chooses differently for one of them fails a test.
- pyscf is held at 2.15.0: 2.15.1, released on 17 November 2026, passes the tests on
  Linux but has no wheel for macOS on Apple silicon, and its source distribution lacks
  `pyscf/lib/libxcfun.patch`, so pip's build of it fails; an install that admitted it
  failed on such a Mac.
- A step file that does not name the run that made it, a `lowlevel.npz` whose arrays
  have another molecule's shape, whose record contradicts itself or that does not
  decompress: each is a damaged run, said in words before anything is computed on it.
- Three tests that are expected to fail, strictly, state what release v1.3 does not do
  yet: a turned nitrile, a mirror image and another listing of one xyz geometry each
  get another spectrum. The day a release answers alike, they pass and must be unmarked.
- One molecule of hold-out (a), benzene, is evaluated in the tests: the family rule, the
  network and the evaluation are tied to the numbers the record was made from.
- A release whose evaluation record gives the first-order error of another number of
  seeds than the release holds is refused: the record was measured on another set.
- Release v1.3 ships `measured.json`, what `aromir evaluate` wrote on its two hold-outs,
  and a test holds `evaluation.json`'s tables to it: the record's numbers can be followed
  to their measurement inside the package.
- Whether a molecule is in the training set is decided by its canonical SMILES; a test
  holds every SMILES of v1.3's lists to RDKit's present canonical form, so an RDKit that
  writes one of them differently fails a test instead of answering 'not seen'.
- The network's correction no longer depends on the LAPACK build. The pseudo-inverse of
  the Wilson B matrix was `np.linalg.pinv` at its default cutoff, which lies inside the
  rounding residue of B's six null singular values: on numpy 2.5.4's Linux wheels one of
  them came back above the cutoff for 72 of the 1,240 molecules of the training corpus
  (4-cyanobiphenyl among them), B⁺ reached 1e13 and the corrected spectrum was
  meaningless, while another build gave the right answer for the same input.
  `aromir.network.primitives.pseudo_inverse` now keeps exactly the 3N − 6 largest singular
  values and refuses, with an `InternalCoordinatesError`, a B whose values on either side
  of that count are not where they belong (a linear molecule, primitives that miss a
  direction). With the v1.3 release the Linux build's ΔH for 76 corpus molecules, 71 of
  those 72 among them, now agrees with the Windows build's to 2.4e-7 hartree/bohr² (bands
  to 2e-4 cm⁻¹); on Windows 75 of the 76 are unchanged to the bit.
- An alkyne between two rings or an allene no longer breaks the pseudo-inverse on every
  build. geomeTRIC measures a linear angle against a fixed axis, so where two such groups
  share an axis that is bent by θ rad, a rotation enters B at about 0.01 θ of its largest
  singular value: 3.5e-8 for diphenylacetylene at its minimum (the 76th molecule above:
  ΔH 6e17 before, 0.056 hartree/bohr² now), 1e-4 for start geometries of unsymmetrical
  alkynes. The count drops that direction, and B⁺ then differs from the B⁺ of a B without
  rigid motions by about 0.3 θ of its largest element (measured on molecules of up to 60
  atoms); a bend above about 0.1 rad (6°) is refused, and so is a molecule in which that
  rotation comes within a tenth of the smallest real singular value — rods of several
  alkynes and some 90 atoms or more.

### Removed

- The Lorentzian broadening (`spectrum.broadened`, `grid`, `FWHM`, `GRID`), which no
  command used, with its tests.
