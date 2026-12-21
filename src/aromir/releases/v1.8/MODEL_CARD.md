---
license: cc-by-4.0
library_name: aromir
tags:
  - chemistry
  - infrared-spectroscopy
  - hessian
  - equivariant
model_name: The ΔH network of aromir 0.1.0.dev0
---

# The ΔH network of aromir 0.1.0.dev0

A correction to the Hessian of an aromatic molecule. The network reads a cheap B3LYP/6-31G* Hessian and returns ΔH, the difference to ωB97X/6-31G* (the DFT proxy: the network's ΔH is trained on ωB97X − B3LYP Hessians). The corrected Hessian gives harmonic infrared band positions closer to that level at the cost of the cheap one.

- **Seeds:** 3 (0, 1, 2); the applied correction is their mean, and their spread is reported per band.
- **Networks:** The spectrum is made by the release networks, trained on the 1253 labelled entries of their training pool, the test sets' molecules included (1199 distinct neutral molecules by SMILES and the radical cations of 50 molecules): each of the 3 networks is fitted on a random 85 % of the entries and stopped on the other 15 %, a different 15 % per seed, so not every entry is fitted by every network (with 3 networks about 0.15³ ≈ 0.3 % by none). Its error bars were measured on the measurement networks of the same version — the same recipe trained without the test sets' molecules — on molecules those networks never saw; the release networks themselves have seen the test sets' molecules, so they have no out-of-sample error of their own.
- **Licensed families:** ring-ip, CH-stretch, CH-oop, other (within 3 cm⁻¹ on test set (a): unseen molecules and on test set (b): held-out scaffolds).
- **Not licensed:** none.
- **On thin ground:** 'other' is within the licence line on test set (a) at 2.36 cm⁻¹, on 8 molecules: resampling the test set's molecules puts the error between 1.21 and 3.46 cm⁻¹, and 13% of the resamples lie above the line.
- **Use it through:** [aromir](https://github.com/thebreadishard/aromir), which builds the inputs, applies the correction and writes a certificate for every band.

## How well it is known

The rms error of the corrected band positions of the seeds' mean against ωB97X/6-31G*, in cm⁻¹, on molecules the measurement networks never trained on — the same recipe trained without the test sets, whose error is the error bar of what aromir prints; the release networks aromir runs trained on these molecules too. In square brackets the 95 % interval when the test set's molecules are resampled. The licence is read on the band error of the measurement networks' seed mean, the error bar of what the release networks deliver, as recorded to two decimals; chosen on 16 November 2026, after it and the first-order error per seed had both been measured on both hold-outs.

| family | test set (a), 8 molecules | test set (b), 40 molecules | licensed |
|---|---|---|---|
| ring-ip | 0.76 [0.54–1.00], 199 bands | 0.91 [0.80–1.01], 1194 bands | yes |
| CH-stretch | 0.85 [0.35–1.36], 73 bands | 1.66 [1.37–1.94], 410 bands | yes |
| CH-oop | 1.21 [0.79–1.66], 46 bands | 0.85 [0.70–1.02], 84 bands | yes |
| other | 2.36 [1.21–3.46], 156 bands | 1.85 [1.61–2.09], 1258 bands | yes |

- test set (a): unseen molecules — eight of the ten molecules set aside on 19 September 2026, before any network was trained; the licence and the promotion are decided on these eight, the set of 30 October on which every version is clean. For v1.8 the other two, benzonitrile and 2-naphthoic acid, are clean as well: on all ten its measurement networks read ring-ip 0.72 [0.51–0.95], CH-stretch 0.78 [0.32–1.27], CH-oop 1.11 [0.76–1.48], other 2.19 [1.15–3.21] cm⁻¹, which decides nothing
- test set (b): held-out scaffolds — the 40 substituted molecules of two ring scaffolds, fluorene (21) and fluoranthene (19), set aside on 8 October 2026, that have analytic Hessians at both levels and a minimum at the low level: of the 41 on that list, 9-nitrofluorene has an imaginary low-level mode, and 30 more fluoranthene children (set b+) have semi-numerical Hessians only and are not read here. No measurement network trained on a molecule containing fluorene's ring system; five that contain fluoranthene's, benzo[k]fluoranthene and four of its derivatives, were trained on

For comparison, the first-order error of each seed alone, the number a training run reports and the one earlier versions of this card printed as the error: its mean over the seeds, each seed's value in brackets. It is not the error of what aromir prints.

| family | test set (a) | test set (b) |
|---|---|---|
| ring-ip | 1.08 (0.89, 1.17, 1.17) | 1.30 (1.11, 1.36, 1.42) |
| CH-stretch | 0.99 (1.43, 1.00, 0.54) | 2.01 (2.52, 1.94, 1.55) |
| CH-oop | 1.48 (1.21, 1.71, 1.53) | 1.06 (1.11, 1.07, 1.01) |
| other | 3.71 (4.07, 2.45, 4.61) | 2.86 (2.80, 2.51, 3.27) |

A family is licensed when the band error of the seeds' mean, as recorded to two decimals, is within 3 cm⁻¹ on every test set. aromir's certificate marks each band with its family, that family's error and whether the band itself is licensed, which asks more: see the limits below.

Coupled cluster: not measured for this network version.

Sources: every error in this record: `aromir evaluate` with the measurement networks (E7_rungC_v18_c07_model_n1196_seed0.pt, E7_rungC_v18_c07_model_n1196_seed1.pt, E7_rungC_v18_c07_model_n1196_seed2.pt) on the two hold-outs as probes/results_m1/aromir_audit_fixes_2026-11-16/holdouts_for_aromir.py of thebreadishard/udacity-capstone-plan (plan 05) writes them; counterpart, within 0.01 cm⁻¹ in every cell: probes/results_m1/aromir_v18_release_2026-12-17/product_error.json (aromir's code on the stored Hessians, in aromir's atom order); the capstone's read in the corpus's atom order is modules/05_support_predictor/out/v18/E7_rungC_v18_c07_product_error.json; the molecules with a band of each family: the same `aromir evaluate` (format 3); the hold-outs are v1.4's, and every count equals v1.4's record, whose counterpart is probes/results_m1/aromir_266_counts_2026-11-18/count_bands.py of thebreadishard/udacity-capstone-plan (plan 05) (the molecules with a low-level mode of the family, which no network changes); hold-out (b)'s description: modules/05_support_predictor/corpus/holdout_b_frozen_2026-10-08.txt (41 molecules) and probes/results_m1/aromir_audit_answers_2026-11-18/scaffolds.log of thebreadishard/udacity-capstone-plan (plan 05); for v1.8's measurement networks probes/results_m1/aromir_v18_release_2026-12-17/holdout_facts.log; 9-nitrofluorene's imaginary mode and set b+: probes/results_m1/aromir_audit_v14_2026-11-18/AUDIT.md, K2; hold-out (a) on ten, which decides nothing: probes/results_m1/aromir_v18_release_2026-12-17/a10_measured.json (`aromir evaluate` with the measurement networks on set 'a' of modules/05_support_predictor/out/v18/E7_rungC_v18_c07_a8read_seed0.json) of thebreadishard/udacity-capstone-plan (plan 05); that none of the ten was trained on: holdout_facts.log beside it.

## What it was trained on

- 1253 labelled entries of the training pool, each a neutral closed-shell molecule or the radical cation of one, with an aromatic ring: 1199 distinct neutral molecules by SMILES and the radical cations of 50 molecules (the 1203 neutral entries hold 1199 distinct molecules: a molecule may be an entry under more than one identifier). The measurement networks, on which every error is read, trained on 1149 of those neutral molecules; the release networks on all of the entries, the test sets' molecules included.
- Elements: C, Cl, F, H, N, O, S.
- Sizes: 8 to 40 atoms.
- Held out from the measurement networks, on which every error is read: 8 in test set (a); 40 in test set (b); the release networks trained on these molecules.
- The training Hessians were used as pyscf's analytic Hessians, without the soft-mode repair; aromir gives the network a molecule's Hessian prepared the same way. It measures the soft modes in either case, to decide whether the geometry is a minimum and for the positions it prints: the correction is added to the Hessian with its soft modes measured.

## Where it stops being known

- **The level is ωB97X/6-31G*.** The errors above are against that level, not against experiment.
- **The network's positions are harmonic.** `aromir spectrum` adds an anharmonic shift where its anharmonic step applies; that step carries its own bars, no licence, and is not in the errors above.
- **Neutral, closed-shell, aromatic molecules only**, of the elements C, H, N, O, S. aromir refuses anything else before computing, Cl and F as well: the training data holds them, but they lie outside the agreed scope.
- **Sizes outside 8 to 40 atoms are extrapolation.** `aromir spectrum` refuses them unless `--outside-training-sizes` is given; its certificate then licenses none of their bands.
- **Not licensed: no family.** Bands of an unlicensed family are printed with their measured error and marked.
- The internal coordinates are built on the atoms in a canonical order; atoms the bond graph cannot tell apart are told apart by their distances to the others, and dihedrals enter by their cosine, which is meant to make the answer independent of how the molecule's atoms are numbered; the measurements say how far it is. The spread between arbitrary atom orders (the evaluation's atom-order spread) was not measured for this release; the spread between xyz listings put into aromir's canonical order is below.
- **A rigid rotation of the molecule** moved band positions by up to 0.00 cm⁻¹ on 3 molecule(s) with a linear group and 0.00 cm⁻¹ on 4 molecule(s) without a linear group (8 trial(s) per molecule). These are the largest seen, not bounds.
- **The molecule's mirror image** moved band positions by up to 0.00 cm⁻¹ on 3 molecule(s) with a linear group and 0.00 cm⁻¹ on 4 molecule(s) without a linear group (1 trial(s) per molecule). These are the largest seen, not bounds.
- **Another listing of the same atoms in an xyz file** moved band positions by up to 0.07 cm⁻¹ on 3 molecule(s) with a linear group and 0.04 cm⁻¹ on 4 molecule(s) without a linear group (12 trial(s) per molecule). These are the largest seen, not bounds.
  The network turns with the molecule; what moved came through its inputs, which each presentation computes anew, and through single-precision arithmetic; the test sets' errors hold none of this. Source: scripts/measure_invariance.py of aromir at 9f824610a6f6b65d31822716986531dfc231da11, 2026-12-17, on the release networks v1.8 ships (their tensors are named in tensor_sha256): benzonitrile, phenylacetylene and diphenylacetylene with a linear group; benzene, biphenyl, 2-methylnaphthalene and phenol without; stored B3LYP geometries and Hessians of thebreadishard/capstone-data (modules/05_support_predictor/corpus/molecules), the trials of v1.3's record.
- **A band's licence follows its own measured spread.** For every molecule, aromir's certificate has the networks correct the same molecule given in other ways: 8 random rotations, the mirror image and a rotated mirror image, 4 random listings of the atoms put into aromir's canonical order and swaps of atoms the bond graph cannot tell apart (all of them up to 12; of more, 12 symmetries of the heavy-atom skeleton and 6 exchanges of hydrogens), drawn with the seed 7. Each band is paired with itself by its motion, and it is licensed only when its position lay no more than 3 cm⁻¹ from the printed one in every presentation tried: the distance from the printed presentation, not the range between presentations, and a sample, not a bound. Where that cannot be measured, no band is licensed. The corrected positions are printed either way. The spreads above are the release's record, measured on a few molecules: they describe the network and decide no licence.
- **Band heights have no error bar.** They are computed on the corrected modes with the cheap level's dipole derivatives, which are not corrected.
- **A family is a rule, not a kind of bond.** ring-ip: between 950 and 1750 cm⁻¹ and in the molecular plane: ring stretches and in-plane bends, and with them every other mode there, such as a C=O stretch or a CH₃ deformation; in a non-planar molecule every mode in that window. CH-stretch: above 2800 cm⁻¹ with most of its motion on hydrogens: the C–H stretches, and by the same rule an O–H or N–H stretch. CH-oop: between 600 and 1050 cm⁻¹, out of the molecular plane and on hydrogens; a non-planar molecule has none, and its C–H wags fall under other or ring-ip. other: every mode the three rules above do not take. aromir's certificate licenses a band only when its family is within the licence line, the molecule lies inside the training sizes and holds no charge separation or aromatic ring size the training molecules lack, its low-level mode is real, the band is real for the seeds' mean and for every seed, its own position moved by no more than the licence line when the molecule was turned, mirrored or listed in another order, and a CH-stretch or CH-oop band moves carbon-bound hydrogens. A ring-ip band is licensed as the rule takes it, C=O stretches included.

## What it is

An equivariant message-passing encoder (PaiNN type) over the atoms, and a head that predicts one number per pair of internal coordinates: an entry of ΔF. The Cartesian correction is ΔH = Bᵀ ΔF B with B the Wilson matrix, so it is symmetric and free of translations. It is free of rotations and turns with the molecule: a linear angle is measured in the molecule's own frame.

- Encoder: 4 blocks, 64 scalar and 64 vector channels, sum pooling.
- Head: hidden width 512, with the pair features, a learned share of the low level's own force constant, the sign carrier.
- Pair pattern f; primitives by the canonical_spatial angle choice, dihedrals cos, linear reference molecule, sign-free pair features; every molecule, and each seed's correction of it, averaged over its symmetries found to 0.003 bohr.
- 606,082 parameters per seed.

## Files

| file | seed | sha256 |
|---|---|---|
| seed-0.safetensors | 0 | `f4d52d06452e93990ae4b3ef63e5fc9ce5f9c217465f059bdb4597c0bd7cbf1a` |
| seed-1.safetensors | 1 | `8f2394a2e9997be28f11af76ffb28091d91ea78ab7289a9cf149e3ce9b98c4b9` |
| seed-2.safetensors | 2 | `d280ddabd42d65f2a813979a18d554b6941dd6b33c1ed169390979f282d51fd8` |

Each `seed-<n>.json` beside its tensors holds the recipe and that sha256; `evaluation.json`, `training.json`, `invariance.json`, `release.json`, `measurement.json` hold the records this card is written from, and `measured.json`, where the folder has it, is the output of `aromir evaluate` the error tables are copied from: the loader refuses tables that differ from it. `release.json` binds `evaluation.json`, `training.json`, `measurement.json`, `measured.json` and `invariance.json` by the SHA-256 of their content. `invariance.json` names the seeds' tensor files it was measured on by their SHA-256, and the loader refuses it beside other weights.

## Use

```console
$ pip install torch --index-url https://download.pytorch.org/whl/cpu
$ pip install git+https://github.com/thebreadishard/aromir
$ aromir spectrum "c1ccc2ccccc2c1" --out results/naphthalene
```

aromir uses the release inside the package; `--release <folder>` names another, such as a copy of this one.

## Licence

Weights and records: CC BY 4.0. Code: MIT, at https://github.com/thebreadishard/aromir.

This card was written by `aromir card` from the files of `aromir/releases/v1.8` (network record 1.8).
