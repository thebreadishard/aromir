# Regression pins of the network

These files hold the output of the code the network's weights are trained with (the
capstone repository's inference path), so that aromir's rewrite is held to the same
numbers without importing that repository.

Written by `probes/aromir_network_golden.py` of `thebreadishard/udacity-capstone-plan`
(plan 05) with torch 2.15.0, geomeTRIC 1.1.1 and RDKit 2026.9.2.

- `<configuration>.safetensors` and `.json`: a seeded random network under the trainer's
  parameter names, with the trainer's constructor record. Every parameter and buffer is
  drawn, so no zero-initialised row hides a wiring error.
- `<configuration>_<molecule>.npz`: the molecule (an RDKit geometry), a seeded random
  symmetric matrix standing in for the low-level Hessian, the trainer's ΔH for it, and the
  integer inputs (pattern pairs, pair classes, hinge classes, parities) that say where a
  mismatch starts.

The six configurations: `carried_shape` (the carried recipe's switches: pattern f, pair
features, low-level share, sum pooling), `order_free` (canonical angle choice, cos-encoded
dihedrals), `parity_odd` (the parity-odd factor, mean pooling, pattern d), `carrier`
(the sign carrier on the retrain's inputs: canonical angle choice, cos-encoded dihedrals,
the linear reference from the molecule, sign-free pair features), `symmetrized`
(the inputs of the networks aromir 0.1.0 ships: `carrier` on the spatial angle choice, every
molecule averaged over its symmetries at 3e-3 bohr before its inputs are built; its pins also
hold the averaged geometry, `symmetrized_coords_bohr`) and `phosphorus` (`symmetrized` with
the phosphorus slot in the pair features, 68 wide).

`phosphorus` (benzene, where the slot stays empty; phosphinine; phenylphosphine;
phosphaethynylbenzene, phosphorus in a linear group) was written on 21 December 2026 with
`aromir_network_golden.py <out> phosphorus`, torch 2.14.0, geomeTRIC 1.1.1, RDKit 2026.9.2
and numpy 2.5.4. MMFF has no parameters for phosphaethynylbenzene, whose pin is the geometry
as RDKit embeds it, not optimised; RDKit's UFF typer warns on the phosphorus of phosphinine
and of phosphaethynylbenzene while embedding.

`carrier` and the record `order_free.json`, which now names all four primitive settings as
the trainer's records do, were written on 8 December 2026 with torch 2.14.0, geomeTRIC 1.1.1,
RDKit 2026.9.2 and numpy 2.5.4; the same run gave the other pins' integer inputs exactly and
their ΔH within 1.0e-6 of the stored files (largest difference over largest element).

`symmetrized` (benzene, toluene, benzonitrile, biphenyl, phenanthrene) was written on 17
December 2026 with `aromir_network_golden.py <out> symmetrized`, torch 2.14.0, geomeTRIC
1.1.1, RDKit 2026.9.2: the trainer's tensors come from `rungC_infer.input_tensors_of`,
which symmetrizes the molecule's folder (`molecular_symmetry.symmetrized_folder`) first.

## The pseudo-inverse's fixture

`wilson_b_biphenyl_cn.npz` holds 4-cyanobiphenyl at its B3LYP/6-31G* geometry (`symbols`,
`coords_bohr`), its Wilson B matrix exactly as numpy 2.5.4 on Linux (OpenBLAS 0.3.34,
SkylakeX kernel) built it (`wilson_b`, 114 × 69), and `np.linalg.pinv` of that matrix from
numpy 2.5.1 on Windows (`pseudo_inverse_windows`, largest element 3.30). On the Linux build
the same call keeps the first null singular value (the 64th of 69, returned as 7e-15) and
its B⁺ reaches 1e13. Written
by `probes/results_m1/aromir_pinv_2026-11-16/make_fixture.py` of the capstone repository.
