"""Whether the network reads the same inputs for the same molecule given another way.

A molecule turned in space, mirrored or with its atoms listed in another order is the same
molecule; a network whose answer is to follow from the molecule alone must read the same
numbers for it. This module compares the inputs of two presentations (``inputs.build`` on
each, the second brought by an ``own_spread.Change``), so that a recipe can be held to that
before a network is trained on it (``scripts/invariance_gate.py``).

The declared gauge. Wilson's B, the internal force constants F and the odd primitives'
sines may differ by the order of the primitives and by one sign per primitive (row p of B
to s_p B_p, F_pq to s_p s_q F_pq, a sine to s_p times it): they carry the projection, and
the sine puts the convention's sign back on an odd pair's output. Every other number the
network reads must be equal once atoms and primitives are matched: the pair list, its
classes and features, the low-level force constants of each pair in the order the head
reads them (``model.force_constant_inputs``) and the pooling; the atom inputs must move with
the presentation. For a network with the parity-odd factor the parities and sines are
judged too, and an even primitive, which has no sine to carry a sign, may not turn its
row. Under the sign carrier a sign row (``model.sign_rows``) may turn, since its pairs take
F_pq's sign, and any other row may not; which rows are sign rows is judged too. A network
with neither sees a turned row only through its signed inputs, F_pq and the pair features;
where both are zero, as a symmetry can make them, the inputs pass and the bands judge.
That is no gap for the mirror image of a planar molecule, whose bands are the same
whatever the head answers on those pairs. The inputs are compared over the primitives
matched on both sides, so one missing primitive does not hide the others.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np

from aromir.network.model import force_constant_inputs, sign_rows

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from aromir.molecule import FloatArray
    from aromir.network.inputs import NetworkInputs
    from aromir.own_spread import Change

INPUT_TOLERANCE: Final = 1e-4
"""Largest |a − b| / max(1, |a|) of an input that is the same: float32 inputs of a turned
molecule agree to about 1e-6, a convention changes them by order one."""
ROW_MATCH: Final = 1e-5
"""Two B rows are one primitive when |cos| exceeds 1 − ROW_MATCH and their lengths agree
to ROW_MATCH: a rotation and a renumbering keep a row's length."""
REPORTED: Final = (
    "force_constants_raw",
    "rows_turned",
    "pairs_reversed",
    "primitives",
    "primitives_changed",
)
"""Reported, not judged: what the gauge allows, and the sizes."""
COUNTED: Final = (
    "primitives_unmatched",
    "primitives_ambiguous",
    "pairs_one_side",
    "pairs_listed_twice",
    "even_rows_turned",
    "other_rows_turned",
)
"""Judged as counts: any one fails the presentation."""


@dataclass(frozen=True, eq=False)
class Inputs:
    """A presentation's network inputs as arrays, with the head's per-pair force constants.

    Attributes:
        low: (P, 3) what ``model.force_constant_inputs`` gives the head.
        parity_odd: Whether the head has the parity-odd factor; with ``sign_carrier`` it
            decides what a turned row breaks.
        sign_carrier: Whether the head has the sign carrier.
        sign_rows: (K,) the rows whose sign is a convention, read under the sign carrier
            only (all false otherwise).
        Every other attribute is the ``NetworkInputs`` field of the same name.
    """

    atomic_numbers: NDArray[np.float64]
    positions: FloatArray
    hessian: FloatArray
    hinge_classes: NDArray[np.float64]
    wilson_b: FloatArray
    force_constants: FloatArray
    pairs: NDArray[np.int64]
    pair_classes: NDArray[np.float64]
    pair_features: FloatArray
    pool: FloatArray
    odd: NDArray[np.bool_]
    sines: FloatArray
    low: FloatArray
    parity_odd: bool
    sign_carrier: bool
    sign_rows: NDArray[np.bool_]


def as_arrays(built: NetworkInputs, *, parity_odd: bool, sign_carrier: bool) -> Inputs:
    """Return a molecule's inputs as arrays.

    Raises:
        ValueError: A head with the parity-odd factor, on inputs built without parities.
    """
    if parity_odd and built.odd.numel() != built.wilson_b.shape[0]:
        msg = "a head with the parity-odd factor reads parities: build with parity=True"
        raise ValueError(msg)

    def floats(tensor: object) -> FloatArray:
        return np.asarray(tensor, dtype=float)

    return Inputs(
        atomic_numbers=floats(built.atomic_numbers),
        positions=floats(built.positions),
        hessian=floats(built.hessian),
        hinge_classes=floats(built.hinge_classes),
        wilson_b=floats(built.wilson_b),
        force_constants=floats(built.force_constants),
        pairs=np.asarray(built.pairs, dtype=np.int64),
        pair_classes=floats(built.pair_classes),
        pair_features=floats(built.pair_features),
        pool=floats(built.pool),
        odd=np.asarray(built.odd, dtype=bool),
        sines=floats(built.sines),
        low=floats(
            force_constant_inputs(built, parity_odd=parity_odd, sign_carrier=sign_carrier).detach()
        ),
        parity_odd=parity_odd,
        sign_carrier=sign_carrier,
        sign_rows=(
            np.asarray(sign_rows(built), dtype=bool)
            if sign_carrier
            else np.zeros(built.wilson_b.shape[0], dtype=bool)
        ),
    )


def gap(first: FloatArray, second: FloatArray) -> float:
    """Return the largest |first − second| / max(1, |first|); 0 for empty arrays."""
    if first.size == 0:
        return 0.0
    return float(np.max(np.abs(first - second) / np.maximum(1.0, np.abs(first))))


def as_presented(wilson_b: FloatArray, change: Change) -> FloatArray:
    """Return rows of the molecule's B as the presented molecule sees them.

    The presented atom k is the molecule's atom ``change.order[k]``, moved by
    ``change.matrix``; the rows' columns follow.
    """
    n_rows, n_atoms = wilson_b.shape[0], len(change.order)
    rows = wilson_b.reshape(n_rows, n_atoms, 3)[:, list(change.order), :] @ change.matrix.T
    return np.asarray(rows.reshape(n_rows, 3 * n_atoms))


@dataclass(frozen=True, eq=False)
class Match:
    """The presented primitive of each of the molecule's, or −1, and its sign.

    Attributes:
        index: (K,) the presented primitive, −1 where none matches.
        sign: (K,) s_p, 0 where none matches.
        shared: How many of the molecule's primitives share their presented row with
            another and are left unmatched.
    """

    index: NDArray[np.int64]
    sign: FloatArray
    shared: int


def match_primitives(rows: FloatArray, presented: FloatArray) -> Match:
    """Return which presented B row is each row up to sign, direction and length alike."""
    norm, presented_norm = np.linalg.norm(rows, axis=1), np.linalg.norm(presented, axis=1)
    cosine = (rows / norm[:, None]) @ (presented / presented_norm[:, None]).T
    best = np.argmax(np.abs(cosine), axis=1)
    value = cosine[np.arange(len(best)), best]
    found = (np.abs(value) > 1 - ROW_MATCH) & (
        np.abs(presented_norm[best] / norm - 1.0) < ROW_MATCH
    )
    taken, counts = np.unique(best[found], return_counts=True)
    shared = found & np.isin(best, taken[counts > 1])
    found &= ~shared
    return Match(
        np.where(found, best, -1).astype(np.int64),
        np.where(found, np.sign(value), 0.0),
        int(shared.sum()),
    )


def atom_gaps(stored: Inputs, presented: Inputs, change: Change) -> dict[str, float]:
    """Return the atom inputs' gaps: renumbered, and positions and Hessian moved too."""
    order = np.array(change.order)
    blocks = np.kron(np.eye(len(order)), change.matrix)
    index = (3 * order[:, None] + np.arange(3)).ravel()
    centred = stored.positions - stored.positions.mean(axis=0)
    return {
        "atomic_numbers": gap(stored.atomic_numbers[order], presented.atomic_numbers),
        "hinge_classes": gap(stored.hinge_classes[order], presented.hinge_classes),
        "positions": gap(
            centred[order] @ change.matrix.T,
            presented.positions - presented.positions.mean(axis=0),
        ),
        "hessian": gap(blocks @ stored.hessian[np.ix_(index, index)] @ blocks.T, presented.hessian),
    }


def primitive_gaps(stored: Inputs, presented: Inputs, change: Change) -> dict[str, float]:
    """Return the primitive inputs' gaps under the gauge, over the primitives matched."""
    rows = as_presented(stored.wilson_b, change)
    match = match_primitives(rows, presented.wilson_b)
    mine = np.flatnonzero(match.index >= 0)
    theirs, sign = match.index[mine], match.sign[mine]
    pair_of, pair_here = np.ix_(mine, mine), np.ix_(theirs, theirs)
    return (
        {
            "primitives": float(len(rows)),
            "primitives_changed": float(len(presented.wilson_b) - len(rows)),
            "primitives_unmatched": float((match.index < 0).sum() - match.shared),
            "primitives_ambiguous": float(match.shared),
            "rows_turned": float((sign < 0).sum()),
            "wilson_b": gap(sign[:, None] * rows[mine], presented.wilson_b[theirs]),
            "force_constants": gap(
                np.outer(sign, sign) * stored.force_constants[pair_of],
                presented.force_constants[pair_here],
            ),
            "force_constants_raw": gap(
                stored.force_constants[pair_of], presented.force_constants[pair_here]
            ),
            "pool": gap(stored.pool[mine][:, list(change.order)], presented.pool[theirs]),
        }
        | turn_gaps(stored, presented, match)
        | pair_gaps(stored, presented, match)
    )


def turn_gaps(stored: Inputs, presented: Inputs, match: Match) -> dict[str, float]:
    """Return whether every turned row is one the head carries back onto its output.

    Under the sign carrier: the rows turned that are no sign rows, and the sign rows' gap.
    Under the parity-odd factor: the even rows turned, and the parities' and sines' gaps.
    Neither: nothing, a turned row shows in the signed inputs.

    Raises:
        ValueError: The two presentations were read by different heads.
    """
    if (stored.parity_odd, stored.sign_carrier) != (presented.parity_odd, presented.sign_carrier):
        msg = "the two presentations were read by different heads"
        raise ValueError(msg)
    mine = np.flatnonzero(match.index >= 0)
    theirs, sign = match.index[mine], match.sign[mine]
    if stored.sign_carrier:
        return {
            "other_rows_turned": float(((sign < 0) & ~stored.sign_rows[mine]).sum()),
            "sign_rows": gap(
                stored.sign_rows[mine].astype(float), presented.sign_rows[theirs].astype(float)
            ),
        }
    if not stored.parity_odd:
        return {}
    return {
        "even_rows_turned": float(((sign < 0) & ~stored.odd[mine]).sum()),
        "sines": gap(sign * stored.sines[mine], presented.sines[theirs]),
        "odd": gap(stored.odd[mine].astype(float), presented.odd[theirs].astype(float)),
    }


PairRow = tuple[float, "FloatArray", "FloatArray", bool]


def listed_twice(built: Inputs) -> int:
    """Return how many pairs are listed more than once, in either orientation."""
    return len(built.pairs) - len({(min(p, q), max(p, q)) for p, q in built.pairs.tolist()})


def pair_rows(built: Inputs, renamed: NDArray[np.int64] | None) -> dict[tuple[int, int], PairRow]:
    """Return each pair's class, features, head force constants and whether it is reversed.

    Keyed by its two primitives, unordered; ``renamed`` gives a presented primitive its
    name in the molecule (−1: unmatched, the pair is left out). The force constants keep
    the order the head reads them, so a pair that arrives reversed shows.
    """
    found: dict[tuple[int, int], PairRow] = {}
    for row, (first, second) in enumerate(built.pairs):
        a, b = (
            (int(first), int(second))
            if renamed is None
            else (int(renamed[first]), int(renamed[second]))
        )
        if a < 0 or b < 0:
            continue
        found[min(a, b), max(a, b)] = (
            float(built.pair_classes[row]),
            built.pair_features[row],
            built.low[row],
            a > b,
        )
    return found


def pair_gaps(stored: Inputs, presented: Inputs, match: Match) -> dict[str, float]:
    """Return the pairs on one side only, those reversed, and the pair inputs' gaps."""
    mine = np.flatnonzero(match.index >= 0)
    renamed = np.full(len(presented.wilson_b), -1, dtype=np.int64)
    renamed[match.index[mine]] = mine
    matched = np.zeros(len(match.index), dtype=bool)
    matched[mine] = True
    here = {
        key: row
        for key, row in pair_rows(stored, None).items()
        if matched[key[0]] and matched[key[1]]
    }
    there = pair_rows(presented, renamed)
    common = sorted(here.keys() & there.keys())
    found = {
        "pairs_one_side": float(len(here.keys() ^ there.keys())),
        "pairs_listed_twice": float(listed_twice(stored) + listed_twice(presented)),
        "pairs_reversed": float(sum(there[key][3] for key in common)),
    }
    for column, name in enumerate(("pair_classes", "pair_features", "pair_force_constants")):
        found[name] = (
            gap(
                np.stack([np.atleast_1d(here[k][column]) for k in common]),
                np.stack([np.atleast_1d(there[k][column]) for k in common]),
            )
            if common
            else 0.0
        )
    return found


def gaps(stored: Inputs, presented: Inputs, change: Change) -> dict[str, float]:
    """Return every input's gap for one presentation (``failing`` judges them)."""
    return atom_gaps(stored, presented, change) | primitive_gaps(stored, presented, change)


def failing(found: dict[str, float]) -> list[str]:
    """Return the inputs of one presentation that break the gauge, empty when it passes."""
    counted = [name for name in COUNTED if found.get(name, 0.0)]
    judged = [
        name
        for name, value in found.items()
        # Written as "not ≤" so that a NaN, which compares false either way, fails.
        if name not in REPORTED and name not in COUNTED and not value <= INPUT_TOLERANCE
    ]
    changed = ["primitive_count"] if found.get("primitives_changed", 0.0) else []
    return counted + changed + judged
