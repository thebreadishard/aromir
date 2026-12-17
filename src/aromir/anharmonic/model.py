"""The model x2*: each B3LYP mode's anharmonic shift from its GFN2-xTB partner's.

x2* is kernel ridge on the inputs FX — the mode's family, ω/1000, its hydrogen share h,
its out-of-plane share o and the GVPT2 shift of the matched GFN2-xTB mode — trained on the
pooled table of 37 molecules whose B3LYP VPT2 shifts are known, at the configuration a
nested read chose per family. The artefact (``x2star_v3.json``) is that table, not a
fitted model: every prediction fits and predicts in one call, as the registered read did.
Loading it predicts its probe rows, so a changed feature, configuration or library shows
before any force field is computed.

Per B3LYP mode the step is the model's shift with its family's bar, or no step with a
reason: a large-amplitude mode, a mode without a GFN2-xTB partner, a partner outside
perturbation theory's domain, a family and range nothing was measured in, or a family
the certificate's rule names differently. The bar is the rms of the step against its VPT2
label on the target molecules — or, where a dated amendment pooled it over more molecules,
that amendment's — and not an error of a position; for a mode of family 'other' with an
out-of-plane share of 0.8 or more it was not measured, and no bar is carried.

Both matches, B3LYP mode to GFN2-xTB mode and corrected band to B3LYP mode, are
``match_sets``: one mode to one mode where that overlap holds, otherwise near-degenerate
set to set, so a degenerate pair is not refused for its basis.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from importlib import resources
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from scipy.linalg import solve
from scipy.optimize import linear_sum_assignment

from aromir import families
from aromir.anharmonic.qff import masses_amu
from aromir.constants import ANGSTROM_PER_BOHR
from aromir.molecule import Geometry
from aromir.vibrations import Modes

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from aromir.molecule import FloatArray

ARTEFACT_FILE: Final = "x2star_v3.json"
FORMAT: Final = 3
MODEL: Final = "x2*"
SUPERSEDED: Final = {
    2: "its training table was built with the one-to-one match to the xtb field, which "
    "refused a degenerate pair for its basis"
}
FEATURE_FAMILIES: Final = ("CH-stretch", "CH-oop", "ring-ip", "other")
"""The family one-hot columns of the inputs, in the training's order."""
TABLE_KEYS: Final = ("omega", "delta", "family", "h", "o", "xtb")
REQUIRED: Final = (
    "commit",
    "registration",
    "decisions",
    "scope",
    "training_molecules",
    "windows",
    "molecules",
    "targets",
    "elements",
    "compositions",
    "probes",
    "bars",
)
AMENDMENTS: Final = "bar_amendments"
AMENDMENT_KEYS: Final = (
    "family",
    "registered_cm",
    "printed_cm",
    "molecules",
    "modes",
    "basis",
    "larger_on",
    "record",
    "registration",
)
PROBE_TOLERANCE_CM: Final = 1e-6
"""A probe's shift here against the fit's: libraries move the solve by about 1e-10 cm⁻¹,
a wrong feature, configuration or table row by whole cm⁻¹."""
MIN_PROBES: Final = 10
FEW_MOLECULES: Final = 5
"""A composition the training table holds fewer molecules of is named on the certificate."""
NOT_MEASURED_FAMILY: Final = "other"
NOT_MEASURED_O: Final = 0.8
KRR_ALPHAS: Final = (1e-2, 1e-1, 1.0)
KRR_GAMMAS: Final = (0.3, 1.0, 3.0)
"""Divided by the number of input columns: the inputs are standardised."""

MIN_OVERLAP: Final = 0.5
"""A mode whose one-to-one partner overlaps less (squared) is read as a member of a set."""
SET_TOLERANCE_CM: Final = 1.0
"""Modes chained by gaps in ω of at most this form one near-degenerate set: it covers the
numerical splitting of an exact degeneracy (stored Hessians split benzene's pairs by up
to 0.62 cm⁻¹) and chains few unrelated neighbours (3 would chain the C–H stretches)."""
SET_MIN_OVERLAP: Final = 0.8
"""A mode read as a set must lie this far in the span of the set's partners."""
SET_MAX_MODES: Final = 4
"""A chained set of more modes is a crowded stretch of spectrum, not a degenerate level."""

SP_CC_MAX_BOHR: Final = 1.25 / ANGSTROM_PER_BOHR
"""A C–C this short makes both carbons sp (C≡C 1.20 Å; aromatic C–C 1.36 Å or more)."""
XH_BOND_MAX_BOHR: Final = 1.15 / ANGSTROM_PER_BOHR
"""A hydrogen this close to an atom is bonded to it."""
LARGE_AMPLITUDE_SHARE: Final = 0.5
LABILE_PARTNERS: Final = ("N", "O")
PLANAR_BOHR: Final = 0.5

LARGE_AMPLITUDE: Final = "large-amplitude"
NO_XTB_PARTNER: Final = "no-xtb-partner"
XTB_PARTNER_MARKED: Final = "xtb-partner-marked"
UNMEASURED: Final = "unmeasured"
MIXED_BAND: Final = "mixed-band"
MIXED_SET: Final = "set-of-two-families"
FAMILY_MISMATCH: Final = "family-mismatch"
_SET_TEXT: Final = (
    f"a near-degenerate set of at most {SET_MAX_MODES} of them that holds {SET_MIN_OVERLAP} of it"
)
REASON_TEXT: Final = {
    LARGE_AMPLITUDE: "a large-amplitude mode (half or more of its hydrogen motion on an "
    "sp-carbon, N–H or O–H hydrogen): the model was not trained on such modes",
    NO_XTB_PARTNER: f"no GFN2-xTB mode matches this B3LYP mode (overlap below {MIN_OVERLAP}) "
    f"and neither does {_SET_TEXT}, so the model has no input for it",
    XTB_PARTNER_MARKED: "the matched GFN2-xTB mode is outside perturbation theory's domain, "
    "so its shift is not a number the theory can state",
    UNMEASURED: "no model was measured for this family in this range",
    MIXED_BAND: f"the corrected band mixes B3LYP modes (its partner overlaps below "
    f"{MIN_OVERLAP}, and it has no partner in {_SET_TEXT}), so no mode's step is its own",
    MIXED_SET: "the corrected band lies in a near-degenerate set of B3LYP modes of different "
    "families, so no family's step and bar are its own",
    FAMILY_MISMATCH: "the step's family rule and the certificate's name different families "
    "for this mode, so no family's model is its own",
}
NOT_MEASURED_TEXT: Final = (
    f"the step's error is not measured for this kind of mode (family '{NOT_MEASURED_FAMILY}' "
    f"with an out-of-plane share of {NOT_MEASURED_O} or more)"
)

Table = dict[str, "NDArray[Any]"]


class ArtefactError(ValueError):
    """The model's artefact cannot be traced to its read or is not reproduced here."""


def config_name(alpha: float, gamma: float) -> str:
    """Return a configuration's name as the artefact writes it."""
    return f"krr-FX α={alpha:g} γ={gamma:g}"


CONFIGS: Final = {config_name(a, g): (a, g) for a in KRR_ALPHAS for g in KRR_GAMMAS}


def _inputs(table: Table) -> FloatArray:
    """Return the input columns FX: family one-hot, ω/1000, h, o, the partner's shift."""
    onehot = np.stack([(table["family"] == f).astype(float) for f in FEATURE_FAMILIES], axis=1)
    columns = [table["omega"][:, None] / 1000.0, table["h"][:, None], table["o"][:, None]]
    return np.hstack([onehot, *columns, table["xtb"][:, None]])


def predict(config: str, train: Table, test: Table) -> FloatArray:
    """Return x2*'s shift of every test row: kernel ridge with an RBF kernel on FX.

    Inputs and targets are standardised on the training table; a row of a family the
    table lacks gets the table's mean shift.
    """
    alpha, gamma = CONFIGS[config]
    x, xt = _inputs(train), _inputs(test)
    mean, std = x.mean(axis=0), x.std(axis=0)
    std[std == 0] = 1.0
    x, xt = (x - mean) / std, (xt - mean) / std
    y_mean, y_std = float(train["delta"].mean()), float(train["delta"].std()) or 1.0
    y = (train["delta"] - y_mean) / y_std
    width = gamma / x.shape[1]
    kernel = np.exp(-width * _squared_distances(x, x))
    kernel.flat[:: len(x) + 1] += alpha
    dual = solve(kernel, y, assume_a="pos", overwrite_a=True)
    out = np.exp(-width * _squared_distances(xt, x)) @ dual * y_std + y_mean
    seen = np.isin(test["family"], np.unique(train["family"]))
    out[~seen] = float(train["delta"].mean())
    return np.asarray(out, dtype=float)


def _squared_distances(a: FloatArray, b: FloatArray) -> FloatArray:
    """Return |a_i − b_j|², computed as scikit-learn's RBF kernel computes it."""
    out = (a * a).sum(axis=1)[:, None] - 2 * a @ b.T + (b * b).sum(axis=1)[None, :]
    np.maximum(out, 0, out=out)
    if a is b:
        np.fill_diagonal(out, 0)
    return np.asarray(out, dtype=float)


@dataclass(frozen=True)
class FamilyModel:
    """One family's model in one window: its configuration and its bars.

    Attributes:
        config: The configuration the nested read chose.
        bar_cm: The registered bar: the step's rms against the targets' VPT2 labels.
        n_training_modes: The family's rows in the window's table.
        n_target_rows: The target modes the bar was read on.
        per_target_rms_cm: That rms on each target molecule.
    """

    config: str
    bar_cm: float
    n_training_modes: int
    n_target_rows: int
    per_target_rms_cm: dict[str, float]


@dataclass(frozen=True, eq=False)
class Window:
    """A reading window's training table and its families' models."""

    name: str
    bounds: tuple[float, float]
    families: dict[str, FamilyModel]
    table: Table

    def holds(self, omega: FloatArray) -> NDArray[np.bool_]:
        """Return which positions lie inside the window, both bounds included."""
        return np.asarray((omega >= self.bounds[0]) & (omega <= self.bounds[1]), dtype=bool)


@dataclass(frozen=True, eq=False)
class Artefact:
    """The checked artefact: its windows and the rest of its record."""

    windows: tuple[Window, ...]
    header: dict[str, Any]

    @property
    def elements(self) -> frozenset[str]:
        """The elements of the training molecules: the model has seen no other."""
        return frozenset(self.header["elements"])

    def registered_bars(self) -> dict[str, float]:
        """Return each family's registered bar, cm⁻¹."""
        return {f: m.bar_cm for w in self.windows for f, m in w.families.items()}

    def bars(self) -> dict[str, float]:
        """Return each family's bar as it is printed: the registered one, or the amended one."""
        amended = {a["family"]: a["printed_cm"] for a in self.header[AMENDMENTS]}
        return {f: amended.get(f, bar) for f, bar in self.registered_bars().items()}

    def composition(self, symbols: tuple[str, ...]) -> dict[str, Any]:
        """Return how many training molecules hold exactly these elements, and if that is few."""
        key = ",".join(sorted(set(symbols)))
        n = int(self.header["compositions"].get(key, 0))
        return {
            "elements": key,
            "training_molecules": n,
            "of": len(self.header["training_molecules"]),
            "few": n < FEW_MOLECULES,
        }

    def seen(self, smiles: str) -> dict[str, Any]:
        """Return whether the model has seen a molecule: in its table, as a target, or not."""
        for role, key in (("training", "molecules"), ("target", "targets")):
            for name, listed in self.header[key].items():
                if listed == smiles:
                    return {"role": role, "id": name}
        return {"role": "unseen", "id": None}

    def record(self) -> dict[str, Any]:
        """Return what a result keeps of the artefact: its source, its bars, its targets."""
        return {
            "file": ARTEFACT_FILE,
            "commit": self.header["commit"],
            "written": self.header["written"],
            "bars_cm": self.bars(),
            AMENDMENTS: self.header[AMENDMENTS],
            "training_molecules": len(self.header["training_molecules"]),
            "elements": sorted(self.elements),
            "target_composition": self.header["target_composition"],
            "targets": {
                f: {"rows": m.n_target_rows, "per_target_rms_cm": m.per_target_rms_cm}
                for w in self.windows
                for f, m in w.families.items()
            },
        }


def registered_bars_of(artefact_record: dict[str, Any]) -> dict[str, float]:
    """Return a result's registered bars: its printed bars with each amended one put back.

    Raises:
        ArtefactError: The printed bars are not the amendments' for an amended family.
    """
    printed, amendments = dict(artefact_record["bars_cm"]), artefact_record.get(AMENDMENTS, [])
    stray = [a["family"] for a in amendments if printed.get(a["family"]) != a["printed_cm"]]
    if stray:
        msg = f"the record's printed bars {printed} are not its amendments' for {stray}"
        raise ArtefactError(msg)
    return printed | {a["family"]: a["registered_cm"] for a in amendments}


def _window(name: str, raw: dict[str, Any]) -> Window:
    """Return one window of the record, checked: equal columns, known configurations, counts."""
    table = {
        k: np.asarray(raw["table"][k], dtype=str if k == "family" else float) for k in TABLE_KEYS
    }
    if len({len(v) for v in table.values()}) != 1 or not len(table["omega"]):
        msg = f"window {name}: the training table's columns are empty or differ in length"
        raise ArtefactError(msg)
    models = {}
    for family, m in raw["families"].items():
        count = int((table["family"] == family).sum())
        if family not in FEATURE_FAMILIES or m["config"] not in CONFIGS:
            msg = f"window {name}: family {family!r} with configuration {m['config']!r}"
            raise ArtefactError(msg)
        if count != m["n_training_modes"] or not count:
            msg = f"window {name}: {count} {family} rows, the record says {m['n_training_modes']}"
            raise ArtefactError(msg)
        models[family] = FamilyModel(
            m["config"], m["bar_cm"], count, m["n_target_rows"], m["per_target_rms_cm"]
        )
    low, high = raw["window"]
    bounds = (float(low), math.inf if high is None else float(high))
    return Window(name, bounds, models, table)


def _check_probes(windows: tuple[Window, ...], probes: list[dict[str, Any]]) -> None:
    """Refuse the artefact unless this machine's model reproduces every probe row."""
    by_name = {w.name: w for w in windows}
    covered = {(p["window"], p["family"]) for p in probes}
    modelled = {(w.name, f) for w in windows for f in w.families}
    if len(probes) < MIN_PROBES or covered != modelled:
        msg = f"{len(probes)} probe rows over {sorted(covered)}: too few, or not every family"
        raise ArtefactError(msg)
    for p in probes:
        window = by_name[p["window"]]
        row = {k: np.array([p[k]], dtype=str if k == "family" else float) for k in TABLE_KEYS}
        got = float(predict(window.families[p["family"]].config, window.table, row)[0])
        if not abs(got - p["shift_cm"]) <= PROBE_TOLERANCE_CM:
            msg = (
                f"the probe at {p['omega']:.1f} cm⁻¹ ({p['family']}) gives {got:.6f} cm⁻¹ here "
                f"against the fit's {p['shift_cm']:.6f}: "
                "this code or its libraries are not the fit's"
            )
            raise ArtefactError(msg)


def _check_amendments(windows: tuple[Window, ...], raw: dict[str, Any]) -> None:
    """Refuse amendments that are not one per modelled family with their fields and numbers."""
    amendments = raw.get(AMENDMENTS)
    if not isinstance(amendments, list):
        msg = f"no list {AMENDMENTS!r}: an artefact with only registered bars states an empty one"
        raise ArtefactError(msg)
    models = {f: m for w in windows for f, m in w.families.items()}
    named = [a.get("family") for a in amendments]
    if len(set(named)) != len(named) or not set(named) <= set(models):
        msg = f"amendments name {named}: each must name one modelled family once"
        raise ArtefactError(msg)
    for a in amendments:
        missing = [k for k in AMENDMENT_KEYS if k not in a]
        if missing:
            msg = f"the {a['family']} amendment lacks {missing}"
            raise ArtefactError(msg)
        if a["registered_cm"] != models[a["family"]].bar_cm:
            msg = f"the {a['family']} amendment replaces a bar the family does not have"
            raise ArtefactError(msg)
        if not (isinstance(a["printed_cm"], float) and a["printed_cm"] > 0):
            msg = f"the {a['family']} amendment prints {a['printed_cm']!r}, not a positive number"
            raise ArtefactError(msg)
        if not a["larger_on"]["rms_cm"] > a["printed_cm"]:
            msg = f"the {a['family']} amendment names a molecule on which the step fared no worse"
            raise ArtefactError(msg)


def check(raw: dict[str, Any]) -> Artefact:
    """Return the artefact's record as a checked object.

    Raises:
        ArtefactError: Another format or model, a record that does not name its reads,
            commit and training molecules, a family modelled in two windows, a probe row
            this machine does not reproduce, or a malformed amendment.
    """
    if raw.get("format") in SUPERSEDED:
        msg = f"format {raw['format']} is superseded: {SUPERSEDED[raw['format']]}"
        raise ArtefactError(msg)
    if raw.get("format") != FORMAT or raw.get("model") != MODEL:
        msg = (
            f"format {raw.get('format')!r} of {raw.get('model')!r}; "
            f"aromir reads {FORMAT} of {MODEL}"
        )
        raise ArtefactError(msg)
    missing = [k for k in REQUIRED if not raw.get(k)]
    untraced = [
        n
        for n, w in raw.get("windows", {}).items()
        if not all(w.get(k) for k in ("s2b_read", "s3_read", "route_rule"))
    ]
    if missing or untraced:
        msg = f"not traced to a read: missing {missing}, windows without their reads {untraced}"
        raise ArtefactError(msg)
    windows = tuple(_window(n, w) for n, w in raw["windows"].items())
    modelled = [f for w in windows for f in w.families]
    if len(set(modelled)) != len(modelled):
        msg = f"a family has a model in two windows: {sorted(modelled)}"
        raise ArtefactError(msg)
    _check_probes(windows, raw["probes"])
    _check_amendments(windows, raw)
    return Artefact(windows, {k: v for k, v in raw.items() if k != "windows"})


def load() -> Artefact:
    """Return the artefact shipped with the package, checked (``check``)."""
    text = resources.files("aromir.anharmonic").joinpath(ARTEFACT_FILE).read_text(encoding="utf-8")
    return check(json.loads(text))


@dataclass(frozen=True, eq=False)
class SetMatch:
    """``match_sets``' answer, per mode of the first side.

    Attributes:
        partner: The one-to-one partner on the other side; −1 without a match.
        overlap: The squared overlap read: with the partner, or with the set's span.
        set_wise: Matched as a set after the one-to-one overlap fell below the line.
        weights: Each matched mode's row sums to 1: 1 at the partner, or the set's squared
            overlaps, normalised.
    """

    partner: NDArray[np.int64]
    overlap: FloatArray
    set_wise: NDArray[np.bool_]
    weights: FloatArray

    def carry(self, values: FloatArray) -> FloatArray:
        """Return the values carried over: the partner's, or the set's weighted mean."""
        out = np.full(len(self.partner), np.nan)
        one = (self.partner >= 0) & ~self.set_wise
        out[one] = values[self.partner[one]]
        for i in np.flatnonzero(self.set_wise):
            members = np.flatnonzero(self.weights[i])
            out[i] = self.weights[i, members] @ values[members]
        return out

    def flagged(self, flags: NDArray[np.bool_]) -> NDArray[np.bool_]:
        """Return whether a matched mode's partner — or any member of its set — is flagged.

        A flagged member's value is not bounded, so no share of it is small: at 4 % of the
        weight a marked shift of +180 moved a mean of −10 to −2.4.
        """
        return np.asarray(((self.weights > 0) & flags[None, :]).any(axis=1), dtype=bool)


def _mode_sets(omega: FloatArray) -> NDArray[np.int64]:
    """Return per mode the number of its near-degenerate set, chained by small gaps in ω."""
    order = np.argsort(omega, kind="stable")
    label = np.empty(len(omega), dtype=np.int64)
    label[order] = np.concatenate([[0], np.cumsum(np.diff(omega[order]) > SET_TOLERANCE_CM)])
    return label


def match_sets(omega: FloatArray, q: FloatArray, q_other: FloatArray) -> SetMatch:
    """Match modes ``q`` (ω ``omega``) to the modes ``q_other``, one to one or set to set.

    1. The one-to-one assignment of largest total squared overlap gives mode i its partner
       p(i); at a squared overlap of ``MIN_OVERLAP`` or more that is the match.
    2. Otherwise i's set S holds the modes chained to it by gaps in ω of at most
       ``SET_TOLERANCE_CM``; the other side's set is T = p(S). The overlap read is the
       squared norm of i's projection on the span of T.
    3. At ``SET_MIN_OVERLAP`` or more i is matched as a set and carries T's values weighted
       by squared overlap; below it, i has no match. A set of more than
       ``SET_MAX_MODES`` modes is not read as a set.

    Two vectors of a degenerate pair are an arbitrary basis of a plane, so one vector's
    overlap with one vector is anything between 0 and 1 while the planes coincide
    (benzene's pair at 1655 cm⁻¹ overlapped a fresh field at 0.498 and 0.487). A mode
    alone in its set whose partner is alone in its set is read as step 1 reads it.

    Raises:
        ValueError: The arrays do not match, or the first side has more modes.
    """
    if (
        q.shape[0] != q_other.shape[0]
        or q.shape[1] > q_other.shape[1]
        or omega.shape != (q.shape[1],)
    ):
        msg = f"modes {q.shape} at {omega.shape} positions against modes {q_other.shape}"
        raise ValueError(msg)
    squared = (q.T @ q_other) ** 2
    rows, columns = linear_sum_assignment(-squared)
    partner = np.full(q.shape[1], -1, dtype=np.int64)
    best = np.zeros(q.shape[1])
    best[rows] = squared[rows, columns]
    partner[rows] = columns
    sets = _mode_sets(omega)
    overlap, weights = best.copy(), np.zeros_like(squared)
    single = best >= MIN_OVERLAP
    set_wise = np.zeros(len(omega), dtype=bool)
    weights[single, partner[single]] = 1.0
    for i in np.flatnonzero(~single):
        partners = partner[sets == sets[i]]
        if len(partners) == 1 or len(partners) > SET_MAX_MODES:
            continue
        overlap[i] = squared[i, partners].sum()
        if overlap[i] >= SET_MIN_OVERLAP:
            weights[i, partners] = squared[i, partners] / overlap[i]
            set_wise[i] = True
    return SetMatch(np.where(single | set_wise, partner, -1), overlap, set_wise, weights)


@dataclass(frozen=True, eq=False)
class StepModes:
    """A molecule's harmonic modes as the step reads them.

    Attributes:
        symbols: The elements, in atom order.
        coords_bohr: The geometry, shape (N, 3).
        omega_cm: Harmonic positions, ascending.
        q: Mass-weighted modes as columns, signs fixed (``qff.fix_mode_signs``).
    """

    symbols: tuple[str, ...]
    coords_bohr: FloatArray
    omega_cm: FloatArray
    q: FloatArray


def _hydrogen_share_on(modes: StepModes, partners: tuple[str, ...]) -> FloatArray:
    """Return per mode the share of its hydrogen motion on H bound to an sp carbon or a partner."""
    symbols = np.array(modes.symbols)
    x = modes.coords_bohr
    n = len(symbols)
    distance = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=2)
    carbon = symbols == "C"
    sp = carbon & ((distance < SP_CC_MAX_BOHR) & carbon[None, :] & ~np.eye(n, dtype=bool)).any(
        axis=1
    )
    sp |= np.isin(symbols, partners)
    hydrogen = symbols == "H"
    bound = hydrogen & ((distance < XH_BOND_MAX_BOHR) & sp[None, :]).any(axis=1)
    amplitude = (modes.q.reshape(n, 3, -1) ** 2).sum(axis=1)
    total = amplitude[hydrogen].sum(axis=0)
    share: FloatArray = np.divide(
        amplitude[bound].sum(axis=0), total, out=np.zeros_like(total), where=total > 0
    )
    return share


def _shares(modes: StepModes) -> tuple[FloatArray, FloatArray]:
    """Return per mode its hydrogen share h and its share along the plane's normal o.

    The normal is the axis of the largest principal moment; o is read for every molecule,
    planar or not, as the training read it.
    """
    n = len(modes.symbols)
    masses = masses_amu(modes.symbols)
    amplitude = (modes.q.reshape(n, 3, -1) ** 2).sum(axis=1)
    hydrogen = np.array(modes.symbols) == "H"
    h = amplitude[hydrogen].sum(axis=0) if hydrogen.any() else np.zeros(modes.q.shape[1])
    x = modes.coords_bohr - (modes.coords_bohr * masses[:, None]).sum(axis=0) / masses.sum()
    inertia = sum(
        m * (np.dot(r, r) * np.eye(3) - np.outer(r, r)) for r, m in zip(x, masses, strict=True)
    )
    moments, axes = np.linalg.eigh(inertia)
    normal = axes[:, np.argmax(moments)]
    o = ((modes.q.reshape(n, 3, -1) * normal[None, :, None]).sum(axis=1) ** 2).sum(axis=0)
    return np.asarray(h, dtype=float), np.asarray(o, dtype=float)


@dataclass(frozen=True)
class ModeStep:
    """One B3LYP mode's step: Δ_anh with its family's bar, or None with the reason."""

    mode: int
    omega_cm: float
    family: str
    h: float
    o: float
    xtb_overlap: float
    delta_anh_cm: float | None
    reason: str | None
    bar_cm: float | None
    error_not_measured: bool
    window: str | None

    def as_record(self) -> dict[str, Any]:
        """Return the step as a JSON-ready record."""
        return asdict(self)


@dataclass(frozen=True)
class XtbModes:
    """The GFN2-xTB field as the step reads it: each mode's shift, its mark, the modes."""

    delta_cm: FloatArray
    marked: NDArray[np.bool_]
    q: FloatArray


def _described(modes: StepModes, xtb: XtbModes) -> Table:
    """Return the modes' inputs and flags, with their GFN2-xTB partners' shifts."""
    h, o = _shares(modes)
    geometry = Geometry(modes.symbols, modes.coords_bohr)
    family = families.classify(geometry, Modes(modes.omega_cm, modes.q))
    match = match_sets(modes.omega_cm, modes.q, xtb.q)
    return {
        "omega": modes.omega_cm,
        "family": np.array(family),
        "h": h,
        "o": o,
        "xtb": match.carry(xtb.delta_cm),
        "xtb_overlap": match.overlap,
        "large_amplitude": _hydrogen_share_on(modes, LABILE_PARTNERS) >= LARGE_AMPLITUDE_SHARE,
        "no_xtb": match.partner < 0,
        "marked": match.flagged(xtb.marked),
    }


def mode_steps(modes: StepModes, xtb: XtbModes, artefact: Artefact) -> list[ModeStep]:
    """Return per B3LYP mode, in the modes' order, its step or the reason it has none."""
    table = _described(modes, xtb)
    n = len(modes.omega_cm)
    reason: list[str | None] = [None] * n
    for code, flag in (
        (LARGE_AMPLITUDE, table["large_amplitude"]),
        (NO_XTB_PARTNER, table["no_xtb"]),
        (XTB_PARTNER_MARKED, table["marked"]),
    ):
        for flagged_mode in np.flatnonzero(flag):
            reason[flagged_mode] = reason[flagged_mode] or code
    usable = np.array([r is None for r in reason])
    delta, bar = np.full(n, np.nan), np.full(n, np.nan)
    window_of: list[str | None] = [None] * n
    printed = artefact.bars()
    for window in artefact.windows:
        at = np.flatnonzero(usable & window.holds(table["omega"]))
        if not len(at):
            continue
        test = {k: table[k][at] for k in TABLE_KEYS if k != "delta"} | {"delta": np.zeros(len(at))}
        for family, model in window.families.items():
            chosen = test["family"] == family
            if chosen.any():
                delta[at[chosen]] = predict(model.config, window.table, test)[chosen]
                bar[at[chosen]] = printed[family]
                for member in at[chosen]:
                    window_of[int(member)] = window.name
    out = []
    for i in range(n):
        if reason[i] is None and not np.isfinite(delta[i]):
            reason[i] = UNMEASURED
        stepped = reason[i] is None
        flagged = bool(
            stepped
            and table["family"][i] == NOT_MEASURED_FAMILY
            and table["o"][i] >= NOT_MEASURED_O
        )
        out.append(
            ModeStep(
                mode=i,
                omega_cm=float(table["omega"][i]),
                family=str(table["family"][i]),
                h=float(table["h"][i]),
                o=float(table["o"][i]),
                xtb_overlap=float(table["xtb_overlap"][i]),
                delta_anh_cm=float(delta[i]) if stepped else None,
                reason=reason[i],
                bar_cm=float(bar[i]) if stepped and not flagged else None,
                error_not_measured=flagged,
                window=window_of[i],
            )
        )
    return out


def agree_on_family(steps: list[ModeStep], certified: list[str]) -> list[ModeStep]:
    """Return the steps with every mode withheld whose family the certificate names otherwise."""
    if len(certified) != len(steps):
        msg = f"{len(certified)} families for {len(steps)} steps"
        raise ValueError(msg)
    return [
        s
        if s.family == f or s.reason is not None
        else replace(
            s, delta_anh_cm=None, reason=FAMILY_MISMATCH, bar_cm=None, error_not_measured=False
        )
        for s, f in zip(steps, certified, strict=True)
    ]


@dataclass(frozen=True)
class BandStep:
    """A corrected band's step: its B3LYP partner, the overlap read, and what it carries."""

    mode: int | None
    overlap: float
    delta_anh_cm: float | None
    reason: str | None
    bar_cm: float | None
    error_not_measured: bool
    set_wise: bool

    def as_record(self) -> dict[str, Any]:
        """Return the band's step as a JSON-ready record."""
        return asdict(self)


def _withheld(mode: int | None, overlap: float, reason: str | None, *, set_wise: bool) -> BandStep:
    """Return a band's step that carries nothing, for the reason given."""
    return BandStep(
        mode=mode,
        overlap=overlap,
        delta_anh_cm=None,
        reason=reason,
        bar_cm=None,
        error_not_measured=False,
        set_wise=set_wise,
    )


def _set_band(match: SetMatch, k: int, steps: list[ModeStep]) -> BandStep:
    """Return the step of a band matched as a set: its members' overlap-weighted mean.

    One member without a step leaves the band without one (the heaviest such member's
    reason): what it would have carried is not known, so no share of it is small. Members
    of different families leave it without one too: a band prints one family and one bar.
    """
    members = [
        (float(match.weights[k, j]), steps[int(j)]) for j in np.flatnonzero(match.weights[k])
    ]
    without = sorted(((w, s) for w, s in members if s.reason is not None), key=lambda m: -m[0])
    partner, overlap = int(match.partner[k]), float(match.overlap[k])
    if without:
        return _withheld(partner, overlap, without[0][1].reason, set_wise=True)
    if len({s.family for _, s in members}) != 1:
        return _withheld(partner, overlap, MIXED_SET, set_wise=True)
    delta = sum(w * (s.delta_anh_cm or 0.0) for w, s in members) / sum(w for w, _ in members)
    flagged = any(s.error_not_measured for _, s in members)
    bar = None if flagged else members[0][1].bar_cm
    return BandStep(
        mode=partner,
        overlap=overlap,
        delta_anh_cm=float(delta),
        reason=None,
        bar_cm=bar,
        error_not_measured=flagged,
        set_wise=True,
    )


def carry_to_bands(
    omega_bands: FloatArray, q_bands: FloatArray, q_modes: FloatArray, steps: list[ModeStep]
) -> list[BandStep]:
    """Return each corrected band's step, matched to the B3LYP modes by overlap, never by rank."""
    if len(steps) != q_modes.shape[1]:
        msg = f"{len(steps)} steps for {q_modes.shape[1]} B3LYP modes"
        raise ValueError(msg)
    match = match_sets(omega_bands, q_bands, q_modes)
    out = []
    for k, partner in enumerate(match.partner):
        if partner < 0:
            out.append(_withheld(None, float(match.overlap[k]), MIXED_BAND, set_wise=False))
        elif match.set_wise[k]:
            out.append(_set_band(match, k, steps))
        else:
            s = steps[int(partner)]
            out.append(
                BandStep(
                    mode=int(partner),
                    overlap=float(match.overlap[k]),
                    delta_anh_cm=s.delta_anh_cm,
                    reason=s.reason,
                    bar_cm=s.bar_cm,
                    error_not_measured=s.error_not_measured,
                    set_wise=False,
                )
            )
    return out
