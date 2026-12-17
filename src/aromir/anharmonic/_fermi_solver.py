"""Polyads of Fermi-resonant states, solved variationally: pyVPT2's solver, vendored.

Copied from pyVPT2 (https://github.com/philipmnel/pyvpt2), ``pyvpt2/fermi_solver.py`` and
``process_fermi_solver`` of ``pyvpt2/vpt2.py`` at commit 1ccd185a (19 October 2026), which
merges the polyads one interaction bridges and assigns eigenvalues to states one to one.
That fix is on pyVPT2's master but in no release (0.1.2, September 2024, lacks it), and
pyVPT2 imports psi4 when it is loaded, which no pip install of aromir can provide; the
solver itself needs numpy only. The copy changes names, types and layout, not the
arithmetic; it is to be replaced by the released package once a release holds the fix.

pyVPT2's licence (BSD 3-Clause):

Copyright 2021-2024 Philip Nelson

Redistribution and use in source and binary forms, with or without modification, are
permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of
   conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice, this list of
   conditions and the following disclaimer in the documentation and/or other materials
   provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors may be used
   to endorse or promote products derived from this software without specific prior
   written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS
OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR
TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np

if TYPE_CHECKING:
    from aromir.molecule import FloatArray

State = tuple[int, ...]
Resonance = tuple[int, tuple[int, int]]
"""(k, (i, j)): the fundamental k in resonance with the overtone or combination i + j."""

PROVENANCE: Final = "pyVPT2 1ccd185a (philipmnel/pyvpt2, BSD-3-Clause), vendored"
_OVERTONE: Final = 1
_COMBINATION: Final = 2


@dataclass(frozen=True)
class _Interaction:
    """Two coupled states with their energies, the cubic constant and the Fermi type."""

    left: State
    left_nu: float
    right: State
    right_nu: float
    phi: float
    kind: int


class _Polyad:
    """States coupled by Fermi interactions, and their effective Hamiltonian."""

    def __init__(self, interaction: _Interaction) -> None:
        self.states: set[State] = set()
        self.nu: dict[State, float] = {}
        self.couplings: dict[tuple[State, State], tuple[float, int]] = {}
        self.add(interaction)

    def add(self, interaction: _Interaction) -> None:
        self.states.update([interaction.left, interaction.right])
        self.nu[interaction.left] = interaction.left_nu
        self.nu[interaction.right] = interaction.right_nu
        self.couplings[interaction.left, interaction.right] = (interaction.phi, interaction.kind)

    def merge(self, other: _Polyad) -> None:
        self.states.update(other.states)
        self.nu.update(other.nu)
        self.couplings.update(other.couplings)

    def solve(self) -> dict[State, float]:
        """Return each state's eigenvalue, one eigenvalue per state.

        Repeatedly the largest remaining squared coefficient (state row, eigenvector column)
        is taken and both are retired: taking each eigenvector's own largest component
        instead can give two eigenvectors the same state.
        """
        index = {state: i for i, state in enumerate(self.states)}
        hamiltonian = np.zeros((len(index), len(index)))
        for state, i in index.items():
            hamiltonian[i, i] = self.nu[state]
        for (left, right), (phi, kind) in self.couplings.items():
            i, j = index[left], index[right]
            element = phi / 4 if kind == _OVERTONE else phi / (np.sqrt(2) * 2)
            hamiltonian[i, j] = hamiltonian[j, i] = element
        values, vectors = np.linalg.eigh(hamiltonian)
        weight = np.square(vectors)
        value_of_row: dict[int, float] = {}
        for _ in range(len(values)):
            row, column = np.unravel_index(np.argmax(weight), weight.shape)
            value_of_row[int(row)] = float(values[column])
            weight[row, :] = -1.0
            weight[:, column] = -1.0
        return {state: value_of_row[i] for state, i in index.items()}


def _solve(interactions: list[_Interaction]) -> dict[State, float]:
    """Return every coupled state's variational energy, polyad by polyad."""
    polyads: list[_Polyad] = []
    for interaction in interactions:
        hits = [p for p in polyads if interaction.left in p.states or interaction.right in p.states]
        if not hits:
            polyads.append(_Polyad(interaction))
            continue
        target = hits[0]
        for other in hits[1:]:
            target.merge(other)
            polyads.remove(other)
        target.add(interaction)
    out: dict[State, float] = {}
    for polyad in polyads:
        out.update(polyad.solve())
    return out


def fundamentals(
    resonances: list[Resonance],
    nu: FloatArray,
    overtone: FloatArray,
    band: FloatArray,
    phi3: FloatArray,
) -> tuple[FloatArray, list[int]]:
    """Return the fundamentals after the polyads are solved, and the modes they moved.

    ``nu`` are the deperturbed fundamentals, ``overtone`` and ``band`` the first overtones
    and combination bands, ``phi3`` the cubic constants, all in cm⁻¹.
    """
    listed = set(resonances)
    modes = range(len(nu))
    interactions = [
        _Interaction(
            (i,), float(nu[i]), (j, j), float(overtone[j]), float(phi3[i, j, j]), _OVERTONE
        )
        for i, j in itertools.permutations(modes, 2)
        if (i, (j, j)) in listed
    ]
    interactions += [
        _Interaction(
            (i,), float(nu[i]), (j, k), float(band[j, k]), float(phi3[i, j, k]), _COMBINATION
        )
        for i, j, k in itertools.permutations(modes, 3)
        if (i, (j, k)) in listed and j < k
    ]
    out = np.array(nu, dtype=float)
    moved = []
    for state, value in _solve(interactions).items():
        if len(state) == 1:
            out[state[0]] = value
            moved.append(state[0])
    return out, moved
