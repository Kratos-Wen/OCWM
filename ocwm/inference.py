"""Exact inference over the admissible configurations of a procedure.

Transition at bin b -> b+1 (``TransitionChain.potentials``):
    move along edge e:  H_e = min(r_e, HAZARD_CAP)                        (x detector edge factor)
    persistence:        max(1 - sum_{e leaving x} H_e, PERSISTENCE_FLOOR)  (x detector persistence factor)
Rows are not renormalised; the forward pass normalises the filtered distribution at every bin.

``forward_backward`` gives the posterior marginals gamma_b(x); ``log_evidence`` gives log Z_d of the same forward
recursion. ``decode`` infers the procedure (largest log Z_d) and reads per-component states from gamma.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

HAZARD_CAP = 0.5
PERSISTENCE_FLOOR = 0.05


class TransitionChain:
    """Admissible configurations of one procedure with their edges and rates."""

    def __init__(self, configurations: dict, rates: np.ndarray):
        self.n_states = len(configurations["X"])
        self.n_types = len(rates)
        self.src, self.dst, self.tid = configurations["src"], configurations["dst"], configurations["tid"]
        self.rates = rates
        F = sp.csr_matrix((np.ones(len(self.src)), (self.src, self.tid)), shape=(self.n_states, self.n_types))
        F.data[:] = 1.0
        self.F = F                                  # (states, edge types): 1 if the type leaves the state
        self.init = configurations["init"]

    def potentials(self, n_bins: int, transition_factor=None):
        """log persistence (n_bins, states) and edge probabilities (n_bins, types); transition_factor = (log persistence
        factor (n_bins,), log edge-type factor (n_bins, types)) of the change detector."""
        He = np.minimum(self.rates[None, :] * np.exp(np.zeros((n_bins, self.n_types))), HAZARD_CAP)
        stay = np.log(np.maximum(1.0 - (self.F @ He.T).T, PERSISTENCE_FLOOR))
        if transition_factor is not None:
            ls, le = transition_factor
            stay = stay + ls[:, None]
            He = He * np.exp(le)
        return stay, He

    def log_evidence(self, phi: np.ndarray, transition_factor=None) -> float:
        """log Z = log P(o_1:B) of the forward recursion (per-bin normalisers and potential shifts accumulated)."""
        nb = len(phi)
        stay, He = self.potentials(nb, transition_factor)
        m = phi[0].max()
        a = self.init * np.exp(phi[0] - m)
        z = a.sum()
        al = a / z
        lz = m + np.log(z)
        for b in range(nb - 1):
            new = al * np.exp(stay[b])
            new = new + np.bincount(self.dst, weights=al[self.src] * He[b, self.tid], minlength=self.n_states)
            m = phi[b + 1].max()
            new = new * np.exp(phi[b + 1] - m)
            z = new.sum()
            al = new / z
            lz += m + np.log(z)
        return float(lz)

    def forward_backward(self, phi: np.ndarray, transition_factor=None):
        """(filtered alpha, posterior gamma), both (n_bins, states)."""
        nb, nK = len(phi), self.n_states
        stay, He = self.potentials(nb, transition_factor)
        al = np.zeros((nb, nK))
        a = self.init * np.exp(phi[0] - phi[0].max())
        al[0] = a / a.sum()
        for b in range(nb - 1):
            prev = al[b]
            new = prev * np.exp(stay[b])
            new += np.bincount(self.dst, weights=prev[self.src] * He[b, self.tid], minlength=nK)
            new *= np.exp(phi[b + 1] - phi[b + 1].max())
            al[b + 1] = new / new.sum()
        be = np.ones(nK)
        gam = np.zeros((nb, nK))
        gam[-1] = al[-1]
        for b in range(nb - 2, -1, -1):
            w = np.exp(phi[b + 1] - phi[b + 1].max()) * be
            es = np.exp(stay[b])
            he = He[b, self.tid]
            be = es * w + np.bincount(self.src, weights=he * w[self.dst], minlength=nK)
            be /= be.sum()
            g = al[b] * be
            gam[b] = g / g.sum()
        return al, gam


def component_marginals(gamma: np.ndarray, categories: np.ndarray, n_cat: int = 3):
    """Per-component marginals sum_{x: v_j(x) = v} gamma_b(x) and their argmax.
    categories: (states, J) category (value + 1) of every component in every configuration."""
    nK, nV = categories.shape
    oh = np.zeros((nK, nV * n_cat))
    for j in range(nV):
        oh[np.arange(nK), j * n_cat + categories[:, j]] = 1.0
    mp = gamma @ oh
    return mp.reshape(len(gamma), nV, n_cat).argmax(-1), mp.reshape(len(gamma), nV, n_cat)


def choose_procedure(log_z: dict, tie_break=None):
    """Procedure with the largest log Z among finite values; ties -> the first key in sorted (string) order, or
    ``tie_break(log_z)`` when given (IMPACT: ties -> reassembly). Returns (procedure, all finite)."""
    ks = sorted(log_z, key=str)
    fin = [k for k in ks if np.isfinite(log_z[k])]
    if tie_break is not None and len(fin) == len(ks):
        return tie_break(log_z), True
    if not fin:
        return ks[0], False
    best = fin[0]
    for k in fin[1:]:
        if log_z[k] > log_z[best]:
            best = k
    return best, True


@dataclass
class Decoding:
    """Result of decoding one recording.

    ``procedure``: the inferred procedure; ``log_evidence``: log Z_d of every candidate procedure; ``state``:
    (n_bins, J) int8 component values per bin (argmax of the marginals); ``marginals``: (n_bins, J, 3) posterior over
    the values (-1, 0, 1); ``finite``: False if any forward or backward quantity overflowed.
    """
    procedure: object
    log_evidence: dict
    state: np.ndarray
    marginals: np.ndarray
    finite: bool


def decode(chains: dict, categories: dict, phi_of, factor_of=None, tie_break=None) -> Decoding:
    """Procedure inference + forward-backward + per-component read-out for one recording.

    chains       {procedure: TransitionChain}
    categories   {procedure: (states, J) value + 1 of every component in every configuration}
    phi_of(d)    (n_bins, states) log observation potential under procedure d (None: d cannot explain the recording)
    factor_of(n) change-detector transition factor for n bins, or None"""
    log_z = {}
    for d in sorted(chains, key=str):
        phi = phi_of(d)
        if phi is None:
            continue
        log_z[d] = chains[d].log_evidence(phi, factor_of(len(phi)) if factor_of is not None else None)
        del phi
    best, finite = choose_procedure(log_z, tie_break)
    phi = phi_of(best)
    al, gam = chains[best].forward_backward(phi, factor_of(len(phi)) if factor_of is not None else None)
    ok = bool(np.isfinite(al).all() and np.isfinite(gam).all())
    cat, marg = component_marginals(gam, categories[best])
    return Decoding(procedure=best, log_evidence={str(k): float(v) for k, v in log_z.items()},
                    state=(cat - 1).astype(np.int8), marginals=marg, finite=ok and finite)
