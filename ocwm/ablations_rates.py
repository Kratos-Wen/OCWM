"""Rates of the configuration graph learned by maximum likelihood (the "learned rates" row of the ablation study;
requires PyTorch).

Same configurations and edges as the counted model. At configuration x the options {persistence} U {edges leaving x} get a
softmax with logits
    edge e:       a_type(e) + sum_{j in components(type(e))} (V h(x))_j
    persistence:  c + u . h(x),      h(x) = tanh(W1 f(x) + b1),
f(x) = one-hot component codes, fraction of components per value, high-water progress, procedure one-hot (hidden width 16).
Training data: every training bin whose configuration is admissible is labelled with the first change within the next bin (the
edge of that change type; a change that is not an edge of the configuration is split evenly over the single-component edges that
contain one of its component changes; no such edge: the bin is left out), otherwise persistence. Full-batch Adam (lr 0.02, seed
2027), early stopping on the same likelihood of the validation state tracks (evaluated every 10 steps, patience 40), or a fixed
number of steps. The learned move probabilities replace the counted ones (cap 0.5, persistence floor 0.05).
"""
from __future__ import annotations

import numpy as np
import torch

from .inference import HAZARD_CAP, PERSISTENCE_FLOOR
from .ablations import lz_forward

SEED = 2027
HIDDEN, LR, MAX_STEPS, EVAL_EVERY, PATIENCE = 16, 0.02, 4000, 10, 40


def _n_bins(spec, n):
    return max((n - 1 - spec.offset) // spec.bin_frames, 0)


def edge_counts(dynamics, tracks):
    """Per procedure: persistence counts per configuration and change counts per edge. tracks: dicts (proc, S codes)."""
    spec, types = dynamics.spec, dynamics.types
    B, nT = spec.bin_frames, len(types)
    key2tid = {(ty["dir"], ty["mem"]): tid for tid, ty in enumerate(types)}
    maps = {}
    for d, L in dynamics.configurations.items():
        em, outs = {}, {}
        for e, (s, t) in enumerate(zip(L["src"].tolist(), L["tid"].tolist())):
            em[(s, t)] = e
            outs.setdefault(s, []).append(e)
        idx = {(x.tobytes(), h.tobytes()): k for k, (x, h) in enumerate(zip(L["X"].astype(np.int8), L["HW"].astype(np.int8)))}
        maps[d] = (em, outs, idx)
    cnt = {d: dict(stay=np.zeros(len(L["X"])), edge=np.zeros(len(L["src"]))) for d, L in dynamics.configurations.items()}
    ar = np.arange(spec.n_components)[None, :]
    for t in tracks:
        d = t["proc"]
        if d not in dynamics.configurations:
            continue
        S = np.asarray(t["S"], np.int64)
        hw = np.maximum.accumulate(spec.rank[d][ar, S], axis=0)
        cf = np.flatnonzero((S[1:] != S[:-1]).any(1)) + 1
        L = dynamics.configurations[d]
        em, outs, idx = maps[d]
        S8, H8 = S.astype(np.int8), hw.astype(np.int8)
        for b in range(_n_bins(spec, len(S))):
            g = b * B + spec.offset
            k = idx.get((S8[g].tobytes(), H8[g].tobytes()))
            if k is None:
                continue
            si = np.searchsorted(cf, g, side="right")
            if not (si < len(cf) and cf[si] <= g + B):
                cnt[d]["stay"][k] += 1
                continue
            f = cf[si]
            js = np.flatnonzero(S[f] != S[f - 1])
            mem = tuple((int(j), int(S[f - 1, j]), int(S[f, j])) for j in js)
            tid = key2tid.get((d, mem))
            e = em.get((k, tid)) if tid is not None else None
            if e is not None:
                cnt[d]["edge"][e] += 1
                continue
            ms = set(mem)
            cand = [e2 for e2 in outs.get(k, []) if L["tid"][e2] >= nT and spec.single_changes[L["tid"][e2] - nT][1:] in ms]
            for e2 in cand:
                cnt[d]["edge"][e2] += 1.0 / len(cand)
    return cnt


def node_features(dynamics, d):
    """(configurations, F) features of the admissible configurations of procedure ``d``: one-hot codes per component,
    the fraction of components at each value, the progress (sum of high-water ranks) and a one-hot of the procedure."""
    spec, L = dynamics.spec, dynamics.configurations[d]
    X, HW = L["X"].astype(np.int64), L["HW"].astype(np.int64)
    nC, ncode = spec.n_components, spec.rank[d].shape[1]
    nK = len(X)
    f = np.zeros((nK, nC * ncode))
    f[np.arange(nK)[:, None], np.arange(nC)[None, :] * ncode + X] = 1.0
    V = spec.value[d][np.arange(nC)[None, :], X]
    cnt = np.stack([(V == v).mean(1) for v in (-1, 0, 1)], 1)
    prog = (HW.sum(1) / max(1, int(spec.rank[d].max()) * nC))[:, None]
    dirs = np.zeros((nK, len(spec.procedures)))
    dirs[:, spec.procedures.index(d)] = 1.0
    return np.concatenate([f, cnt, prog, dirs], 1)


class RateModel(torch.nn.Module):
    """Transition model of the learned-rates ablation: a one-hidden-layer network on the configuration features gives
    a persistence logit and, through a per-type bias ``a`` and a component-weighted projection, one logit per leaving
    edge; the softmax over {stay} and the leaving edges gives the move probabilities. ``a0`` initialises the biases at
    the log pooled rate."""

    def __init__(self, nfeat, hidden, ncomp, ntype, a0):
        super().__init__()
        self.l1 = torch.nn.Linear(nfeat, hidden)
        self.V = torch.nn.Parameter(torch.randn(hidden, ncomp, dtype=torch.float64) * 0.05)
        self.u = torch.nn.Linear(hidden, 1)
        self.a = torch.nn.Parameter(torch.full((ntype,), float(a0), dtype=torch.float64))
        self.double()
        torch.nn.init.normal_(self.l1.weight, std=0.1)
        torch.nn.init.zeros_(self.l1.bias)
        torch.nn.init.zeros_(self.u.weight)
        torch.nn.init.zeros_(self.u.bias)

    def n_parameters(self):
        """Number of learned parameters."""
        return int(sum(p.numel() for p in self.parameters()))

    def logp(self, F, src, tid, M):
        """log p(persistence | x) (configurations,) and log p(e | source of e) (edges,)."""
        h = torch.tanh(self.l1(F))
        Z = h @ self.V
        le = self.a[tid] + (Z[src] * M[tid]).sum(1)
        ls = self.u(h)[:, 0]
        nK = F.shape[0]
        mx = torch.maximum(torch.full((nK,), -1e30, dtype=le.dtype).scatter_reduce(0, src, le, "amax", include_self=True), ls)
        den = torch.exp(ls - mx).index_add(0, src, torch.exp(le - mx[src]))
        lz = mx + torch.log(den)
        return ls - lz, le - lz[src]


def fit_rates(dynamics, train_tracks, val_tracks=None, steps=None, seed=SEED):
    """(move probabilities {procedure: (edges,)}, info). steps=None: early stopping on ``val_tracks``."""
    torch.manual_seed(seed)
    spec = dynamics.spec
    cnts = {"train": edge_counts(dynamics, train_tracks)}
    if steps is None:
        cnts["val"] = edge_counts(dynamics, val_tracks)
    procs = list(dynamics.configurations)
    F, src, tid, off = [], [], [], 0
    for d in procs:
        L = dynamics.configurations[d]
        F.append(node_features(dynamics, d))
        src.append(L["src"] + off)
        tid.append(L["tid"])
        off += len(L["X"])
    P = dict(F=torch.tensor(np.concatenate(F)), src=torch.tensor(np.concatenate(src)), tid=torch.tensor(np.concatenate(tid)))
    for nm, c in cnts.items():
        P[f"ns_{nm}"] = torch.tensor(np.concatenate([c[d]["stay"] for d in procs]))
        P[f"ne_{nm}"] = torch.tensor(np.concatenate([c[d]["edge"] for d in procs]))
    tcomps = [tuple(ty["comps"]) for ty in dynamics.types] + [(j,) for (_, j, _, _) in spec.single_changes]
    M = torch.zeros(len(tcomps), spec.n_components, dtype=torch.float64)
    for t, cs in enumerate(tcomps):
        for j in cs:
            M[t, j] = 1.0
    net = RateModel(P["F"].shape[1], HIDDEN, spec.n_components, len(tcomps), np.log(max(dynamics.rates["pooled"], 1e-6)))
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    ntr = float(P["ns_train"].sum() + P["ne_train"].sum())
    nva = float(P["ns_val"].sum() + P["ne_val"].sum()) if "ns_val" in P else 0.0

    def nll(part):
        """Negative log-likelihood of the persistence and edge counts of ``part`` ("train" or "val")."""
        lsy, lev = net.logp(P["F"], P["src"], P["tid"], M)
        return -(P[f"ns_{part}"] @ lsy + P[f"ne_{part}"] @ lev)

    best, best_state, bad = (float("inf"), 0), None, 0
    for step in range(1, (steps if steps is not None else MAX_STEPS) + 1):
        opt.zero_grad()
        loss = nll("train") / ntr
        loss.backward()
        opt.step()
        if steps is None and step % EVAL_EVERY == 0:
            with torch.no_grad():
                v = float(nll("val") / nva)
            if v < best[0] - 1e-9:
                best, bad = (v, step), 0
                best_state = {k: x.detach().clone() for k, x in net.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    if steps is None:
        net.load_state_dict(best_state)
    with torch.no_grad():
        lev = net.logp(P["F"], P["src"], P["tid"], M)[1].numpy()
        train_nll = float(nll("train") / ntr)
    out, o = {}, 0
    for d in procs:
        n = len(dynamics.configurations[d]["src"])
        out[d] = np.exp(lev[o:o + n])
        o += n
    info = {"steps": int(best[1] if steps is None else steps), "early_stopped": steps is None, "parameters": net.n_parameters(),
            "train_nll_per_bin": train_nll, "best_val_nll_per_bin": best[0] if steps is None else None}
    return out, info


class EdgeRateChain:
    """Chain over the configurations of one procedure with per-edge move probabilities (not renormalised; the forward pass
    normalises every bin). transition_factor = (log persistence factor (n_bins,), log factor per edge type (n_bins, types))."""

    def __init__(self, configurations: dict, move_prob: np.ndarray):
        self.init = np.asarray(configurations["init"], np.float64)
        self.nK = len(self.init)
        self.src, self.dst = np.asarray(configurations["src"], np.int64), np.asarray(configurations["dst"], np.int64)
        self.tid = np.asarray(configurations["tid"], np.int64)
        self.Pm = np.minimum(np.asarray(move_prob, np.float64), HAZARD_CAP)
        self.stay0 = np.maximum(1.0 - np.bincount(self.src, weights=self.Pm, minlength=self.nK), PERSISTENCE_FLOOR)

    def _terms(self, transition_factor):
        if transition_factor is None:
            return None, None
        ls, le = transition_factor
        return ls, np.exp(le)

    def _stay(self, ls, b):
        return self.stay0 if ls is None else self.stay0 * np.exp(ls[b])

    def _he(self, ex, b):
        return self.Pm if ex is None else self.Pm * ex[b][self.tid]

    def log_evidence(self, phi: np.ndarray, transition_factor=None) -> float:
        """log Z of the forward recursion under the learned move probabilities."""
        ls, ex = self._terms(transition_factor)
        return lz_forward(self.init, phi, lambda b, al: al * self._stay(ls, b)
                          + np.bincount(self.dst, weights=al[self.src] * self._he(ex, b), minlength=self.nK))

    def forward_backward(self, phi: np.ndarray, transition_factor=None):
        """(filtered alpha, posterior gamma), both (n_bins, configurations)."""
        ls, ex = self._terms(transition_factor)
        nb = len(phi)
        al = np.zeros((nb, self.nK))
        a = self.init * np.exp(phi[0] - phi[0].max())
        al[0] = a / a.sum()
        for b in range(nb - 1):
            prev = al[b]
            new = prev * self._stay(ls, b) + np.bincount(self.dst, weights=prev[self.src] * self._he(ex, b), minlength=self.nK)
            new *= np.exp(phi[b + 1] - phi[b + 1].max())
            al[b + 1] = new / new.sum()
        be = np.ones(self.nK)
        gam = np.zeros((nb, self.nK))
        gam[-1] = al[-1]
        for b in range(nb - 2, -1, -1):
            w = np.exp(phi[b + 1] - phi[b + 1].max()) * be
            he = self._he(ex, b)
            be = self._stay(ls, b) * w + np.bincount(self.src, weights=he * w[self.dst], minlength=self.nK)
            be /= be.sum()
            g = al[b] * be
            gam[b] = g / g.sum()
        return al, gam


def rate_chains(dynamics, move_prob: dict) -> dict:
    """{procedure: EdgeRateChain} from the learned move probabilities of every procedure."""
    return {d: EdgeRateChain(L, move_prob[d]) for d, L in dynamics.configurations.items()}
