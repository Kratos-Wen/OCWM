"""Alternative dynamics of the ablation study on IMPACT.

Rows (``configs/ablations_impact.json``):
  independent_chains            the classifier decoded as independent per-component chains over the three values, with free
                                transitions between them and one chain for both procedures; observation of component j:
                                q_j(v) = sum_{c in C: c_j = v} q~(c) + q~(null) / 3, raised to the weight w
  independent_chains_detector   the same with the change detector applied to every component chain
  ranked_chains                 one chain per procedure and component over the ranked values (single-component forward changes of
                                the procedure); the procedure is inferred by evidence
  ranked_chains_detector        the same with the change detector
  graph                         the configuration graph without the change detector
  full                          the full model
  component_marginals           the configuration graph observed through the per-component head, phi_b(x) = prod_j p_bj(v_j(x))^w
  learned_rates                 the rates of the configuration graph learned by maximum likelihood (``ocwm.ablations_rates``)
  fact, actfusion               the configuration probabilities of another segmenter as observation, with a change detector fitted
                                on that segmenter's input

Component chains: rate of a change (ev + 0.5) / (risk + 1) over the training bins, initial distribution (count + 0.1) normalised;
move probability min(rate, 0.5), persistence max(1 - sum of moves, 0.05). With the change detector, persistence is multiplied by
max(pi_b(no change), eps)^kappa and a change by max(pi_b(k), eps)^kappa, k its event class.
"""
from __future__ import annotations

import numpy as np

from . import detector as det
from .dynamics import event_class
from .inference import HAZARD_CAP, PERSISTENCE_FLOOR, Decoding, choose_procedure
from .potentials import PROB_FLOOR

VALUES = (-1, 0, 1)
RATE_NUM, RATE_DEN, INIT_PSEUDO = 0.5, 1.0, 0.1
ROWS = ("independent_chains", "independent_chains_detector", "ranked_chains", "ranked_chains_detector", "graph", "full",
        "component_marginals", "learned_rates", "fact", "actfusion")


# ---------------------------------------------------------------------------------------------- independent component chains
def free_moves(n_components: int):
    """Every change between two different values of every component."""
    return [(j, a, b) for j in range(n_components) for a in VALUES for b in VALUES if a != b]


def ranked_moves(spec, procedure):
    """Single-component forward changes of a procedure, as (component, value from, value to)."""
    R, V = spec.rank[procedure], spec.value[procedure]
    out = []
    for j in range(spec.n_components):
        cs = [c for c in range(R.shape[1]) if R[j, c] >= 0]
        for fr in cs:
            for to in cs:
                if R[j, to] > R[j, fr]:
                    out.append((j, int(V[j, fr]), int(V[j, to])))
    return out


def lz_forward(init, phi, step):
    """log P(o_1:B) of a normalised forward recursion; step(b, alpha_b) is alpha_{b+1} before the observation of bin b+1."""
    m = phi[0].max()
    a = init * np.exp(phi[0] - m)
    z = a.sum()
    al, lz = a / z, m + np.log(z)
    for b in range(len(phi) - 1):
        new = step(b, al)
        m = phi[b + 1].max()
        new = new * np.exp(phi[b + 1] - m)
        z = new.sum()
        al = new / z
        lz += m + np.log(z)
    return float(lz)


class IndependentChains:
    """One three-value chain per component; moves [(component, value from, value to)], init (J, 3) over values (-1, 0, 1)."""

    def __init__(self, moves, rates, init):
        self.moves, self.rates, self.init = list(moves), np.asarray(rates, np.float64), np.asarray(init, np.float64)
        self.n_components = len(self.init)

    @staticmethod
    def count(value_tracks, moves, n_components: int, bin_frames: int = 10) -> "IndependentChains":
        """Rates and initial distribution counted on (frames, J) value tracks, one step every ``bin_frames`` frames."""
        risk, ev = np.zeros(len(moves)), np.zeros(len(moves))
        init = np.zeros((n_components, 3))
        for S in value_tracks:
            S = np.asarray(S, np.int64)
            n = len(S)
            for j in range(n_components):
                init[j, S[0, j] + 1] += 1
            g = np.arange(0, (n - 1) // bin_frames) * bin_frames
            a, b = S[g], S[np.minimum(g + bin_frames, n - 1)]
            for m, (j, fr, to) in enumerate(moves):
                at = a[:, j] == fr
                risk[m] += at.sum()
                ev[m] += (at & (b[:, j] == to)).sum()
        rates = (ev + RATE_NUM) / (risk + RATE_DEN)
        return IndependentChains(moves, rates, (init + INIT_PSEUDO) / (init + INIT_PSEUDO).sum(1, keepdims=True))

    def transitions(self, n_bins: int, detector_lp=None):
        """{component: (n_bins, 3, 3) transition potentials over values}; detector_lp: (n_bins, 4) or None."""
        He = np.minimum(self.rates[None, :] * np.ones((n_bins, len(self.moves))), HAZARD_CAP)
        out = {}
        for j in range(self.n_components):
            ms = [m for m, mv in enumerate(self.moves) if mv[0] == j]
            Tm = np.zeros((n_bins, 3, 3))
            for m in ms:
                _, fr, to = self.moves[m]
                Tm[:, fr + 1, to + 1] += He[:, m]
            for s in range(3):
                Tm[:, s, s] = np.maximum(1.0 - Tm[:, s].sum(1), PERSISTENCE_FLOOR)
            if detector_lp is not None:
                stay = np.exp(detector_lp[:n_bins, 0])
                for s in range(3):
                    Tm[:, s, s] *= stay
                for m in ms:
                    _, fr, to = self.moves[m]
                    Tm[:, fr + 1, to + 1] *= np.exp(detector_lp[:n_bins, event_class([(0, fr, to)])])
            out[j] = Tm
        return out

    def log_evidence(self, phi: np.ndarray, detector_lp=None) -> float:
        """phi: (n_bins, J, 3) log observation potential over values."""
        T = self.transitions(len(phi), detector_lp)
        lz = 0.0
        for j in range(self.n_components):
            lz += lz_forward(self.init[j], phi[:, j], lambda b, al, Tm=T[j]: al @ Tm[b])
        return lz

    def posterior(self, phi: np.ndarray, detector_lp=None) -> np.ndarray:
        """(n_bins, J, 3) posterior marginals over values (forward-backward per component)."""
        nb = len(phi)
        T = self.transitions(nb, detector_lp)
        E = np.exp(phi - phi.max(-1, keepdims=True))
        gam = np.zeros((nb, self.n_components, 3))
        for j in range(self.n_components):
            Tm, e = T[j], E[:, j]
            al = np.zeros((nb, 3))
            a0 = self.init[j] * e[0]
            al[0] = a0 / a0.sum()
            for b in range(nb - 1):
                a = (al[b] @ Tm[b]) * e[b + 1]
                al[b + 1] = a / a.sum()
            be = np.ones(3)
            gg = np.zeros((nb, 3))
            gg[-1] = al[-1]
            for b in range(nb - 2, -1, -1):
                be = Tm[b] @ (e[b + 1] * be)
                be /= be.sum()
                x = al[b] * be
                gg[b] = x / x.sum()
            gam[:, j] = gg
        return gam


def decode_independent(chains: dict, phi: np.ndarray, detector_lp=None, tie_break=None) -> Decoding:
    """Procedure with the largest evidence among {procedure: IndependentChains}, per-component posterior and argmax read-out."""
    log_z = {d: chains[d].log_evidence(phi, detector_lp) for d in sorted(chains, key=str)}
    best, finite = choose_procedure(log_z, tie_break)
    gam = chains[best].posterior(phi, detector_lp)
    ok = bool(np.isfinite(gam).all())
    return Decoding(procedure=best, log_evidence={str(k): float(v) for k, v in log_z.items()},
                    state=(gam.argmax(-1) - 1).astype(np.int8), marginals=gam, finite=ok and finite)


# ---------------------------------------------------------------------------------------------- observations
def component_evidence(class_prob: np.ndarray, vocabulary: dict, w: float) -> np.ndarray:
    """(n_bins, J, 3) w * log q_j(v): per-component marginals of the floored classifier output (null class spread evenly)."""
    classes = np.asarray(vocabulary["classes"], np.int64)
    nc = classes.shape[1]
    M = np.zeros((len(classes) + 1, nc * 3))
    for c, codes in enumerate(classes):
        M[c, 3 * np.arange(nc) + codes] = 1.0
    M[int(vocabulary["null_index"]), :] = 1.0 / 3.0
    P = np.clip(np.asarray(class_prob, np.float64), PROB_FLOOR, None)
    P /= P.sum(-1, keepdims=True)
    return (w * np.log(P @ M)).reshape(len(P), nc, 3)


def component_head_potential(component_prob: np.ndarray, categories: np.ndarray, w: float) -> np.ndarray:
    """(n_bins, states) w * sum_j log p_bj(v_j(x)); component_prob (n_bins, J, 3) over value + 1, floored per component."""
    X = np.asarray(categories, np.int64)
    K, nc = X.shape
    oh = np.zeros((nc * 3, K))
    for j in range(nc):
        oh[j * 3 + X[:, j], np.arange(K)] = 1.0
    P = np.clip(np.asarray(component_prob, np.float64), PROB_FLOOR, None)
    P /= P.sum(-1, keepdims=True)
    return w * (np.log(P).reshape(len(P), -1) @ oh)


def detector_log_potential(posterior: np.ndarray, n_bins: int, config: det.DetectorConfig, K: int) -> np.ndarray:
    """(n_bins, 4) kappa * log max(pi_b, eps) of the change-detector posterior aligned to transition b -> b+1 (0 where undefined)."""
    p = np.asarray(posterior, np.float64)
    q = np.full((n_bins, 4), np.nan)
    m = min(n_bins, len(p))
    q[:m] = p[:m]
    pa = det.align(q, K, config.direction)
    ok = np.isfinite(pa[:, 0])
    lp = np.zeros((n_bins, 4))
    lp[ok] = config.kappa * np.log(np.maximum(pa[ok], config.epsilon))
    return lp


def segmenter_observation(prob: np.ndarray, names, vocabulary: dict, bin_frames: int = 10) -> np.ndarray:
    """Per-frame posterior of a segmenter over its configuration classes (name 's' + one character per component: 'e' in
    progress, '0' absent, '1' placed) -> (n_bins, classes) over the classifier's classes, averaged over frames [10b, 10b + 10);
    classes outside the vocabulary and non-configuration classes go to the null class."""
    lut = {tuple(int(x) for x in c): i for i, c in enumerate(vocabulary["classes"])}
    null, nc = int(vocabulary["null_index"]), len(vocabulary["classes"][0])
    code = {"e": 0, "0": 1, "1": 2}
    M = np.zeros((len(names), len(vocabulary["classes"]) + 1))
    for k, nm in enumerate(names):
        nm = str(nm)
        c = tuple(code[ch] for ch in nm[1:]) if nm.startswith("s") and len(nm) == nc + 1 else None
        M[k, lut[c] if c is not None and c in lut else null] = 1.0
    joint = np.asarray(prob, np.float64) @ M
    nb = -(-len(joint) // bin_frames)
    return np.stack([joint[b * bin_frames:(b + 1) * bin_frames].mean(0) for b in range(nb)]).astype(np.float32)


def bin_mean_features(X: np.ndarray, bin_frames: int = 10) -> np.ndarray:
    """(D, frames) per-frame features -> (n_bins, D) float32 means over frames [10b, 10b + 10)."""
    X = np.asarray(X, np.float64)
    nb = -(-X.shape[1] // bin_frames)
    return np.stack([X[:, b * bin_frames:(b + 1) * bin_frames].mean(1) for b in range(nb)]).astype(np.float32)
