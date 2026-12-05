"""Change detector: a logistic classifier over {no change, leave in-progress, enter in-progress, direct change}.

Input at bin c: z_c (the two hand-query features, bin averages, concatenated) and, for the ``z_and_delta`` input,
Delta z_c = z_{c+K} - z_c (``forward``) or z_c - z_{c-K} (``causal``), K = window in bins.
Target: class of the first (forward) / last (causal) change of the state track in the window (c, c+K] / (c-K, c].
Fit: features standardised with training statistics; no-change rows subsampled to at most 5x the change rows; change
and no-change rows carry equal total weight; multinomial logistic regression; C chosen by weighted log-loss over three
participant groups of the training recordings (grid extended while the best C is on an edge).

In the dynamics, the posterior pi_b aligned to transition b -> b+1 weights persistence by max(pi_b(no change), eps)^kappa
and an edge of class k by max(pi_b(k), eps)^kappa.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SEED = 2027
C_GRID = (0.0001, 0.0003, 0.001, 0.003, 0.01)
MAX_NEG_PER_POS = 5
N_GROUPS = 3


@dataclass(frozen=True)
class DetectorConfig:
    """Change-detector settings of a dataset and split.

    ``direction``: "forward" (window after the bin, offline decoding) or "causal" (window before the bin);
    ``inputs``: "z_and_delta" (features and their change over the window) or "z"; ``window_s``: window in seconds;
    ``kappa`` and ``epsilon``: exponent and floor of the transition factor ``max(pi, epsilon)^kappa``.
    """
    direction: str
    inputs: str
    window_s: int
    kappa: float
    epsilon: float

    def window_bins(self, bins_per_second: int) -> int:
        """Window length in bins."""
        return int(self.window_s) * int(bins_per_second)


def features(Z: np.ndarray, K: int, direction: str):
    """Valid bins c and (z_c, Delta z_c) for one recording; Z: (n_bins, D) float32."""
    nb = len(Z)
    if direction == "forward":
        c = np.arange(0, max(nb - K, 0))
        return c, Z[c], Z[c + K] - Z[c]
    c = np.arange(K, nb)
    return c, Z[c], Z[c] - Z[c - K]


def change_events(values: np.ndarray, bin_frames: int = 10):
    """(bin, event class) of every change of a (frames, J) value track; bin = first bin whose window ends at or after
    the change frame."""
    from .dynamics import event_class
    out = []
    for f in np.flatnonzero((values[1:] != values[:-1]).any(1)) + 1:
        js = np.flatnonzero(values[f] != values[f - 1])
        out.append((int(f + bin_frames - 1) // bin_frames,
                    event_class([(int(j), int(values[f - 1, j]), int(values[f, j])) for j in js])))
    return out


def training_rows(recordings, K, direction):
    """recordings: iterable of (hand features (n_bins, D) float32, events [(bin, class)], participant)."""
    X0, Dl, Y, part = [], [], [], []
    for Z, ev, p in recordings:
        c, z0, d = features(Z, K, direction)
        eb = np.array([e[0] for e in ev], np.int64)
        ek = np.array([e[1] for e in ev], np.int64)
        y = np.zeros(len(c), np.int64)
        for i, cc in enumerate(c):
            lo, hi = (cc, cc + K) if direction == "forward" else (cc - K, cc)
            sel = np.flatnonzero((eb > lo) & (eb <= hi))
            if len(sel):
                y[i] = ek[sel[0] if direction == "forward" else sel[-1]]
        X0.append(z0); Dl.append(d); Y.append(y); part += [p] * len(c)
    return np.concatenate(X0), np.concatenate(Dl), np.concatenate(Y), np.array(part)


def balance_weights(has):
    """Sample weights that give the change rows (``has`` True) and the no-change rows equal total weight."""
    w = np.ones(len(has), np.float64)
    ne, nn = has.sum(), (~has).sum()
    if ne and nn:
        w[has] = 0.5 * len(has) / ne
        w[~has] = 0.5 * len(has) / nn
    return w


def participant_groups(part):
    """The participants of the training rows split into ``N_GROUPS`` groups (fixed permutation) for the choice of C."""
    parts = np.array(sorted(set(part)))
    rng = np.random.default_rng(SEED)
    return np.array_split(rng.permutation(parts), N_GROUPS)


def _proba(clf, X):
    p = np.full((len(X), 4), 1e-9)
    p[:, clf.classes_] = clf.predict_proba(X)
    return p / p.sum(1, keepdims=True)


class ChangeDetector:
    """Fitted change detector (standardisation statistics + logistic regression)."""

    def __init__(self, config: DetectorConfig, bins_per_second: int):
        self.config = config
        self.K = config.window_bins(bins_per_second)

    def _design(self, z0, d):
        z = (z0 - self.mu) / self.sd
        return (np.hstack([z, (d - self.dmu) / self.dsd]) if self.config.inputs == "z_and_delta" else z).astype(np.float64)

    def fit(self, recordings):
        """recordings: list of (hand features (n_bins, D) float32, change events, participant), training split only."""
        from sklearn.linear_model import LogisticRegression
        cfg, K = self.config, self.K
        X0, Dl, Y, part = training_rows(recordings, K, cfg.direction)
        self.mu, self.sd = X0.mean(0), X0.std(0) + 1e-6
        self.dmu, self.dsd = Dl.mean(0), Dl.std(0) + 1e-6
        X = self._design(X0, Dl)
        has = Y > 0
        rng = np.random.default_rng(SEED + int(cfg.window_s))
        ev, ne = np.flatnonzero(has), np.flatnonzero(~has)
        sub = np.sort(np.r_[ev, rng.choice(ne, size=min(len(ne), MAX_NEG_PER_POS * len(ev)), replace=False)])
        Xs, ys, ps, ws = X[sub], Y[sub], part[sub], balance_weights(has[sub])

        def cv_loss(c):
            """Weighted log-loss of regularisation C summed over the held-out participant groups."""
            ll = 0.0
            for g in participant_groups(ps):
                te = np.isin(ps, g)
                clf = LogisticRegression(C=c, max_iter=500).fit(Xs[~te], ys[~te], sample_weight=ws[~te])
                pr = _proba(clf, Xs[te])
                ll += float(-(ws[te] * np.log(pr[np.arange(te.sum()), ys[te]])).sum())
            return ll
        cv = {c: cv_loss(c) for c in C_GRID}
        for _ in range(4):
            cs = sorted(cv)
            best = min(cv, key=cv.get)
            if best == cs[0]:
                cv[cs[0] / 3.0] = cv_loss(cs[0] / 3.0)
            elif best == cs[-1]:
                cv[cs[-1] * 3.0] = cv_loss(cs[-1] * 3.0)
            else:
                break
        self.C = min(cv, key=cv.get)
        self.cv_loss = dict(sorted(cv.items()))
        self.clf = LogisticRegression(C=self.C, max_iter=1000).fit(Xs, ys, sample_weight=ws)
        self.n_rows, self.n_used = int(len(Y)), int(len(sub))
        self.class_counts = np.bincount(Y, minlength=4).tolist()
        return self

    def predict(self, Z: np.ndarray) -> np.ndarray:
        """(n_bins, 4) float32 posterior per bin (NaN where the window leaves the recording)."""
        c, z0, d = features(Z, self.K, self.config.direction)
        p = np.full((len(Z), 4), np.nan, np.float32)
        if len(c):
            p[c] = _proba(self.clf, self._design(z0, d))
        return p


def align(p: np.ndarray, K: int, direction: str) -> np.ndarray:
    """Posterior of the window centred on transition b -> b+1 (offline decoding); NaN outside the recording."""
    nb = len(p)
    b = np.arange(nb)
    c = b - (K - 1) // 2 if direction == "forward" else b + (K + 1) // 2
    out = np.full((nb, 4), np.nan)
    ok = (c >= 0) & (c < nb)
    out[ok] = p[c[ok]]
    return out


def transition_factor(posterior: np.ndarray, n_bins: int, config: DetectorConfig, K: int, edge_classes: np.ndarray):
    """(log persistence factor (n_bins,), log edge factor (n_bins, edge types)) from a detector posterior; bins
    without a defined posterior get no factor."""
    p = posterior.astype(np.float64)
    q = np.full((n_bins, 4), np.nan)
    m = min(n_bins, len(p))
    q[:m] = p[:m]
    pa = align(q, K, config.direction)
    ok = np.isfinite(pa[:, 0])
    lp = np.zeros((n_bins, 4))
    lp[ok] = config.kappa * np.log(np.maximum(pa[ok], config.epsilon))
    return lp[:, 0], lp[:, edge_classes]
