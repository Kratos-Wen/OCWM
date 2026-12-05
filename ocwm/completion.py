"""Completion rule: the per-frame state track from which steps are read.

Three integers in bins of 10 frames, applied in this order:
  min_run  runs of a component value shorter than ``min_run`` bins (and not at the end) merge into the preceding value;
  split    changes of several components on the same frame are spread apart by ``split`` bins, in the order of the first
           bin of the current run in which the posterior of each component supports its new value (> 0.5);
  lag      the track is delayed by ``lag`` bins.
Selection (validation only): feasible = POS >= POS(0, 0, 0) - 0.01; argmax step-F1; ties -> smaller delay, fewer
non-zero integers, key.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

GRID = {"lag": [0, 1, 2, 3, 4, 6, 9, 12, 15, 20, 30, 45, 60, 90],
        "min_run": [0, 3, 6, 10, 15, 20, 30, 45, 60, 90],
        "split": [0, 1, 3, 6, 10, 15, 20, 30, 45]}


def apply(state: np.ndarray, marginals: np.ndarray, lag: int = 0, min_run: int = 0, split: int = 0,
          bin_frames: int = 10) -> np.ndarray:
    """state: (frames, J) values; marginals: (n_bins, J, 3) posterior over values (-1, 0, 1)."""
    S = state.copy()
    T = len(S)
    if min_run > 1:
        for c in range(S.shape[1]):
            s = S[:, c]
            changed = True
            while changed:
                changed = False
                st = np.r_[0, np.nonzero(np.diff(s))[0] + 1]
                en = np.r_[st[1:], T]
                for a, e in zip(st[1:], en[1:]):
                    if e - a < bin_frames * min_run and e < T:
                        s[a:e] = s[a - 1]
                        changed = True
                        break
            S[:, c] = s
    if split > 0:
        S2 = S.copy()
        for t in np.nonzero((S[1:] != S[:-1]).sum(1) >= 2)[0] + 1:
            ch = np.nonzero(S[t] != S[t - 1])[0]
            b = min((t + bin_frames - 1) // bin_frames, len(marginals) - 1)
            first = []
            for c in ch:
                k, vi = b, int(S[t, c]) + 1
                while k - 1 >= 0 and marginals[k - 1, c, vi] > 0.5:
                    k -= 1
                first.append((k, c))
            for r, (_, c) in enumerate(sorted(first)):
                d = bin_frames * r * split
                if d == 0:
                    continue
                run_end = t
                while run_end < T and S[run_end, c] == S[t, c]:
                    run_end += 1
                S2[t:min(t + d, run_end), c] = S[t - 1, c]
        S = S2
    if lag > 0:
        L = bin_frames * lag
        S = np.concatenate([np.repeat(S[:1], L, 0), S[:-L]], 0) if L < T else np.repeat(S[:1], T, 0)
    return S


def key(c: dict) -> str:
    """String key of a rule ``{"lag", "min_run", "split"}``."""
    return f"lag{c['lag']}|min_run{c['min_run']}|split{c['split']}"


def grid():
    """Every rule of the selection grid ``GRID``, as dicts."""
    for vals in itertools.product(GRID["lag"], GRID["min_run"], GRID["split"]):
        yield dict(zip(("lag", "min_run", "split"), vals))


def select(results: dict) -> dict:
    """results: {key: {"cfg": {...}, "pos": float, "f1": float, "delay": float}} on validation -> selected cfg."""
    num = lambda x: float(x) if x == x else float("-inf")                                   # noqa: E731
    nchg = lambda c: (c["lag"] > 0) + (c["min_run"] > 0) + (c["split"] > 0)                 # noqa: E731
    base = results[key({"lag": 0, "min_run": 0, "split": 0})]
    feas = [(k, r) for k, r in results.items() if num(r["pos"]) >= num(base["pos"]) - 0.01]
    order = lambda kr: (-num(kr[1]["f1"]), num(kr[1]["delay"]) if not math.isnan(kr[1]["delay"]) else float("inf"),
                        nchg(kr[1]["cfg"]), kr[0])                                           # noqa: E731
    return sorted(feas, key=order)[0][1]["cfg"]
