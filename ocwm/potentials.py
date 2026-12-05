"""Observation potential phi_b(x) = q~_b(c(x))^w, in log form.

q_b is the configuration classifier's output averaged over the frames of bin b, q~_b the same output clipped at
PROB_FLOOR and renormalised; c(x) is the class of configuration x (the null class for configurations without a class
of their own, so every such configuration takes the null-class output).
"""
from __future__ import annotations

import numpy as np

PROB_FLOOR = 1e-6


def floored_log_prob(prob: np.ndarray, floor: float = PROB_FLOOR) -> np.ndarray:
    """log q~: (n_bins, classes) bin posteriors clipped at ``floor``, renormalised, in float64."""
    P = np.clip(np.asarray(prob, np.float64), floor, None)
    P /= P.sum(-1, keepdims=True)
    return np.log(P)


def observation_potential(prob: np.ndarray, classes_of_states: np.ndarray, w: float) -> np.ndarray:
    """(n_bins, states) log phi = w * log q~_b(c(x)); classes_of_states: (states,) class index of every configuration."""
    idx = np.asarray(classes_of_states, np.int64)
    logq = floored_log_prob(prob)
    if idx.min() < 0 or idx.max() >= logq.shape[1]:
        raise ValueError("configuration class outside the classifier's classes")
    return w * logq[:, idx]


def bin_average(x: np.ndarray, frames: int, bin_frames: int = 10) -> np.ndarray:
    """(frames, ...) -> (n_bins, ...) mean over frames [max(0, 10b - 9), 10b] (bin b ends at frame 10b), float64."""
    x = np.asarray(x, np.float64)
    nb = (frames + bin_frames - 1) // bin_frames
    cs = np.concatenate([np.zeros_like(x[:1]), np.cumsum(x, 0)])
    g = np.arange(nb) * bin_frames
    lo, hi = np.clip(g - bin_frames + 1, 0, None), np.minimum(g, frames - 1)
    return (cs[hi + 1] - cs[lo]) / (hi - lo + 1).reshape(-1, *([1] * (x.ndim - 1)))


def to_frames(per_bin: np.ndarray, frames: int, bin_frames: int = 10) -> np.ndarray:
    """Per-bin array -> per-frame array: frame t takes bin ceil(t / 10)."""
    idx = np.minimum((np.arange(frames) + bin_frames - 1) // bin_frames, len(per_bin) - 1)
    return per_bin[idx]
