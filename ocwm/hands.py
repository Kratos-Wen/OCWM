"""Hand read-outs of the observation network.

Per hand, the hand heads give per-frame action posteriors (stored as bin averages, bins of 10 frames), three phase logits
(normal, anomaly, recovery) and six error-type logits (in the order of the benchmark's error-type mapping).

  action      the action track of a hand is the Viterbi path over the bins under an initial distribution and a transition
              matrix counted from the training action annotations, with observation term log max(p_b(a), 1e-6);
              counts: one label per bin (the most frequent annotated action of its frames), bigrams of consecutive labelled
              bins (staying included), the first labelled bin of every training stream, add-one smoothing over the actions;
              frame t takes bin min(ceil(t / 10), B - 1)
  phase       per-frame argmax of the phase logits
  error type  per-frame sigmoid of the error-type logits
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

BIN_FRAMES = 10
PROB_FLOOR = 1e-6
N_PHASES = 3
HANDS = ("left", "right")


def bin_labels(labels: np.ndarray, n_bins: int, n_actions: int, bin_frames: int = BIN_FRAMES) -> np.ndarray:
    """(T,) action ids -> (n_bins,) most frequent id per bin (frame t in bin min(ceil(t / 10), n_bins - 1)); -1 for a bin
    without a valid frame."""
    lab = np.asarray(labels, np.int64)
    b = np.minimum((np.arange(len(lab)) + bin_frames - 1) // bin_frames, n_bins - 1)
    ok = (lab >= 0) & (lab < n_actions)
    cnt = np.zeros((n_bins, n_actions), np.int64)
    np.add.at(cnt, (b[ok], lab[ok]), 1)
    out = cnt.argmax(1)
    out[cnt.sum(1) == 0] = -1
    return out


def count_transitions(label_tracks, n_actions: int, bin_frames: int = BIN_FRAMES):
    """(transition counts (A, A), initial counts (A,)) from per-frame training label tracks of one hand."""
    C = np.zeros((n_actions, n_actions), np.int64)
    pi = np.zeros(n_actions, np.int64)
    for lab in label_tracks:
        nb = (len(lab) + bin_frames - 1) // bin_frames
        b = bin_labels(lab, nb, n_actions, bin_frames)
        ok = np.flatnonzero(b >= 0)
        if not len(ok):
            continue
        pi[b[ok[0]]] += 1
        m = (b[:-1] >= 0) & (b[1:] >= 0)
        np.add.at(C, (b[:-1][m], b[1:][m]), 1)
    return C, pi


@dataclass(frozen=True)
class ActionDynamics:
    """Add-one smoothed log initial distribution and log transition matrix of one hand."""
    log_initial: np.ndarray        # (A,)
    log_transition: np.ndarray     # (A, A) from -> to

    @staticmethod
    def from_counts(transitions: np.ndarray, initial: np.ndarray) -> "ActionDynamics":
        """Add-one smoothing of (A, A) bigram counts and (A,) initial counts."""
        A = len(initial)
        return ActionDynamics(np.log((initial + 1.0) / (initial.sum() + A)),
                              np.log((transitions + 1.0) / (transitions.sum(1, keepdims=True) + A)))


def viterbi(log_obs: np.ndarray, log_initial: np.ndarray, log_transition: np.ndarray) -> np.ndarray:
    """Most probable path (B,) of a first-order chain; log_obs (B, A)."""
    B, A = log_obs.shape
    back = np.empty((B, A), np.int32)
    d = log_initial + log_obs[0]
    for b in range(1, B):
        s = d[:, None] + log_transition
        back[b] = s.argmax(0)
        d = s.max(0) + log_obs[b]
    path = np.empty(B, np.int64)
    path[-1] = int(d.argmax())
    for b in range(B - 1, 0, -1):
        path[b - 1] = back[b, path[b]]
    return path


def to_frames(per_bin: np.ndarray, frames: int, bin_frames: int = BIN_FRAMES) -> np.ndarray:
    """Expand a per-bin sequence to ``frames`` frames (frame t takes bin min(ceil(t / bin_frames), B - 1))."""
    return per_bin[np.minimum((np.arange(frames) + bin_frames - 1) // bin_frames, len(per_bin) - 1)]


def action_track(prob_bins: np.ndarray, frames: int, dynamics: ActionDynamics) -> np.ndarray:
    """(frames,) action ids of one hand from its (n_bins, A) bin posteriors."""
    log_obs = np.log(np.maximum(np.asarray(prob_bins, np.float64), PROB_FLOOR))
    return to_frames(viterbi(log_obs, dynamics.log_initial, dynamics.log_transition), frames)


def phase_track(logits: np.ndarray) -> np.ndarray:
    """(T,) phase id from the (T, 9) logits of one hand."""
    return np.asarray(logits, np.float32)[:, :N_PHASES].argmax(1).astype(np.int64)


def error_type_scores(logits: np.ndarray) -> np.ndarray:
    """(T, 6) float32 error-type probabilities from the (T, 9) logits of one hand."""
    x = np.asarray(logits, np.float32)[:, N_PHASES:].astype(np.float64)
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)


@dataclass(frozen=True)
class HandOutputs:
    """Stored hand-head outputs of one recording (``.npz``): ``frames``, bin-averaged action posteriors
    (n_bins, 2, A) and per-frame head logits (T, 2, 9); hand 0 = left, 1 = right."""
    frames: int
    action_prob_bins: np.ndarray
    logits: np.ndarray

    @staticmethod
    def load(path, actions_key: str = "action_prob_bins", logits_key: str = "phase_logits") -> "HandOutputs":
        """Read the ``.npz`` file of one recording and check the shapes against its frame count."""
        with np.load(Path(path)) as z:
            n = int(z["frames"])
            p = z[actions_key].astype(np.float64)
            g = z[logits_key].astype(np.float32)
        if p.shape[:2] != ((n + BIN_FRAMES - 1) // BIN_FRAMES, 2) or g.shape[:2] != (n, 2):
            raise ValueError(f"{path}: unexpected shapes {p.shape}, {g.shape} for {n} frames")
        return HandOutputs(n, p, g)

    def actions(self, hand: int, dynamics: ActionDynamics) -> np.ndarray:
        """(frames,) decoded action ids of one hand."""
        return action_track(self.action_prob_bins[:, hand], self.frames, dynamics)

    def phases(self, hand: int) -> np.ndarray:
        """(frames,) phase ids of one hand."""
        return phase_track(self.logits[:, hand])

    def error_types(self, hand: int) -> np.ndarray:
        """(frames, 6) error-type probabilities of one hand."""
        return error_type_scores(self.logits[:, hand])
