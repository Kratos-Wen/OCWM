"""Training targets of the observation network, per feature frame of a training recording.

labels (T, 2)          per-hand label head: IMPACT hand actions (TAS-B left / right); IndustReal, CaptainCook4D: the
                       configuration class on the first hand stream (the second stream has no labels)
phase (T, 2)           phase class (IMPACT: PPR left / right; CaptainCook4D: 0 correct / 1 erroneous step on the first
                       stream, steps only; IndustReal: none)
errors (T, 2, 6)       error types (IMPACT: ATR; CaptainCook4D: the six frame-observable error categories of the step)
error_mask (T, 2)      frames with error-type labels
components (T, J)      component value + 1 (IGNORE for unlabelled recordings and for components a recipe does not have)
configuration (T,)     IMPACT: class of the frame's configuration in C (classes of ``ocwm.datasets.impact``)
IGNORE (-100) marks missing labels. State tracks and classifier classes come from ``ocwm.datasets``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..datasets import captaincook4d as CC
from ..datasets import impact as IM
from ..datasets import industreal as IR
from .config import ERROR_TYPES

IGNORE = -100
HANDS = ("L", "R")
CC4D_ERROR_TYPES = ("Preparation Error", "Measurement Error", "Technique Error", "Timing Error", "Temperature Error",
                    "Order Error")


@dataclass
class Stream:
    """Training targets of one recording on the feature clock: ``labels`` (T, 2) per-hand label ids, ``phase``
    (T, 2) phase ids (IGNORE where unlabelled), ``errors`` (T, 2, 6) error-type targets with their ``error_mask``
    (T, 2), ``components`` (T, J) component codes or None, ``configuration`` (T,) configuration class or None."""
    recording: str
    frames: int
    labels: np.ndarray
    phase: np.ndarray
    errors: np.ndarray
    error_mask: np.ndarray
    components: np.ndarray | None
    configuration: np.ndarray | None = None


@dataclass
class TrainingSet:
    """The training streams of a dataset and split with the label vocabulary, the number of components and, on
    IMPACT, the configuration classes ``{"classes", "null_index"}``."""
    streams: list
    label_names: list
    components: int
    classes: dict | None = None

    def phase_weights(self):
        """(2, 3) per-hand phase class weights sqrt(total / count), normalised to mean 1 (NaN without labels; the
        loss maps it to 0)."""
        import torch
        counts = []
        for h in range(2):
            y = np.concatenate([s.phase[:, h] for s in self.streams])
            counts.append(np.bincount(y[y >= 0], minlength=3))
        counts = np.stack(counts)
        w = torch.tensor((counts.sum(1, keepdims=True) / np.maximum(counts, 1)) ** 0.5, dtype=torch.float32)
        return w / w.mean(1, keepdim=True)


def _no_phase(n):
    return np.full((n, 2), IGNORE, np.int64), np.zeros((n, 2, ERROR_TYPES), np.float32), np.zeros((n, 2), np.float32)


def read_mapping(path) -> list:
    """Class names of a ``mapping.txt`` (``<id> <name>`` per line, ids contiguous from 0)."""
    names = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            i, name = line.split(maxsplit=1)
            if int(i) != len(names):
                raise ValueError(f"non-contiguous mapping {path}")
            names.append(name.strip())
    return names


def _frame_labels(path, names) -> np.ndarray:
    lut = {n: i for i, n in enumerate(names)}
    return np.asarray([lut[t] for t in Path(path).read_text().split()], np.int64)


# ---------------------------------------------------------------------------------------------------------- IMPACT
def impact(recordings, frames_of, paths: dict, split: str) -> TrainingSet:
    """recordings: front streams of the training split of the network; paths: {"annotations" (ASR), "benchmark"
    (the benchmark's dataset folder with TAS/, PPR/, ATR/)}; state labels for the state split's training recordings."""
    bench = Path(paths["benchmark"])
    actions = read_mapping(bench / "TAS" / "mapping_TAS-B.txt")
    phases = read_mapping(bench / "PPR" / "mapping_PPR.txt")
    tracks = {r: IM.state_track(paths["annotations"], r) for r in IM.split(split)["train"]}
    classes = IM.classifier_classes(tracks)                 # C: configurations of the split's training state tracks
    values = {r: tracks[r] for r in recordings if r in tracks}
    lut = {tuple(c): i for i, c in enumerate(classes["classes"])}
    streams = []
    for r in recordings:
        n = int(frames_of(r))
        labels = np.stack([_frame_labels(bench / "TAS" / f"groundTruth_TAS-B{h}" / f"{r}.txt", actions) for h in HANDS], 1)
        phase = np.stack([_frame_labels(bench / "PPR" / f"groundTruth_PPR_{h}" / f"{r}.txt", phases) for h in HANDS], 1)
        errors = np.stack([np.load(bench / "ATR" / f"groundTruth_ATR_{h}" / f"{r}.npy").astype(np.float32) for h in HANDS], 1)
        mask = np.stack([np.load(bench / "ATR" / f"mask_ATR_{h}" / f"{r}.npy").astype(np.float32).reshape(-1) for h in HANDS], 1)
        if labels.shape != (n, 2) or phase.shape != (n, 2) or errors.shape != (n, 2, ERROR_TYPES) or mask.shape != (n, 2):
            raise ValueError(f"{r}: label geometry differs from {n} feature frames")
        comps = conf = None
        if r in values:
            S = values[r]
            if len(S) != n:
                raise ValueError(f"{r}: state track has {len(S)} frames, features {n}")
            comps = (S.astype(np.int16) + 1).astype(np.int8)
            conf = np.array([lut.get(tuple(int(v) for v in row), IGNORE) for row in comps.astype(np.int64)], np.int64)
        streams.append(Stream(r, n, labels, phase, errors, mask, comps, conf))
    return TrainingSet(streams, actions, IM.N_COMPONENTS, classes)


# ---------------------------------------------------------------------------------------------------------- IndustReal
def industreal(recordings, frames_of, paths: dict) -> TrainingSet:
    """Label head = configuration classifier (classes of ``ocwm.datasets.industreal``); no phase labels."""
    values = {r: IR.state_track(paths["labels"], r, int(frames_of(r))) for r in recordings}
    names = IR.classifier_classes(values)
    lut = {n: i for i, n in enumerate(names)}
    streams = []
    for r in recordings:
        S = values[r]
        labels = np.full((len(S), 2), IGNORE, np.int64)
        labels[:, 0] = [lut.get(IR.state_name(x), lut["unseen_label"]) for x in S]
        streams.append(Stream(r, len(S), labels, *_no_phase(len(S)), (S.astype(np.int16) + 1).astype(np.int8)))
    return TrainingSet(streams, names, IR.N_COMPONENTS)


# ---------------------------------------------------------------------------------------------------------- CaptainCook4D
def captaincook4d(recordings, frames_of, paths: dict) -> TrainingSet:
    """Label head = classifier over the steps in progress (classes of ``ocwm.datasets.captaincook4d``); phase and
    error types from the step-level error annotation."""
    ann = CC.Annotations(paths["annotations"])
    names = CC.classifier_classes(ann, recordings)
    lut = {n: i for i, n in enumerate(names)}
    errors_of = {r["recording_id"]: r for r in json.loads((Path(paths["annotations"]) / "annotation_json/error_annotations.json").read_text())}
    streams = []
    for r in recordings:
        n = int(frames_of(r))
        y = CC.step_ids(ann, r, n)
        labels = np.full((n, 2), IGNORE, np.int64)
        labels[:, 0] = [lut.get("background" if s == 0 else f"step_{s}", lut["unseen_label"]) for s in y]
        phase, errors, mask = _no_phase(n)
        t = (CC.STRIDE * (np.arange(n) + 1) - 1) / CC.NATIVE_FPS
        for s in errors_of[r]["step_annotations"]:
            if s["start_time"] < 0:
                continue
            on = (t >= s["start_time"]) & (t < s["end_time"])
            tags = {e["tag"] for e in s.get("errors", [])}
            phase[on, 0] = 1 if tags else 0
            if tags:
                errors[on, 0] = [float(x in tags) for x in CC4D_ERROR_TYPES]
                mask[on, 0] = 1.0
        comps = (CC.state_track(ann, r, n) + 1).astype(np.int8)
        comps[:, len(ann.recipe_steps[ann.recipe_of[r]]):] = IGNORE
        streams.append(Stream(r, n, labels, phase, errors, mask, comps))
    return TrainingSet(streams, names, ann.n_components)


def build(dataset: str, split: str, recordings, frames_of, paths: dict) -> TrainingSet:
    """Training set of a dataset and split; ``frames_of(rec)`` gives the feature frames, ``paths`` the ``data``
    section of the model configuration."""
    if dataset == "impact":
        return impact(recordings, frames_of, paths, split)
    if dataset == "industreal":
        return industreal(recordings, frames_of, paths)
    if dataset == "captaincook4d":
        return captaincook4d(recordings, frames_of, paths)
    raise KeyError(dataset)
