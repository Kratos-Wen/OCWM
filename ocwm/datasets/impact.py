"""IMPACT: 17 components with values {-1 in progress, 0 absent, 1 placed}, front camera at 30 fps, bins of 10 frames.

Procedures: disassembly (``D``) and reassembly (``R``); the procedure of a training recording is read from its name.
Component codes are value + 1. Ranks follow the order of change in training: reassembly absent < in progress < placed,
disassembly placed < in progress < absent. State tracks come from the ASR annotation (``<recording>_asr.json``).
Splits: S1 (the benchmark's split of the state task) and S2 (held-out participant), shipped in ``splits/impact``.
"""
from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

import numpy as np

from ..dynamics import ProcedureSpec, make_track

NAME = "impact"
N_COMPONENTS = 17
FPS = 30.0
BIN_FRAMES = 10
BINS_PER_SECOND = 3
PROCEDURES = ("D", "R")
RANK = {"D": {1: 0, -1: 1, 0: 2}, "R": {0: 0, -1: 1, 1: 2}}
EXCURSION_GAP = 300


def split(name: str) -> dict:
    """{"train", "val", "test"} recording lists (front-camera stream names) of split S1 or S2."""
    out = {}
    root = resources.files("ocwm.datasets") / "splits" / "impact" / name
    for part in ("train", "val", "test"):
        f = root / f"{part}.txt"
        out[part] = [x.strip() for x in f.read_text().splitlines() if x.strip()] if f.is_file() else []
    out["train"] = sorted(out["train"])
    return out


def procedure(rec: str) -> str:
    """Procedure of a recording from its name: ``D`` (disassembly) or ``R`` (reassembly)."""
    return "D" if rec.split("_")[1] == "Disassembly" else "R"


def participant(rec: str) -> str:
    """Participant code of a recording (first field of its name)."""
    return rec.split("_")[0]


def annotation(ann_dir, rec: str) -> dict:
    """The state annotation ``<recording>_asr.json`` of a recording."""
    return json.loads((Path(ann_dir) / f"{rec}_asr.json").read_text())


def state_track(ann_dir, rec: str, repair: bool = True) -> np.ndarray:
    """(frames, 17) int8 component values of a recording from its state annotation."""
    A = annotation(ann_dir, rec)
    n = int(A["frame_count"])
    seq = sorted(A["state_sequence"], key=lambda r: r["frame"])
    if seq[0]["frame"] != 0:
        raise ValueError(f"{rec}: state annotation does not start at frame 0")
    S = np.empty((n, len(A["components"])), np.int8)
    for i, r in enumerate(seq):
        e = seq[i + 1]["frame"] if i + 1 < len(seq) else n
        S[r["frame"]:e] = r["state"]
    return repair_excursions(S) if repair else S


def repair_excursions(S: np.ndarray, max_gap: int = EXCURSION_GAP) -> np.ndarray:
    """A frame on which every component changes, followed within ``max_gap`` frames by a second such frame, is a
    transient excursion of the annotation: components whose value after the second frame equals the value before the
    first are reset to that value in between."""
    J = S.shape[1]
    k = (S[1:] != S[:-1]).sum(1)
    full = np.flatnonzero(k == J) + 1
    if len(full) < 2:
        return S
    S2 = S.copy()
    for t1, t2 in zip(full[:-1], full[1:]):
        if t2 - t1 <= max_gap:
            js = np.flatnonzero(S[t2] == S[t1 - 1])
            S2[t1:t2, js] = S[t1 - 1, js]
    return S2


def spec() -> ProcedureSpec:
    """Procedure specification: codes 0, 1, 2 = values -1, 0, 1, ranked per procedure as in ``RANK``."""
    rank = {d: np.array([[RANK[d][c - 1] for c in range(3)]] * N_COMPONENTS) for d in PROCEDURES}
    value = {d: np.array([[c - 1 for c in range(3)]] * N_COMPONENTS) for d in PROCEDURES}
    return ProcedureSpec(PROCEDURES, rank, value, bin_frames=BIN_FRAMES)


def training_tracks(ann_dir, recordings):
    """Coded training tracks (codes = value + 1) in recording order, and the value tracks."""
    tracks, values = [], {}
    for rec in recordings:
        S = state_track(ann_dir, rec)
        values[rec] = S
        tracks.append(make_track(rec, participant(rec), procedure(rec), S.astype(np.int64) + 1, len(S)))
    return tracks, values


def classifier_classes(value_tracks) -> dict:
    """Classes of the configuration classifier: the distinct configurations of the labelled training tracks (sorted by
    code tuple) followed by the null class."""
    rows = set()
    for _, a in sorted(value_tracks.items()):
        for r in np.unique(np.asarray(a).astype(np.int16) + 1, axis=0):
            rows.add(tuple(int(x) for x in r))
    classes = sorted(rows)
    return {"classes": [list(c) for c in classes], "null_index": len(classes)}


def classes_of_states(vocabulary: dict, codes: np.ndarray) -> np.ndarray:
    """(states,) classifier class of every configuration (codes = value + 1); configurations outside the vocabulary
    take the null class."""
    lut = {tuple(int(x) for x in c): i for i, c in enumerate(vocabulary["classes"])}
    null = int(vocabulary["null_index"])
    return np.array([lut.get(tuple(int(x) for x in row), null) for row in np.asarray(codes, np.int64)], np.int64)


def load_vocabulary(path) -> dict:
    """Classifier vocabulary written with the observation network: {"classes": [[codes]...], "null_index": k}."""
    v = json.loads(Path(path).read_text())
    return {"classes": v["classes"], "null_index": int(v["null_index"])}


def tie_break(log_z: dict) -> str:
    """Disassembly only if its evidence is strictly larger."""
    return "D" if log_z["D"] > log_z["R"] else "R"
