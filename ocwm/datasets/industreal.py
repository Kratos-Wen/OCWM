"""IndustReal: 11 components (component 0 = base, always installed, not scored) with values {-1 incorrectly installed,
0 not installed, 1 installed}, 10 fps, bins of 10 frames. Procedures: assembly (``assy``) and maintenance (``main``).

State track: the rows of ``PSR_labels_raw.csv`` (one per labelled frame), each held until the next. Maintenance removes
and reinstalls components, so a component's codes are (level, value) pairs: the level is the position in the
run-length-deduplicated training sequences of the component (levels beyond the first change are kept while at least
``min_support`` training sequences reach them), and -1 is added to every level >= 1 and ranked first within it.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from ..dynamics import ProcedureSpec, make_track

NAME = "industreal"
N_COMPONENTS = 11
FPS = 10.0
BIN_FRAMES = 10
BINS_PER_SECOND = 1
PROCEDURES = ("assy", "main")
SCORED_COMPONENTS = tuple(range(1, 11))
MIN_SUPPORT = 5


def split(annotation_dir) -> dict:
    """Official split: {"train", "val", "test"} recording ids (``extracted/annotations/<part>.csv``)."""
    return {s: sorted({r[0] for r in csv.reader(open(Path(annotation_dir) / f"{s}.csv"))}) for s in ("train", "val", "test")}


def procedure(rec: str) -> str:
    """Procedure of a recording from its id: ``assy`` (assembly) or ``main`` (maintenance)."""
    return "assy" if "assy" in rec else "main"


def participant(rec: str) -> str:
    """Participant code of a recording (first field of its id)."""
    return rec.split("_")[0]


def frame_count(meta_dir, rec: str) -> int:
    """Number of video frames of a recording (feature metadata ``<rec>.meta.json``)."""
    return int(json.loads((Path(meta_dir) / f"{rec}.meta.json").read_text())["source_frames"])


def raw_rows(labels_dir, rec: str):
    """[(frame, (11,) component values)] of ``PSR_labels_raw.csv`` in file order."""
    rows = []
    for r in csv.reader(open(Path(labels_dir) / rec / "PSR_labels_raw.csv")):
        rows.append((int(r[0][:-4]), np.array([int(v) for v in r[1:]], dtype=np.int8)))
    return rows


def state_track(labels_dir, rec: str, n: int) -> np.ndarray:
    """(n, 11) int8 per-frame component values."""
    rows = raw_rows(labels_dir, rec)
    S = np.zeros((n, N_COMPONENTS), np.int8)
    S[:] = rows[0][1]
    for f, st in rows:
        if f < n:
            S[f:] = st
    return S


def _dedup(v):
    out = [int(v[0])]
    for x in v[1:]:
        if int(x) != out[-1]:
            out.append(int(x))
    return out


def build_spec(value_tracks: dict, min_support: int = MIN_SUPPORT):
    """Progress scripts, spec and coded training tracks from the training value tracks {rec: (n, 11)} (insertion order)."""
    recs = list(value_tracks)
    scripts = {}
    for d in PROCEDURES:
        for j in range(N_COMPONENTS):
            seqs = [_dedup(value_tracks[r][:, j]) for r in recs if procedure(r) == d]
            lv = []
            for i in range(max(len(q) for q in seqs)):
                sup = [q[i] for q in seqs if len(q) > i]
                if i > 1 and len(sup) < min_support:
                    break
                vals = set(sup) | ({-1} if i > 0 else set())
                lv.append(sorted(vals, key=lambda x: (x != -1, x)))
            scripts[(d, j)] = [(i, x) for i, vals in enumerate(lv) for x in vals]
    ncode = max(len(v) for v in scripts.values())
    rank, value = {}, {}
    for d in PROCEDURES:
        rank[d] = np.full((N_COMPONENTS, ncode), -1, np.int64)
        value[d] = np.zeros((N_COMPONENTS, ncode), np.int64)
        for j in range(N_COMPONENTS):
            for c, (i, x) in enumerate(scripts[(d, j)]):
                rank[d][j, c], value[d][j, c] = c, x
    tracks = []
    for r in recs:
        d = procedure(r)
        S = value_tracks[r]
        codes = np.zeros(S.shape, np.int64)
        for j in range(N_COMPONENTS):
            sc = scripts[(d, j)]
            pos = np.r_[0, np.cumsum(S[1:, j] != S[:-1, j])]
            memo = {}
            for t, (p, x) in enumerate(zip(pos.tolist(), S[:, j].tolist())):
                k = (p, x)
                if k not in memo:
                    cs = [c for c, (i, v) in enumerate(sc) if v == x and i <= p]
                    if not cs:
                        cs = [c for c, (i, v) in enumerate(sc) if v == x]
                    if not cs:
                        raise ValueError(f"value {x} of component {j} not in the {d} script")
                    memo[k] = max(cs, key=lambda c: (sc[c][0], c))
                codes[t, j] = memo[k]
        tracks.append(make_track(r, participant(r), d, codes, len(S)))
    return ProcedureSpec(PROCEDURES, rank, value, bin_frames=BIN_FRAMES, offset=0), tracks, scripts


def state_name(values) -> str:
    """Class name of a configuration: ``s`` followed by one character per component (e / 0 / 1 for -1 / 0 / 1)."""
    return "s" + "".join({-1: "e", 0: "0", 1: "1"}[int(x)] for x in values)


def classifier_classes(value_tracks: dict) -> list:
    """Class names of the configuration classifier: background (never a target), the configurations of the training
    tracks (sorted by name), and the null class."""
    seen = set()
    for S in value_tracks.values():
        seen |= {state_name(x) for x in np.unique(S, axis=0)}
    return ["background"] + sorted(seen) + ["unseen_label"]


def classes_of_states(class_names: list, values: np.ndarray) -> np.ndarray:
    """(states,) class of every configuration given its (states, 11) values; unseen configurations -> null class."""
    lut = {n: i for i, n in enumerate(class_names)}
    null = lut["unseen_label"]
    return np.array([lut.get(state_name(r), null) for r in values], np.int64)
