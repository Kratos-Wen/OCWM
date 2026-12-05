"""CaptainCook4D: the components of a recording are the steps of its recipe (at most 25), with values {0 not started,
-1 in progress, 1 done}. Feature clock: native 29.97-fps frames read with stride 3 (feature i = native frame 3i + 2,
about 10 fps), bins of 10 features. Procedures are recipes; precedence is induced from the training tracks.

The value track follows the step annotation: the step in progress at a feature frame is the annotated step whose
[start, end) interval contains the frame's time (steps with negative start are ignored); a step is in progress during its
first run and done afterwards. Classifier classes: background (no step), the training step ids, the null class.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from ..dynamics import ProcedureSpec, make_track

NAME = "captaincook4d"
NATIVE_FPS = 30.0
STRIDE = 3
BIN_FRAMES = 10
BINS_PER_SECOND = 1
RANK_OF_VALUE = {0: 0, -1: 1, 1: 2}


class Annotations:
    """Step annotations, recipes, participants and the official recordings split."""

    def __init__(self, root):
        root = Path(root)
        self.root = root
        self.steps = json.loads((root / "annotation_json/step_annotations.json").read_text())
        err = json.loads((root / "annotation_json/error_annotations.json").read_text())
        self.recipe_of = {r["recording_id"]: r["activity_id"] for r in err}
        self.recipe_steps = {int(k): sorted(set(v)) for k, v in
                             json.loads((root / "annotation_json/activity_idx_step_idx.json").read_text()).items()}
        self.person = {r["recording_id"]: r["person_id"] for r in csv.DictReader(open(root / "metadata/video_information.csv"))}
        d = json.loads((root / "data_splits/recordings_data_split_combined.json").read_text())
        self.split = {k: sorted(v) for k, v in d.items()}
        recs = [r for p in ("train", "val", "test") for r in self.split[p]]
        self.recipes = sorted({self.recipe_of[r] for r in recs})
        self.n_components = max(len(self.recipe_steps[a]) for a in self.recipes)


def frame_count(meta_dir, rec: str) -> int:
    """Feature frames of a recording: native frames (feature metadata ``<rec>_360p.meta.json``) // stride."""
    return int(json.loads((Path(meta_dir) / f"{rec}_360p.meta.json").read_text())["source_frames"]) // STRIDE


def step_ids(ann: Annotations, rec: str, n: int) -> np.ndarray:
    """(n,) step id in progress at every feature frame (0 = background)."""
    t = (STRIDE * (np.arange(n) + 1) - 1) / NATIVE_FPS
    y = np.zeros(n, np.int64)
    for s in ann.steps[rec]["steps"]:
        if s["start_time"] < 0:
            continue
        y[(t >= s["start_time"]) & (t < s["end_time"])] = int(s["step_id"])
    return y


def state_track(ann: Annotations, rec: str, n: int) -> np.ndarray:
    """(n, n_components) step values on the feature clock (component j = j-th step of the recipe)."""
    y = step_ids(ann, rec, n)
    st = ann.recipe_steps[ann.recipe_of[rec]]
    X = np.zeros((n, ann.n_components), np.int64)
    for j, s in enumerate(st):
        on = y == s
        if not on.any():
            continue
        first = int(np.flatnonzero(on)[0])
        X[first:, j] = 1
        X[on, j] = -1
    return X


def spec(ann: Annotations) -> ProcedureSpec:
    """Codes 0, 1, 2 = values -1, 0, 1; ranks not started < in progress < done; components beyond the recipe keep 0."""
    rank, value = {}, {}
    for a in ann.recipes:
        ns = len(ann.recipe_steps[a])
        rk = np.full((ann.n_components, 3), -1, np.int64)
        vl = np.tile(np.array([-1, 0, 1]), (ann.n_components, 1))
        for j in range(ann.n_components):
            if j < ns:
                rk[j] = [RANK_OF_VALUE[-1], RANK_OF_VALUE[0], RANK_OF_VALUE[1]]
            else:
                rk[j, 1] = 0
        rank[str(a)], value[str(a)] = rk, vl
    return ProcedureSpec([str(a) for a in ann.recipes], rank, value, bin_frames=BIN_FRAMES, offset=0)


def training_tracks(ann: Annotations, recordings, frames_of):
    """Coded training tracks (codes = value + 1) in recording order, and the value tracks; ``frames_of(rec)`` gives
    the number of feature frames."""
    tracks, values = [], {}
    for rec in recordings:
        X = state_track(ann, rec, frames_of(rec))
        values[rec] = X
        tracks.append(make_track(rec, ann.person[rec], str(ann.recipe_of[rec]), X + 1, len(X)))
    return tracks, values


def classifier_classes(ann: Annotations, train) -> list:
    """Class names of the step classifier: background, every step id annotated in the training recordings, and the
    null class."""
    ids = set()
    for r in train:
        for s in ann.steps[r]["steps"]:
            if s["start_time"] >= 0:
                ids.add(int(s["step_id"]))
    return ["background"] + [f"step_{i}" for i in sorted(ids)] + ["unseen_label"]


def classes_of_states(ann: Annotations, class_names: list, recipe: str, codes: np.ndarray) -> np.ndarray:
    """(states,) class of every configuration: the step in progress (code 0; the last one if several), else background;
    steps without a class of their own take the null class."""
    lut = {n: i for i, n in enumerate(class_names)}
    st = ann.recipe_steps[int(recipe)]
    out = np.full(len(codes), lut["background"], np.int64)
    rows, cols = np.nonzero(np.asarray(codes) == 0)
    for r, c in zip(rows, cols):
        out[r] = lut.get(f"step_{st[c]}", lut["unseen_label"])
    return out


def step_labels(ann: Annotations, recipe: str, values: np.ndarray) -> np.ndarray:
    """Per-frame step label from a value track under the given (inferred) recipe: the first component in progress."""
    steps = np.array(ann.recipe_steps[int(recipe)])
    act = values[:, :len(steps)] == -1
    lab = np.zeros(len(values), np.int64)
    has = act.any(1)
    lab[has] = steps[act.argmax(1)[has]]
    return lab
