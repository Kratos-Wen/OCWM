"""IMPACT hand-task evaluation: action segmentation (TAS-BL / TAS-BR) and error-type recognition (ATR_L / ATR_R).

Ported from the evaluators of the IMPACT benchmark release (FACT ``utils/evaluate.py``: ``Checkpoint`` with background
class 0; ``utils/atr.py``: ``evaluate_atr_predictions``). FACT is MIT-licensed:

    Copyright 2024 Zijia Lu
    Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
    documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
    rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
    persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright notice
    and this permission notice shall be included in all copies or substantial portions of the Software.
    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.

Action segmentation: Acc over non-background ground-truth frames pooled over recordings, Edit averaged over recordings,
F1@{10,25,50} from true/false positives pooled over recordings, background segments excluded. Error types: per annotated
error segment of the evaluated recordings, the mean of the predicted probabilities over its frames; average precision per
error type with at least one positive segment; mAP = their mean. All values in percent.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .hands import HANDS

BACKGROUND = (0,)
OVERLAPS = (0.10, 0.25, 0.50)
SIDE = {"left": "L", "right": "R"}


# ------------------------------------------------------------------------------------------------ segment metrics
def _segments(label: np.ndarray):
    """[(label, start, end)] with inclusive end."""
    label = np.asarray(label)
    loc = np.flatnonzero(label[:-1] != label[1:])
    starts = np.r_[0, loc + 1]
    ends = np.r_[loc, len(label) - 1]
    return [(label[s], int(s), int(e)) for s, e in zip(starts, ends)]


def _foreground(segs, bg):
    segs = [s for s in segs if s[0] not in bg]
    return [s[0] for s in segs], [s[1] for s in segs], [s[2] + 1 for s in segs]


def _levenshtein(p, y) -> float:
    m, n = len(p), len(y)
    D = np.zeros([m + 1, n + 1], np.float64)
    D[:, 0] = np.arange(m + 1)
    D[0, :] = np.arange(n + 1)
    for j in range(1, n + 1):
        for i in range(1, m + 1):
            D[i, j] = D[i - 1, j - 1] if y[j - 1] == p[i - 1] else min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (1 - D[-1, -1] / max(m, n)) * 100


def edit_score(pred: np.ndarray, gt: np.ndarray, bg=BACKGROUND) -> float:
    """Segmental edit score (percent) of the non-background segment labels (the benchmark's definition)."""
    return _levenshtein(_foreground(_segments(pred), bg)[0], _foreground(_segments(gt), bg)[0])


def f_counts(pred: np.ndarray, gt: np.ndarray, overlap: float, bg=BACKGROUND):
    """(true positives, false positives, false negatives) of the non-background segments at an IoU threshold (the
    benchmark's definition: each predicted segment is matched to its best ground-truth segment)."""
    p_label, p_start, p_end = _foreground(_segments(pred), bg)
    y_label, y_start, y_end = _foreground(_segments(gt), bg)
    tp = fp = 0
    hits = np.zeros(len(y_label))
    for j in range(len(p_label)):
        if not y_label:
            fp += 1
            continue
        inter = np.minimum(p_end[j], y_end) - np.maximum(p_start[j], y_start)
        union = np.maximum(p_end[j], y_end) - np.minimum(p_start[j], y_start)
        iou = (1.0 * inter / union) * ([p_label[j] == y_label[x] for x in range(len(y_label))])
        idx = np.array(iou).argmax()
        if iou[idx] >= overlap and not hits[idx]:
            tp += 1
            hits[idx] = 1
        else:
            fp += 1
    return float(tp), float(fp), float(len(y_label) - sum(hits))


def segment_metrics(predictions: dict, targets: dict, bg=BACKGROUND) -> dict:
    """predictions / targets: {stream: (T,) ids} of one hand (equal lengths)."""
    streams = sorted(predictions)
    if set(streams) != set(targets) or not streams:
        raise ValueError("prediction and target streams differ")
    gts, preds = [np.asarray(targets[s], np.int64) for s in streams], [np.asarray(predictions[s], np.int64) for s in streams]
    for s, p, g in zip(streams, preds, gts):
        if p.shape != g.shape:
            raise ValueError(f"length mismatch {s}")
    edits = [edit_score(p, g, bg) for p, g in zip(preds, gts)]
    edits = [e for e in edits if not np.isnan(e)]
    g_, p_ = np.concatenate(gts), np.concatenate(preds)
    correct = g_ == p_
    fg = np.array([g not in bg for g in g_])
    out = {"acc": float(correct[fg].mean() * 100), "acc_incl_bg": float(correct.mean() * 100),
           "edit": float(np.mean(edits)) if edits else float("nan")}
    for ov in OVERLAPS:
        tp = fp = fn = 0.0
        for p, g in zip(preds, gts):
            a, b, c = f_counts(p, g, ov, bg)
            tp, fp, fn = tp + a, fp + b, fn + c
        pr, rc = tp / float(tp + fp + 1e-5), tp / float(tp + fn + 1e-5)
        out[f"f1_{int(round(ov * 100))}"] = float(np.nan_to_num(2.0 * (pr * rc) / (pr + rc + 1e-5)) * 100)
    out["streams"] = len(streams)
    return out


# ------------------------------------------------------------------------------------------------ error types
def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Average precision of binary targets ranked by score (NaN without a positive)."""
    y_true = np.asarray(y_true, np.uint8)
    y_score = np.asarray(y_score, np.float64)
    pos = int(y_true.sum())
    if pos == 0:
        return float("nan")
    y_true = y_true[np.argsort(-y_score, kind="mergesort")]
    tp, fp = np.cumsum(y_true), np.cumsum(1 - y_true)
    return float((tp / np.maximum(tp + fp, 1))[y_true == 1].sum() / pos)


def error_type_metrics(probabilities: dict, segments_manifest, names: list) -> dict:
    """probabilities: {stream: (T, 6)}; segments_manifest: ``.jsonl`` of annotated error segments (video_id, start_frame,
    end_frame, labels); segments of streams without predictions are skipped."""
    targets, scores, used = [], [], set()
    for line in Path(segments_manifest).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        lab = np.asarray(r["labels"], np.uint8)
        if lab.sum() == 0 or r["video_id"] not in probabilities:
            continue
        p = probabilities[r["video_id"]]
        a, e = max(0, int(r["start_frame"])), min(len(p) - 1, int(r["end_frame"]))
        if e < a:
            continue
        targets.append(lab)
        scores.append(p[a:e + 1].mean(axis=0))
        used.add(r["video_id"])
    out = {"segments": float(len(targets)), "videos": float(len(used)), "mAP": 0.0, "AP": {}}
    if not targets:
        return out
    y, s = np.asarray(targets, np.uint8), np.asarray(scores, np.float32)
    aps = []
    for i, n in enumerate(names):
        ap = average_precision(y[:, i], s[:, i])
        out["AP"][n] = ap * 100.0 if not np.isnan(ap) else float("nan")
        if not np.isnan(ap):
            aps.append(ap * 100.0)
    if aps:
        out["mAP"] = float(np.mean(aps))
    return out


# ------------------------------------------------------------------------------------------------ benchmark files
def _read_list(path):
    return [x for x in Path(path).read_text().split() if x]


class HandBenchmark:
    """Files of the IMPACT benchmark's hand tasks under ``root`` (the release's ``dataset`` folder):
    ``TAS/mapping_TAS-B.txt``, ``TAS/groundTruth_TAS-B{L,R}/<stream>.txt``, ``TAS/splits_TAS-B{L,R}/<part>.split<k>.bundle``,
    ``ATR/mapping_ATR.txt``, ``ATR/splits_ATR-{L,R}/<part>.split<k>.bundle``, ``ATR/atr_segments_{L,R}/<part>.split<k>.jsonl``."""

    def __init__(self, root, split: int = 2, view: str = "front"):
        self.root, self.split, self.view = Path(root), int(split), view
        self.actions = [l.split(maxsplit=1)[1].strip() for l in (self.root / "TAS/mapping_TAS-B.txt").read_text().splitlines() if l.strip()]
        self._lut = {n: i for i, n in enumerate(self.actions)}
        self.error_types = [l.split(maxsplit=1)[1].strip().lower().replace("-", "_").replace(" ", "_")
                            for l in (self.root / "ATR/mapping_ATR.txt").read_text().splitlines() if l.strip()]

    def _in_view(self, streams):
        return [s for s in streams if self.view is None or s.endswith(f"_{self.view}")]

    def action_streams(self, hand: str, part: str):
        """Streams of the action task of a hand in ``part`` ("train", "val", "test"), restricted to the view."""
        return self._in_view(_read_list(self.root / f"TAS/splits_TAS-B{SIDE[hand]}/{part}.split{self.split}.bundle"))

    def error_type_streams(self, hand: str, part: str):
        """Streams of the error-type task of a hand in ``part``, restricted to the view."""
        return self._in_view(_read_list(self.root / f"ATR/splits_ATR-{SIDE[hand]}/{part}.split{self.split}.bundle"))

    def action_labels(self, stream: str, hand: str) -> np.ndarray:
        """(T,) annotated action ids of a hand in a stream."""
        toks = (self.root / f"TAS/groundTruth_TAS-B{SIDE[hand]}/{stream}.txt").read_text().split()
        return np.asarray([self._lut[t] for t in toks], np.int64)

    def training_streams(self, hand: str):
        """Training streams of the hand heads: streams of the hand's training list that no hand validates or tests."""
        held = {s for h in HANDS for part in ("val", "test") for s in self.action_streams(h, part)}
        return sorted(s for s in self.action_streams(hand, "train") if s not in held)

    def score_actions(self, predictions: dict, hand: str) -> dict:
        """Segment metrics on the test streams; predictions are cut or padded (last label) to the annotation length."""
        P, G = {}, {}
        for s in self.action_streams(hand, "test"):
            g = self.action_labels(s, hand)
            p = np.asarray(predictions[s], np.int64).reshape(-1)
            P[s] = p[:len(g)] if len(p) >= len(g) else np.concatenate([p, np.full(len(g) - len(p), p[-1])])
            G[s] = g
        return segment_metrics(P, G)

    def score_error_types(self, probabilities: dict, hand: str) -> dict:
        """Error-type metrics (mAP over the types) on the test streams from per-frame (T, 6) probabilities."""
        P = {s: np.asarray(probabilities[s], np.float32) for s in self.error_type_streams(hand, "test")}
        return error_type_metrics(P, self.root / f"ATR/atr_segments_{SIDE[hand]}/test.split{self.split}.jsonl", self.error_types)
