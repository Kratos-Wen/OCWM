"""CaptainCook4D step segmentation at the 10-fps feature clock: F1@{10,25,50}, Edit and frame accuracy (MS-TCN
definitions; Edit and F1 over non-background segments), on the annotated span of each recording with the step in
progress as the label. Predicted steps outside the recording's recipe count as background."""
from __future__ import annotations

import numpy as np

from ..datasets.captaincook4d import step_ids

BACKGROUND = 0


def segments(y):
    """[(label, start, end)] runs of a per-frame label sequence (end exclusive)."""
    segs, s = [], 0
    for i in range(1, len(y) + 1):
        if i == len(y) or y[i] != y[s]:
            segs.append((int(y[s]), s, i)); s = i
    return segs


def edit_score(p, g, bg=BACKGROUND):
    """Segmental edit score (percent) between the non-background segment label sequences of prediction and truth."""
    a = [l for l, _, _ in segments(p) if l != bg]; b = [l for l, _, _ in segments(g) if l != bg]
    D = np.zeros((len(a) + 1, len(b) + 1)); D[:, 0] = np.arange(len(a) + 1); D[0] = np.arange(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    return (1 - D[-1, -1] / max(len(a), len(b), 1)) * 100


def f1_counts(p, g, thr, bg=BACKGROUND):
    """(true positives, false positives, false negatives) of the segments at IoU threshold ``thr``; each ground-truth
    segment matches at most one prediction."""
    ps = [(l, s, e) for l, s, e in segments(p) if l != bg]; gs = [(l, s, e) for l, s, e in segments(g) if l != bg]
    used = np.zeros(len(gs), bool); tp = fp = 0
    for l, s, e in ps:
        best, bj = 0, -1
        for j, (gl, gsrt, gend) in enumerate(gs):
            if gl != l:
                continue
            inter = max(0, min(e, gend) - max(s, gsrt)); uni = max(e, gend) - min(s, gsrt)
            iou = inter / uni
            if iou > best:
                best, bj = iou, j
        if best >= thr and not used[bj]:
            tp += 1; used[bj] = True
        else:
            fp += 1
    return tp, fp, len(gs) - used.sum()


def segmentation_metrics(preds: dict, gts: dict) -> dict:
    """Frame accuracy, mean edit score and F1@{10,25,50} (segment counts pooled over recordings) of
    {recording: labels} predictions against ground truth."""
    corr = tot = 0; edits = []; c = {t: [0, 0, 0] for t in (0.1, 0.25, 0.5)}
    for v in gts:
        p, g = preds[v], gts[v]
        corr += (p == g).sum(); tot += len(g); edits.append(edit_score(p, g))
        for t in c:
            a, b, d = f1_counts(p, g, t)
            c[t][0] += a; c[t][1] += b; c[t][2] += d
    out = {"Acc": corr / tot * 100, "Edit": float(np.mean(edits))}
    for t, (tp, fp, fn) in c.items():
        pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
        out[f"F1@{int(t * 100)}"] = 200 * pr * rc / max(pr + rc, 1e-9)
    return out


def evaluate(pred_labels: dict, ann) -> dict:
    """pred_labels: {recording: (feature frames,) predicted step id} in scoring order; ``ann``: datasets.captaincook4d
    Annotations. Ground truth on the same clock, cropped to the annotated span; predictions restricted to the recipe."""
    P, G = {}, {}
    for v, p in pred_labels.items():
        g = step_ids(ann, v, len(p))
        idx = np.flatnonzero(g > 0)
        lo, hi = (idx[0], idx[-1] + 1) if len(idx) else (0, len(g))
        pb, G[v] = p[lo:hi], g[lo:hi]
        P[v] = np.where(np.isin(pb, [0] + list(ann.recipe_steps[ann.recipe_of[v]])), pb, 0)
    return segmentation_metrics(P, G)
