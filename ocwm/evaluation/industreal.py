"""IndustReal evaluation.

Assembly state from the per-frame state tracks (components 1-10; the base is not scored): macro-F1 per component over
the values present (frames pooled over the test recordings), averaged over components; transition-F1 as one F1 over the
changes of all recordings and components, each annotated change matched to the nearest unused predicted change of the
same component and new value within the tolerance; final-state accuracy.

Procedure steps: the benchmark's state -> step conversion and step metrics (POS, F1, delay), averaged over recordings.
"""
from __future__ import annotations

import csv
import json
from importlib import resources
from pathlib import Path

import numpy as np

from ..datasets.industreal import N_COMPONENTS, state_track
from ..third_party.industreal_psr import psr_utils as PU

FPS = 10


def state_metrics(tracks: dict, labels_dir, tol_frames: int = 10) -> dict:
    """tracks: {recording: (frames, 11) values} (scoring order)."""
    from sklearn.metrics import f1_score
    G, P = [], []
    tp = fp = fn = 0
    fin = []
    for rec, S in tracks.items():
        T = state_track(labels_dir, rec, len(S))
        G.append(T[:, 1:]); P.append(S[:, 1:])
        for c in range(1, N_COMPONENTS):
            gch = [(t, T[t, c]) for t in np.flatnonzero(np.diff(T[:, c])) + 1]
            pch = [(t, S[t, c]) for t in np.flatnonzero(np.diff(S[:, c])) + 1]
            used = set()
            m = 0
            for t, v in gch:
                best = None
                for j, (u, w) in enumerate(pch):
                    if j in used or w != v or abs(u - t) > tol_frames:
                        continue
                    if best is None or abs(u - t) < abs(pch[best][0] - t):
                        best = j
                if best is not None:
                    used.add(best); m += 1
            tp += m; fn += len(gch) - m; fp += len(pch) - m
        ok = T[-1, 1:] == S[-1, 1:]
        fin.append(ok.mean())
    G = np.concatenate(G); P = np.concatenate(P)
    f1s = [f1_score(G[:, c], P[:, c], average="macro", labels=sorted(set(G[:, c]) | set(P[:, c])), zero_division=0)
           for c in range(G.shape[1])]
    prec = tp / max(tp + fp, 1); rec_ = tp / max(tp + fn, 1)
    return {"macro_f1": float(np.mean(f1s)) * 100, "transition_f1": 200 * prec * rec_ / max(prec + rec_, 1e-9),
            "transition_tp_fp_fn": [tp, fp, fn], "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "final_state_acc": float(np.mean(fin)) * 100}


def procedure_info():
    """The benchmark's procedure description (steps, their components and values), shipped with the package."""
    return json.loads((resources.files("ocwm.third_party.industreal_psr") / "procedure_info.json").read_text())


def step_labels(labels_dir, rec: str):
    """Annotated step completions of a recording (``PSR_labels.csv``): [{"frame", "id", "description"}]."""
    out = []
    for r in csv.reader(open(Path(labels_dir) / rec / "PSR_labels.csv")):
        out.append({"frame": int(r[0][:-4]), "id": int(r[1]), "description": r[2]})
    return out


def step_metrics(tracks: dict, labels_dir) -> dict:
    """tracks: {recording: (frames, 11) values} at the native frame clock; mean POS / F1 / delay (s) over recordings."""
    pinfo = procedure_info()
    ms = []
    for rec, S in tracks.items():
        pred = PU.track_to_steps(np.asarray(S), pinfo, frames=np.arange(len(S)))
        ms.append(PU.determine_performance(step_labels(labels_dir, rec), pred, pinfo))
    return {"pos": float(np.mean([m["pos"] for m in ms])), "f1": float(np.mean([m["f1"] for m in ms])),
            "delay_s": float(np.mean([m["avg_delay"] for m in ms]) / FPS), "recordings": len(ms)}
