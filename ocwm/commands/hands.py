"""Score the hand read-outs on IMPACT (front-view test recordings of split S2): action segmentation F1@50 and
error-type mAP per hand and their mean over the hands.

OCWM's action track of a hand is the Viterbi path over the stored hand-head action posteriors under transition counts
from the training action annotations (``ocwm.hands``); its error-type probabilities are the sigmoid of the stored
error-type logits. Other methods' stored test predictions can be scored alongside with the same evaluator
(``ocwm.hands_eval``).

The configuration file (``configs/hands.example.json``; ``${VAR}`` is expanded from the environment):
  benchmark    the IMPACT benchmark's ``dataset`` folder (contains TAS/ and ATR/)
  split        benchmark split (2)
  ocwm         {"outputs": pattern of the hand-head outputs with {stream} (.npz written by `ocwm predict`)}
  others       {name: {"actions": {"left": DIR, "right": DIR}, "error_types": {"left": DIR, "right": DIR}}}
               DIR/<stream>.npy: per-frame action ids (actions) or (T, 6) error-type probabilities (error_types)

example: ocwm hands --config hands.json --out outputs/hands_S2
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ocwm.config import load_json
from ocwm.hands import HANDS, ActionDynamics, HandOutputs, count_transitions
from ocwm.hands_eval import HandBenchmark

HELP = "score the hand read-outs (IMPACT action segmentation and error types)"
OCWM_ROW = "OCWM"


def add_arguments(ap):
    """Arguments of ``ocwm hands``."""
    ap.add_argument("--config", required=True, help="hand configuration (format of configs/hands.example.json)")
    ap.add_argument("--out", type=Path, default=None, help="write the decoded tracks per hand and the scores here")


def action_dynamics(bench: HandBenchmark) -> dict:
    """{hand: (ActionDynamics, transition counts, initial counts)} from the training action annotations."""
    out = {}
    n_actions = len(bench.actions)
    for h in HANDS:
        C, pi = count_transitions((bench.action_labels(s, h) for s in bench.training_streams(h)), n_actions)
        out[h] = (ActionDynamics.from_counts(C, pi), C, pi)
    return out


def ocwm_tracks(config: dict, bench: HandBenchmark, dynamics: dict):
    """({hand: {stream: action track}}, {hand: {stream: error-type probabilities}}) on the test streams."""
    pattern = config["ocwm"]["outputs"]
    streams = sorted({s for h in HANDS for s in bench.action_streams(h, "test") + bench.error_type_streams(h, "test")})
    acts, errs = {h: {} for h in HANDS}, {h: {} for h in HANDS}
    for s in streams:
        o = HandOutputs.load(pattern.format(stream=s))
        for i, h in enumerate(HANDS):
            acts[h][s] = o.actions(i, dynamics[h][0])
            errs[h][s] = o.error_types(i)
    return acts, errs


def _load_dir(d, streams, dtype):
    return {s: np.load(Path(d) / f"{s}.npy").astype(dtype) for s in streams}


def scores(config: dict, out: Path | None = None) -> dict:
    """{row: {hand: {"actions": segment metrics, "error_types": error-type metrics}}}; with ``out`` the OCWM tracks
    and the transition counts are written."""
    bench = HandBenchmark(config["benchmark"], int(config.get("split", 2)))
    res = {}
    dyn = action_dynamics(bench)
    acts, errs = ocwm_tracks(config, bench, dyn)
    res[OCWM_ROW] = {h: {"actions": bench.score_actions(acts[h], h), "error_types": bench.score_error_types(errs[h], h)}
                     for h in HANDS}
    if out is not None:
        for h in HANDS:
            for kind, tr in (("actions", acts[h]), ("error_types", errs[h])):
                d = out / kind / h
                d.mkdir(parents=True, exist_ok=True)
                for s, x in tr.items():
                    np.save(d / f"{s}.npy", x)
            np.savez_compressed(out / f"counts_{h}.npz", transitions=dyn[h][1], initial=dyn[h][2])
    for row, spec in config.get("others", {}).items():
        res[row] = {}
        for h in HANDS:
            r = {}
            if "actions" in spec:
                r["actions"] = bench.score_actions(_load_dir(spec["actions"][h], bench.action_streams(h, "test"), np.int64), h)
            if "error_types" in spec:
                r["error_types"] = bench.score_error_types(
                    _load_dir(spec["error_types"][h], bench.error_type_streams(h, "test"), np.float32), h)
            res[row][h] = r
    return res


def cells(config: dict, out: Path | None = None) -> dict:
    """{(row, "Action" | "Error"): mean over the hands of action F1@50 / error-type mAP}."""
    out_cells = {}
    for row, per_hand in scores(config, out).items():
        if all("actions" in per_hand[h] for h in HANDS):
            out_cells[(row, "Action")] = float(np.mean([per_hand[h]["actions"]["f1_50"] for h in HANDS]))
        if all("error_types" in per_hand[h] for h in HANDS):
            out_cells[(row, "Error")] = float(np.mean([per_hand[h]["error_types"]["mAP"] for h in HANDS]))
    return out_cells


def run(a):
    """Score every row and print the per-hand values and their means."""
    config = load_json(a.config)
    config = config.get("hands", config)
    res = scores(config, a.out)
    c = {}
    for row, per_hand in res.items():
        for col, key, m in (("Action", "actions", "f1_50"), ("Error", "error_types", "mAP")):
            if all(key in per_hand[h] for h in HANDS):
                c[f"{row} | {col}"] = {"mean": float(np.mean([per_hand[h][key][m] for h in HANDS])),
                                       **{h: per_hand[h][key][m] for h in HANDS}}
    if a.out is not None:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "hand_scores.json").write_text(json.dumps({"cells": c, "scores": res}, indent=1, default=float))
    print(json.dumps(c, indent=1))
