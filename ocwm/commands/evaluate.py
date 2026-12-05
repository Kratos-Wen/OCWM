"""Score decoded test tracks (the output of ``ocwm decode``) with the benchmark's evaluators.

IMPACT and IndustReal: assembly state (macro-F1, transition-F1 at 0.5 / 1 / 2 s) from the decoded tracks, and the
procedure steps (POS, step-F1, delay) after the completion rule of the decoding configuration. CaptainCook4D: step
segmentation (F1@50, Edit, frame accuracy) of the step in progress under the inferred recipe. The result is printed as
JSON and, with ``--out``, written to a file.

example: ocwm evaluate --data data.json --dataset impact --split S1 --decodes outputs/impact_S1
"""
from __future__ import annotations

import json
from pathlib import Path

from ocwm import datasets as DS
from ocwm import pipeline
from ocwm.config import DecodingConfig, load_json
from ocwm.datasets import impact as IM
from ocwm.inference import Decoding
from ocwm.io import load_decoding

HELP = "score decoded state tracks with the benchmark's evaluators"
DATASETS = ("impact", "industreal", "captaincook4d")


def add_arguments(ap):
    """Arguments of ``ocwm evaluate``."""
    ap.add_argument("--data", required=True, help="data configuration (format of configs/data.example.json)")
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--split", required=True, help="impact: S1 | S2; industreal, captaincook4d: official")
    ap.add_argument("--decodes", type=Path, required=True, help="directory written by `ocwm decode` (<dir>/decodes/*.npz)")
    ap.add_argument("--config", default=None, help="decoding parameters (default configs/decoding/<dataset>_<split>.json)")
    ap.add_argument("--out", type=Path, default=None, help="write the metrics to this JSON file")


def run(a):
    """Load the decoded tracks of the test recordings and print their metrics."""
    data = load_json(a.data)
    cfg = DecodingConfig.load(a.config) if a.config else DecodingConfig.named(a.dataset, a.split)
    paths = data[a.dataset]
    vocab = IM.load_vocabulary(paths["observations"][a.split]["vocabulary"]) if a.dataset == "impact" else None
    ds = DS.load(a.dataset, a.split, paths, vocabulary=vocab)
    dec = {}
    for r in ds.test:
        z = load_decoding(a.decodes / "decodes" / f"{r}.npz")
        dec[r] = (Decoding(procedure=z["procedure"], log_evidence={}, state=z["state"], marginals=z["marginals"], finite=True),
                  z["frames"])
    out = {"procedure_accuracy": pipeline.procedure_accuracy(ds, dec), "metrics": pipeline.evaluate(ds, dec, cfg, paths)}
    text = json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(text)
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)
