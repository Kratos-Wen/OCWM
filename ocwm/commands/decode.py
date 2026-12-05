"""Decode the test recordings of a dataset and split with the configuration world model.

Builds the dynamics from the training state tracks, fits the change detector on the training recordings and decodes
every test recording with the frozen parameters of the split (``configs/decoding/<dataset>_<split>.json`` unless
``--config`` names another file). Writes ``<out>/decodes/<recording>.npz`` (per-bin component values, posterior
marginals, frame count, inferred procedure) and ``<out>/procedures.json`` (inferred procedure and the log evidence of
every candidate procedure).

example: ocwm decode --data data.json --dataset impact --split S1 --out outputs/impact_S1 --workers 4
"""
from __future__ import annotations

import json
from pathlib import Path

from ocwm import pipeline
from ocwm.config import DecodingConfig, load_json
from ocwm.io import save_decoding

HELP = "decode the test recordings with the configuration world model"
DATASETS = ("impact", "industreal", "captaincook4d")


def add_arguments(ap):
    """Arguments of ``ocwm decode``."""
    ap.add_argument("--data", required=True, help="data configuration (format of configs/data.example.json)")
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--split", required=True, help="impact: S1 | S2; industreal, captaincook4d: official")
    ap.add_argument("--config", default=None, help="decoding parameters (default configs/decoding/<dataset>_<split>.json)")
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    ap.add_argument("--workers", type=int, default=1, help="recordings decoded in parallel (one process each)")


def run(a):
    """Build, fit, decode and write; prints the dynamics summary and the procedure accuracy."""
    cfg = DecodingConfig.load(a.config) if a.config else None
    ds, model, store, cfg = pipeline.build(a.dataset, a.split, load_json(a.data), cfg)
    print(json.dumps(model.dynamics.summary()), flush=True)
    det = model.fit_detector(ds, store.hand_features)
    post = {r: det.predict(store.hand_features(r)) for r in ds.test}
    dec = pipeline.decode_all(model, store, ds.test, post, a.workers)
    procs = {}
    a.out.mkdir(parents=True, exist_ok=True)
    for r, (d, frames) in dec.items():
        save_decoding(a.out / "decodes" / f"{r}.npz", d, frames)
        procs[r] = {"procedure": str(d.procedure), "log_evidence": d.log_evidence, "finite": d.finite}
    (a.out / "procedures.json").write_text(json.dumps(procs, indent=1))
    print(json.dumps(pipeline.procedure_accuracy(ds, dec)), flush=True)
