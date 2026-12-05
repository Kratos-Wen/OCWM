"""Decode and score the IMPACT test recordings for the rows of the ablation table.

Every row uses the frozen parameters of ``configs/ablations_impact.json`` and the decoding configuration of the split
(``configs/decoding/impact_<split>.json``: observation weight, change detector); the change detectors are fitted on the
training recordings. Steps are read with the completion rule of the row (the full model's unless the row has its own).
IMPACT S2 inherits every parameter of S1.

Rows (``ocwm.ablations.ROWS``):
  independent_chains[_detector]   one chain per component over free moves, without / with the change detector
  ranked_chains[_detector]        one chain per component over rank-ordered moves, without / with the change detector
  graph                           the precedence graph without the change detector
  full                            the complete model
  component_marginals             the per-component head of the network in place of the configuration classifier
  learned_rates                   transition rates learned by gradient ascent on the training tracks
  fact, actfusion                 a segmenter's class posteriors in place of the configuration classifier

The data configuration needs two additions for the last three rows:
  impact.observations.<split>.component_key   key of the per-component head output (n_bins, J, 3) in the classifier file
  impact.segmenters.<name>.<split>            {"posteriors": ".../{recording}.npz" with ``prob`` (frames, classes) and
                                               ``names``, "features": ".../{recording}.npy" with the segmenter's input}
Writes ``<out>/<row>/decodes/<recording>.npz`` and ``<out>/metrics.json``.

example: ocwm ablations --data data.json --split S1 --out outputs/ablations_S1 --rows graph,full --workers 4
"""
from __future__ import annotations

import dataclasses
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from ocwm import ablations as A
from ocwm import detector as det
from ocwm import pipeline
from ocwm.config import CONFIG_DIR, DecodingConfig, load_json
from ocwm.datasets import impact as IM
from ocwm.inference import decode
from ocwm.io import save_decoding
from ocwm.potentials import observation_potential
from ocwm.third_party.ms_tcn2 import eval_metrics as E

HELP = "decode and score the rows of the IMPACT ablation table"
ABLATION_CONFIG = CONFIG_DIR / "ablations_impact.json"


def add_arguments(ap):
    """Arguments of ``ocwm ablations``."""
    ap.add_argument("--data", required=True, help="data configuration (format of configs/data.example.json)")
    ap.add_argument("--split", required=True, choices=("S1", "S2"))
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    ap.add_argument("--rows", default=",".join(A.ROWS), help="comma-separated rows (default: all)")
    ap.add_argument("--config", default=None, help="row definitions (default configs/ablations_impact.json)")
    ap.add_argument("--workers", type=int, default=1, help="decodes run in parallel (one process each)")
    ap.add_argument("--select-rate-steps", action="store_true",
                    help="learned_rates: early stopping on the S1 validation recordings instead of the configured steps")


@dataclasses.dataclass
class Context:
    """Everything shared by the rows of one split: dataset, full model, observation store, decoding configuration,
    the dataset's data paths, the row definitions and a cache of per-row models."""
    split: str
    ds: object
    model: object
    store: object
    decoding: DecodingConfig
    paths: dict
    config: dict
    cache: dict = dataclasses.field(default_factory=dict)

    @property
    def vocabulary(self):
        """Classifier vocabulary of the IMPACT split (configuration classes and null index)."""
        return self.ds.extra["vocabulary"]


def setup(data: dict, split: str, config: dict | None = None) -> Context:
    """Build the full model of the split and the context of the rows."""
    config = config or load_json(ABLATION_CONFIG)
    decoding = DecodingConfig.load(CONFIG_DIR / "decoding" / config["decoding"][split])
    ds, model, store, decoding = pipeline.build("impact", split, data, decoding)
    return Context(split, ds, model, store, decoding, data["impact"], config)


def row_config(ctx, row) -> dict:
    """Definition of a row."""
    return ctx.config["rows"][row]


def completion_rule(ctx, row) -> dict:
    """Completion rule of a row: its own, or the full model's."""
    return row_config(ctx, row).get("completion_rule", ctx.config["completion_rule"])


# ---------------------------------------------------------------------------------------------- inputs
def component_head(ctx, rec):
    """(n_bins, J, 3) per-component head output of a recording."""
    obs = ctx.paths["observations"][ctx.split]
    f = Path(obs["classifier"].format(recording=obs.get("file_name", "{recording}").format(recording=rec)))
    with np.load(f) as z:
        return z[obs["component_key"]].astype(np.float64)


def segmenter_paths(ctx, name) -> dict:
    """Posterior and feature patterns of a segmenter for the split."""
    return ctx.paths["segmenters"][name][ctx.split]


def segmenter_observation(ctx, name, rec):
    """A segmenter's per-frame class posteriors of a recording, binned and mapped to the classifier's vocabulary."""
    with np.load(segmenter_paths(ctx, name)["posteriors"].format(recording=rec), allow_pickle=True) as z:
        prob, names = z["prob"], [str(x) for x in z["names"]]
    return A.segmenter_observation(prob, names, ctx.vocabulary).astype(np.float64)


def segmenter_features(ctx, name, rec):
    """A segmenter's (D, frames) input of a recording, averaged per bin (input of the row's change detector)."""
    return A.bin_mean_features(np.load(segmenter_paths(ctx, name)["features"].format(recording=rec)))


def validation_tracks(ctx):
    """Coded state tracks of the validation recordings (the benchmark's dense state annotation)."""
    out = []
    for rec in ctx.ds.extra["split_lists"]["val"]:
        ann = IM.annotation(ctx.paths["annotations"], rec)
        g = E.build_dense_gt_states(ann, int(ann["frame_count"]), 1, IM.N_COMPONENTS)
        out.append(dict(proc=IM.procedure(rec), S=g.T.astype(np.int64) + 1, n=g.shape[1]))
    return out


# ---------------------------------------------------------------------------------------------- per-row models
def segmenter_model(ctx, row):
    """The model with the row's observation weight and change-detector configuration (same dynamics)."""
    rc = row_config(ctx, row)
    d = rc["change_detector"]
    cfg = det.DetectorConfig(direction=d["direction"], inputs=d["inputs"], window_s=int(d["window_s"]), kappa=float(d["kappa"]),
                             epsilon=float(d["epsilon"]))
    return dataclasses.replace(ctx.model, w=float(rc["observation_weight"]), detector_config=cfg,
                               K=cfg.window_bins(ctx.ds.bins_per_second), detector=None)


def model_of(ctx, row):
    """The model a row decodes with (cached per segmenter row)."""
    if row_config(ctx, row).get("observation") == "segmenter":
        if row not in ctx.cache:
            ctx.cache[row] = segmenter_model(ctx, row)
        return ctx.cache[row]
    return ctx.model


def fit_detector(ctx, row):
    """Change detector of a row, fitted on the training recordings (the observation network's hand features, or the
    segmenter's input)."""
    m = model_of(ctx, row)
    rc = row_config(ctx, row)
    if rc.get("observation") == "segmenter":
        return m.fit_detector(ctx.ds, lambda r: segmenter_features(ctx, rc["segmenter"], r))
    return m.fit_detector(ctx.ds, ctx.store.hand_features)


def detector_posteriors(ctx, row) -> dict:
    """{test recording: change-detector posterior (n_bins, 4)} of a row."""
    rc = row_config(ctx, row)
    d = fit_detector(ctx, row)
    if rc.get("observation") == "segmenter":
        return {r: d.predict(segmenter_features(ctx, rc["segmenter"], r)) for r in ctx.ds.test}
    return {r: d.predict(ctx.store.hand_features(r)) for r in ctx.ds.test}


def independent_chains(ctx, kind):
    """{procedure: IndependentChains} counted from the training tracks; ``kind`` = "free" (any move) or "ranked"
    (moves in the order of the ranks)."""
    key = f"chains_{kind}"
    if key not in ctx.cache:
        ds, J = ctx.ds, IM.N_COMPONENTS
        if kind == "free":
            ch = A.IndependentChains.count([ds.values[r] for r in ds.train], A.free_moves(J), J)
            ctx.cache[key] = {d: ch for d in ctx.model.dynamics.procedures}
        else:
            ctx.cache[key] = {d: A.IndependentChains.count([ds.values[r] for r in ds.train if ds.procedure(r) == d],
                                                           A.ranked_moves(ds.spec, d), J)
                              for d in ctx.model.dynamics.procedures}
    return ctx.cache[key]


def learned_rate_chains(ctx, select_steps=False):
    """Transition chains with rates learned by gradient ascent (``ocwm.ablations_rates``), fitted once per context."""
    if "rate_chains" not in ctx.cache:
        from ocwm import ablations_rates as AR
        dyn = ctx.model.dynamics
        steps = None if select_steps else int(row_config(ctx, "learned_rates")["steps"][ctx.split])
        Pm, info = AR.fit_rates(dyn, ctx.ds.tracks, validation_tracks(ctx) if steps is None else None, steps=steps)
        ctx.cache["rate_chains"], ctx.cache["rate_fit"] = AR.rate_chains(dyn, Pm), info
    return ctx.cache["rate_chains"]


# ---------------------------------------------------------------------------------------------- decoding
def decode_row(ctx, row, rec, posterior=None):
    """Decoding of one test recording for one row; ``posterior`` = the row's change-detector posterior or None."""
    rc = row_config(ctx, row)
    m = model_of(ctx, row)
    use_det = bool(rc.get("change_detector")) if rc.get("observation") != "segmenter" else True
    post = posterior if use_det else None
    if rc.get("observation") == "segmenter":
        return m.decode(segmenter_observation(ctx, rc["segmenter"], rec), post)
    prob, _ = ctx.store.classifier_output(rec)
    if "chains" in rc:
        phi = A.component_evidence(prob, ctx.vocabulary, m.w)
        lp = None if post is None else A.detector_log_potential(post, len(phi), m.detector_config, m.K)
        return A.decode_independent(independent_chains(ctx, rc["chains"]), phi, lp, m.tie_break)
    if row in ("graph", "full"):
        return m.decode(prob, post)
    def detector_factor(nb):
        """Change-detector transition factor for nb bins."""
        return det.transition_factor(post, nb, m.detector_config, m.K, m.dynamics.edge_classes)
    factor_of = detector_factor if post is not None else None
    if rc.get("observation") == "component_head":
        head = component_head(ctx, rec)
        return decode(m.chains, m.categories, lambda d: A.component_head_potential(head, m.categories[d], m.w), factor_of,
                      m.tie_break)
    if row == "learned_rates":
        return decode(learned_rate_chains(ctx), m.categories, lambda d: observation_potential(prob, m.classes[d], m.w), factor_of,
                      m.tie_break)
    raise KeyError(row)


_W = {}


def _one(args):
    row, rec = args
    ctx, post = _W["ctx"], _W["posteriors"].get(row) or {}
    dec = decode_row(ctx, row, rec, post.get(rec))
    return row, rec, dec, ctx.store.classifier_output(rec)[1]


def decode_rows(ctx, rows, posteriors: dict, workers: int = 1) -> dict:
    """{row: {recording: (Decoding, frames)}}; ``posteriors``: {row: {recording: change-detector posterior}}."""
    for row in rows:                                # build shared models before forking
        rc = row_config(ctx, row)
        if "chains" in rc:
            independent_chains(ctx, rc["chains"])
        if row == "learned_rates":
            learned_rate_chains(ctx)
        model_of(ctx, row)
    _W.update(ctx=ctx, posteriors=posteriors)
    jobs = [(row, r) for row in rows for r in ctx.ds.test]
    out = {row: {} for row in rows}
    if workers <= 1:
        res = map(_one, jobs)
    else:
        pool = mp.get_context("fork").Pool(workers)
        res = pool.imap_unordered(_one, jobs)
    for row, rec, dec, frames in res:
        out[row][rec] = (dec, frames)
    if workers > 1:
        pool.close()
        pool.join()
    return {row: {r: out[row][r] for r in ctx.ds.test} for row in rows}


def score(ctx, row, decodings: dict) -> dict:
    """Assembly state (mF1, trF1 at 1 s) and procedure steps (POS, F1, delay) after the row's completion rule."""
    cfg = dataclasses.replace(ctx.decoding, completion_rule={k: int(v) for k, v in completion_rule(ctx, row).items()})
    m = pipeline.evaluate(ctx.ds, decodings, cfg, ctx.paths)
    st, steps = m["state"], m["steps"]
    return {"mF1": 100 * st["macro_f1"], "trF1": 100 * st["trans_f1"], "POS": steps["pos"], "F1": steps["f1"],
            "Delay": steps["delay_s"], "completion_rule": cfg.completion_rule}


def run(a):
    """Decode every requested row, write the decodes and ``metrics.json``."""
    rows = [r for r in a.rows.split(",") if r]
    ctx = setup(load_json(a.data), a.split, load_json(a.config) if a.config else None)
    t0 = time.time()
    posteriors = {}
    if any(row_config(ctx, r).get("change_detector") for r in rows if row_config(ctx, r).get("observation") != "segmenter"):
        p = detector_posteriors(ctx, "full")
        posteriors.update({r: p for r in rows if row_config(ctx, r).get("observation") != "segmenter"})
    for r in rows:
        if row_config(ctx, r).get("observation") == "segmenter":
            posteriors[r] = detector_posteriors(ctx, r)
    if "learned_rates" in rows:
        learned_rate_chains(ctx, a.select_rate_steps)
    dec = decode_rows(ctx, rows, posteriors, a.workers)
    report = {"split": a.split, "rows": {}}
    for r in rows:
        for rec, (d, frames) in dec[r].items():
            save_decoding(a.out / r / "decodes" / f"{rec}.npz", d, frames)
        report["rows"][r] = {**score(ctx, r, dec[r]), "procedure_accuracy": pipeline.procedure_accuracy(ctx.ds, dec[r])}
        print(r, json.dumps(report["rows"][r]), flush=True)
    if "rate_fit" in ctx.cache:
        report["learned_rates_fit"] = ctx.cache["rate_fit"]
    report["seconds"] = round(time.time() - t0, 1)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "metrics.json").write_text(json.dumps(report, indent=1))
