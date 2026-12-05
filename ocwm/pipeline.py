"""End-to-end steps shared by the scripts: build the model of a dataset and split, fit the change detector, decode the
test recordings, and score the decoded state tracks with the benchmark's evaluators."""
from __future__ import annotations

import multiprocessing as mp

import numpy as np

from . import completion
from . import datasets as DS
from .config import DecodingConfig
from .datasets import captaincook4d as CC
from .datasets import impact as IM
from .evaluation import captaincook4d as EC
from .evaluation import impact as EI
from .evaluation import industreal as ER
from .io import ObservationStore
from .model import ConfigurationWorldModel
from .potentials import to_frames


def build(name: str, split: str, data: dict, decoding: DecodingConfig | None = None):
    """(dataset, model, observation store) for one dataset and split; ``data``: the data configuration."""
    paths = data[name]
    obs = paths["observations"][split]
    store = ObservationStore.from_config(obs)
    vocab = IM.load_vocabulary(obs["vocabulary"]) if name == "impact" else None
    ds = DS.load(name, split, paths, vocabulary=vocab)
    decoding = decoding or DecodingConfig.named(name, split)
    return ds, ConfigurationWorldModel.build(ds, decoding), store, decoding


_W = {}


def _decode_one(rec):
    model, store, post = _W["model"], _W["store"], _W["posteriors"]
    prob, frames = store.classifier_output(rec)
    dec = model.decode(prob, post[rec])
    return rec, dec, frames


def decode_all(model, store, recordings, posteriors: dict, workers: int = 1) -> dict:
    """{recording: (Decoding, frames)}; ``posteriors``: change-detector posterior per recording."""
    _W.update(model=model, store=store, posteriors=posteriors)
    out = {}
    if workers <= 1:
        for r in recordings:
            rec, dec, frames = _decode_one(r)
            out[rec] = (dec, frames)
        return out
    order = sorted(recordings, key=lambda r: -len(posteriors[r]))          # longest first
    with mp.get_context("fork").Pool(workers) as pool:
        for rec, dec, frames in pool.imap_unordered(_decode_one, order):
            out[rec] = (dec, frames)
    return {r: out[r] for r in recordings}


def frame_tracks(decodings: dict) -> dict:
    """{recording: (per-frame values, per-bin marginals as stored in float32)}."""
    return {r: (to_frames(d.state.astype(np.int64), n), d.marginals.astype(np.float32).astype(np.float64))
            for r, (d, n) in decodings.items()}


def evaluate(ds, decodings: dict, decoding: DecodingConfig, paths: dict, test_order=None) -> dict:
    """Metrics of the decoded test tracks (assembly state, steps after the completion rule, or step segmentation)."""
    tracks = frame_tracks(decodings)
    rule = decoding.completion_rule
    if ds.name == "impact":
        order = [r for r in (test_order or ds.test) if r in tracks]
        st = EI.state_metrics({r: tracks[r][0] for r in order}, paths["annotations"], order, tolerances_frames=(15, 30, 60))
        steps = EI.StepEvaluator(paths["annotations"]).evaluate(
            {r: completion.apply(S, M, **rule) for r, (S, M) in tracks.items()})
        return {"state": st, "steps": steps}
    if ds.name == "industreal":
        order = sorted(tracks)
        st = {tol: ER.state_metrics({r: tracks[r][0] for r in order}, paths["labels"], tol) for tol in (5, 10, 20)}
        steps = ER.step_metrics({r: completion.apply(*tracks[r], **rule) for r in order}, paths["labels"])
        return {"state": st, "steps": steps}
    ann = ds.extra["annotations"]
    order = sorted(tracks)
    labels = {r: CC.step_labels(ann, decodings[r][0].procedure, tracks[r][0]) for r in order}
    return {"segmentation": EC.evaluate(labels, ann)}


def procedure_accuracy(ds, decodings: dict) -> dict:
    """How many recordings were assigned their annotated procedure, and which were not."""
    wrong = sorted(r for r, (d, _) in decodings.items() if str(d.procedure) != str(ds.procedure(r)))
    return {"recordings": len(decodings), "correct": len(decodings) - len(wrong), "wrong": wrong}
