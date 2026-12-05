"""Dataset definitions: recordings and splits, training state tracks, component codes and the classifier's classes.

``load(name, split, paths)`` returns a ``Dataset`` with everything the model needs from the training split, built from
the dataset's own annotation files (``paths``: the dataset's entry of the data configuration).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from . import captaincook4d, impact, industreal

NAMES = ("impact", "industreal", "captaincook4d")


@dataclass
class Dataset:
    """One dataset and split as the world model sees it.

    ``train`` / ``test``: recording lists (training sorted); ``spec``: ``dynamics.ProcedureSpec``; ``tracks``: coded
    training tracks (input of the dynamics); ``values``: {training recording: (frames, J) value track};
    ``participant(rec)`` and ``procedure(rec)``: metadata of a recording (the procedure is used for training and
    scoring only, never for decoding); ``classes_of(procedure, codes)``: classifier class of every configuration;
    ``n_classes``: size of the classifier's vocabulary; ``tie_break``: optional rule for equal log evidence;
    ``extra``: dataset-specific objects (annotations, vocabulary, split lists).
    """
    name: str
    split: str
    bins_per_second: int
    train: list
    test: list
    spec: object
    tracks: list
    values: dict
    participant: Callable
    procedure: Callable
    classes_of: Callable
    n_classes: int
    tie_break: Callable | None = None
    extra: dict = field(default_factory=dict)


def load(name: str, split: str, paths: dict, vocabulary=None) -> Dataset:
    """Build the ``Dataset`` of ``name`` ("impact", "industreal", "captaincook4d") and ``split`` from the dataset's
    annotation files; ``paths`` is the dataset's entry of the data configuration, ``vocabulary`` the IMPACT classifier
    vocabulary written with the observation network (derived from the training tracks when omitted)."""
    if name == "impact":
        sp = impact.split(split)
        tracks, values = impact.training_tracks(paths["annotations"], sp["train"])
        vocab = vocabulary if vocabulary is not None else impact.classifier_classes(values)
        return Dataset(name, split, impact.BINS_PER_SECOND, sp["train"], sp["test"], impact.spec(), tracks, values,
                       impact.participant, impact.procedure,
                       lambda d, codes: impact.classes_of_states(vocab, codes), len(vocab["classes"]) + 1,
                       tie_break=impact.tie_break, extra={"vocabulary": vocab, "split_lists": sp})
    if name == "industreal":
        sp = industreal.split(paths["annotations"])
        values = {r: industreal.state_track(paths["labels"], r, industreal.frame_count(paths["frame_counts"], r))
                  for r in sp["train"]}
        spec, tracks, scripts = industreal.build_spec(values)
        names = industreal.classifier_classes(values)
        return Dataset(name, split, industreal.BINS_PER_SECOND, sp["train"], sp["test"], spec, tracks, values,
                       industreal.participant, industreal.procedure,
                       lambda d, codes: industreal.classes_of_states(names, spec.values(d, codes)), len(names),
                       extra={"class_names": names, "scripts": scripts, "split_lists": sp})
    if name == "captaincook4d":
        ann = captaincook4d.Annotations(paths["annotations"])
        sp = ann.split
        frames_of = lambda r: captaincook4d.frame_count(paths["frame_counts"], r)       # noqa: E731
        tracks, values = captaincook4d.training_tracks(ann, sp["train"], frames_of)
        names = captaincook4d.classifier_classes(ann, sp["train"])
        return Dataset(name, split, captaincook4d.BINS_PER_SECOND, sp["train"], sp["test"], captaincook4d.spec(ann), tracks,
                       values, lambda r: ann.person[r], lambda r: str(ann.recipe_of[r]),
                       lambda d, codes: captaincook4d.classes_of_states(ann, names, d, codes), len(names),
                       extra={"annotations": ann, "class_names": names, "split_lists": sp, "frames_of": frames_of})
    raise KeyError(name)
