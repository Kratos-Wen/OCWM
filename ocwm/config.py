"""Configuration files.

Three kinds of JSON files configure a run:

* the *data configuration* (format of ``configs/data.example.json``): where the annotations of each dataset and the
  outputs of the observation network are; every string may contain ``${VAR}``, expanded from the environment
  (``OCWM_DATA_ROOT``, ``OCWM_FEATURE_ROOT``, ``OCWM_RUN_ROOT`` in the example);
* the *decoding configuration* (``configs/decoding/<dataset>_<split>.json``): the frozen parameters of the world
  model for one dataset and split (observation weight, change detector, completion rule);
* the *model configuration* (``configs/model/<dataset>_<split>.json``): network, training and feature settings of the
  observation network.

``CONFIG_DIR`` is the ``configs/`` folder of the source checkout; set ``OCWM_CONFIG_DIR`` to use another folder.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from .detector import DetectorConfig

CONFIG_DIR = Path(os.environ.get("OCWM_CONFIG_DIR") or Path(__file__).resolve().parents[1] / "configs")


def _expand(o):
    """Expand ``${VAR}`` in every string of a JSON value; an unset variable is an error, not a silent literal."""
    if isinstance(o, dict):
        return {k: _expand(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_expand(v) for v in o]
    if isinstance(o, str):
        s = os.path.expandvars(o)
        if "${" in s:
            raise KeyError(f"unset environment variable in {o!r}")
        return s
    return o


def load_json(path) -> dict:
    """Read a JSON configuration file and expand the environment variables in its strings."""
    return _expand(json.loads(Path(path).read_text()))


def model_config_path(dataset: str, split: str) -> Path:
    """``configs/model/<dataset>_<split>.json`` (IMPACT) or ``configs/model/<dataset>.json`` (one split per dataset)."""
    p = CONFIG_DIR / "model" / f"{dataset}_{split}.json"
    return p if p.is_file() else CONFIG_DIR / "model" / f"{dataset}.json"


@dataclass(frozen=True)
class DecodingConfig:
    """Frozen decoding parameters of one dataset and split.

    ``observation_weight`` is the exponent ``w`` of the classifier posterior in the observation potential; ``detector``
    configures the change detector and its transition factor; ``completion_rule`` holds the parameters of the step
    completion rule (``lag``, ``min_run``, ``split`` in bins) or is ``None`` for datasets without procedure steps.
    """
    dataset: str
    split: str
    observation_weight: float
    detector: DetectorConfig
    completion_rule: dict | None

    @staticmethod
    def load(path) -> "DecodingConfig":
        """Read a decoding configuration file."""
        c = load_json(path)
        d = c["change_detector"]
        rule = c.get("completion_rule")
        return DecodingConfig(dataset=c["dataset"], split=c["split"], observation_weight=float(c["observation_weight"]),
                              detector=DetectorConfig(direction=d["direction"], inputs=d["inputs"], window_s=int(d["window_s"]),
                                                      kappa=float(d["kappa"]), epsilon=float(d["epsilon"])),
                              completion_rule=None if rule is None else {k: int(rule[k]) for k in ("lag", "min_run", "split")})

    @staticmethod
    def named(dataset: str, split: str) -> "DecodingConfig":
        """The shipped configuration ``configs/decoding/<dataset>_<split>.json``."""
        path = CONFIG_DIR / "decoding" / f"{dataset}_{split}.json"
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; run from the source checkout (pip install -e .) or set OCWM_CONFIG_DIR")
        return DecodingConfig.load(path)
