"""Checkpoints of the observation network.

A checkpoint is a ``torch.save`` dictionary ``{"format": FORMAT, "config": NetworkConfig dict, "state_dict": ...,
"update": int, "classes": ...}``; ``classes`` holds the configuration classes of the IMPACT classifier
(``ocwm.datasets.impact.classifier_classes``) and is ``None`` on the other datasets.
"""
from __future__ import annotations

from pathlib import Path

import torch

from .config import NetworkConfig
from .model import ObservationNetwork

FORMAT = "ocwm-observation-network-v1"


def load(path, device="cpu", classes: dict | None = None) -> tuple[ObservationNetwork, dict]:
    """(network in eval mode, checkpoint metadata without the weights); ``classes`` overrides the stored classes."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("format") != FORMAT:
        raise ValueError(f"{path}: not an OCWM observation-network checkpoint")
    model = ObservationNetwork(NetworkConfig.from_dict(saved["config"]))
    model.load_state_dict(saved["state_dict"], strict=True)
    model.to(device).eval()
    meta = {k: v for k, v in saved.items() if k != "state_dict"}
    if classes is not None:
        meta["classes"] = classes
    return model, meta


def save(path, model: ObservationNetwork, update: int, classes: dict | None = None):
    """Write a checkpoint atomically (temporary file, then rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"format": FORMAT, "config": model.config.to_dict(), "state_dict": model.state_dict(), "update": int(update),
                "classes": classes}, tmp)
    tmp.replace(path)
