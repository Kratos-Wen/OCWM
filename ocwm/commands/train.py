"""Train the observation network of a dataset and split.

Reads the network, training and data settings of a model configuration (``configs/model/<name>.json``;
``${OCWM_DATA_ROOT}`` and ``${OCWM_FEATURE_ROOT}`` are expanded from the environment) and writes into ``--out``:
``weights/weights_<u>.pt`` every ``eval_every`` updates, the outputs of the validation recordings for these weights
(``val/u<u>/``, input of the checkpoint rule), ``step_losses.jsonl``, ``metrics.jsonl``, ``training.json`` and
``last.pt``, from which an interrupted run resumes.

example: ocwm train --config configs/model/impact_S1.json --out runs/impact_S1
"""
from __future__ import annotations

import os
from pathlib import Path

HELP = "train the observation network of a dataset and split"


def add_arguments(ap):
    """Arguments of ``ocwm train``."""
    ap.add_argument("--config", type=Path, required=True, help="model configuration (configs/model/*.json)")
    ap.add_argument("--out", type=Path, required=True, help="run directory")
    ap.add_argument("--workers", type=int, default=6, help="clip loader processes")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--updates", type=int, default=None, help="override the number of updates (schedule length)")


def run(a):
    """Train with deterministic kernels (cuBLAS workspace fixed before CUDA initialises)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    from ocwm.config import load_json
    from ocwm.train import train

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    train(load_json(a.config), a.out, torch.device(a.device), workers=a.workers, updates=a.updates)
