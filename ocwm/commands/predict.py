"""Export the per-bin outputs of a trained observation network, the input of the decoder.

For every recording of the requested parts (the split lists of ``ocwm.datasets``) writes
``<out>/observations/<recording>.npz`` (``config_prob`` classifier posteriors, ``frames``, and the hand-head outputs
``label_prob``, ``label_ids``, ``phase_logits``, ``component_prob``) and ``<out>/hand_features/<recording>.npz``
(``hands``: bin-mean hand-query features), see ``ocwm.network.export``. On IMPACT also ``<out>/classes.json``, the
configuration classes of the classifier, which the decoder reads as the classifier's vocabulary. Inference is fp32
with deterministic kernels.

example: ocwm predict --config configs/model/impact_S1.json --checkpoint runs/impact_S1/weights/weights_01500.pt \\
                      --out $OCWM_RUN_ROOT/impact_S1
"""
from __future__ import annotations

import json
import os
from pathlib import Path

HELP = "export the per-bin outputs of a trained observation network"


def add_arguments(ap):
    """Arguments of ``ocwm predict``."""
    ap.add_argument("--config", type=Path, required=True, help="model configuration (configs/model/*.json)")
    ap.add_argument("--checkpoint", type=Path, required=True, help="weights file written by `ocwm train`")
    ap.add_argument("--out", type=Path, required=True, help="output directory (observations/, hand_features/, classes.json)")
    ap.add_argument("--parts", default="train,val,test", help="comma-separated split parts to export")
    ap.add_argument("--recordings", type=Path, default=None, help="additional recordings, one per line")
    ap.add_argument("--device", default="cuda")


def split_lists(config: dict) -> dict:
    """``{"train", "val", "test"}`` recording lists of the dataset and split of a model configuration."""
    from ocwm.datasets import captaincook4d as CC
    from ocwm.datasets import impact as IM
    from ocwm.datasets import industreal as IR

    ds, data = config["dataset"], config["data"]
    if ds == "impact":
        return IM.split(config["split"])
    if ds == "industreal":
        return IR.split(data["annotations"])
    return CC.Annotations(data["annotations"]).split


def run(a):
    """Load the checkpoint, run the network on every requested recording and write the decoder inputs."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    from ocwm.config import load_json
    from ocwm.features.store import Sources
    from ocwm.network import checkpoint as CK
    from ocwm.network import export as EX

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = load_json(a.config)
    device = torch.device(a.device)
    model, meta = CK.load(a.checkpoint, device)
    if model.config.configuration_classes:
        if meta.get("classes") is None:
            raise SystemExit("the checkpoint carries no configuration classes")
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "classes.json").write_text(json.dumps(meta["classes"]))
    lists = split_lists(config)
    recs = sorted({r for p in a.parts.split(",") if p for r in lists.get(p, [])})
    if a.recordings is not None:
        recs = sorted(set(recs) | {x.strip() for x in a.recordings.read_text().splitlines() if x.strip()})
    sources = Sources.from_config(config["data"]["features"], model.config.sources)
    for r in recs:
        x, held = sources.recording(r)
        obs, hands = EX.predict(model, torch.from_numpy(x), held, device)
        EX.write(a.out, r, obs, hands)
        print(json.dumps({"recording": r, "frames": int(obs["frames"]), "bins": int(len(obs["config_prob"]))}), flush=True)
