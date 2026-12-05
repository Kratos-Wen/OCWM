#!/usr/bin/env python3
"""DiffAct (the benchmark's copy, third_party/diffact, + impact_diffact.patch) on a prepared bench with the benchmark's released
IMPACT recipe (tasks/PPR/diffact/configs/ppr_l_videomaev2.json; identical to the TAS recipe up to names: 1,500 epochs, batch 16,
learning rate 3e-4, temporal sample rate 4, class weighting, boundary loss). Released rule: the final-epoch model, no validation.

  train   --config C --bench B --impact DIR --out O      train, save <out>/final.pt
  predict --config C --bench B --impact DIR --out O --parts val test
          the released post-processed decoder-agg prediction per stream -> <out>/pred_<part>/<stream>.npy (class ids, label clock)

Configuration keys: "sample_rate" (default: the recipe's), "epochs", "batch_size", "seed".
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from common import SEED, Bench, load_config, save_ids

RECIPE = "tasks/PPR/diffact/configs/ppr_l_videomaev2.json"


def setup(c, bench: Bench, impact: Path):
    """Load the released recipe, seed, and build the trainer and data readers of a bench."""
    import torch
    code = impact / "third_party/diffact"
    sys.path.insert(0, str(code))
    os.chdir(code)
    import main as DM
    from dataset import VideoFeatureDataset, get_data_dict
    p = json.loads((impact / RECIPE).read_text())
    p["encoder_params"]["input_dim"] = bench.dim()
    for k, key in (("epochs", "num_epochs"), ("sample_rate", "sample_rate"), ("batch_size", "batch_size")):
        if c.get(k):
            p[key] = int(c[k])
    torch.manual_seed(int(c.get("seed", SEED)))
    np.random.seed(int(c.get("seed", SEED)))
    events = bench.names()

    def data(part):
        """DiffAct data dictionary of a split part."""
        return get_data_dict(feature_dir=str(bench.root / "features"), label_dir=str(bench.root / "groundTruth"), video_list=bench.part(part),
                             event_list=events, sample_rate=p["sample_rate"], temporal_aug=p["temporal_aug"],
                             boundary_smooth=p["boundary_smooth"], dataset_name="generic", feat_dim=bench.dim(), feature_type="auto")
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    tr = DM.Trainer(dict(p["encoder_params"]), dict(p["decoder_params"]), dict(p["diffusion_params"]), events, p["sample_rate"],
                    p["temporal_aug"], p["set_sampling_seed"], p["postprocess"], "generic", device=dev)
    return p, tr, data, VideoFeatureDataset, events, dev


def train(c, bench, impact, out):
    """Train a row and save its final model."""
    import torch
    out.mkdir(parents=True, exist_ok=True)
    p, tr, data, VFD, events, _ = setup(c, bench, impact)
    d = data("train")
    train_ds, train_test = VFD(d, len(events), "train"), VFD(d, len(events), "test")
    t0 = time.time()
    tr.train(train_ds, train_test, train_test, train_test, p["loss_weights"], p["class_weighting"], p["soft_label"], p["num_epochs"],
             p["batch_size"], p["learning_rate"], p["weight_decay"], label_dir=str(bench.root / "groundTruth"), result_dir=str(out / "ckpt"),
             log_freq=10 ** 9, log_train_results=False, evaluate=False)
    torch.save(tr.model.state_dict(), out / "final.pt")
    print(f"trained {p['num_epochs']} epochs in {time.time() - t0:.0f} s", flush=True)


def predict(c, bench, impact, out, parts):
    """Write the released post-processed predictions for the requested parts."""
    import torch
    p, tr, data, VFD, events, dev = setup(c, bench, impact)
    tr.model.load_state_dict(torch.load(out / "final.pt", map_location="cpu"))
    tr.model.eval()
    tr.model.to(dev)
    for part in parts:
        ds = VFD(data(part), len(events), "test")
        with torch.no_grad():
            for i in range(len(ds)):
                video, pred, _ = tr.test_single_video(i, ds, "decoder-agg", dev)
                save_ids(out / f"pred_{part}", video, pred)


def main():
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("train", "predict"))
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--impact", type=Path, required=True, help="patched IMPACT checkout (apply_patches.py)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parts", nargs="+", default=["val", "test"])
    a = ap.parse_args()
    c, b = load_config(a.config), Bench(a.bench)
    out = a.out.resolve()
    train(c, b, a.impact, out) if a.stage == "train" else predict(c, b, a.impact, out, a.parts)


if __name__ == "__main__":
    main()
