#!/usr/bin/env python3
"""ASQuery (upstream commit prepared by the benchmark's setup script, third_party/asquery/upstream) on a prepared bench with the
benchmark's released TAS recipe (tasks/TAS/asquery/configs/fas_l_videomaev2.yaml: AdamW 1e-4, weight decay 0.05, EMA, batch 1).

  train   --config C --bench B --impact DIR --out O       upstream rule: best validation F1@10 -> max_f1.pth.tar (EMA weights)
  predict --config C --bench B --impact DIR --out O --parts val test
          one pass of the selected EMA weights -> <out>/pred_<part>/<stream>.npy (class ids, label clock)

Configuration key "epochs": length of the cosine schedule (upstream adds its warm-up epochs); chosen on validation F1@10 among
25, 50, 100, 200 (and 400 when 200 is best).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import yaml

from common import SEED, Bench, load_config, python, run, save_ids

RECIPE = "tasks/TAS/asquery/configs/fas_l_videomaev2.yaml"


def make_config(c, bench: Bench, impact: Path, out: Path) -> Path:
    """Write the ASQuery configuration of a row from the released recipe."""
    cfg = yaml.safe_load((impact / RECIPE).read_text())
    cfg["dataset"].update(anno_dir=str(bench.root / "splits_TAS-BL"), feat_folder=str(bench.root / "features"),
                          gt_dir=str(bench.root / "groundTruth_TAS-BL"), mapping_file=str(bench.root / "mapping_TAS-B.txt"),
                          num_classes=len(bench.names()), input_dim=bench.dim())
    cfg["dataset_name"] = "breakfast"             # generic layout reader of upstream (no IMPACT path overrides)
    cfg["init_rand_seed"] = int(c.get("seed", SEED))
    cfg["output_folder"] = str(out / "ckpt")
    cfg["train_split"], cfg["val_split"] = ["train", "1"], ["val", "1"]
    if c.get("epochs"):
        cfg["opt"]["epochs"] = int(c["epochs"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "ckpt").mkdir(exist_ok=True)
    (out / "asq_cfg.yaml").write_text(yaml.safe_dump(cfg))
    return out / "asq_cfg.yaml"


def train(c, bench, impact, out):
    """Train a row with the upstream ``main.py``."""
    up = impact / "third_party/asquery/upstream"
    cfg = make_config(c, bench, impact, out)
    src = "import runpy, sys\nsys.argv = ['main.py'] + sys.argv[1:]\nrunpy.run_path('main.py', run_name='__main__')\n"
    run([python(), "-u", "-c", src, cfg, "--output", "run"], cwd=up)


def predict(c, bench, impact, out, parts):
    """Write the predictions of the selected EMA weights for the requested parts."""
    import torch
    up = impact / "third_party/asquery/upstream"
    sys.path.insert(0, str(up))
    os.chdir(up)
    from libs.core import load_config as asq_config
    from libs.datasets import make_dataset
    from libs.modeling import make_meta_arch
    cfg = asq_config(str(out / "asq_cfg.yaml"))
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    cfg["model"]["train_cfg"]["head_empty_cls"] = []
    net = make_meta_arch(cfg["model_name"], **cfg["model"])
    ck = torch.load(sorted((out / "ckpt").glob("*/max_f1.pth.tar"))[-1], map_location="cpu", weights_only=False)
    net.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in ck["state_dict_ema"].items()}, strict=False)
    net = net.to(dev).eval()
    for part in parts:
        ds = make_dataset(cfg["dataset_name"], False, [part, "1"], **cfg["dataset"])
        for i in range(len(ds)):
            v = ds[i]
            with torch.no_grad():
                vl = [{**v, "feats": v["feats"].to(dev), "segments": v["segments"].to(dev), "labels": v["labels"].to(dev)}]
                x, m, lab = net.preprocessing(vl, net.num_level)
                feats, masks = net.backbone(x, m)
                mask_feat, fpn_feats, fpn_masks = net.neck(feats, masks)
                cls = net.frame_head(fpn_feats, fpn_masks)
                om, ob = net.action_head(mask_feat, fpn_feats, [z.squeeze(1) for z in fpn_masks])
                res = net.inference(lab, om, ob, frame_cls_logits=cls)
            save_ids(out / f"pred_{part}", v["video_id"], res[0][1].cpu().numpy().astype(np.int64))


def main():
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("train", "predict"))
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--impact", type=Path, required=True, help="IMPACT checkout with ASQuery prepared (apply_patches.py)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parts", nargs="+", default=["val", "test"])
    a = ap.parse_args()
    c, b = load_config(a.config), Bench(a.bench)
    out = a.out.resolve()
    train(c, b, a.impact, out) if a.stage == "train" else predict(c, b, a.impact, out, a.parts)


if __name__ == "__main__":
    main()
