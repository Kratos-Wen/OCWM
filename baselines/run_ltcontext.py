#!/usr/bin/env python3
"""LTContext (the benchmark's copy, third_party/ltcontext, + impact_ltcontext.patch) on a prepared bench with the benchmark's
released TAS recipe (tasks/TAS/ltcontext/configs/fas_l_videomaev2.yaml: Adam 2.5e-4, 120 epochs, warm-up 15, batch 1, frame
sampling rate 1). Selection: the released best-checkpoint rule on the validation list.

  train   --config C --bench B --impact DIR --out O
  predict --config C --bench B --impact DIR --out O --parts val test [--checkpoint FILE]
          predictions of the selected checkpoint (or of FILE) -> <out>/pred_<part>/<stream>.npy (class ids, label clock)

IMPACT S2 has no validation split: its run is tested with the checkpoint of the epoch its S1 twin selected
(configuration key "test_epoch"). Requires the package distinctipy (plot colours of the released validation meter).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from common import SEED, Bench, load_config, python, run, save_ids

RECIPE = "tasks/TAS/ltcontext/configs/fas_l_videomaev2.yaml"


def options(c, bench: Bench, impact: Path) -> list:
    """Command-line options of the released recipe for a bench."""
    return ["--cfg", impact / RECIPE, "--keep-data-paths",
            "DATA.PATH_TO_DATA_DIR", bench.root, "DATA.SPLITS_DIR", "splits_TAS-BL", "DATA.GROUND_TRUTH_DIR", "groundTruth_TAS-BL",
            "DATA.MAPPING_FILE", "mapping_TAS-B.txt", "DATA.FEATURES_DIR", bench.root / "features", "DATA.FEATURE_TYPE", "videomaev2",
            "MODEL.INPUT_DIM", bench.dim(), "MODEL.NUM_CLASSES", len(bench.names()), "RNG_SEED", c.get("seed", SEED),
            "DATA.CV_SPLIT_NUM", 1, "DATA_LOADER.NUM_WORKERS", 2]


def train(c, bench, impact, out):
    """Train a row with the benchmark's ``run_net.py``."""
    code = impact / "third_party/ltcontext"
    run([python(), "-u", code / "run_net.py", *options(c, bench, impact), "OUTPUT_DIR", out / "train"], cwd=code)


def checkpoint(c, out: Path, given: Path | None) -> Path:
    """The checkpoint to test: the given file, the configured epoch, or the released best checkpoint."""
    if given:
        return given
    if c.get("test_epoch"):
        return next((out / "train").glob(f"**/checkpoint_epoch_{int(c['test_epoch']):05d}.pyth"))
    return sorted((out / "train").glob("**/best_checkpoint.pyth"))[-1]


def predict(c, bench, impact, out, parts, given):
    """Write the predictions of the selected checkpoint for the requested parts."""
    code = impact / "third_party/ltcontext"
    ck = checkpoint(c, out, given)
    for part in parts:
        save = out / f"save_{part}"
        run([python(), "-u", code / "run_net.py", *options(c, bench, impact), "OUTPUT_DIR", out / f"test_{part}", "TRAIN.ENABLE", "False",
             "TEST.ENABLE", "True", "TRAIN.EVAL_SPLIT", part, "TEST.CHECKPOINT_PATH", ck, "TEST.SAVE_PREDICTIONS", "True",
             "TEST.SAVE_RESULT_PATH", save], cwd=code)
        for d in sorted(next(save.glob("*/*")).iterdir()):
            if (d / "pred.npy").exists():
                save_ids(out / f"pred_{part}", d.name, np.load(d / "pred.npy"))
    (out / "checkpoint.txt").write_text(f"{ck}\n")


def main():
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("train", "predict"))
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--impact", type=Path, required=True, help="patched IMPACT checkout (apply_patches.py)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parts", nargs="+", default=["val", "test"])
    ap.add_argument("--checkpoint", type=Path, default=None)
    a = ap.parse_args()
    c, b = load_config(a.config), Bench(a.bench)
    out = a.out.resolve()
    train(c, b, a.impact, out) if a.stage == "train" else predict(c, b, a.impact, out, a.parts, a.checkpoint)


if __name__ == "__main__":
    main()
