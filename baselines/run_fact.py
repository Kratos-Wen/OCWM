#!/usr/bin/env python3
"""FACT (the benchmark's copy, third_party/fact) on a prepared bench with the benchmark's released TAS recipe
(tasks/TAS/fact/configs/fas_l_videomaev2.yaml: Adam 1e-4, 150 epochs, learning-rate decay at 80, batch 1).

  train      --config C --bench B --impact DIR --out O     train, ONE test pass with the selected network
  posteriors --config C --bench B --impact DIR --out O --parts val test
             per-frame class posterior of the selected network, (1 - mwt) softmax(token of the frame) + mwt softmax(frame branch),
             the quantity whose argmax FACT predicts (<out>/posteriors/<part>/<stream>.npz: prob (T, C), pred)

Configuration keys: "multitask" (one head per label family, needs impact_fact_multitask.patch), "epochs" / "eval_every"
(fixed schedule; default released), "seed". Recipe adjustments of every row: the average transcript length is recomputed on the
bench's training labels, and the validation interval is 2,000 x (training streams / 448) updates rounded to 50 (the release
validates every ~4.5 epochs). Selection: best validation F1@50 (released rule); a fixed schedule evaluates once at its end and
uses the final network (IMPACT S2, which has no validation split: epochs = ceil(S1 best iteration / S1 training streams)).
Outputs: <out>/pred_test/<stream>.npy and <out>/pred_val/<stream>.npy (class ids of the label clock); multi-task runs also
<out>/pred_test_groups/<family>[_prob]/<stream>.npy.
"""
from __future__ import annotations

import argparse
import gzip
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np

from common import Bench, load_config, python, run, save_ids, seeded_module

FAMILIES = [("joint", "mapping_joint.txt", "cls"), ("TAS-BL", "mapping_TAS-B.txt", "cls"), ("TAS-BR", "mapping_TAS-B.txt", "cls"),
            ("PPR_L", "mapping_PPR.txt", "cls"), ("PPR_R", "mapping_PPR.txt", "cls"), ("ATR_L", "mapping_ATR.txt", "ml"),
            ("ATR_R", "mapping_ATR.txt", "ml")]
BACKGROUND = ("background", "NULL", "NONE")


def average_transcript_length(bench: Bench, multitask: bool) -> float:
    """Mean number of foreground segments per training stream (a recipe parameter of FACT)."""
    gt = bench.root / ("groundTruth_joint" if multitask else "groundTruth")
    counts = []
    for v in bench.part("train"):
        f = gt / f"{v}.txt"
        if not f.exists():
            continue
        y = f.read_text().split()
        counts.append(sum(1 for i in range(len(y)) if y[i] not in BACKGROUND and (i == 0 or y[i] != y[i - 1])))
    return round(float(np.mean(counts)), 2)


def make_config(c: dict, bench: Bench, impact: Path, out: Path) -> Path:
    """Write the FACT configuration of a row from the released recipe."""
    text = (impact / "tasks/TAS/fact/configs/fas_l_videomaev2.yaml").read_text()
    multitask = bool(c.get("multitask"))
    if multitask:
        text = re.sub(r"\ndataset: .*", "\ndataset: impact_multi", text)
    text = re.sub(r"average_transcript_len: .*", f"average_transcript_len: {average_transcript_length(bench, multitask)}", text)
    every = max(50, int(round(2000 * len(bench.part("train")) / 448 / 50.0)) * 50)
    text = re.sub(r"eval_every: .*", f"eval_every: {c.get('eval_every', every)}", text)
    if c.get("epochs"):
        text = re.sub(r"\nepoch: \d+", f"\nepoch: {c['epochs']}", text)
    if multitask:
        q = lambda i: ", ".join(f"'{g[i]}'" for g in FAMILIES)                                        # noqa: E731
        text += "MULTI:\n  aux_w: 1.0\n  groups: [%s]\n  maps: [%s]\n  types: [%s]\n  select: %s\n" % (
            q(0), q(1), q(2), "last" if c.get("epochs") else "best")
    out.mkdir(parents=True, exist_ok=True)
    (out / "fact_cfg.yaml").write_text(text)
    return out / "fact_cfg.yaml"


def overrides(c: dict, bench: Bench, mark: str) -> list:
    """Command-line overrides of the released configuration for a bench."""
    s = ["aux.gpu", "0", "split", "split1", "aux.mark", mark, "impact_root", bench.root, "impact_feature_root", bench.root / "features"]
    if not c.get("multitask"):
        s += ["impact_task", "FAS_L", "impact_feature_type", "videomaev2"]
    return s


def log_dir(code: Path, mark: str) -> Path:
    """The log directory of a run, found from its test checkpoint."""
    gz = [g for g in sorted(code.glob("log/**/saves/test/*.gz")) if mark in str(g)]
    if len(gz) != 1:
        raise SystemExit(f"expected one test checkpoint of run {mark}, found {len(gz)}")
    return gz[0].parents[2]


def export_ids(gz: Path, code: Path, dst: Path):
    """Save the per-frame predictions stored in a FACT checkpoint."""
    sys.path.insert(0, str(code))
    ck = pickle.load(gzip.open(gz, "rb"))
    for v, o in ck.videos.items():
        save_ids(dst, v, o.pred)


def train(c, bench, impact, out):
    """Train a row and export its validation and test predictions."""
    code = impact / "third_party/fact"
    mark = c["name"]
    cfg = make_config(c, bench, impact, out)
    run([python(), "-u", "-c", seeded_module("src.train", c.get("seed", 2027)), "--cfg", cfg, "--set", *overrides(c, bench, mark)], cwd=code)
    ld = log_dir(code, mark)
    export_ids(next((ld / "saves/test").glob("*.gz")), code, out / "pred_test")
    if (ld / "best_ckpt.gz").exists():
        export_ids(ld / "best_ckpt.gz", code, out / "pred_val")
    if c.get("multitask"):
        gdir = next((ld / "saves/test").glob("*.gz")).parent / "groups"
        for f in sorted(gdir.glob("*.npz")):
            with np.load(f) as z:
                for g, _, t in FAMILIES:
                    if t == "cls":
                        save_ids(out / "pred_test_groups" / g, f.stem, z[g + "_ids"])
                    (out / "pred_test_groups" / f"{g}_prob").mkdir(parents=True, exist_ok=True)
                    np.save(out / "pred_test_groups" / f"{g}_prob" / f"{f.stem}.npy", z[g + "_prob"])
    (out / "log_dir.txt").write_text(str(ld) + "\n")


def posteriors(c, bench, impact, out, parts):
    """Write the per-frame class posteriors of the selected network."""
    import torch
    torch.set_num_threads(1)
    code = impact / "third_party/fact"
    sys.path.insert(0, str(code))
    os.chdir(code)
    from src.configs.utils import setup_cfg
    from src.models.blocks import FACT
    from src.utils.dataset import DataLoader, create_dataset
    ld = Path((out / "log_dir.txt").read_text().strip())
    cfg = setup_cfg([str(out / "fact_cfg.yaml")], [str(x) for x in overrides(c, bench, c["name"])])
    if (ld / "best_ckpt.gz").exists():
        it = int(pickle.load(gzip.open(ld / "best_ckpt.gz", "rb")).iteration)
    else:
        nets = sorted(ld.glob("ckpts/network.iter-*.net"))
        it = int(nets[-1].stem.split("-")[-1])
    net_file = ld / "ckpts" / f"network.iter-{it}.net"
    if not net_file.exists():                             # the validation checkpoint records the step after the update
        net_file = ld / "ckpts" / f"network.iter-{it - 1}.net"
    dataset, val_dataset, test_dataset = create_dataset(cfg)
    net = FACT(cfg, dataset.input_dimension, dataset.nclasses)
    sd = torch.load(net_file, map_location="cpu")
    for k in ("frame_pe.pe", "action_pe.pe"):
        sd.pop(k, None)
    net.load_state_dict(sd, strict=False)
    net.eval()
    mwt = float(cfg.FACT.mwt)
    for part, ds in (("val", val_dataset), ("test", test_dataset)):
        if part not in parts:
            continue
        od = out / "posteriors" / part
        od.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            for names, seq, train_labels, _ in DataLoader(ds, batch_size=1, shuffle=False):
                net(seq, train_labels)
                blk = net.block_list[-1]
                fprob = torch.softmax(blk.frame_clogit.squeeze(1), dim=-1)
                acl = blk.action_clogit.squeeze(1)
                attn = blk.a2f_attn.squeeze(0)
                loc = torch.where(acl.argmax(1) != acl.shape[-1] - 1)[0]
                if len(loc) == 0:
                    prob = fprob
                else:
                    tok = torch.softmax(acl[:, :-1], dim=1)
                    prob = (1 - mwt) * tok[loc[attn[:, loc].argmax(-1)]] + mwt * fprob
                p = prob.numpy().astype(np.float32)
                np.savez_compressed(od / f"{names[0]}.npz", prob=p, pred=p.argmax(1).astype(np.int16))


def main():
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("train", "posteriors"))
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--impact", type=Path, required=True, help="patched IMPACT checkout (apply_patches.py)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parts", nargs="+", default=["val", "test"])
    a = ap.parse_args()
    c, b = load_config(a.config), Bench(a.bench)
    if c.get("epochs") and "eval_every" not in c:          # fixed schedule: one evaluation at its end
        c["eval_every"] = int(c["epochs"]) * len(b.part("train"))
    if a.stage == "train":
        train(c, b, a.impact, a.out)
    else:
        posteriors(c, b, a.impact, a.out, a.parts)


if __name__ == "__main__":
    main()
