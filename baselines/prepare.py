#!/usr/bin/env python3
"""Benches for the baselines: features and labels in the layout of the released segmentation code (common.py).

Features (one (D, T) float32 file per stream, T = frames of the label clock):
  features --dataset impact|industreal|captaincook4d --input vjepa|vjepa+dino --streams LIST --out DIR
           --pooled DIR [--dense DIR --dino DIR]
    vjepa       the pooled V-JEPA 2.1 store (<stream>.npy, (frames, 1664): mean of the 16 spatial tokens of a frame);
                CaptainCook4D: feature frame i = native frame 3i + 2 (about 10 fps), stored values rounded to float16.
    vjepa+dino  [V-JEPA mean | mean of the 144 DINOv3 tokens of the latest 4-fps sample at or before the frame] (2,688-d).
                IMPACT / IndustReal: V-JEPA mean of the dense tokens (<stream>.npz 'dense_features', (frames, 16, 1664));
                CaptainCook4D: the 'vjepa' block above. DINOv3: <name>.d16x9.npy (samples, 144 x 1024) and <name>.meta.json
                ('frame_indices': clock frame of every sample).
Labels:
  impact      --split S1|S2 --annotations DIR --features DIR --out BENCH
              one class per 17-component configuration ('s' + one of e/0/1 per component, e = in progress) from the released
              state annotation; vocabulary = configurations of the training and validation streams after an unused
              'background' class, followed by 'unseen_label'. Lists (--lists, file order): S1 = the benchmark's
              dataset/ASR/splits, S2 = ocwm/datasets/splits/impact/S2 (no validation: the validation list repeats the training list).
  impact-multitask --split S1|S2 --joint BENCH --benchmark DIR --train-list FILE --features DIR --out BENCH
              one head per label family: joint (configuration, from the 'impact' bench), TAS-BL / TAS-BR (hand actions),
              PPR_L / PPR_R (phases), ATR_L / ATR_R (error types, (T, 6) multi-hot + mask). Training streams = the front training
              streams of the observation network (every family a stream carries); validation and S1 test: joint only;
              S2 test: joint test U the benchmark's split-2 front test of every hand family (per-family lists test_<family>).
  industreal  --annotations DIR --labels DIR --features DIR --out BENCH
              one class per 11-component state ('%d' of every value) of PSR_labels_raw.csv held until the next row; vocabulary =
              the states of all recordings of the official split.
  captaincook4d --annotations DIR --features DIR --out BENCH
              step in progress at feature frame i (time (3(i + 1) - 1) / 30 s); classes 'background' and 'step1' .. 'step353'
              (the step ids of the dataset, 1 .. 352, and one unused id); official recordings split.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from common import PARTS, Bench, link, read_list, write_list, write_mapping

VJ_DIM, DINO_DIM, DINO_TOKENS, DINO_FPS = 1664, 1024, 144, 4.0
CC4D_STRIDE, CC4D_OFFSET = 3, 2
CC4D_STEP_CLASSES = 353
CLOCK_FPS = {"impact": 30.0, "industreal": 10.0, "captaincook4d": 30.0}
HAND_FAMILIES = ("TAS-BL", "TAS-BR", "PPR_L", "PPR_R", "ATR_L", "ATR_R")
FAMILY_DIRS = {"TAS-BL": ("TAS", "splits_TAS-BL"), "TAS-BR": ("TAS", "splits_TAS-BR"), "PPR_L": ("PPR", "splits_PPR_L"),
               "PPR_R": ("PPR", "splits_PPR_R"), "ATR_L": ("ATR", "splits_ATR-L"), "ATR_R": ("ATR", "splits_ATR-R")}


# ---------------------------------------------------------------------------------------------------- features
def dino_frames(meta_path: Path, n_samples: int, clock_frames: int, clock_fps: float) -> np.ndarray:
    """Clock frame of every DINOv3 sample (from the metadata, or 4 fps on the clock), validated."""
    if meta_path.exists():
        f = np.asarray(json.loads(meta_path.read_text())["frame_indices"], np.int64)
    else:
        r = clock_fps / DINO_FPS
        f = np.floor(np.arange(n_samples) * r + 1e-9).astype(np.int64)
    if len(f) != n_samples or f[0] != 0 or np.any(np.diff(f) <= 0) or f[-1] >= clock_frames:
        raise ValueError(f"{meta_path}: invalid sample frames")
    return f


def dino_held(dino_dir: Path, name: str, frames: np.ndarray, clock_frames: int, clock_fps: float) -> np.ndarray:
    """(len(frames), 1024): mean DINOv3 token of the latest sample at or before every clock frame."""
    mm = np.load(dino_dir / f"{name}.d16x9.npy", mmap_mode="r")
    sf = dino_frames(dino_dir / f"{name}.meta.json", len(mm), clock_frames, clock_fps)
    means = np.empty((len(mm), DINO_DIM), np.float32)
    for a in range(0, len(mm), 512):
        means[a:a + 512] = np.asarray(mm[a:a + 512], np.float32).reshape(-1, DINO_TOKENS, DINO_DIM).mean(1)
    idx = np.searchsorted(sf, frames, side="right") - 1
    if idx.min() < 0:
        raise ValueError(f"{name}: frame before the first DINOv3 sample")
    return means[idx]


def dense_mean(path: Path) -> np.ndarray:
    """(frames, 1664) mean over the 16 dense V-JEPA tokens of every frame."""
    with np.load(path) as z:
        m = z["dense_features"]
    out = np.empty((len(m), VJ_DIM), np.float32)
    for a in range(0, len(m), 2048):
        out[a:a + 2048] = np.asarray(m[a:a + 2048], np.float32).mean(1)
    return out


def stream_features(a, v: str) -> np.ndarray:
    """(D, T) input features of one stream for the requested dataset and input kind."""
    pooled = np.load(a.pooled / f"{v}.npy", mmap_mode="r")
    if a.dataset == "captaincook4d":
        n = len(pooled) // CC4D_STRIDE
        frames = CC4D_OFFSET + CC4D_STRIDE * np.arange(n)
        vj = np.asarray(pooled[frames]).astype(np.float16).astype(np.float32)
        if a.input == "vjepa":
            return vj.T
        d3 = dino_held(a.dino, f"{v}_front", frames, len(pooled), CLOCK_FPS[a.dataset])
        return np.concatenate([vj, d3], 1).T
    if a.input == "vjepa":
        return np.asarray(pooled, np.float32).T
    vj = dense_mean(a.dense / f"{v}.npz")
    name = v if a.dataset == "impact" else f"{v}_front"
    d3 = dino_held(a.dino, name, np.arange(len(vj)), len(vj), CLOCK_FPS[a.dataset])
    return np.concatenate([vj, d3], 1).T


def cmd_features(a):
    """``features`` command: write one feature file per stream."""
    a.out.mkdir(parents=True, exist_ok=True)
    for v in read_list(a.streams):
        x = np.ascontiguousarray(stream_features(a, v), np.float32)
        np.save(a.out / f"{v}.npy", x)
        print(v, x.shape, flush=True)


# ---------------------------------------------------------------------------------------------------- labels
def new_bench(out: Path, features: Path) -> Bench:
    """Create a bench directory with a link to the features."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "groundTruth").mkdir(exist_ok=True)
    link(features.resolve(), out / "features")
    return Bench(out)


def write_bench(b: Bench, labels: dict, names: list, parts: dict, unknown: str):
    """Write ground truth, mapping and split lists of a bench; labels outside ``names`` become ``unknown``."""
    lut = set(names)
    for v, lab in labels.items():
        (b.root / "groundTruth" / f"{v}.txt").write_text("\n".join(x if x in lut else unknown for x in lab) + "\n")
    write_mapping(b.root / "mapping.txt", names)
    for p, L in parts.items():
        write_list(b.root / "splits" / f"{p}.split1.bundle", L)
    b.finalize()


def feature_frames(features: Path, v: str) -> int:
    """Number of frames T of a stream's feature file."""
    return int(np.load(features / f"{v}.npy", mmap_mode="r").shape[1])


def impact_lists(split: str, lists: Path | None) -> dict:
    """Stream lists in file order: the given directory ({train,val,test}.split1.bundle, e.g. the benchmark's dataset/ASR/splits for
    S1) or the lists shipped in ocwm/datasets/splits/impact; without a validation list it repeats the training list."""
    from importlib import resources
    out = {}
    for p in PARTS:
        f = (lists / f"{p}.split1.bundle") if lists else resources.files("ocwm.datasets") / "splits" / "impact" / split / f"{p}.txt"
        out[p] = read_list(f) if f.is_file() else []
    out["val"] = out["val"] or list(out["train"])
    return out


def cmd_impact(a):
    """``impact`` command: configuration labels of the IMPACT state annotation."""
    from ocwm.datasets import impact as IM
    from ocwm.third_party.ms_tcn2.eval_metrics import build_dense_gt_states
    parts = impact_lists(a.split, a.lists)
    char = {-1: "e", 0: "0", 1: "1"}
    labels = {}
    for v in sorted({x for L in parts.values() for x in L}):
        content = IM.annotation(a.annotations, v)
        T = feature_frames(a.features, v)
        if int(content.get("frame_count") or content["meta_data"]["num_frames"]) != T:
            raise ValueError(f"{v}: annotation and feature lengths differ")
        S = build_dense_gt_states(content, T, 1, IM.N_COMPONENTS).T
        labels[v] = ["s" + "".join(char[int(x)] for x in row) for row in S]
    seen = sorted({x for p in ("train", "val") for v in parts[p] for x in labels[v]})
    write_bench(new_bench(a.out, a.features), labels, ["background"] + seen + ["unseen_label"], parts, "unseen_label")


def cmd_impact_multitask(a):
    """``impact-multitask`` command: one label family per head on the front training streams."""
    joint, rel = Bench(a.joint), a.benchmark
    gt = {f: rel / FAMILY_DIRS[f][0] / f"groundTruth_{f}" for f in HAND_FAMILIES}
    gt["joint"] = joint.root / "groundTruth"
    ext = {f: ".npy" if f.startswith("ATR") else ".txt" for f in ("joint",) + HAND_FAMILIES}
    mask = {f: rel / "ATR" / f"mask_{f}" for f in ("ATR_L", "ATR_R")}

    def has(f, v):
        """Whether the family's label (and mask) of a stream exists."""
        return (gt[f] / f"{v}{ext[f]}").exists() and (f not in mask or (mask[f] / f"{v}.npy").exists())

    train = read_list(a.train_list)
    fam = {f: {p: [] for p in PARTS} for f in gt}
    for f in gt:
        fam[f]["train"] = [v for v in train if has(f, v)]
    fam["joint"]["val"] = joint.part("val")
    tests = {"joint": joint.part("test")}
    if a.split == "S2":
        for f in HAND_FAMILIES:
            d, s = FAMILY_DIRS[f]
            tests[f] = [v for v in read_list(rel / d / s / "test.split2.bundle") if v.endswith("_front")]
    for f, L in tests.items():
        if not all(has(f, v) for v in L) or set(L) & set(train):
            raise ValueError(f"test list of {f}")
        fam[f]["test"] = list(L)
    test = []
    for f in tests:
        test += [v for v in tests[f] if v not in test]
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "features").mkdir(exist_ok=True)
    for v in sorted(set(train) | set(fam["joint"]["val"]) | set(test)):
        link((a.features / f"{v}.npy").resolve(), out / "features" / f"{v}.npy")
    for f in gt:
        od = out / f"groundTruth_{f}"
        od.mkdir(exist_ok=True)
        if f in mask:
            (out / f"mask_{f}").mkdir(exist_ok=True)
        for v in sorted({x for L in fam[f].values() for x in L}):
            shutil.copyfile(gt[f] / f"{v}{ext[f]}", od / f"{v}{ext[f]}")
            n = len(np.load(od / f"{v}.npy", mmap_mode="r")) if ext[f] == ".npy" else len((od / f"{v}.txt").read_text().split())
            if n != feature_frames(a.features, v):
                raise ValueError(f"{f}/{v}: label length differs from the feature length")
            if f in mask:
                shutil.copyfile(mask[f] / f"{v}.npy", out / f"mask_{f}" / f"{v}.npy")
    shutil.copyfile(joint.root / "mapping.txt", out / "mapping_joint.txt")
    for d, m in (("TAS", "mapping_TAS-B.txt"), ("PPR", "mapping_PPR.txt"), ("ATR", "mapping_ATR.txt")):
        shutil.copyfile(rel / d / m, out / m)
    for side in "LR":
        link((rel / "ATR" / f"atr_segments_{side}").resolve(), out / f"atr_segments_{side}")
    for p, L in (("train", train), ("val", fam["joint"]["val"]), ("test", test)):
        write_list(out / "splits" / f"{p}.split1.bundle", L)
    for f, L in tests.items():
        write_list(out / "splits" / f"test_{f}.split1.bundle", L)


def cmd_industreal(a):
    """``industreal`` command: state labels of the official split."""
    from ocwm.datasets import industreal as IR
    sp = IR.split(a.annotations)
    parts = {p: sp[p] for p in PARTS}
    labels = {}
    for v in sorted({x for L in parts.values() for x in L}):
        S = IR.state_track(a.labels, v, feature_frames(a.features, v))
        labels[v] = ["".join("%d" % x for x in row) for row in S]
    names = sorted({x for lab in labels.values() for x in lab})
    write_bench(new_bench(a.out, a.features), labels, names, parts, names[0])


def cmd_captaincook4d(a):
    """``captaincook4d`` command: step-in-progress labels of the official split."""
    from ocwm.datasets import captaincook4d as CC
    ann = CC.Annotations(a.annotations)
    parts = {p: [f"{r}_360p" for r in ann.split[p]] for p in PARTS}
    names = ["background"] + [f"step{i}" for i in range(1, CC4D_STEP_CLASSES + 1)]
    labels = {}
    for p in PARTS:
        for r in ann.split[p]:
            v = f"{r}_360p"
            ids = CC.step_ids(ann, r, feature_frames(a.features, v))
            labels[v] = [names[i] for i in ids]
    write_bench(new_bench(a.out, a.features), labels, names, parts, "background")


def main():
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("--dataset", required=True, choices=("impact", "industreal", "captaincook4d"))
    f.add_argument("--input", required=True, choices=("vjepa", "vjepa+dino"))
    f.add_argument("--streams", type=Path, required=True)
    f.add_argument("--pooled", type=Path, required=True)
    f.add_argument("--dense", type=Path)
    f.add_argument("--dino", type=Path)
    f.add_argument("--out", type=Path, required=True)
    i = sub.add_parser("impact")
    i.add_argument("--split", required=True, choices=("S1", "S2"))
    i.add_argument("--annotations", type=Path, required=True)
    i.add_argument("--lists", type=Path, default=None, help="directory of {train,val,test}.split1.bundle (default: the shipped lists)")
    m = sub.add_parser("impact-multitask")
    m.add_argument("--split", required=True, choices=("S1", "S2"))
    m.add_argument("--joint", type=Path, required=True, help="the 'impact' bench of the same split")
    m.add_argument("--benchmark", type=Path, required=True, help="dataset directory of the IMPACT benchmark (TAS, PPR, ATR)")
    m.add_argument("--train-list", type=Path, required=True)
    r = sub.add_parser("industreal")
    r.add_argument("--annotations", type=Path, required=True)
    r.add_argument("--labels", type=Path, required=True)
    c = sub.add_parser("captaincook4d")
    c.add_argument("--annotations", type=Path, required=True)
    for p in (i, m, r, c):
        p.add_argument("--features", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"features": cmd_features, "impact": cmd_impact, "impact-multitask": cmd_impact_multitask, "industreal": cmd_industreal,
     "captaincook4d": cmd_captaincook4d}[a.cmd](a)


if __name__ == "__main__":
    main()
