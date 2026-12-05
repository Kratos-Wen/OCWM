#!/usr/bin/env python3
"""ActFusion (official code + actfusion.patch, or + actfusion_multitask.patch for the multi-task rows) on a prepared bench with
the released Breakfast configuration (encoder 12 x 256, decoder 8 x 128, learning rate 1e-4, 1,001 epochs, batch 16; ActFusion
releases no IMPACT configuration); the input dimension and the temporal sample rate are set per row.

  train      --config C --bench B --code DIR --out O     train; checkpoint = best validation TAS score (Acc + Edit + F1@{10,25,50}) / 5
  predict    --config C --bench B --code DIR --out O --parts val test
             one label-free pass per part with the selected checkpoint -> <out>/pred_<part>/<stream>.npy (class ids, label clock);
             multi-task: <out>/pred_blocks/<family>/ and <out>/prob_blocks/<family>/ of the test part
  posteriors --config C --bench B --code DIR --out O --parts val test
             the per-frame class posterior whose argmax ActFusion predicts: mean of the DDIM samples over the temporal-augmentation
             offsets (seed = position of the stream in its list), median filter per class, renormalised, restored to the label clock
             (<out>/posteriors/<part>/<stream>.npz: prob (T, C), pred)

Configuration keys: "sample_rate", "epochs" (fixed schedule: the final model is used; IMPACT S2 has no validation split and runs
the S1 twin's best epoch + 1), "multitask", "batch_size".
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from common import SEED, Bench, link, load_config, python, read_mapping, run, save_ids, write_list

FAMILIES = [("joint", "mapping_joint.txt"), ("TAS-BL", "mapping_TAS-B.txt"), ("TAS-BR", "mapping_TAS-B.txt"), ("PPR_L", "mapping_PPR.txt"),
            ("PPR_R", "mapping_PPR.txt"), ("ATR_L", "mapping_ATR.txt"), ("ATR_R", "mapping_ATR.txt")]
SIGMOID = ("ATR_L", "ATR_R")


def data_dir(c: dict, bench: Bench, out: Path) -> Path:
    """<out>/data/<name>: the bench in ActFusion's layout (train / selection / held-out lists)."""
    name = c["name"]
    ds = out / "data" / name
    (ds / "splits").mkdir(parents=True, exist_ok=True)
    link(bench.root / "features", ds / "features")
    if c.get("multitask"):
        for g, m in FAMILIES:
            link(bench.root / f"groundTruth_{g}", ds / f"groundTruth_{g}")
            link(bench.root / m, ds / m)
        for g in SIGMOID:
            link(bench.root / f"mask_{g}", ds / f"mask_{g}")
        link(bench.root / "mapping_joint.txt", ds / "mapping.txt")
    else:
        link(bench.root / "groundTruth", ds / "groundTruth")
        link(bench.root / "mapping.txt", ds / "mapping.txt")
    for part, f in (("train", "train"), ("val", "selection"), ("test", "heldout_test")):
        write_list(ds / "splits" / f"{f}.split1.bundle", bench.part(part))
    shutil.copyfile(ds / "splits/heldout_test.split1.bundle", ds / "splits/test.split1.bundle")
    return ds


def make_config(c: dict, bench: Bench, code: Path, out: Path) -> Path:
    """Write the ActFusion configuration of a row from the released Breakfast configuration."""
    ds = data_dir(c, bench, out)
    cfg = json.loads((code / "configs/Breakfast.json").read_text())
    epochs = int(c.get("epochs", cfg["num_epochs"]))
    cfg.update(naming=c["name"], root_data_dir=str(out / "data"), dataset_name=c["name"], sample_rate=int(c["sample_rate"]),
               batch_size=int(c.get("batch_size", 16)), num_epochs=epochs, log_freq=epochs - 1 if c.get("epochs") else 25,
               checkpoint_selection="tas", split_id="1", result_dir=str(out / "result_cfg"),
               selection_split_file=str(ds / "splits/selection.split1.bundle"), heldout_split_file=str(ds / "splits/heldout_test.split1.bundle"))
    cfg["encoder_params"]["input_dim"] = bench.dim()
    if c.get("multitask"):
        cfg["seed"] = SEED
        cfg["checkpoint_selection"] = "last" if c.get("epochs") else "tas"
        cfg["label_groups"] = [dict(name=g, gt=f"groundTruth_{g}", mapping=m, **({"type": "sigmoid", "mask": f"mask_{g}"} if g in SIGMOID else {}))
                               for g, m in FAMILIES]
    (out / "af_cfg.json").write_text(json.dumps(cfg, indent=1))
    return out / "af_cfg.json"


def main_py(code: Path, cfg: Path, name: str, out: Path, *extra):
    """Run ActFusion's ``main.py`` with the given extra arguments."""
    (out / "cwd").mkdir(exist_ok=True)
    src = f"import runpy, sys\nsys.path.insert(0, {str(code)!r})\nsys.argv = ['main.py'] + sys.argv[1:]\nrunpy.run_path({str(code / 'main.py')!r}, run_name='__main__')\n"
    run([python(), "-u", "-c", src, "--config", cfg, "--result_dir", name, *extra], cwd=out / "cwd")


def result_dir(c, out):
    """ActFusion's result directory of a row."""
    return out / "cwd/result" / c["name"] / c["name"] / "split1"


def train(c, bench, code, out):
    """Train a row."""
    cfg = make_config(c, bench, code, out)
    main_py(code, cfg, c["name"], out, *(["--tas-only"] if c.get("multitask") else []))


def predict(c, bench, code, out, parts):
    """Write the predictions of the selected checkpoint for the requested parts."""
    cfg = out / "af_cfg.json"
    P = json.loads(cfg.read_text())
    names = read_mapping(Path(P["root_data_dir"]) / P["dataset_name"] / "mapping.txt")
    lut = {n: i for i, n in enumerate(names)}
    held = Path(P["heldout_split_file"])
    test_list = held.read_text()
    for part in parts:
        held.write_text(Path(P["selection_split_file"]).read_text() if part == "val" else test_list)
        try:
            main_py(code, cfg, c["name"], out, "--test", "--tas-only")
        finally:
            held.write_text(test_list)
        rd = result_dir(c, out)
        if c.get("multitask"):
            for v in bench.part(part):
                with np.load(rd / "pred_npz" / f"{v}.npz") as z:
                    for g, _ in FAMILIES if part == "test" else ():
                        if f"ids_{g}" in z:
                            save_ids(out / "pred_blocks" / g, v, z[f"ids_{g}"])
                        (out / "prob_blocks" / g).mkdir(parents=True, exist_ok=True)
                        np.save(out / "prob_blocks" / g / f"{v}.npy", z[f"prob_{g}"])
                    if "ids_joint" in z:
                        save_ids(out / f"pred_{part}", v, z["ids_joint"])
            shutil.rmtree(rd / "pred_npz")
            continue
        for f in sorted((rd / "prediction").glob("*.txt")):
            labs = " ".join(x for x in f.read_text().split("\n") if not x.startswith("#")).split()
            save_ids(out / f"pred_{part}", f.stem, [lut.get(x, 0) for x in labs])
        shutil.rmtree(rd / "prediction")


def posteriors(c, bench, code, out, parts):
    """Write the per-frame class posteriors of the selected checkpoint."""
    import torch
    from argparse import Namespace
    from scipy.ndimage import median_filter
    torch.set_num_threads(1)
    sys.path.insert(0, str(code))
    from src.dataset import VideoFeatureDataset, get_data_dict, restore_full_sequence
    from src.model.actfusion import ActFusion
    from src.utils import load_config_file
    P = load_config_file(str(out / "af_cfg.json"))
    ds_dir = Path(P["root_data_dir"]) / P["dataset_name"]
    events = read_mapping(ds_dir / "mapping.txt")
    args = Namespace(pos=P.get("pos", "none"), n_mask=P.get("n_mask", 10), patch_size=P.get("patch_size", 10), split="1")
    model = ActFusion(dict(P["encoder_params"]), dict(P["decoder_params"]), dict(P["diffusion_params"]), len(events), torch.device("cpu"), args)
    model.load_state_dict(torch.load(result_dir(c, out) / "best_tas_model.pth", map_location="cpu"))
    model.eval()
    sr, med = int(P["sample_rate"]), int(P["postprocess"]["value"])
    lists = {"val": P["selection_split_file"], "test": P["heldout_split_file"]}
    for part in parts:
        vids = [x.strip().split(".")[0] for x in Path(lists[part]).read_text().splitlines() if x.strip()]
        od = out / "posteriors" / part
        od.mkdir(parents=True, exist_ok=True)
        for idx, v in enumerate(vids):
            dd = get_data_dict(str(ds_dir / "features"), str(ds_dir / "groundTruth"), [v], events, sample_rate=sr,
                               temporal_aug=P["temporal_aug"], boundary_smooth=P["boundary_smooth"])
            feature, label, _, _ = VideoFeatureDataset(dd, len(events), mode="test")[0]
            seed = idx if P["set_sampling_seed"] else None
            with torch.no_grad():
                outs = [model.ddim_sample(feature[i], seed, args=args) for i in range(len(feature))]
            m = min(o.shape[2] for o in outs)
            o = torch.cat([x[:, :, :m] for x in outs], 0).mean(0).numpy()
            o = np.stack([median_filter(o[k], size=med) for k in range(len(o))])
            o = o / o.sum(0, keepdims=True)
            ticks = restore_full_sequence(np.arange(o.shape[1], dtype=np.float64), full_len=int(label.shape[-1]), left_offset=sr // 2,
                                          right_offset=(sr - 1) // 2, sample_rate=sr).astype(np.int64)
            p = o[:, ticks].T.astype(np.float32)
            np.savez_compressed(od / f"{v}.npz", prob=p, pred=p.argmax(1).astype(np.int16))


def main():
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("train", "predict", "posteriors"))
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--code", type=Path, required=True, help="patched ActFusion checkout (apply_patches.py)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parts", nargs="+", default=["val", "test"])
    a = ap.parse_args()
    c, b = load_config(a.config), Bench(a.bench)
    {"train": lambda: train(c, b, a.code, a.out), "predict": lambda: predict(c, b, a.code, a.out, a.parts),
     "posteriors": lambda: posteriors(c, b, a.code, a.out, a.parts)}[a.stage]()


if __name__ == "__main__":
    main()
