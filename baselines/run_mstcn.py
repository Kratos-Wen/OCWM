#!/usr/bin/env python3
"""MS-TCN++ (the benchmark's copy, third_party/ms_tcn2, + impact_mstcn2.patch) with the released recipe: 11 / 10 / 3 layers,
64 feature maps, Adam 5e-4, batch 6, cross-entropy + 0.15 truncated smoothing loss, trained to convergence.

IMPACT assembly state (the released ASR model: 17 components x 3 values):
  state-train   --config C --bench B --impact DIR --annotations DIR --out O     released main.py, one checkpoint per epoch
  state-select  --config C --bench B --annotations DIR --out O
                S1: validation macro-F1 of the checkpoints at multiples of 50 epochs, in order; stop when two consecutive
                checkpoints do not improve on the best; N = the best (earlier on ties). S2: N of the S1 twin ("test_epoch").
  state-predict --config C --bench B --impact DIR --out O --parts val test [--checkpoint FILE]
                -> <out>/pred_state17_<part>/<stream>.npz with 'state' (T, 17) in {-1, 0, 1}
Class labels (IndustReal and CaptainCook4D states / steps, IMPACT hand actions and error types): the same stages built from the
released modules with C outputs (the released model hard-codes the 17 x 3 head):
  classes       --config C --bench B --impact DIR --out O
                validation every 5 epochs (F1@50 pooled over streams; error types: the benchmark's ATR mAP), at most "epochs"
                (800) epochs, stop after "patience" (100) epochs without improvement; ONE test pass with the best weights
                -> <out>/pred_test/<stream>.npy (class ids) or <out>/prob_test/<stream>.npy ((T, 6) error-type probabilities)
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np

from common import SEED, Bench, fit_length, load_config, python, read_list, read_mapping, run

DIM_DEFAULT = 1664


# ---------------------------------------------------------------------------------------------------- IMPACT state model
def state_train(c, bench: Bench, impact: Path, annotations: Path, out: Path):
    """Train the released IMPACT state model with the benchmark's ``main.py``; record the checkpoint directory."""
    code = impact / "third_party/ms_tcn2"
    run([python(), "-u", "main.py", "--action", "train", "--dataset", "IMPACT", "--experiment", "ms_tcn2", "--split", "1",
         "--num_epochs", c.get("epochs", 800), "--bz", 6, "--lr", 0.0005, "--split_dir", bench.root / "splits", "--impact_split", "split1",
         "--bundle_split", "train", "--camera", "front", "--annotation_dir", annotations, "--feature_dir", bench.root / "features",
         "--input_dim", bench.dim()], cwd=code)
    (out / "checkpoints.txt").parent.mkdir(parents=True, exist_ok=True)
    (out / "checkpoints.txt").write_text(str(code / "models/ms_tcn2/split_1") + "\n")


def state_model(impact: Path, ck: Path, dim: int):
    """The released MS-TCN++ state model with the weights of a checkpoint."""
    import torch
    sys.path.insert(0, str(impact / "third_party/ms_tcn2"))
    from model import MS_TCN2
    m = MS_TCN2(11, 10, 3, 64, dim, 51)
    m.load_state_dict(torch.load(ck, map_location="cpu"))
    return m.eval()


def state_tracks(model, bench: Bench, streams, transpose: bool = False) -> dict:
    """{stream: (T, 17) component values} predicted by a state model."""
    import torch
    out = {}
    with torch.no_grad():
        for v in streams:
            x = np.load(bench.root / "features" / f"{v}.npy").astype(np.float32)
            x = x.T if transpose else x
            S = torch.argmax(model(torch.from_numpy(x)[None])[-1].view(1, 17, 3, -1), dim=2)[0].numpy().T.astype(np.int8) - 1
            out[v] = S
    return out


def state_select(c, bench: Bench, impact: Path, annotations: Path, out: Path):
    """Choose the checkpoint epoch N (validation macro-F1 with early stopping; S2 uses the S1 twin's epoch)."""
    from ocwm.evaluation import impact as EI
    if c.get("test_epoch"):
        sel = {"N": int(c["test_epoch"]), "rule": "epoch of the S1 twin"}
    else:
        ckd = Path((out / "checkpoints.txt").read_text().strip())
        val = sorted(bench.part("val"))
        frames = {v: int(json.loads((annotations / f"{v}_asr.json").read_text())["frame_count"]) for v in val}
        curve, best, best_ep, miss, n = [], -1.0, None, 0, None
        for ep in range(50, int(c.get("epochs", 800)) + 1, 50):
            tr = state_tracks(state_model(impact, ckd / f"epoch-{ep}.model", bench.dim()), bench, val)
            f1 = EI.state_metrics({v: fit_length(S, frames[v]) for v, S in tr.items()}, annotations, val)["macro_f1"]
            curve.append((ep, f1))
            print("validation macro-F1", ep, round(100 * f1, 2), flush=True)
            if f1 > best:
                best, best_ep, miss = f1, ep, 0
            else:
                miss += 1
                if miss >= 2:
                    n = best_ep
                    break
        sel = {"N": n if n is not None else best_ep, "curve": curve}
    (out / "select.json").write_text(json.dumps(sel, indent=1))


def state_predict(c, bench: Bench, impact: Path, out: Path, parts, given: Path | None):
    """Write the state tracks of the selected (or given) checkpoint for the requested parts."""
    if given is None:
        ckd = Path((out / "checkpoints.txt").read_text().strip())
        given = ckd / f"epoch-{json.loads((out / 'select.json').read_text())['N']}.model"
    model = state_model(impact, given, int(c.get("input_dim", bench.dim())))
    for part in parts:
        d = out / f"pred_state17_{part}"
        d.mkdir(parents=True, exist_ok=True)
        for v, S in state_tracks(model, bench, bench.part(part), transpose=bool(c.get("frames_first"))).items():
            np.savez_compressed(d / f"{v}.npz", state=S)


# ---------------------------------------------------------------------------------------------------- class-label model
def class_model(impact: Path, dim: int, nc: int):
    """An MS-TCN++ with ``nc`` output classes built from the benchmark's modules."""
    import torch.nn as nn
    import torch.nn.functional as F
    import torch
    sys.path.insert(0, str(impact / "third_party/ms_tcn2"))
    from model import Prediction_Generation, Refinement

    class MSTCN2(nn.Module):
        """Prediction generation stage followed by three refinement stages."""
        def __init__(self):
            super().__init__()
            self.PG = Prediction_Generation(11, 64, dim, nc)
            self.Rs = nn.ModuleList([copy.deepcopy(Refinement(10, 64, nc, nc)) for _ in range(3)])

        def forward(self, x):
            """Stacked stage outputs (stages, B, C, T)."""
            out = self.PG(x)
            outs = [out]
            for R in self.Rs:
                out = R(F.softmax(out, dim=1))
                outs.append(out)
            return torch.stack(outs, 0)
    return MSTCN2()


def segments(y, bg=0):
    """[(label, start, end)] foreground runs of a per-frame label sequence."""
    out, s = [], 0
    for i in range(1, len(y) + 1):
        if i == len(y) or y[i] != y[s]:
            if y[s] != bg and y[s] >= 0:
                out.append((int(y[s]), s, i))
            s = i
    return out


def f1_50(P: dict, G: dict) -> float:
    """Segmental F1 at IoU 0.5 pooled over the streams of {stream: ids} predictions and ground truth."""
    tp = fp = fn = 0
    for k in P:
        ps, gs = segments(P[k]), segments(G[k])
        used, hit = [False] * len(gs), 0
        for c, a, b in ps:
            best, bi = 0.0, -1
            for j, (c2, a2, b2) in enumerate(gs):
                if c2 != c or used[j]:
                    continue
                inter = max(0, min(b, b2) - max(a, a2))
                iou = inter / (b - a + b2 - a2 - inter)
                if iou > best:
                    best, bi = iou, j
            if best >= 0.5:
                hit += 1
                used[bi] = True
        tp, fp, fn = tp + hit, fp + len(ps) - hit, fn + len(gs) - hit
    return 100 * 2 * tp / max(2 * tp + fp + fn, 1)


def classes(c, bench: Bench, impact: Path, out: Path):
    """Train a class-label model with validation-based early stopping and write its test predictions."""
    import torch
    import torch.nn.functional as F
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    task, R, split = c.get("task", "TAS-BL"), bench.root, str(c.get("split_id", 1))
    atr = task.startswith("ATR")
    if atr:
        side = task[-1]
        sp, gt, mk = R / f"splits_ATR-{side}", R / f"groundTruth_ATR_{side}", R / f"mask_ATR_{side}"
        names = read_mapping(R / "mapping_ATR.txt")
    else:
        sp, gt = R / f"splits_{task}", R / f"groundTruth_{task}"
        names = read_mapping(R / ("mapping_TAS-S.txt" if task == "TAS-S" else "mapping_TAS-B.txt"))
    lut, nc, dim = {n: i for i, n in enumerate(names)}, len(names), bench.dim()
    lists = {p: read_list(sp / f"{p}.split{split}.bundle") for p in ("train", "val", "test")}

    def load(v):
        """Features and targets of a stream (class ids, or multi-hot error types with their mask)."""
        x = np.load(R / "features" / f"{v}.npy")
        x = (x if x.shape[0] == dim else x.T).astype(np.float32)
        if atr:
            y, m = np.load(gt / f"{v}.npy").astype(np.float32), np.load(mk / f"{v}.npy").astype(bool)
            n = min(x.shape[1], len(y))
            return x[:, :n], (y[:n], m[:n] & (y[:n].sum(1) > 0))
        y = np.array([lut.get(t, -100) for t in (gt / f"{v}.txt").read_text().split()], np.int64)
        n = min(x.shape[1], len(y))
        return x[:, :n], y[:n]

    data = {p: {v: load(v) for v in lists[p]} for p in ("train", "val")}
    model = class_model(impact, dim, nc).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=float(c.get("lr", 5e-4)))

    def predict(vids):
        """Final-stage logits of the given streams."""
        model.eval()
        res = {}
        with torch.no_grad():
            for v in vids:
                x = data["val"][v][0] if v in data["val"] else load(v)[0]
                res[v] = model(torch.from_numpy(x)[None].to(dev))[-1][0].float().cpu()
        model.train()
        return res

    def score():
        """Validation score: F1@50 (classes) or the benchmark's error-type mAP."""
        lo = predict(lists["val"])
        if atr:
            sys.path.insert(0, str(impact / "third_party/ltcontext"))
            from ltc.utils.atr import evaluate_atr_predictions
            pr = {v: torch.sigmoid(o).T.numpy() for v, o in lo.items()}
            return evaluate_atr_predictions(pr, str(R / f"atr_segments_{side}"), "val", int(split), str(R / "mapping_ATR.txt"))["ATR_mAP_present"]
        return f1_50({v: o.argmax(0).numpy() for v, o in lo.items()}, {v: data["val"][v][1] for v in lo})

    out.mkdir(parents=True, exist_ok=True)
    best, best_ep, hist, tr = -1.0, -1, [], list(lists["train"])
    epochs, every, patience, bz = int(c.get("epochs", 800)), int(c.get("eval_every", 5)), int(c.get("patience", 100)), 6
    for ep in range(1, epochs + 1):
        random.shuffle(tr)
        for i in range(0, len(tr), bz):
            b = tr[i:i + bz]
            L = max(data["train"][v][0].shape[1] for v in b)
            X = torch.zeros(len(b), dim, L)
            Y = torch.zeros(len(b), L, nc) if atr else torch.full((len(b), L), -100, dtype=torch.long)
            M = torch.zeros(len(b), L)
            for j, v in enumerate(b):
                x, y = data["train"][v]
                n = x.shape[1]
                X[j, :, :n] = torch.from_numpy(x)
                if atr:
                    Y[j, :n], M[j, :n] = torch.from_numpy(y[0]), torch.from_numpy(y[1].astype(np.float32))
                else:
                    Y[j, :n] = torch.from_numpy(y)
            X, Y, M = X.to(dev), Y.to(dev), M.to(dev)
            loss = 0
            for p in model(X):
                if atr:
                    bce = F.binary_cross_entropy_with_logits(p.permute(0, 2, 1), Y, reduction="none").mean(-1)
                    loss = loss + (bce * M).sum() / M.sum().clamp_min(1)
                else:
                    loss = loss + F.cross_entropy(p, Y, ignore_index=-100)
                    lp = F.log_softmax(p, dim=1)
                    loss = loss + 0.15 * torch.clamp((lp[:, :, 1:] - lp[:, :, :-1].detach()) ** 2, 0, 16).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep % every == 0 or ep == epochs:
            s = score()
            hist.append((ep, s))
            print(f"epoch {ep} validation {s:.2f}", flush=True)
            if s > best:
                best, best_ep = s, ep
                torch.save(model.state_dict(), out / "best.pt")
            if patience and ep - best_ep >= patience:
                break
    (out / "select.json").write_text(json.dumps({"best_val": best, "best_epoch": best_ep, "last_epoch": ep, "history": hist}, indent=1))
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    d = out / ("prob_test" if atr else "pred_test")
    d.mkdir(exist_ok=True)
    for v, o in predict(lists["test"]).items():
        np.save(d / f"{v}.npy", torch.sigmoid(o).T.numpy().astype(np.float16) if atr else o.argmax(0).numpy().astype(np.int64))


def main():
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("state-train", "state-select", "state-predict", "classes"))
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--impact", type=Path, required=True, help="patched IMPACT checkout (apply_patches.py)")
    ap.add_argument("--annotations", type=Path, default=None, help="IMPACT state annotations (<stream>_asr.json)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parts", nargs="+", default=["val", "test"])
    ap.add_argument("--checkpoint", type=Path, default=None)
    a = ap.parse_args()
    c, b, out = load_config(a.config), Bench(a.bench), a.out.resolve()
    if a.stage == "state-train":
        state_train(c, b, a.impact, a.annotations, out)
    elif a.stage == "state-select":
        state_select(c, b, a.impact, a.annotations, out)
    elif a.stage == "state-predict":
        state_predict(c, b, a.impact, out, a.parts, a.checkpoint)
    else:
        classes(c, b, a.impact, out)


if __name__ == "__main__":
    main()
