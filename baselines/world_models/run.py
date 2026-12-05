#!/usr/bin/env python3
"""Train, select and apply the adapted world models (IMPACT, front view).

  train    --model latent|rssm --data DATA.json --split S1|S2 --updates N --out DIR [--device cuda]
           AdamW (learning rate 5e-4, betas 0.9 / 0.98, weight decay 0.05 on matrices), linear warm-up over min(200, N / 10) updates,
           cosine decay to 5 %, gradient clipping 1.0; every update one batch of 32 crops of 128 bins and one of 8 crops of 512 bins
           (RSSM: 256; half of the long crops start at the first bin). Loss per bin: L1 of the predicted next standardised feature
           (+ the RSSM's reconstruction and KL terms) + cross-entropy of the probe on the detached latent against the bin's state
           distribution. S1: every 250 updates the probe is scored by validation macro-F1 (best_probe.pt); S2 (no validation
           split): a checkpoint every 250 updates.
  schedule --runs DIR [DIR ...]        the run (number of updates among 3,000, 6,000, 12,000, 24,000) with the best validation
                                       macro-F1 of its probe -> selection.json
  predict  --model latent|rssm --data DATA.json --split S1|S2 --part val|test --checkpoint FILE --out DIR
           probe posterior of every bin -> <out>/<stream>.npz with 'state' (bins, 17) int8, 'marginals' (bins, 17, 3) float32 over the
           values (-1, 0, 1), 'frames'. S2 uses the S1 schedule and the checkpoint of the S1 probe's update.
DATA.json: {"features": dir of pooled V-JEPA 2.1 features, "benchmark": IMPACT dataset dir (TAS labels), "annotations": state
annotations, "actions": {"val": dir, "test": dir} of the hand-head action posteriors (<stream>.npz), "actions_key",
"train_list": {"S1": file, "S2": file} (front training streams of the observation network)}.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import data as D
import models as M

SEED = 2027


def load_data_config(path) -> dict:
    """Read the data configuration."""
    return json.loads(Path(path).read_text())


def read_list(p):
    """Stream ids of a list file."""
    return [x.strip() for x in Path(p).read_text().splitlines() if x.strip()]


def val_macro_f1(model, mu, sd, cfgd, streams, posteriors):
    """Validation macro-F1 of the probe's configuration read-out."""
    from ocwm.evaluation import impact as EI
    preds = {}
    with torch.no_grad():
        for v in streams:
            x = D.features(Path(cfgd["features"]), v)
            z = D.bin_mean(x.float()).half().float()
            h, _ = model.trunk(((z - mu) / sd)[None], posteriors[v][None])
            P = (model.probe_logits(h)[0].float().argmax(-1) - 1).cpu().numpy()
            preds[v] = P[np.minimum((np.arange(len(x)) + D.BIN - 1) // D.BIN, len(P) - 1)]
    return EI.state_metrics(preds, cfgd["annotations"], streams)["macro_f1"]


def train(a):
    """``train`` command."""
    from ocwm.datasets import impact as IM
    cfgd = load_data_config(a.data)
    dev = torch.device(a.device)
    torch.set_num_threads(8 if dev.type == "cuda" else 1)
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    cfg = M.config(a.model)
    labelled = set(IM.split(a.split)["train"])

    def state_of(v, n):
        """State track of a labelled training stream, or None."""
        if v not in labelled:
            return None
        S = IM.state_track(cfgd["annotations"], v)
        return S if len(S) == n else None

    streams = sorted(read_list(cfgd["train_list"][a.split]))
    store = D.TrainStore(streams, Path(cfgd["features"]), Path(cfgd["benchmark"]), state_of, dev)
    mu, sd = store.standardiser()
    model = M.make(cfg).to(dev)
    val, post = [], {}
    if a.split == "S1":
        val = IM.split("S1")["val"]
        post = {v: D.action_posteriors(Path(cfgd["actions"]["val"]), v, cfgd.get("actions_key", "action_prob_bins"),
                                       D.n_bins(len(D.features(Path(cfgd["features"]), v)))).to(dev) for v in val}
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": no_decay, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.98))
    warm = max(1, min(200, a.updates // 10))

    def lr_at(u):
        """Learning rate at an update (warm-up, then cosine decay)."""
        return a.lr * (u + 1) / warm if u < warm else a.lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * (u - warm) / max(1, a.updates - warm))))

    batches = ((32, 128, 0.0), (8, 256 if a.model == "rssm" else 512, 0.5))
    amp = dev.type == "cuda"
    a.out.mkdir(parents=True, exist_ok=True)
    best, t0 = (-1.0, None), time.time()
    for u in range(a.updates):
        for g in opt.param_groups:
            g["lr"] = lr_at(u)
        model.train()
        loss = 0.0
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            for B, L, anchored in batches:
                z, ac, valid, st, sm = store.batch(rng, B, L, anchored, mu, sd)
                h, zh = model.trunk(z, ac)
                tv = valid[:, :-1] & valid[:, 1:]
                loss = loss + ((zh[:, :-1].float() - z[:, 1:]).abs().mean(-1) * tv).sum() / tv.sum().clamp_min(1) * (B * L)
                if hasattr(model, "aux_loss"):
                    loss = loss + model.aux_loss(valid) * (B * L)
                lp = model.probe_logits(h.detach()).float().log_softmax(-1)
                m = sm & valid
                loss = loss + ((-(st * lp).sum(-1).mean(-1)) * m).sum() / m.sum().clamp_min(1) * (B * L)
            loss = loss / sum(B * L for B, L, _ in batches)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step = u + 1
        ck = {"model": model.state_dict(), "mu": mu.cpu(), "sd": sd.cpu(), "cfg": cfg, "step": step}
        if a.split == "S2" and step % 250 == 0:
            torch.save(ck, a.out / f"ckpt_step_{step:05d}.pt")
        if a.split == "S1" and (step % 250 == 0 or step == a.updates):
            model.eval()
            f1 = val_macro_f1(model, mu.to(dev), sd.to(dev), cfgd, val, post)
            if f1 > best[0]:
                best = (f1, step)
                torch.save(ck, a.out / "best_probe.pt")
            print(f"update {step} validation macro-F1 {100 * f1:.2f} ({time.time() - t0:.0f} s)", flush=True)
    torch.save(ck, a.out / "final.pt")
    (a.out / "run.json").write_text(json.dumps({"model": a.model, "split": a.split, "updates": a.updates, "parameters": M.parameters(model),
                                                "best_probe": {"step": best[1], "val_macro_f1": best[0]}}, indent=1))


def schedule(a):
    """``schedule`` command: pick the run with the best validation probe."""
    runs = [(json.loads((Path(r) / "run.json").read_text()), Path(r)) for r in a.runs]
    rec, path = max(runs, key=lambda x: (x[0]["best_probe"]["val_macro_f1"], -x[0]["updates"]))
    out = {"selected": str(path), "updates": rec["updates"], "probe_step": rec["best_probe"]["step"],
           "candidates": {str(p): r["best_probe"] for r, p in runs}}
    (Path(a.runs[0]).parent / "selection.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def predict(a):
    """``predict`` command: write the probe posteriors of every stream of a part."""
    from ocwm.datasets import impact as IM
    cfgd = load_data_config(a.data)
    s = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model = M.make(s["cfg"])
    model.load_state_dict(s["model"])
    model.eval()
    torch.set_num_threads(1)
    mu, sd = s["mu"], s["sd"]
    a.out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for v in IM.split(a.split)[a.part]:
            x = D.features(Path(cfgd["features"]), v)
            z = D.bin_mean(x.float()).half().float()
            act = D.action_posteriors(Path(cfgd["actions"][a.part]), v, cfgd.get("actions_key", "action_prob_bins"), len(z))
            h, _ = model.trunk(((z - mu) / sd)[None], act[None])
            P = model.probe_logits(h)[0].float().softmax(-1).numpy()
            np.savez_compressed(a.out / f"{v}.npz", state=(P.argmax(-1) - 1).astype(np.int8), marginals=P.astype(np.float32),
                                frames=np.array(len(x)))


def main():
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--updates", type=int, required=True, choices=(3000, 6000, 12000, 24000))
    t.add_argument("--device", default="cuda")
    t.add_argument("--lr", type=float, default=5e-4)
    p = sub.add_parser("predict")
    p.add_argument("--part", required=True, choices=("val", "test"))
    p.add_argument("--checkpoint", type=Path, required=True)
    for q in (t, p):
        q.add_argument("--model", required=True, choices=("latent", "rssm"))
        q.add_argument("--data", type=Path, required=True)
        q.add_argument("--split", required=True, choices=("S1", "S2"))
        q.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("schedule")
    s.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    {"train": train, "schedule": schedule, "predict": predict}[a.cmd](a)


if __name__ == "__main__":
    main()
