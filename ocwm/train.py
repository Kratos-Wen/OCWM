"""Training of the observation network: one network per dataset and training split (``configs/model/*.json``).

Every update draws ``batch_clips`` clips of ``clip_len`` feature frames: the recording with probability proportional
to its length, a speed log-uniform in ``speed_range`` (source span = clip_len x speed, capped by the recording, resampled
to clip_len frames) and a uniform start. Updates are accumulated over micro-batches. AdamW with weight decay on the
weight matrices except the queries, the token position embeddings and the hand embedding; linear warm-up, cosine decay
to ``lr_floor`` x peak; gradient clipping; bf16 autocast on GPU. Every ``eval_every`` updates the weights are saved
and, if the split has validation recordings, their outputs are exported for the checkpoint rule.
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .datasets import captaincook4d as CC
from .datasets import industreal as IR
from .features.store import Sources
from .network import checkpoint as CK
from .network import export as EX
from .network import targets as TG
from .network.config import NetworkConfig, Source
from .network.losses import label_loss, objective
from .network.model import ObservationNetwork, parameter_counts
from .network.pooling import HeldTokens


@dataclass(frozen=True)
class TrainingConfig:
    """Schedule and optimiser settings (section ``training`` of the model configuration): number of updates,
    evaluation interval, clips per update and per micro-batch, clip length, speed range of the resampling, AdamW
    settings, warm-up fraction, final learning-rate fraction, gradient clip, seed, precision and the candidate
    checkpoints of the selection rule."""
    updates: int = 1500
    eval_every: int = 100
    batch_clips: int = 64
    micro_batch: int = 32
    clip_len: int = 4096
    speed_range: tuple = (0.8, 1.25)
    lr: float = 1.2e-3
    betas: tuple = (0.9, 0.98)
    weight_decay: float = 0.05
    warmup_fraction: float = 0.05
    lr_floor: float = 0.02
    gradient_clip: float = 1.0
    seed: int = 2027
    precision: str = "bf16"
    candidates: tuple = (1200, 1300, 1400, 1500)


# ---------------------------------------------------------------------------------------------------------- clips
def resample(span: int, length: int) -> np.ndarray:
    """``length`` positions covering ``span`` source frames (the latest source frame at the same relative time)."""
    if span == length:
        return np.arange(length, dtype=np.int64)
    return np.minimum(np.arange(length, dtype=np.int64) * span // length, span - 1)


def plan_clips(lengths, count: int, clip_len: int, rng: np.random.Generator, speed_range) -> list:
    """``count`` clip plans {stream, start, span}: the stream drawn in proportion to its length, the speed log-uniform
    in ``speed_range`` (span = clip_len x speed, capped by the stream), the start uniform."""
    lengths = np.asarray(lengths, np.int64)
    low, high = float(speed_range[0]), float(speed_range[1])
    probability = lengths / lengths.sum()
    plan = []
    for _ in range(count):
        i = int(rng.choice(len(lengths), p=probability))
        speed = float(np.exp(rng.uniform(np.log(low), np.log(high)))) if high > low else low
        span = int(min(lengths[i], max(2, round(clip_len * speed))))
        start = int(rng.integers(0, lengths[i] - span + 1))
        plan.append({"stream": i, "start": start, "span": span})
    return plan


class ClipPlan:
    """Deterministic clip plan; epoch e (``steps`` updates) uses default_rng([seed, e]), so training resumes at any
    epoch boundary."""

    def __init__(self, lengths, steps: int, batch: int, clip_len: int, seed: int, speed_range, first_epoch: int, last_epoch: int):
        self.args = (lengths, steps * batch, clip_len, seed, speed_range)
        self.first_epoch, self.last_epoch = first_epoch, last_epoch

    def __iter__(self):
        lengths, count, clip_len, seed, speed = self.args
        for epoch in range(self.first_epoch, self.last_epoch):
            yield from plan_clips(lengths, count, clip_len, np.random.default_rng([seed, epoch]), speed)


class Clips(Dataset):
    """Training clips; items are plan entries {stream, start, span}."""

    def __init__(self, streams: list, sources: Sources, clip_len: int, components: int, configuration: bool):
        self.streams, self.sources, self.clip_len = streams, sources, int(clip_len)
        self.components, self.configuration = int(components), bool(configuration)

    def __len__(self):
        return len(self.streams)

    def __getitem__(self, item: dict) -> dict:
        s = self.streams[item["stream"]]
        idx = item["start"] + resample(item["span"], self.clip_len)
        x = self.sources.frame.read(s.recording, idx)
        if not np.isfinite(x).all():
            raise ValueError(f"non-finite tokens in {s.recording}")
        native, T = self.sources.frame.clock(idx), self.sources.frame.native_frames(s.recording)
        out = {"features": torch.from_numpy(np.ascontiguousarray(x)), "labels": torch.from_numpy(s.labels[idx]),
               "phase": torch.from_numpy(s.phase[idx]), "errors": torch.from_numpy(s.errors[idx]),
               "error_mask": torch.from_numpy(s.error_mask[idx]),
               "components": (torch.full((len(idx), self.components), TG.IGNORE, dtype=torch.long) if s.components is None
                              else torch.from_numpy(s.components[idx].astype(np.int64)))}
        if self.configuration:
            out["configuration"] = (torch.full((len(idx),), TG.IGNORE, dtype=torch.long) if s.configuration is None
                                    else torch.from_numpy(s.configuration[idx]))
        for k, h in enumerate(self.sources.held):
            xs, ix = h.clip(s.recording, T, native)
            out[f"held{k}"], out[f"held{k}_index"] = torch.from_numpy(xs), torch.from_numpy(ix)
        return out


def batches(loader, batch: int):
    """Group the clips of a loader into batches of ``batch``: tensors are stacked, held samples kept as lists."""
    group = []
    for sample in loader:
        group.append(sample)
        if len(group) == batch:
            keys = [k for k in group[0] if not k.startswith("held")]
            out = {k: torch.stack([g[k] for g in group]) for k in keys}
            for k in range(sum(1 for g in group[0] if g.endswith("_index"))):
                out[f"held{k}"] = [g[f"held{k}"] for g in group]
                out[f"held{k}_index"] = torch.stack([g[f"held{k}_index"] for g in group])
            yield out
            group = []


# ---------------------------------------------------------------------------------------------------------- optimisation
def seed_all(seed: int):
    """Seed Python, numpy and PyTorch (all devices)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_optimizer(model: ObservationNetwork, t: TrainingConfig):
    """(AdamW, schedule): weight decay on the weight matrices only (1-D tensors, the queries, the token position
    embedding and the hand embedding are exempt); linear warm-up, then cosine decay to ``lr_floor`` x peak."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        exempt = p.ndim < 2 or name in ("pooling.queries", "pooling.position", "hand_embedding")
        (no_decay if exempt else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": t.weight_decay}, {"params": no_decay, "weight_decay": 0.}],
                            lr=t.lr, betas=tuple(t.betas))
    warmup = max(1, round(t.warmup_fraction * t.updates))

    def schedule(step):
        """Learning-rate multiplier at an update."""
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1., (step - warmup) / max(1, t.updates - warmup))
        return t.lr_floor + (1 - t.lr_floor) * 0.5 * (1 + math.cos(math.pi * progress))
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, schedule)


def held_inputs(batch: dict, part: slice, n_held: int, device) -> list:
    """``HeldTokens`` of every held source for the clips ``part`` of a batch, on the device."""
    return [HeldTokens.from_clips(batch[f"held{k}"][part], batch[f"held{k}_index"][part]).to(device) for k in range(n_held)]


def optimizer_step(model, batch, optimizer, scheduler, device, t: TrainingConfig, phase_weights):
    """One update: the batch is processed in micro-batches with gradient accumulation (bf16 autocast on GPU), the
    gradient is clipped and the schedule advanced; returns the loss terms, the gradient norm and the learning rate."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    size = batch["features"].size(0)
    micro = t.micro_batch or size
    chunks = -(-size // micro)
    n_held = len(model.config.sources) - 1
    totals = {}
    for c in range(chunks):
        part = slice(c * micro, min(size, (c + 1) * micro))
        mb = {k: v[part].to(device, non_blocking=True) for k, v in batch.items() if torch.is_tensor(v) and not k.startswith("held")}
        held = held_inputs(batch, part, n_held, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=t.precision == "bf16" and device.type == "cuda"):
            out = model(mb["features"], held)
            lab = label_loss(out.labels, mb["labels"], model.config)
        loss, terms = objective(out, mb, phase_weights, model.config, label_loss_value=lab)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("non-finite objective")
        (loss / chunks).backward()
        for k, v in {"loss": float(loss), **terms}.items():
            totals[k] = totals.get(k, 0.) + v / chunks
        del out, loss
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t.gradient_clip, error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
    return {**totals, "grad_norm": float(norm), "lr": optimizer.param_groups[0]["lr"]}


# ---------------------------------------------------------------------------------------------------------- data of a run
def recordings(config: dict, data: dict, part: str) -> list:
    """Recordings of a part (train / val) of the network's split."""
    ds = config["dataset"]
    if ds == "impact":
        return list(config["recordings"][part])
    if ds == "industreal":
        return IR.split(data["annotations"])[part]
    if ds == "captaincook4d":
        return CC.Annotations(data["annotations"]).split[part]
    raise KeyError(ds)


def network_config(config: dict, tset: TG.TrainingSet) -> NetworkConfig:
    """Network configuration from the ``network`` section with the head sizes taken from the training labels; the
    optional ``expected`` sizes guard against a mismatch between labels and configuration."""
    n = dict(config["network"])
    expected = n.pop("expected", {})
    nc = NetworkConfig(label_classes=len(tset.label_names), components=tset.components,
                       configuration_classes=0 if tset.classes is None else len(tset.classes["classes"]) + 1, **n)
    for k, v in expected.items():
        if getattr(nc, k) != v:
            raise ValueError(f"{k}: {getattr(nc, k)} from the training labels, {v} expected by the configuration")
    return nc


def setup(config: dict):
    """(data locations, token sources, training targets) of a run."""
    data = config["data"]
    sources = Sources.from_config(data["features"], [Source(**s) for s in config["network"]["sources"]])
    tset = TG.build(config["dataset"], config["split"], recordings(config, data, "train"), sources.frame.frames, data)
    return data, sources, tset


# ---------------------------------------------------------------------------------------------------------- loop
def _one_thread(_):
    torch.set_num_threads(1)


def train(config: dict, out: Path, device: torch.device, workers: int = 6, updates: int | None = None, log=print):
    """Train (or resume) the network of ``config`` (a loaded ``configs/model`` file, ``${VAR}`` expanded) into ``out``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t = TrainingConfig(**{**config.get("training", {}), **({"updates": updates} if updates else {})})
    data, sources, tset = setup(config)
    nc = network_config(config, tset)
    val = recordings(config, data, "val") if config.get("validate", True) else []
    seed_all(t.seed)
    model = ObservationNetwork(nc).to(device)
    optimizer, scheduler = make_optimizer(model, t)
    last = out / "last.pt"
    done = 0
    if last.exists():
        s = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(s["state_dict"])
        optimizer.load_state_dict(s["optimizer"])
        scheduler.load_state_dict(s["scheduler"])
        done = int(s["update"])
        random.setstate(s["rng"]["python"])
        np.random.set_state(s["rng"]["numpy"])
        torch.set_rng_state(s["rng"]["torch"])
        if torch.cuda.is_available() and s["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state(s["rng"]["cuda"])
    (out / "training.json").write_text(json.dumps({"dataset": config["dataset"], "split": config["split"], "network": nc.to_dict(),
                                                    "training": asdict(t), "train_recordings": [s.recording for s in tset.streams],
                                                    "val_recordings": val, "parameters": parameter_counts(model),
                                                    "classes": tset.classes, "label_names": tset.label_names}, indent=1))
    clips = Clips(tset.streams, sources, t.clip_len, nc.components, nc.configuration_classes > 0)
    plan = ClipPlan([s.frames for s in tset.streams], t.eval_every, t.batch_clips, t.clip_len, t.seed, t.speed_range,
                    done // t.eval_every, math.ceil(t.updates / t.eval_every))
    loader = DataLoader(clips, batch_size=None, sampler=plan, num_workers=workers, pin_memory=device.type == "cuda",
                        prefetch_factor=2 if workers else None, persistent_workers=False,
                        worker_init_fn=_one_thread if workers else None)
    stream = batches(loader, t.batch_clips)
    weights = tset.phase_weights()
    started = time.monotonic()
    while done < t.updates:
        block = min(t.eval_every, t.updates - done)
        totals = {}
        for _ in range(block):
            row = optimizer_step(model, next(stream), optimizer, scheduler, device, t, weights)
            done += 1
            for k, v in row.items():
                totals[k] = totals.get(k, 0.) + v / block
            with open(out / "step_losses.jsonl", "a") as f:
                f.write(json.dumps({"update": done, "loss": row["loss"], "grad_norm": row["grad_norm"], "lr": row["lr"]}) + "\n")
        CK.save(out / "weights" / f"weights_{done:05d}.pt", model, done, tset.classes)
        rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
               torch.cuda.get_rng_state() if torch.cuda.is_available() else None)
        if val:
            dest = out / "val" / f"u{done:05d}"
            for r in val:
                x, held = sources.recording(r)
                obs, hands = EX.predict(model, torch.from_numpy(x), held, device)
                EX.write(dest, r, obs, hands)
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        if rng[3] is not None:
            torch.cuda.set_rng_state(rng[3])
        entry = {"update": done, "hours": (time.monotonic() - started) / 3600, **totals}
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")
        log(json.dumps(entry))
        tmp = last.with_suffix(".tmp")
        torch.save({"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "update": done, "rng": {"python": rng[0], "numpy": rng[1], "torch": rng[2], "cuda": rng[3]}}, tmp)
        tmp.replace(last)
    return model


# ---------------------------------------------------------------------------------------------------------- checkpoint rule
FLOORS = {"impact": {"mF1": 0.3, "trF1": 2.0, "stepF1": 0.010, "delay_s": 0.4},
          "industreal": {"mF1": 0.5, "trF1": 2.0, "stepF1": 0.030, "delay_s": 1.5},
          "captaincook4d": {"F1@50": 0.5, "Edit": 0.5, "Acc": 0.5}}
SIGNS = {"impact": {"mF1": 1, "trF1": 1, "stepF1": 1, "delay_s": -1}, "industreal": {"mF1": 1, "trF1": 1, "stepF1": 1, "delay_s": -1},
         "captaincook4d": {"F1@50": 1, "Edit": 1, "Acc": 1}}


def checkpoint_rule(metrics: dict, dataset: str) -> dict:
    """Choice among the candidate checkpoints from their decoded validation metrics ({update: {metric: value}}; mF1 and
    trF1 in %, stepF1 in [0, 1], delay in s; CaptainCook4D F1@50, Edit, Acc in %). Score = sum over the metrics of
    sign x (m - mean) / max(std, floor) across the candidates; the latest checkpoint within 0.5 of the best score."""
    import statistics as st
    upd = sorted(int(u) for u in metrics)
    floor, sign = FLOORS[dataset], SIGNS[dataset]
    rows = {u: metrics[u] if u in metrics else metrics[str(u)] for u in upd}
    sigma = {m: max(st.pstdev([rows[u][m] for u in upd]), floor[m]) for m in sign}
    mean = {m: st.mean([rows[u][m] for u in upd]) for m in sign}
    score = {u: sum(sign[m] * (rows[u][m] - mean[m]) / sigma[m] for m in sign) for u in upd}
    best = max(score, key=lambda u: (round(score[u], 6), u))
    tied = [u for u in upd if score[best] - score[u] < 0.5]
    return {"selected": max(tied), "argmax": best, "tied": tied, "score": score, "sigma": sigma}
