"""Training objective of the observation network.

total = label loss (mean over stages of [per-hand CE with label smoothing + w_s x truncated smoothing MSE])
      + phase loss (class-weighted phase CE + w_s x smoothing MSE + masked error-type BCE)
      + w_comp x per-component CE + w_conf x configuration CE (IMPACT).
Targets use IGNORE where a label does not exist; a term without targets contributes zero.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .config import PHASES, VALUES, NetworkConfig
from .model import NetworkOutput

IGNORE = -100


def _smoothing(logp: Tensor, clip: float) -> Tensor:
    """Truncated MSE of consecutive log-probabilities (MS-TCN); the earlier frame is detached."""
    return (logp[..., 1:] - logp[..., :-1].detach()).pow(2).clamp(max=clip).mean()


def label_stage_loss(logits: Tensor, targets: Tensor, c: NetworkConfig):
    """logits (2B, A, T), targets (2B, T). CE averaged over the hands that have targets in the batch."""
    pairs, classes, frames = logits.shape
    per_hand = logits.float().view(pairs // 2, 2, classes, frames)
    tg = targets.view(pairs // 2, 2, frames)
    hands = []
    for hand in range(2):
        t = tg[:, hand].reshape(-1)
        if bool((t != IGNORE).any()):
            lg = per_hand[:, hand].permute(0, 2, 1).reshape(-1, classes)
            hands.append(F.cross_entropy(lg, t, ignore_index=IGNORE, label_smoothing=c.label_smoothing))
    logp = F.log_softmax(logits.float(), dim=1)
    ce = torch.stack(hands).mean() if hands else logp.sum() * 0
    return ce, _smoothing(logp, c.smoothing_clip)


def label_loss(stages: list, targets: Tensor, c: NetworkConfig):
    """stages: (2B, A, T) logits per stage; targets (B, T, 2)."""
    rows = targets.permute(0, 2, 1).reshape(-1, targets.size(1))
    total, terms = 0., {}
    for s, logits in enumerate(stages):
        ce, smooth = label_stage_loss(logits, rows, c)
        terms[f"label_ce_{s}"], terms[f"label_smooth_{s}"] = float(ce), float(smooth)
        total = total + ce + c.smoothing_weight * smooth
    return total / len(stages), terms


def phase_loss(phase: Tensor, targets: Tensor, errors: Tensor, error_mask: Tensor, class_weights: Tensor, c: NetworkConfig):
    """phase (2B, 9, T) logits; targets (B, T, 2) phase class; errors (B, T, 2, 6) error-type targets; error_mask
    (B, T, 2); class_weights (2, 3) per hand. The weighted CE is sum(w_y * nll) / sum(w_y) over labelled frames."""
    b = targets.size(0)
    o = phase.float().view(b, 2, phase.size(1), -1)
    w = torch.nan_to_num(class_weights.to(o.device), nan=0.0, posinf=0.0)
    logits = o[:, :, :PHASES]
    hands = [h for h in range(2) if bool((targets[:, :, h] != IGNORE).any())]

    def weighted_ce(lg, tg, wh):
        """Class-weighted cross-entropy of logits (B, 3, T) against targets (B, T), ignoring IGNORE frames."""
        lp = F.log_softmax(lg, 1)
        valid = (tg != IGNORE).to(lp.dtype)
        onehot = F.one_hot(tg.clamp(min=0), lg.size(1)).permute(0, 2, 1).to(lp.dtype)
        nll = -(lp * onehot).sum(1)
        ww = (wh[None, :, None].to(lp.dtype) * onehot).sum(1) * valid
        return (nll * ww).sum() / ww.sum()

    ce = sum(weighted_ce(logits[:, h], targets[:, :, h], w[h]) for h in hands) / max(len(hands), 1) if hands else o.sum() * 0
    smooth = _smoothing(F.log_softmax(logits, 2), c.smoothing_clip)
    a = o[:, :, PHASES:].permute(0, 3, 1, 2)
    m = error_mask[..., None].expand_as(a)
    bce = (F.binary_cross_entropy_with_logits(a, errors, reduction="none") * m).sum() / m.sum().clamp(min=1)
    return ce + c.smoothing_weight * smooth + bce, {"phase_ce": float(ce), "error_bce": float(bce)}


def component_loss(logits: Tensor, targets: Tensor, components: int):
    """logits (B, J * 3, T); targets (B, T, J) class = value + 1."""
    b, _, t = logits.shape
    lg = logits.float().view(b, components, VALUES, t).permute(0, 3, 1, 2).reshape(-1, VALUES)
    tg = targets.reshape(-1)
    if not bool((tg != IGNORE).any()):
        return lg.sum() * 0, {"component_ce": 0.0}
    ce = F.cross_entropy(lg, tg, ignore_index=IGNORE)
    return ce, {"component_ce": float(ce)}


def configuration_loss(logits: Tensor, targets: Tensor):
    """logits (B, C, T); targets (B, T) class of the frame's configuration (never the null class)."""
    b, n, t = logits.shape
    lg = logits.float().permute(0, 2, 1).reshape(-1, n)
    tg = targets.reshape(-1)
    if not bool((tg != IGNORE).any()):
        return lg.sum() * 0, {"configuration_ce": 0.0}
    ce = F.cross_entropy(lg, tg, ignore_index=IGNORE)
    return ce, {"configuration_ce": float(ce)}


def objective(out: NetworkOutput, batch: dict, class_weights: Tensor, c: NetworkConfig, label_loss_value=None):
    """Total loss of one micro-batch. ``batch``: labels (B, T, 2), phase (B, T, 2), errors (B, T, 2, 6),
    error_mask (B, T, 2), components (B, T, J), configuration (B, T) (IMPACT). ``label_loss_value``: the label loss
    if already computed (under autocast)."""
    loss, terms = label_loss_value if label_loss_value is not None else label_loss(out.labels, batch["labels"], c)
    ploss, pterms = phase_loss(out.phase, batch["phase"].long(), batch["errors"].float(), batch["error_mask"].float(),
                               class_weights, c)
    closs, cterms = component_loss(out.components, batch["components"], c.components)
    loss = loss + ploss + c.component_loss_weight * closs
    kterms = {}
    if out.configuration is not None:
        kloss, kterms = configuration_loss(out.configuration, batch["configuration"])
        loss = loss + c.configuration_loss_weight * kloss
    return loss, {**terms, **pterms, **cterms, **kterms}
