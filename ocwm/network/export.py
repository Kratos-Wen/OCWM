"""Per-recording outputs of the observation network, on the bin clock of the decoder.

Bin b covers feature frames [max(0, 10b - 9), 10b] (trailing, bin 0 = frame 0). ``observations/<recording>.npz``:

  config_prob     (n_bins, C)       bin-mean classifier posteriors read by the observation potential:
                                    IMPACT: the configuration classifier (float32, accumulated in float64);
                                    IndustReal, CaptainCook4D: the label head of the first hand stream (float16,
                                    accumulated in float32)
  frames          ()                feature frames of the recording
  label_prob      (n_bins, 2, A)    bin-mean posteriors of the per-hand label heads (float16)
  label_ids       (frames, 2)       per-frame argmax of the label heads (int16)
  phase_logits    (frames, 2, 9)    per hand: phase logits, then error-type logits (float32)
  component_prob  (n_bins, J, 3)    bin-mean per-component posteriors (float32, accumulated in float64)

``hand_features/<recording>.npz``: ``hands`` (n_bins, 2, 256) bin-mean hand-query features z (float16), ``frames``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import VALUES
from .model import ObservationNetwork
from .pooling import HeldTokens

BIN = 10


def bins(frames: int) -> int:
    """Number of bins of a recording with ``frames`` feature frames."""
    return (frames + BIN - 1) // BIN


def bin_mean_float32(x: torch.Tensor, frames: int) -> torch.Tensor:
    """(T, ...) -> (n_bins, ...), cumulative sums in float32."""
    cs = torch.cat((torch.zeros_like(x[:1]), x.float().cumsum(0)), dim=0)
    g = torch.arange(bins(frames), device=x.device) * BIN
    lo, hi = (g - BIN + 1).clamp(min=0), g.clamp(max=frames - 1)
    return (cs[hi + 1] - cs[lo]) / (hi - lo + 1).float().view(-1, *([1] * (x.dim() - 1)))


def bin_mean_float64(x, frames: int) -> np.ndarray:
    """(T, ...) -> (n_bins, ...), cumulative sums in float64."""
    x = np.asarray(x, np.float64)
    cs = np.concatenate([np.zeros_like(x[:1]), np.cumsum(x, 0)])
    g = np.arange(bins(frames)) * BIN
    lo, hi = np.clip(g - BIN + 1, 0, None), np.minimum(g, frames - 1)
    return (cs[hi + 1] - cs[lo]) / (hi - lo + 1).reshape(-1, *([1] * (x.ndim - 1)))


@torch.inference_mode()
def predict(model: ObservationNetwork, frames: torch.Tensor, held: list, device) -> tuple[dict, dict]:
    """One recording in fp32. frames (T, n_0, d_0); held: per held source (samples (S, n, d), hold index (T,)).
    Returns (observations, hand features) as numpy arrays."""
    model.eval()
    n = int(frames.shape[0])
    x = frames.to(device).float()
    hs = [HeldTokens.from_clips(torch.as_tensor(s), torch.as_tensor(i)).to(device) for s, i in held]
    out = model(x, hs)
    prob = F.log_softmax(out.labels[-1].float(), dim=1).exp().permute(2, 0, 1).cpu()          # (T, 2, A)
    label_bins = bin_mean_float32(prob, n).half().numpy()
    c = model.config
    comp = out.components.detach().float()
    comp = comp.view(1, c.components, VALUES, n).permute(0, 3, 1, 2).softmax(-1)[0]           # (T, J, 3)
    obs = {"frames": np.array(n), "label_prob": label_bins, "label_ids": prob.argmax(-1).to(torch.int16).numpy(),
           "phase_logits": out.phase.detach().float().permute(2, 0, 1).cpu().numpy().astype(np.float32),
           "component_prob": bin_mean_float64(comp.double().cpu().numpy(), n).astype(np.float32)}
    if out.configuration is not None:
        q = out.configuration.detach().float().permute(0, 2, 1).softmax(-1)[0]                 # (T, C)
        obs["config_prob"] = bin_mean_float64(q.double().cpu().numpy(), n).astype(np.float32)
    else:
        obs["config_prob"] = label_bins[:, 0]
    hands = {"hands": bin_mean_float32(out.hands.float().cpu(), n).half().numpy(), "frames": np.array(n)}
    return obs, hands


def write(out_dir, recording: str, observations: dict, hands: dict):
    """Write ``observations/<recording>.npz`` and ``hand_features/<recording>.npz`` under ``out_dir``."""
    out_dir = Path(out_dir)
    for sub, arrays in (("observations", observations), ("hand_features", hands)):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
        np.savez(out_dir / sub / f"{recording}.npz", **arrays)
