"""Query pooling: three learned queries (left hand, right hand, context) attend to the tokens of all sources.

Every source has its own LayerNorm (or none), key projection (to ``key_dim``) and value projection (to ``hidden_dim``);
its keys carry a per-token position embedding and a source embedding. One softmax runs over the tokens of all
sources. It is evaluated per source and merged by log-sum-exp, which lets a held source be evaluated once per sample
and gathered to the frames that hold it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

ROW_CHUNK = 8192


@dataclass
class HeldTokens:
    """Samples of a held source for a batch of clips.

    samples (S, n, d): the samples used by the clips, concatenated; row (B * T,): the sample held by every frame;
    clip (S,): the clip of every sample; sizes: samples per clip.
    """
    samples: Tensor
    row: Tensor
    clip: Tensor
    sizes: list

    @staticmethod
    def from_clips(samples, index: Tensor) -> "HeldTokens":
        """samples: one (U_b, n, d) tensor per clip (or one tensor for one clip); index (B, T) or (T,): position of
        the held sample of every frame within its clip's samples."""
        if torch.is_tensor(samples):
            samples = [samples]
        if index.ndim == 1:
            index = index[None]
        sizes = [int(x.shape[0]) for x in samples]
        if len(sizes) != index.shape[0]:
            raise ValueError("one sample set per clip")
        if any(int(index[b].max()) >= sizes[b] or int(index[b].min()) < 0 for b in range(len(sizes))):
            raise ValueError("hold index out of range")
        offset = torch.tensor([0] + sizes[:-1], dtype=torch.long).cumsum(0)
        return HeldTokens(torch.cat(list(samples)), (index.long() + offset[:, None]).reshape(-1),
                          torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes)), sizes)

    def to(self, device) -> "HeldTokens":
        """Copy to a device."""
        return HeldTokens(self.samples.to(device, non_blocking=True), self.row.to(device), self.clip.to(device), self.sizes)


def sample_token_keep(batch: int, tokens: int, drop: float, min_kept: int, device) -> Tensor:
    """(B, N) keep mask: every token is dropped with probability ``drop``; the ``min_kept`` tokens with the highest
    scores are always kept."""
    scores = torch.rand(batch, tokens, device=device)
    keep = scores >= drop
    keep.scatter_(1, scores.topk(min_kept, dim=1).indices, True)
    return keep


def _perturb(x: Tensor, scale: Tensor | None, mask: Tensor | None, seed: int) -> Tensor:
    if scale is not None:
        g = torch.Generator(device=x.device).manual_seed(int(seed))
        x = x + torch.randn(x.shape, generator=g, device=x.device, dtype=x.dtype) * scale[:, None, None].to(x.dtype)
    if mask is not None:
        x = x * mask[:, None, :].to(x.dtype)
    return x


def autocast_on(device: torch.device) -> bool:
    """Whether autocast is active for the device (API differs across PyTorch versions)."""
    try:
        return torch.is_autocast_enabled(device.type)
    except TypeError:                                   # torch < 2.4
        return torch.is_autocast_enabled() if device.type == "cuda" else torch.is_autocast_cpu_enabled()


class QueryPooling(nn.Module):
    """Attention pooling of the tokens of all sources with three learned queries (left hand, right hand, object).

    Every source has its own key and value projections (and a LayerNorm where configured); tokens carry a learned
    position embedding and, with several sources, a source embedding. Held sources are evaluated in chunks of
    ``held_chunk`` samples and expanded to the frames that hold them.
    """

    def __init__(self, sources, hidden_dim: int, key_dim: int, held_chunk: int = 1024):
        super().__init__()
        self.tokens = [int(s.tokens) for s in sources]
        self.held_chunk = int(held_chunk)
        self.norms = nn.ModuleList([nn.LayerNorm(s.dim) if s.layernorm else nn.Identity() for s in sources])
        self.keys = nn.ModuleList([nn.Linear(s.dim, key_dim) for s in sources])
        self.values = nn.ModuleList([nn.Linear(s.dim, hidden_dim) for s in sources])
        self.position = nn.Parameter(torch.zeros(sum(self.tokens), key_dim))
        self.source_embedding = nn.Parameter(torch.zeros(len(sources), key_dim)) if len(sources) > 1 else None
        self.queries = nn.Parameter(torch.randn(3, key_dim) / math.sqrt(key_dim))
        self.offsets = [0]
        for n in self.tokens:
            self.offsets.append(self.offsets[-1] + n)

    def _embedding(self, i: int) -> Tensor:
        e = self.position[self.offsets[i]:self.offsets[i + 1]]
        return e if self.source_embedding is None else e + self.source_embedding[i]

    def _terms(self, i: int, x: Tensor, keep: Tensor | None, scale=None, mask=None, seed: int = 0):
        """Per source: running max m, normaliser Z and unnormalised pooled values N of the three queries."""
        h = self.norms[i](_perturb(x, scale, mask, seed))
        k = self.keys[i](h)
        k = k + self._embedding(i).to(k.dtype)
        v = self.values[i](h)
        logits = torch.einsum("qk,snk->sqn", self.queries.to(k.dtype), k).float() * k.size(-1) ** -0.5
        if keep is not None:
            logits = logits.masked_fill(~keep[:, None, :], float("-inf"))
        m = logits.amax(-1)
        empty = torch.isinf(m)
        m = torch.where(empty, torch.zeros_like(m), m)
        e = torch.exp(logits - m[..., None])
        return torch.where(empty, torch.full_like(m, -1e30), m), e.sum(-1), torch.einsum("sqn,snd->sqd", e, v.float())

    def forward(self, frames: Tensor, held: list, keep: Tensor | None = None, frame_keep: Tensor | None = None,
                held_reg: list | None = None, seed: int = 0):
        """frames (R, n_0, d_0): per-frame tokens of the first source, R = B * T rows; held: one ``HeldTokens`` per
        further source; frame_keep (R, n_0) and keep_i (S_i, n_i) token masks; held_reg: per held source
        {"scale": (S_i,), "mask": (S_i, d_i)} (training). Returns hands (R, 2, D) and context (R, D)."""
        parts = []
        if frames.numel() < 2 ** 31:
            parts.append(self._terms(0, frames, frame_keep))
        else:
            chunks = [self._terms(0, frames[j:j + ROW_CHUNK], None if frame_keep is None else frame_keep[j:j + ROW_CHUNK])
                      for j in range(0, frames.size(0), ROW_CHUNK)]
            parts.append(tuple(torch.cat([c[k] for c in chunks]) for k in range(3)))
        for i, h in enumerate(held, start=1):
            reg = (held_reg or [{}] * len(held))[i - 1]
            ki, scale, mask = (keep[i - 1] if keep is not None else None), reg.get("scale"), reg.get("mask")
            ms, zs, ns = [], [], []
            for j in range(0, h.samples.size(0), self.held_chunk):
                sl = slice(j, min(h.samples.size(0), j + self.held_chunk))
                args = (i, h.samples[sl], None if ki is None else ki[sl], None if scale is None else scale[sl],
                        None if mask is None else mask[sl], seed * 100003 + j + 7 * i)
                out = checkpoint(self._terms, *args, use_reentrant=False) if torch.is_grad_enabled() else self._terms(*args)
                ms.append(out[0])
                zs.append(out[1])
                ns.append(out[2])
            parts.append((torch.cat(ms)[h.row], torch.cat(zs)[h.row], torch.cat(ns)[h.row]))
        top = torch.stack([p[0] for p in parts]).amax(0)
        w = [torch.exp(p[0] - top) for p in parts]
        den = sum(wi * p[1] for wi, p in zip(w, parts))
        pooled = sum(wi[..., None] * p[2] for wi, p in zip(w, parts)) / den[..., None]
        pooled = pooled.to(torch.bfloat16 if autocast_on(frames.device) else torch.float32)
        return pooled[:, :2], pooled[:, 2]
