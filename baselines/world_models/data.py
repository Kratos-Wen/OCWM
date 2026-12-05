"""Inputs of the adapted world models (IMPACT, front view).

Per stream: pooled V-JEPA 2.1 features (<stream>.npy, (frames, 1664) float32, read as float16), averaged over bins of 10 frames
(bin 0 = frame 0, bin b = frames 10b - 9 .. 10b); the per-hand action distribution of every bin (training: bin mean of the one-hot
annotated actions of both hands, groundTruth_TAS-BL / TAS-BR of the benchmark; validation / test: the action posteriors of the
hand heads of the observation network, (bins, 2, 138)); training state targets: bin mean of the one-hot component values of
the state track (streams with a state annotation only).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from models import FEATURE_DIM, N_ACTIONS, N_COMPONENTS

BIN = 10


def n_bins(n: int) -> int:
    """Number of bins of ``n`` frames."""
    return (n + BIN - 1) // BIN


def bin_mean(x: torch.Tensor) -> torch.Tensor:
    """Mean over bins of 10 frames (bin 0 = frame 0)."""
    nb = n_bins(x.shape[0])
    if nb == 1:
        return x[:1]
    rest = x[1:1 + BIN * (nb - 1)].reshape(nb - 1, BIN, *x.shape[1:]).mean(1)
    return torch.cat([x[:1], rest], 0)


def features(root: Path, v: str) -> torch.Tensor:
    """(frames, 1664) pooled features of a stream as float16."""
    a = np.load(root / f"{v}.npy", mmap_mode="r")
    if a.ndim != 2 or a.shape[1] != FEATURE_DIM:
        raise ValueError(f"{v}: feature shape {a.shape}")
    return torch.from_numpy(np.ascontiguousarray(a).astype(np.float16))


def read_mapping(path: Path) -> dict:
    """{class name: id} of a mapping file."""
    names = [line.split(maxsplit=1)[1].strip() for line in path.read_text().splitlines() if line.strip()]
    return {n: i for i, n in enumerate(names)}


def action_labels(benchmark: Path, v: str, n: int, lut: dict) -> torch.Tensor:
    """(n, 2) annotated action ids of the left and right hand."""
    y = np.stack([[lut[t] for t in (benchmark / "TAS" / f"groundTruth_TAS-B{h}" / f"{v}.txt").read_text().split()] for h in "LR"], 1)
    if y.shape != (n, 2):
        raise ValueError(f"{v}: action labels {y.shape} for {n} frames")
    return torch.from_numpy(y.astype(np.int64))


def action_posteriors(root: Path, v: str, key: str, nb: int) -> torch.Tensor:
    """(bins, 2 x 138) action posteriors of both hands of a stream."""
    with np.load(root / f"{v}.npz") as z:
        a = z[key].astype(np.float32)
    if len(a) != nb:
        raise ValueError(f"{v}: {len(a)} posterior bins for {nb} feature bins")
    return torch.from_numpy(a.reshape(len(a), -1))


class TrainStore:
    """Bin features, bin action distributions and soft state targets of the training streams on one device."""

    def __init__(self, streams, feature_root: Path, benchmark: Path, state_of, device):
        lut = read_mapping(benchmark / "TAS" / "mapping_TAS-B.txt")
        self.streams, self.dev = list(streams), device
        self.Z, self.A, self.S = {}, {}, {}
        for v in self.streams:
            x = features(feature_root, v).to(device)
            y = action_labels(benchmark, v, len(x), lut).to(device)
            self.Z[v] = bin_mean(x.float()).half()
            self.A[v] = bin_mean(torch.nn.functional.one_hot(y.clamp(0, N_ACTIONS - 1), N_ACTIONS).float()).reshape(-1, 2 * N_ACTIONS).half()
            st = state_of(v, len(x))
            if st is not None:
                oh = torch.nn.functional.one_hot(torch.from_numpy(st.astype(np.int64) + 1).to(device), 3).float()
                self.S[v] = bin_mean(oh).half()
        self.nb = np.array([len(self.Z[v]) for v in self.streams])

    def standardiser(self):
        """(mean, standard deviation) of the bin features over the training streams."""
        s = torch.zeros(FEATURE_DIM, dtype=torch.float64, device=self.dev)
        s2, n = torch.zeros_like(s), 0
        for z in self.Z.values():
            z = z.double()
            s, s2, n = s + z.sum(0), s2 + (z * z).sum(0), n + len(z)
        mu = s / n
        return mu.float(), (s2 / n - mu * mu).clamp_min(1e-8).sqrt().clamp_min(1e-3).float()

    def batch(self, rng, B, L, anchored_p, mu, sd):
        """Random crops of B streams (drawn in proportion to their length) of L bins; with probability anchored_p a crop starts at 0."""
        ids = rng.choice(len(self.streams), B, p=self.nb / self.nb.sum())
        z = torch.zeros(B, L, FEATURE_DIM, device=self.dev)
        a = torch.zeros(B, L, 2 * N_ACTIONS, device=self.dev)
        valid = torch.zeros(B, L, dtype=torch.bool, device=self.dev)
        st = torch.zeros(B, L, N_COMPONENTS, 3, device=self.dev)
        sm = torch.zeros(B, L, dtype=torch.bool, device=self.dev)
        for r, i in enumerate(ids):
            v = self.streams[i]
            nb = len(self.Z[v])
            b0 = 0 if (nb <= L or rng.random() < anchored_p) else int(rng.integers(0, nb - L + 1))
            m = min(L, nb - b0)
            z[r, :m] = (self.Z[v][b0:b0 + m].float() - mu) / sd
            a[r, :m] = self.A[v][b0:b0 + m].float()
            valid[r, :m] = True
            if v in self.S:
                st[r, :m], sm[r, :m] = self.S[v][b0:b0 + m].float(), True
        return z, a, valid, st, sm
