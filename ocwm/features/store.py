"""Readers of the cached encoder tokens.

Per-frame source (V-JEPA 2.1): ``<recording>.npz`` with the stored member ``dense_features`` (T_native, 16, 1664)
float16, memory-mapped; feature frame i of a recording read with stride s is native frame i * s + s - 1 (the causal
endpoint of the i-th chunk of s frames; s = 1 on IMPACT and IndustReal, 3 on CaptainCook4D).

Held source (DINOv3): ``<recording>.npy`` (N, 9, 16, 1024) float16 with ``<recording>.meta.json`` recording the native
frame of every sample (``frame_indices``) and the native frame count (``clock_frames``). Native frame t holds the
latest sample at or before t.

Paths are patterns with ``{recording}``.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np

_LOCAL_HEADER = struct.Struct("<IHHHHHIIIHH")


def npz_member(path, key: str) -> np.ndarray:
    """Memory map of an uncompressed member of an ``.npz`` archive (``numpy.savez``)."""
    path = Path(path)
    with ZipFile(path) as z:
        info = z.getinfo(f"{key}.npy")
        if info.compress_type != ZIP_STORED:
            with np.load(path) as f:
                return np.asarray(f[key])
        start = int(info.header_offset)
    with path.open("rb") as f:
        f.seek(start)
        head = _LOCAL_HEADER.unpack(f.read(_LOCAL_HEADER.size))
        f.seek(head[-2] + head[-1], 1)
        version = np.lib.format.read_magic(f)
        shape, fortran, dtype = np.lib.format._read_array_header(f, version)
        offset = f.tell()
    return np.memmap(path, mode="r", dtype=dtype, offset=offset, shape=shape, order="F" if fortran else "C")


def sample_frames(clock_frames: int, clock_fps: float, sample_fps: float) -> np.ndarray:
    """Native frames of the held samples: sample k at frame floor(k * clock_fps / sample_fps)."""
    r = clock_fps / sample_fps
    n = int(math.floor((clock_frames - 1) / r + 1e-9)) + 1
    f = np.floor(np.arange(n) * r + 1e-9).astype(np.int64)
    return f[f < clock_frames]


class FrameTokens:
    """Per-frame tokens read with a stride."""

    def __init__(self, pattern: str, stride: int = 1, key: str = "dense_features"):
        self.pattern, self.stride, self.key = pattern, int(stride), key
        self._mm = {}

    def native(self, recording: str) -> np.ndarray:
        """Memory map of the native per-frame tokens (T_native, n, d) of a recording."""
        m = self._mm.get(recording)
        if m is None:
            m = self._mm[recording] = npz_member(self.pattern.format(recording=recording), self.key)
        return m

    def native_frames(self, recording: str) -> int:
        """Number of native frames of a recording."""
        return int(self.native(recording).shape[0])

    def frames(self, recording: str) -> int:
        """Number of feature frames of a recording (native frames // stride)."""
        return self.native_frames(recording) // self.stride

    def clock(self, idx) -> np.ndarray:
        """Native frames of feature frames ``idx``."""
        idx = np.asarray(idx, np.int64)
        return idx * self.stride + self.stride - 1

    def read(self, recording: str, idx) -> np.ndarray:
        """Tokens (len(idx), n, d) of the feature frames ``idx`` of a recording."""
        idx = np.asarray(idx, np.int64)
        if idx.ndim != 1 or not len(idx) or idx.min() < 0 or idx.max() >= self.frames(recording):
            raise ValueError("feature frames out of range")
        nat = self.clock(idx)
        mm = self.native(recording)
        lo, hi = int(nat.min()), int(nat.max()) + 1
        if self.stride == 1 and len(idx) == hi - lo and np.array_equal(nat, np.arange(lo, hi)):
            return np.array(mm[lo:hi])
        return np.array(mm[nat])

    def full(self, recording: str) -> np.ndarray:
        """Tokens of every feature frame of a recording."""
        return self.read(recording, np.arange(self.frames(recording)))


class HeldTokensStore:
    """Sparse samples held causally on the native clock."""

    def __init__(self, pattern: str, meta_pattern: str, tokens: int, dim: int):
        self.pattern, self.meta_pattern, self.tokens, self.dim = pattern, meta_pattern, int(tokens), int(dim)
        self._mm, self._frames = {}, {}

    def samples(self, recording: str) -> np.ndarray:
        """Memory map of the held samples (S, ...) of a recording, checked against the source's token geometry."""
        m = self._mm.get(recording)
        if m is None:
            m = np.load(self.pattern.format(recording=recording), mmap_mode="r")
            if int(np.prod(m.shape[1:])) != self.tokens * self.dim:
                raise ValueError(f"{recording}: sample size {m.shape[1:]} != {self.tokens} x {self.dim}")
            self._mm[recording] = m
        return m

    def sample_frames(self, recording: str, clock_frames: int) -> np.ndarray:
        """Native frame of every held sample (from the metadata), checked against the recording's clock."""
        f = self._frames.get(recording)
        if f is None:
            meta = json.loads(Path(self.meta_pattern.format(recording=recording)).read_text())
            if int(meta["clock_frames"]) != clock_frames:
                raise ValueError(f"{recording}: held source on {meta['clock_frames']} native frames, features on {clock_frames}")
            f = np.asarray(meta["frame_indices"], np.int64) if "frame_indices" in meta else \
                sample_frames(clock_frames, float(meta["clock_fps"]), float(meta["sample_fps"]))
            if len(f) == 0 or f[0] != 0 or np.any(np.diff(f) <= 0) or f[-1] >= clock_frames:
                raise ValueError(f"{recording}: invalid sample frames")
            if len(f) != self.samples(recording).shape[0]:
                raise ValueError(f"{recording}: {self.samples(recording).shape[0]} samples, {len(f)} sample frames")
            self._frames[recording] = f
        return f

    def hold(self, recording: str, clock_frames: int, native) -> np.ndarray:
        """Sample held by each native frame (the latest sample at or before it)."""
        return np.searchsorted(self.sample_frames(recording, clock_frames), np.asarray(native, np.int64), side="right") - 1

    def clip(self, recording: str, clock_frames: int, native):
        """(samples covering the frames (U, n, d), index of every frame into them)."""
        u = self.hold(recording, clock_frames, native)
        u0, u1 = int(u.min()), int(u.max())
        x = np.array(self.samples(recording)[u0:u1 + 1]).reshape(-1, self.tokens, self.dim)
        return x, u - u0

    def full(self, recording: str, clock_frames: int, native):
        """(all samples (S, n, d), hold index of every native frame in ``native``)."""
        x = self.samples(recording)
        return np.array(x).reshape(len(x), self.tokens, self.dim), self.hold(recording, clock_frames, native)


class Sources:
    """The per-frame source and the held sources of one dataset."""

    def __init__(self, frame: FrameTokens, held: list):
        self.frame, self.held = frame, list(held)

    @staticmethod
    def from_config(c: dict, network_sources) -> "Sources":
        """c: {"vjepa2_1": {"path", "stride"}, "dinov3": {"path", "meta"}}, keyed by source name."""
        first = network_sources[0]
        frame = FrameTokens(c[first.name]["path"], int(c[first.name].get("stride", 1)))
        held = [HeldTokensStore(c[s.name]["path"], c[s.name]["meta"], s.tokens, s.dim) for s in network_sources[1:]]
        return Sources(frame, held)

    def recording(self, recording: str):
        """All inputs of a recording: frames (T, n, d) float16 and per held source (samples, hold index (T,))."""
        x = self.frame.full(recording)
        native = self.frame.clock(np.arange(len(x)))
        T = self.frame.native_frames(recording)
        return x, [h.full(recording, T, native) for h in self.held]
