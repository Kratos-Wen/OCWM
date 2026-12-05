"""V-JEPA 2.1 ViT-G/16 tokens of every frame, from the causal window of the 64 frames up to it.

The window of frame t is frames t-63 .. t (frames before the start repeat frame 0). Frames are resized to 384 x 384
(bilinear, aspect not kept), normalised with the ImageNet statistics and encoded (bf16 autocast on GPU) as a
(3, 64, 384, 384) clip; the tokens of the last temporal slot (tubelet 2) form a 24 x 24 grid that is average-pooled
to 4 x 4. The mean of the 24 x 24 tokens is stored as well.

Output: ``<recording>.npz`` with ``dense_features`` (T, 16, 1664) float16 (written uncompressed, read memory-mapped),
``<recording>.pooled.npy`` (T, 1664) float32 and ``<recording>.meta.json`` (``source_frames``).
Code and weights are the official ones (https://github.com/facebookresearch/vjepa2; checkpoint
``vjepa2_1_vitG_384.pt``, https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitG_384.pt).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .video import VideoFrames

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
CLIP_FRAMES = 64
IMAGE_SIZE = 384
PATCH = 16
GRID = 4
DIM = 1664


def load(repo: str, checkpoint: str, device) -> torch.nn.Module:
    """Encoder of the official hub entry ``vjepa2_1_vit_gigantic_384`` with the ``target_encoder`` weights of a local
    checkpoint (the checkpoint's absolute position embedding is unused: the encoder uses RoPE)."""
    encoder, _ = torch.hub.load(repo, "vjepa2_1_vit_gigantic_384", source="local", pretrained=False)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    state = {k.replace("module.", "").replace("backbone.", ""): v for k, v in payload["target_encoder"].items()}
    missing, unexpected = encoder.load_state_dict(state, strict=False)
    if [k for k in missing if "pos_embed" not in k] or [k for k in unexpected if "pos_embed" not in k]:
        raise RuntimeError(f"V-JEPA 2.1 weights do not match: missing {missing[:5]}, unexpected {unexpected[:5]}")
    if int(encoder.embed_dim) != DIM:
        raise RuntimeError(f"expected the 1664-d ViT-G/16 encoder, got {encoder.embed_dim}")
    del payload
    return encoder.eval().to(device)


def window(t: int) -> list:
    """The causal window ending at frame ``t``: ``CLIP_FRAMES`` frame indices, the first ones clamped to frame 0."""
    return [max(0, t - CLIP_FRAMES + 1 + k) for k in range(CLIP_FRAMES)]


def preprocess(frames: torch.Tensor) -> torch.Tensor:
    """(N, H, W, 3) uint8 -> (N, 3, 384, 384) normalised."""
    x = frames.to(torch.float32).permute(0, 3, 1, 2) / 255.0
    x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    return (x - torch.tensor(MEAN, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)) / \
        torch.tensor(STD, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)


@torch.inference_mode()
def encode(model, video: VideoFrames, endpoints, device) -> tuple[np.ndarray, np.ndarray]:
    """Tokens of the given endpoint frames: ((B, 16, 1664) float16, (B, 1664) float32)."""
    device = torch.device(device)
    rows = [window(int(t)) for t in endpoints]
    unique, inverse = torch.unique(torch.tensor(rows, dtype=torch.long).flatten(), sorted=True, return_inverse=True)
    frames = preprocess(torch.from_numpy(video.get(unique.tolist()))).to(device)
    clips = frames.index_select(0, inverse.to(device).flatten()).reshape(len(rows), CLIP_FRAMES, *frames.shape[1:])
    clips = clips.permute(0, 2, 1, 3, 4).contiguous()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out = model(clips)
    if isinstance(out, (tuple, list)):
        out = out[0]
    x = out.detach().float()
    side = IMAGE_SIZE // PATCH
    last = x.reshape(x.size(0), x.size(1) // (side * side), side * side, x.size(-1))[:, -1]
    grid = F.adaptive_avg_pool2d(last.reshape(len(last), side, side, -1).permute(0, 3, 1, 2), (GRID, GRID))
    dense = grid.permute(0, 2, 3, 1).reshape(len(last), GRID * GRID, -1)
    return dense.half().cpu().numpy(), last.mean(dim=1).cpu().numpy()


def extract(model, video: str, out_npz, device, batch: int = 4, endpoints=None) -> dict:
    """Tokens of every frame of a video (or of the given endpoint frames): writes ``<stem>.npz`` (dense 4x4 tokens),
    ``<stem>.pooled.npy`` (mean token) and ``<stem>.meta.json``; returns the metadata."""
    vf = VideoFrames(video)
    n = len(vf)
    ts = np.arange(n) if endpoints is None else np.asarray(endpoints, np.int64)
    dense = np.empty((len(ts), GRID * GRID, DIM), np.float16)
    pooled = np.empty((len(ts), DIM), np.float32)
    for i in range(0, len(ts), batch):
        dense[i:i + batch], pooled[i:i + batch] = encode(model, vf, ts[i:i + batch], device)
    out_npz = Path(out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, dense_features=dense)
    stem = out_npz.name[:-len(".npz")]
    np.save(out_npz.with_name(stem + ".pooled.npy"), pooled)
    meta = {"source_frames": int(n), "dense_shape": list(dense.shape), "clip_frames": CLIP_FRAMES, "image_size": IMAGE_SIZE,
            "temporal_mode": "causal_endpoint", "video_fps": vf.fps}
    out_npz.with_name(stem + ".meta.json").write_text(json.dumps(meta))
    return meta
