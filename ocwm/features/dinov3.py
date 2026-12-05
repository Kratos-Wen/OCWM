"""DINOv3 ViT-L/16 patch tokens, sampled at 4 fps on a recording's native clock.

A frame is resized with its aspect kept (antialiased bilinear) to 1024 px on its long side (1024 x 576 for 16:9 video,
a 64 x 36 patch grid), normalised with the ImageNet statistics and encoded (bf16 autocast on GPU); the final-layer
patch tokens (``x_norm_patchtokens``) are average-pooled twice by 2 x 2 to 16 x 9 (other grids: adaptive pooling to
16 x 9). Sample k is native frame floor(k x clock_fps / 4); a frame later uses the latest sample at or before it.

Output: ``<recording>.npy`` (N, 9, 16, 1024) float16 ([n, row, col, channel]) and ``<recording>.meta.json``.
Code and weights are the official ones: the ``dinov3`` package of https://github.com/facebookresearch/dinov3 (installed
with ``pip install -e <clone>``) and the weights ``dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`` obtained from Meta under
the DINOv3 License.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .store import sample_frames
from .video import VideoFrames

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
GRID = (9, 16)
DIM = 1024


def load(weights: str, device) -> torch.nn.Module:
    """Official ViT-L/16 (package ``dinov3``) with a local weights file."""
    from dinov3.hub.backbones import dinov3_vitl16
    model = dinov3_vitl16(pretrained=True, weights=str(weights))
    return model.eval().to(device)


def input_size(w: int, h: int) -> tuple[int, int]:
    """Network input (width, height): the long side at 1024 px, the short side at the nearest multiple of 16."""
    if w >= h:
        return 1024, max(16, int(round(1024 * h / w / 16)) * 16)
    return max(16, int(round(1024 * w / h / 16)) * 16), 1024


@torch.inference_mode()
def encode(model, frames: np.ndarray, device) -> np.ndarray:
    """(N, H, W, 3) uint8 frames -> (N, 9, 16, 1024) float16 tokens."""
    device = torch.device(device)
    h, w = frames.shape[1:3]
    W, H = input_size(w, h)
    x = torch.from_numpy(frames).to(device).permute(0, 3, 1, 2).float().div_(255.0)
    if (x.shape[-2], x.shape[-1]) != (H, W):
        x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False, antialias=True)
    x = (x - torch.tensor(MEAN, device=device).view(1, 3, 1, 1)) / torch.tensor(STD, device=device).view(1, 3, 1, 1)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out = model.forward_features(x)
    p = out["x_norm_patchtokens"].float()
    gh, gw = H // 16, W // 16
    p = p.reshape(len(x), gh, gw, p.shape[-1]).permute(0, 3, 1, 2)
    if (gh, gw) == (36, 64):
        p = F.avg_pool2d(F.avg_pool2d(p, 2), 2)
    else:
        p = F.adaptive_avg_pool2d(p, GRID)
    return p.permute(0, 2, 3, 1).half().cpu().numpy()


def extract(model, video: str, clock_frames: int, out_npy, device, sample_fps: float = 4.0, clock_fps: float | None = None,
            batch: int = 32) -> dict:
    """Tokens of one recording; ``clock_frames``: native frames of the V-JEPA clock; ``clock_fps``: its rate (default:
    the video's)."""
    vf = VideoFrames(video)
    clock_fps = float(vf.fps if clock_fps is None else clock_fps)
    t = sample_frames(clock_frames, clock_fps, sample_fps)
    vidx = t if abs(clock_fps - vf.fps) < 1e-6 else np.round(t / clock_fps * vf.fps).astype(np.int64)
    clipped = int((vidx > len(vf) - 1).sum())
    vidx = np.clip(vidx, 0, len(vf) - 1)
    out_npy = Path(out_npy)
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_npy.with_suffix(".tmp.npy")
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(len(t), *GRID, DIM))
    for i in range(0, len(vidx), batch):
        mm[i:i + batch] = encode(model, vf.get(vidx[i:i + batch]), device)
    mm.flush()
    del mm
    tmp.replace(out_npy)
    w, h = vf.size
    meta = {"clock_frames": int(clock_frames), "clock_fps": clock_fps, "sample_fps": sample_fps, "frame_indices": t.tolist(),
            "samples": int(len(t)), "video_frames": len(vf), "video_fps": vf.fps, "video_wh": [w, h],
            "input_wh": list(input_size(w, h)), "grid_hw": list(GRID), "samples_clipped_to_last_video_frame": clipped,
            "layout": "(N, 9, 16, 1024) float16, [n, row, col, channel]"}
    out_npy.with_name(out_npy.name[:-len(".npy")] + ".meta.json").write_text(json.dumps(meta))
    return meta
