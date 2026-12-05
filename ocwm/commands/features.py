"""Extract the frozen encoder tokens of a list of recordings.

  vjepa2_1  V-JEPA 2.1 ViT-G/16 at 384 px, one causal 64-frame window per frame, last temporal slot 24x24 -> 4x4
            -> <out>/<recording>.npz (dense_features), <recording>.pooled.npy, <recording>.meta.json
  dinov3    DINOv3 ViT-L/16 at 1024x576, final-layer patch tokens 64x36 -> 16x9, sampled at 4 fps on the clock of
            the V-JEPA features -> <out>/<recording>.npy, <recording>.meta.json

``--list``: one recording per line, ``<recording> <video file>``. ``--repo`` (V-JEPA 2.1): a local clone of
https://github.com/facebookresearch/vjepa2, loaded through its hub entry; DINOv3: the ``dinov3`` package of
https://github.com/facebookresearch/dinov3 must be installed. ``--weights``: the official checkpoint
(``vjepa2_1_vitG_384.pt``; ``dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth``). For DINOv3, ``--clock-meta`` (pattern
with ``{recording}``) points to the V-JEPA metadata that fixes the clock (its ``source_frames``); without it the clock
is the video's frames. Existing outputs are skipped, so an interrupted extraction can be resumed.

example: ocwm features --encoder dinov3 --weights dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth --list recordings.txt \\
                       --out $OCWM_FEATURE_ROOT/impact/dinov3 --clock-meta "$OCWM_FEATURE_ROOT/impact/vjepa2_1/{recording}.meta.json"
"""
from __future__ import annotations

import json
from pathlib import Path

HELP = "extract the frozen encoder tokens (V-JEPA 2.1, DINOv3) of a list of videos"


def add_arguments(ap):
    """Arguments of ``ocwm features``."""
    ap.add_argument("--encoder", choices=("vjepa2_1", "dinov3"), required=True)
    ap.add_argument("--repo", default=None, help="V-JEPA 2.1: local clone of the official repository")
    ap.add_argument("--weights", required=True, help="official checkpoint file of the encoder")
    ap.add_argument("--list", type=Path, required=True, help="text file: one '<recording> <video file>' per line")
    ap.add_argument("--out", type=Path, required=True, help="output directory, one file set per recording")
    ap.add_argument("--clock-meta", default=None, help="DINOv3: V-JEPA metadata pattern with {recording} fixing the clock")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=None, help="frames (DINOv3, default 32) or windows (V-JEPA, default 4) per pass")


def run(a):
    """Extract the tokens of every recording in the list that has no output yet."""
    import torch

    from ocwm.features import dinov3, vjepa
    from ocwm.features.video import VideoFrames

    device = torch.device(a.device)
    items = [line.split(maxsplit=1) for line in a.list.read_text().splitlines() if line.strip()]
    if a.encoder == "vjepa2_1":
        if a.repo is None:
            raise SystemExit("--repo is required for vjepa2_1")
        model = vjepa.load(a.repo, a.weights, device)
    else:
        model = dinov3.load(a.weights, device)
    a.out.mkdir(parents=True, exist_ok=True)
    for rec, video in items:
        video = video.strip()
        if a.encoder == "vjepa2_1":
            dst = a.out / f"{rec}.npz"
            if dst.exists():
                continue
            meta = vjepa.extract(model, video, dst, device, batch=a.batch or 4)
        else:
            dst = a.out / f"{rec}.npy"
            if dst.exists():
                continue
            clock = (int(json.loads(Path(a.clock_meta.format(recording=rec)).read_text())["source_frames"]) if a.clock_meta
                     else len(VideoFrames(video)))
            meta = dinov3.extract(model, video, clock, dst, device, batch=a.batch or 32)
        print(json.dumps({"recording": rec, **{k: meta[k] for k in meta if k in ("source_frames", "samples", "clock_frames")}}),
              flush=True)
