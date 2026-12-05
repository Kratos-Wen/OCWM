"""Frame access to a video file (decord)."""
from __future__ import annotations

import numpy as np


class VideoFrames:
    """Random access to the frames of a video file; ``fps`` and ``size`` (width, height) are read from the file."""

    def __init__(self, path, threads: int = 1):
        import decord
        self.reader = decord.VideoReader(str(path), ctx=decord.cpu(0), num_threads=threads)
        self.fps = float(self.reader.get_avg_fps())
        h, w = self.reader[0].shape[:2]
        self.size = (int(w), int(h))

    def __len__(self) -> int:
        return len(self.reader)

    def get(self, indices) -> np.ndarray:
        """(N, H, W, 3) uint8 frames."""
        return self.reader.get_batch([int(i) for i in indices]).asnumpy()
