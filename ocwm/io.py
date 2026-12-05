"""Inputs from the observation network and decode outputs.

Per recording the observation network provides (one ``.npz`` file each, paths given by patterns with ``{recording}``):
  classifier  bin-averaged configuration-classifier posteriors (n_bins, classes) and the frame count ``frames``;
  features    bin-averaged hand-query features (n_bins, 2, D) read by the change detector.
Key names (and, for files that hold several label streams, the stream index) come from the data configuration.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ObservationStore:
    """Where the observation network's outputs of a dataset and split are.

    ``classifier`` and ``features`` are path patterns with ``{recording}``; ``classifier_key`` / ``features_key`` name
    the arrays inside the ``.npz`` files; ``classifier_stream`` selects one label stream of a multi-stream file;
    ``file_name`` maps a recording id to its file stem (for example ``"{recording}_360p"``).
    """
    classifier: str
    classifier_key: str
    features: str
    features_key: str = "hands"
    classifier_stream: int | None = None
    file_name: str = "{recording}"

    @staticmethod
    def from_config(c: dict) -> "ObservationStore":
        """From the ``observations.<split>`` entry of the data configuration."""
        return ObservationStore(classifier=c["classifier"], classifier_key=c["classifier_key"], features=c["features"],
                                features_key=c.get("features_key", "hands"), classifier_stream=c.get("classifier_stream"),
                                file_name=c.get("file_name", "{recording}"))

    def _path(self, pattern, rec):
        return Path(pattern.format(recording=self.file_name.format(recording=rec)))

    def classifier_output(self, rec: str):
        """(class posteriors (n_bins, classes) float64, frames)."""
        with np.load(self._path(self.classifier, rec)) as z:
            p = z[self.classifier_key]
            if self.classifier_stream is not None:
                p = p[:, self.classifier_stream]
            return p.astype(np.float64), int(z["frames"])

    def hand_features(self, rec: str) -> np.ndarray:
        """(n_bins, 2 * D) float32."""
        with np.load(self._path(self.features, rec)) as z:
            h = z[self.features_key].astype(np.float32)
        return h.reshape(len(h), -1)


def save_decoding(path, decoding, frames: int):
    """Write a ``Decoding`` to ``.npz``: per-bin ``state``, float32 ``marginals``, ``frames`` and ``procedure``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, state=decoding.state, marginals=decoding.marginals.astype(np.float32),
                        frames=np.array(frames), procedure=np.array(str(decoding.procedure)))


def load_decoding(path):
    """Read a file written by ``save_decoding``: {"state", "marginals" (float64), "frames", "procedure"}."""
    with np.load(path) as z:
        return {"state": z["state"], "marginals": z["marginals"].astype(np.float64), "frames": int(z["frames"]),
                "procedure": str(z["procedure"])}
