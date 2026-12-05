"""Shared helpers of the baseline adapters: bench layout, lists, label mappings, configurations, subprocess environment.

Bench layout (one directory per dataset, split and input; the layout of the released temporal-action-segmentation code):
  features/<stream>.npy                 (D, T) float32, one column per frame of the label clock
  groundTruth/<stream>.txt              one class name per frame
  mapping.txt                           "<id> <class name>" per line
  splits/{train,val,test}.split1.bundle stream ids, one per line
  groundTruth_TAS-BL, mapping_TAS-B.txt, splits_TAS-BL   aliases (symbolic links) read by the benchmark's TAS wrappers
Multi-task benches add groundTruth_<family>/ per label family, mapping_<family>.txt and mask_ATR_<side>/ (see prepare.py).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

SEED = 2027
PARTS = ("train", "val", "test")
ALIASES = {"groundTruth_TAS-BL": "groundTruth", "mapping_TAS-B.txt": "mapping.txt", "splits_TAS-BL": "splits"}


def read_list(path) -> list[str]:
    """Stream ids of a list file, one per line (a ``.txt`` suffix is dropped)."""
    return [x.strip().removesuffix(".txt") for x in Path(path).read_text().splitlines() if x.strip()]


def write_list(path, items):
    """Write one item per line."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(f"{x}\n" for x in items))


def read_mapping(path) -> list[str]:
    """Class names of a ``mapping.txt`` (``<id> <name>`` per line) in id order."""
    return [line.split(maxsplit=1)[1].strip() for line in Path(path).read_text().splitlines() if line.strip()]


def write_mapping(path, names):
    """Write ``<id> <name>`` lines."""
    Path(path).write_text("".join(f"{i} {n}\n" for i, n in enumerate(names)))


def link(src, dst):
    """Create a symbolic link unless the destination exists."""
    dst = Path(dst)
    if dst.is_symlink() or dst.exists():
        return
    os.symlink(src, dst)


class Bench:
    """A prepared bench directory."""

    def __init__(self, root):
        self.root = Path(root)

    def part(self, name: str) -> list[str]:
        """Stream ids of a split part ("train", "val", "test")."""
        return read_list(self.root / "splits" / f"{name}.split1.bundle")

    def names(self, mapping: str = "mapping.txt") -> list[str]:
        """Class names of a mapping file of the bench."""
        return read_mapping(self.root / mapping)

    def dim(self) -> int:
        """Feature dimension D of the bench."""
        f = next((self.root / "features").glob("*.npy"))
        return int(np.load(f, mmap_mode="r").shape[0])

    def labels(self, stream: str, family: str | None = None) -> list[str]:
        """Per-frame class names of a stream (of a label family in a multi-task bench)."""
        d = self.root / ("groundTruth" if family is None else f"groundTruth_{family}")
        return (d / f"{stream}.txt").read_text().split()

    def finalize(self):
        """Create the alias links read by the benchmark's wrappers."""
        for alias, target in ALIASES.items():
            link(target, self.root / alias)


def load_config(path) -> dict:
    """Read a JSON row configuration."""
    return json.loads(Path(path).read_text())


def child_env(**extra) -> dict:
    """Environment of the upstream training processes: one BLAS / OpenMP thread, offline experiment logging."""
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
               PYTHONUNBUFFERED="1", WANDB_MODE="offline", WANDB_SILENT="true")
    env.update({k: str(v) for k, v in extra.items()})
    return env


def run(cmd, cwd=None, **env):
    """Run a command in a child process with the training environment; fail on a non-zero exit code."""
    print("+", " ".join(map(str, cmd)), flush=True)
    rc = subprocess.call([str(c) for c in cmd], cwd=cwd, env=child_env(**env))
    if rc:
        raise SystemExit(f"command failed with exit code {rc}")


def python() -> str:
    """The interpreter running this script."""
    return sys.executable


def seeded_module(module: str, seed: int = SEED) -> str:
    """Python source that seeds random / numpy / torch and runs ``module`` as __main__ with the remaining arguments."""
    return ("import random, runpy, sys, numpy as np, torch\n"
            f"random.seed({seed}); np.random.seed({seed}); torch.manual_seed({seed}); torch.cuda.manual_seed_all({seed})\n"
            f"sys.argv = ['{module}'] + sys.argv[1:]\n"
            f"runpy.run_module('{module}', run_name='__main__', alter_sys=True)\n")


def fit_length(x: np.ndarray, n: int) -> np.ndarray:
    """Crop, or pad with the last element, to length n."""
    return x[:n] if len(x) >= n else np.concatenate([x, np.repeat(x[-1:], n - len(x), 0)], 0)


def save_ids(directory, stream: str, ids):
    """Save per-frame class ids of a stream as ``<directory>/<stream>.npy``."""
    Path(directory).mkdir(parents=True, exist_ok=True)
    np.save(Path(directory) / f"{stream}.npy", np.asarray(ids, np.int64).reshape(-1))
