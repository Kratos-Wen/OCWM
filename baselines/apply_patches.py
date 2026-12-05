#!/usr/bin/env python3
"""Check out the upstream baseline code at the pinned commits and apply our patches.

Creates under DEST one checkout per entry of upstream.json:
  DEST/impact               IMPACT benchmark (MS-TCN++, DiffAct, LTContext, FACT, released configurations) + impact_*.patch
  DEST/impact/third_party/asquery/upstream   ASQuery, prepared by the benchmark's own setup script
  DEST/actfusion            ActFusion + actfusion.patch
  DEST/actfusion_multitask  ActFusion + actfusion_multitask.patch

usage: apply_patches.py --dest DIR [--source NAME=PATH_OR_URL ...] [--check]
  --source  clone NAME from a local repository (or another URL) instead of its upstream URL; the commit is the same
  --check   only verify that every patch applies to the pinned commit (git apply --check), leave nothing behind
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def git(*args, cwd=None):
    """Run a git command and fail on a non-zero exit code."""
    subprocess.run(["git", *args], cwd=cwd, check=True)


def checkout(url: str, commit: str, dest: Path):
    """Check out ``commit`` of ``url`` into ``dest`` (shallow fetch of the commit; full clone for a local repository)."""
    if Path(url).is_dir():                                   # local repository: full clone, then the pinned commit
        git("clone", "-q", "--no-checkout", url, str(dest))
        git("checkout", "-q", "--detach", commit, cwd=dest)
        return
    dest.mkdir(parents=True)
    git("init", "-q", cwd=dest)
    git("fetch", "-q", "--depth", "1", url, commit, cwd=dest)
    git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=dest)


def prepare(name: str, entry: dict, dest: Path, source: str | None, check: bool):
    """Check out one upstream entry and apply (or only check) its patches."""
    checkout(source or entry["url"], entry["commit"], dest)
    for p in entry["patches"]:
        git("apply", "--check", str(HERE / "patches" / p), cwd=dest)
        if not check:
            git("apply", str(HERE / "patches" / p), cwd=dest)
        print(f"{name}: {p} {'applies' if check else 'applied'}", flush=True)


def main():
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--source", action="append", default=[], help="NAME=PATH_OR_URL")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--skip-asquery", action="store_true", help="do not run the benchmark's ASQuery setup (needs network)")
    a = ap.parse_args()
    up = json.loads((HERE / "upstream.json").read_text())
    src = dict(s.split("=", 1) for s in a.source)
    root = Path(tempfile.mkdtemp(dir=a.dest.parent if a.dest.parent.exists() else None)) if a.check else a.dest
    try:
        for name in ("impact", "actfusion", "actfusion_multitask"):
            d = root / name
            if d.exists():
                raise SystemExit(f"{d} exists")
            prepare(name, up[name], d, src.get(name), a.check)
        if not a.check and not a.skip_asquery:
            subprocess.run(["bash", "third_party/asquery/scripts/setup.sh"], cwd=root / "impact", check=True)
            got = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root / "impact/third_party/asquery/upstream",
                                 check=True, capture_output=True, text=True).stdout.strip()
            if got != up["asquery"]["commit"]:
                raise SystemExit(f"ASQuery at {got}, expected {up['asquery']['commit']}")
            print("asquery: prepared by the benchmark's setup script", flush=True)
    finally:
        if a.check:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
