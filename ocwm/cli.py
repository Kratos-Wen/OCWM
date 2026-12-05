"""Command line interface: ``ocwm <command> [options]`` (also ``python -m ocwm``).

Commands, in the order of the pipeline:

  features   extract the frozen encoder tokens of a list of videos
  train      train the observation network of a dataset and split
  predict    export the per-bin outputs of a trained observation network
  decode     decode the test recordings with the configuration world model
  evaluate   score decoded state tracks with the benchmark's evaluators
  ablations  decode and score the rows of the IMPACT ablation table
  hands      score the hand read-outs (IMPACT action segmentation and error types)

Every command takes ``--help``. Heavy dependencies (PyTorch, the encoder packages) are imported only by the commands
that need them, so decoding and evaluation run with numpy, scipy and scikit-learn alone.
"""
from __future__ import annotations

import argparse
import importlib
import sys

COMMANDS = ("features", "train", "predict", "decode", "evaluate", "ablations", "hands")


def build_parser() -> argparse.ArgumentParser:
    """The top-level parser with one sub-parser per command (each command module adds its own arguments)."""
    parser = argparse.ArgumentParser(prog="ocwm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", metavar="command")
    sub.required = True
    for name in COMMANDS:
        module = importlib.import_module(f"ocwm.commands.{name}")
        p = sub.add_parser(name, help=module.HELP, description=module.__doc__,
                           formatter_class=argparse.RawDescriptionHelpFormatter)
        module.add_arguments(p)
        p.set_defaults(run=module.run)
    return parser


def main(argv=None) -> int:
    """Parse the command line and run the selected command; returns the process exit code."""
    args = build_parser().parse_args(argv)
    return int(args.run(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
