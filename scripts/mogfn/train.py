"""Train with legacy CLI options or the full protocol YAML from the implementation plan."""
import argparse
import sys
from pathlib import Path

from flowrec.ft_methods.mogfn.config import training_args
from scripts.beauty_conditional.classic_full import run, parse_args, _lock


def main(argv=None):
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--config", type=Path)
    known, rest = p.parse_known_args(argv)
    if known.config:
        # Keep one authority for each setting. Runtime and storage options remain CLI-only.
        runtime = argparse.ArgumentParser(allow_abbrev=False)
        for key in ("root", "output", "device", "reward-cache", "snapshot-every"):
            runtime.add_argument("--"+key)
        for flag in ("smoke","metrics-only-validation","archive-epochs","unpacked-candidates"):
            runtime.add_argument("--"+flag, action="store_true")
        runtime.parse_args(rest)
        rest = training_args(known.config)+rest
    args = parse_args(rest)
    with _lock(args.output):
        run(args)


if __name__=="__main__":
    main(sys.argv[1:])
