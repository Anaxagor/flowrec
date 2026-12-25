"""One loss per GPU. Preview by default, persist the exact plan before executing."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

from scripts.beauty_conditional import classic_full as fit
from scripts.mor_amazon.train import _lock


def commands(loss, floor, beams, returns, *, inputs, output):
    root = output / loss
    common = ["--root", str(inputs), "--loss", loss,
              "--accuracy-floor", str(floor), "--num-beams", str(beams),
              "--num-return-sequences", str(returns), "--metrics-only-validation"]
    for w in fit.GRID:
        yield common + ["--output", str(root / f"fixed_{w:g}"), "--fixed-omega", f"{w:g}"]
    for injection in ("output_concat", "decoder_additive", "decoder_film", "output_film"):
        yield common + ["--output", str(root / injection), "--injection", injection]
    yield common + ["--output", str(root / "target"), "--injection", "output_concat",
                    "--sequential-study", loss]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("loss", choices=tuple(fit.sequential_front.STUDIES))
    parser.add_argument("--root", type=Path, required=True, help="Prepared input bundle root")
    parser.add_argument("--output", type=Path, required=True, help="Parent of the per-loss directories")
    parser.add_argument("--accuracy-floor", type=float, default=.95, choices=(.95, .98))
    parser.add_argument("--num-beams", type=int, default=10)
    parser.add_argument("--num-return-sequences", type=int, choices=(10, 20), default=10)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--test-after-training", action="store_true")
    args = parser.parse_args()
    plan = list(commands(args.loss, args.accuracy_floor, args.num_beams, args.num_return_sequences,
                         inputs=args.root, output=args.output))
    prefix = [sys.executable, "-m", "scripts.beauty_conditional.classic_full"]
    for command in plan:
        fit.check_options(fit.parse_args(command))
        print(shlex.join(prefix + command), flush=True)
    output = args.output / args.loss
    test = [sys.executable, "-m", "scripts.beauty_conditional.pareto_test",
            "--base", str(output), "--root", str(args.root),
            "--recommendations-output", str(output / "test")]
    for command in plan:
        test.extend(["--training", Path(command[command.index("--output") + 1]).name])
    if args.test_after_training:
        print(shlex.join(test), flush=True)
    if not args.execute:
        return
    with _lock(output):
        manifest = output / "queue.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != plan:
                raise ValueError("Existing queue differs from requested training plan")
        else:
            fit._write(manifest, plan)
        for command in plan:
            subprocess.run(prefix + command, check=True)
        if args.test_after_training:
            fit._write(output / "queue-test.json", test)
            subprocess.run(test, check=True)


if __name__ == "__main__":
    main()
