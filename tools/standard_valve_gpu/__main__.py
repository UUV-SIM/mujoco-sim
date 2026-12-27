"""Run the approved CUDA PPO experiment in a fresh output directory."""
import argparse
from pathlib import Path
from time import perf_counter


def main():
    start = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "validation", "held_out"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--run", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seal", type=Path, required=True)
    parser.add_argument("--identity", required=True)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--freeze-sha")
    args = parser.parse_args()
    if not args.run.isidentifier():
        parser.error("invalid run name")
    from .experiment import run_experiment
    run_experiment(args, start)


if __name__ == "__main__":
    main()
