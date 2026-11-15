"""Train six models, evaluate fixed checkpoints, and aggregate paired seeds."""
import argparse
import json
from pathlib import Path

from .config import ARMS, load_config
from .workflow import ROOT, read, write_json, digest, pin_run, seed_root, guarded


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("plan", "train", "evaluate", "benchmark"):
        q = sub.add_parser(name)
        q.add_argument("--config", type=Path, default=ROOT / "configs/article_100_epochs.json")
        q.add_argument("--runs", type=Path, default=Path("runs"))
        q.add_argument("--data", type=Path, default=Path("data/cifar10"))
        q.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
        q.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
        q.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
        if name == "train":
            q.add_argument("--resume", choices=("auto", "last", "best", "none"), default="auto")
            q.add_argument("--stop-after", type=int)
        if name == "benchmark":
            q.add_argument("--batch-size", type=int, default=128)
            q.add_argument("--mode", choices=("both", "training", "inference"), default="both")
            q.add_argument("--warmup", type=int, default=20)
            q.add_argument("--iterations", type=int, default=100)
            q.add_argument("--request-directory", help=argparse.SUPPRESS)
    q = sub.add_parser("prepare-data")
    q.add_argument("--data", type=Path, default=Path("data/cifar10"))
    q.add_argument("--download", action="store_true")
    q = sub.add_parser("aggregate")
    q.add_argument("--runs", type=Path, default=Path("runs"))
    q.add_argument("--output", type=Path, default=Path("metrics.json"))
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "prepare-data":
        from .workflow import prepare_data
        print(prepare_data(args.data, args.download))
        return 0
    if args.command == "aggregate":
        from .metrics import aggregate
        result = aggregate(args.runs)
        write_json(args.output, result)
        print(args.output.resolve())
        return 0
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.arms)) != len(args.arms):
        raise ValueError("Seeds and arms must not be repeated.")
    if any(seed < 0 for seed in args.seeds):
        raise ValueError("Seeds must be nonnegative.")
    if args.command == "benchmark" and min(args.batch_size, args.warmup, args.iterations) < 1:
        raise ValueError("Batch size, warm-up and iteration counts must be positive.")
    if args._worker:
        if len(args.seeds) != 1 or len(args.arms) != 1:
            raise ValueError("One branch per guarded worker.")
        from .workflow import worker
        worker(args)
        return 0
    cfg = load_config(args.config)
    if args.command == "plan":
        print(json.dumps(dict(config=cfg, seeds=args.seeds, arms=args.arms,
                              ordinary_steps_per_branch=((50000-cfg['validation_size']) // cfg['batch_size']) * cfg['epochs'],
                              runs=str(args.runs.resolve()), data=str(args.data.resolve())), indent=2))
        return 0
    for position, seed in enumerate(args.seeds):
        cfg, root = pin_run(args.runs, args.data, args.config, seed)
        rotation = position % len(ARMS)
        ordered = ARMS[rotation:] + ARMS[:rotation]
        for arm in (a for a in ordered if a in args.arms):
            branch = root / arm
            command = [args.command, "--config", str(args.config.resolve()), "--runs", str(args.runs.resolve()),
                       "--data", str(args.data.resolve()), "--seeds", str(seed), "--arms", arm]
            complete = branch / "completion.json"
            if args.command == "train":
                if complete.exists() and read(complete).get("completed") and args.resume == "auto":
                    print(f"Completed: seed {seed}/{arm}")
                    continue
                command += ["--resume", args.resume]
                if args.stop_after is not None:
                    command += ["--stop-after", str(args.stop_after)]
            else:
                if not complete.exists() or not read(complete).get("completed"):
                    raise ValueError(f"Finish training before {args.command}: {branch}")
            if args.command == "benchmark":
                destination = branch / "benchmarks" / f"{args.mode}_b{args.batch_size}"
                checkpoint = branch / "checkpoints/last.pt"
                request = dict(config=cfg, arm=arm, seed=seed, checkpoint_path=str(checkpoint),
                               checkpoint_sha256=digest(checkpoint), data_directory=str(args.data.resolve()),
                               batch_size=args.batch_size, warmup=args.warmup, iterations=args.iterations,
                               modes=["inference", "training"] if args.mode == "both" else [args.mode])
                request_path = destination / "request.json"
                if request_path.exists() and read(request_path) != request:
                    raise ValueError(f"Benchmark request changed: {destination}")
                if (destination / "measurements.json").exists():
                    print(f"Measured: {destination}")
                    continue
                write_json(request_path, request)
                command += ["--request-directory", str(destination)]
            guarded(command, cfg, root / "launches" / arm)
    return 0
