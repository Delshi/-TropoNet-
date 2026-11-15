"""Small, stdlib-only orchestration layer; scientific computation lives in runner."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
import uuid

from .config import load_config, config_hash
from .provenance import source_inventory

ROOT = Path(__file__).resolve().parent.parent


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path, algorithm="sha256"):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name("." + path.name + "." + uuid.uuid4().hex)
    try:
        temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")


def seed_root(runs, seed):
    return Path(runs).resolve() / f"seed_{seed}"


def pin_run(runs, data, config, seed):
    """Pin the actual code and recipe before starting or resuming a seed."""
    cfg = load_config(config)
    cfg["seed"] = seed
    directory = seed_root(runs, seed)
    manifest = dict(schema="article_run_v1", config=cfg, config_hash=config_hash(cfg),
                    source=source_inventory(), data_directory=str(Path(data).resolve()),
                    device="cuda", technical=False)
    path = directory / "run_manifest.json"
    if path.exists():
        if read(path) != manifest:
            raise ValueError(f"Code, recipe or dataset location changed: {path}. Use a new runs directory.")
    else:
        write_json(path, manifest)
    return cfg, directory


def install_backend():
    """Use only the version-checked cuSPARSE ABI used by the study."""
    import torch
    if os.name != "nt":
        raise RuntimeError("Production training was validated on Windows; this release has no Linux CUDA adapter.")
    if torch.version.cuda == "13.0":
        from .sparse.windows_native import install
        install()
    from .sparse.cusparse_spmm import library_info
    return library_info()


def guarded(command, cfg, directory):
    from . import memory_guard
    started = time.perf_counter()
    code = None
    peak = [0.0]

    def emit(row):
        peak[0] = max(peak[0], row.get("job_peak_gib", 0.0))
        append(directory / "guard.jsonl", row)

    try:
        code = memory_guard.run_guarded(
            ROOT / "run.py", command + ["--_worker"], limit_gib=cfg["memory_limit_gib"],
            reserve_gib=cfg["reserve_gib"], free_ram_gib=cfg["free_ram_gib"], emit=emit)
    finally:
        append(directory / "attempts.jsonl", dict(command=command, exit_code=code,
               wall_seconds=time.perf_counter() - started, peak_system_commit_gib=peak[0]))
    if code:
        raise RuntimeError(f"Worker exited with status {code}; completed checkpoints are preserved.")


def worker(args):
    if not os.environ.get("TROPONET_MEMORY_GUARDED"):
        raise RuntimeError("Use the guarded launcher.")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    install_backend()
    seed, arm = args.seeds[0], args.arms[0]
    root = seed_root(args.runs, seed)
    manifest = read(root / "run_manifest.json")
    if manifest["source"] != source_inventory():
        raise ValueError("Worker source differs from the pinned run.")
    if args.command == "train":
        from . import runner, calibration_drift, training_timing
        cfg = dict(manifest["config"], _source_hash=manifest["source"]["source_sha256"])
        branch = root / arm
        resume = args.resume
        if resume == "auto":
            resume = "last" if (branch / "checkpoints/last.pt").exists() else None
        elif resume == "none":
            resume = None
        # This order preserves the completed study's observation boundaries:
        # drift is measured outside the clean update/calibration timers.
        with calibration_drift.install(), training_timing.install():
            runner.train(branch, Path(manifest["data_directory"]), cfg, arm,
                         device="cuda", resume=resume, stop_after=args.stop_after)
    elif args.command == "evaluate":
        from . import evaluation, training_timing
        with training_timing.observe_test(evaluation):
            evaluation.worker(root, arm, Path(manifest["data_directory"]))
    elif args.command == "benchmark":
        from . import benchmark
        benchmark.worker(Path(args.request_directory))


def prepare_data(directory, download=False):
    """Fetch the original binary archive only when explicitly requested."""
    # No torch import is needed to download/check the public dataset.
    from urllib.request import urlopen
    directory = Path(directory).resolve()
    path = directory / "cifar-10-binary.tar.gz"
    md5 = "c32a1d4ab5d03f1284b67883e8d87530"
    if path.exists():
        if digest(path, "md5") != md5:
            raise ValueError("CIFAR-10 archive checksum mismatch; existing file preserved.")
        return path
    if not download:
        raise FileNotFoundError(f"Place the binary CIFAR-10 archive at {path}, or add --download.")
    directory.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".partial")
    try:
        with urlopen("https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz", timeout=120) as response, temp.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        if digest(temp, "md5") != md5:
            raise ValueError("Downloaded archive checksum mismatch.")
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()
    return path
