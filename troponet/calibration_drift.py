"""Read-only, fixed-training-panel observer around the frozen v032 runner.

No Torch import until installed in a guarded worker. No optimizer, model,
calibration or data-loader implementation is replaced. The observer only wraps
construction/calibration and the existing epoch-validation notification.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time
import uuid
from unittest.mock import patch

ARMS = ("cooperation", "random_tree", "full")
BASE = Path(__file__).resolve().parent
POLICY = {
    "schema": "fixed_training_panel_v1",
    "arms": list(ARMS),
    "panel_batches": "calibration_batches",
    "transform": "legacy_v022_training_first_batches",
    "mode": "eval_original_units",
    "phase": "post_calibration_or_epoch_validation",
    "input": "gate_forward_pre_hook",
    "cost": "Included in whole training command time; never added twice",
}


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def append(path, value):
    # Epoch records are infrequent. A streaming atomic replacement keeps a
    # crash from leaving a partial JSON line to corrupt the next resumed write.
    path = Path(path)
    raw = (json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("xb") as stream:
        if path.exists():
            with path.open("rb") as source:
                shutil.copyfileobj(source, stream, length=1 << 20)
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def frozen_calibration(gate):
    return {name: getattr(gate, name).detach().cpu().tolist()
            for name in ("units", "order", "parents", "compensation")}


@contextmanager
def preserved_evaluation(model, device):
    """Preserve RNG, mixed module modes, BN buffers, gradients and telemetry.

Versions detect unexpected writes without cloning the large sparse backbone.
Only small BN buffers and RNG states are copied. Native workspace/cache warming
is allowed and contributes to measured execution time.
    """
    import numpy as np
    import torch
    device = torch.device(device)
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    torch_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    modules = list(model.modules())
    modes = [(module, module.training) for module in modules]
    missing = object()
    summaries = [(module, getattr(module, "last_summary", missing)) for module in modules]
    telemetry = [(module._telemetry.stats, copy.deepcopy(module._telemetry.stats))
                 for module in modules if hasattr(getattr(module, "_telemetry", None), "stats")]
    parameters = [(parameter, parameter._version, parameter.grad,
                   parameter.grad._version if parameter.grad is not None else None)
                  for parameter in model.parameters()]
    buffers = [(buffer, buffer._version) for buffer in model.buffers()]
    bn = [(buffer, buffer.detach().clone()) for module in modules
          if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
          for buffer in module.buffers(recurse=False)]
    try:
        model.eval()
        # no_grad also permits normal (non-inference) sparse layout caches to
        # be created on a cold module and reused by subsequent backward passes.
        with torch.no_grad():
            yield
        if any(p._version != version or p.grad is not grad or
               (grad is not None and grad._version != grad_version)
               for p, version, grad, grad_version in parameters):
            raise RuntimeError("Calibration observer changed a parameter or gradient")
        if any(buffer._version != version for buffer, version in buffers):
            raise RuntimeError("Calibration observer changed a model buffer")
        if any(not torch.equal(buffer, saved) for buffer, saved in bn):
            raise RuntimeError("Calibration observer changed BatchNorm statistics")
    finally:
        for module, mode in modes:
            module.training = mode
        for module, summary in summaries:
            if summary is missing:
                if hasattr(module, "last_summary"):
                    delattr(module, "last_summary")
            else:
                module.last_summary = summary
        for stats, saved in telemetry:
            stats.clear()
            stats.update(saved)
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(torch_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, device)


def measure_panel(model, dataset, config, device, batch_fn, *, baseline=None):
    """Stream the first calibration batches using an independent stream cache."""
    import torch
    from .calibration_drift_metrics import GateDriftAccumulator
    gate = model.gate
    tick = time.perf_counter()
    panel = hashlib.sha256()
    # Share only read-only image/label arrays and metadata. Never advance/reset
    # the ordinary training stream, including its augmentation generators.
    isolated_data = {key: value for key, value in dataset.items() if key != "_ordinary"}
    accumulator = GateDriftAccumulator(gate.units, gate.order, gate.parents, gate.compensation)
    captures = 0

    def capture(module, args):
        nonlocal captures
        accumulator.update(args[0].detach())
        captures += 1

    device = torch.device(device)
    with preserved_evaluation(model, device):
        handle = gate.register_forward_pre_hook(capture)
        try:
            for step in range(config["calibration_batches"]):
                x, y, indices = batch_fn(isolated_data, config, step, device)
                panel.update(json.dumps([int(i) for i in indices]).encode())
                for tensor in (x, y):
                    value = tensor.detach().cpu().contiguous()
                    panel.update(str((tuple(value.shape), str(value.dtype))).encode())
                    panel.update(value.numpy().tobytes())
                model(x)
                del x, y
        finally:
            handle.remove()
        if captures != config["calibration_batches"]:
            raise RuntimeError("Expected one gate-input observation per fixed-panel batch")
        initial = accumulator.finish() if baseline is None else baseline
        metrics = accumulator.finish(baseline=initial)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    return {"panel_sha256": panel.hexdigest(), "metrics": metrics,
            "elapsed_seconds": time.perf_counter() - tick}


def runtime_contract(device):
    import torch
    device = torch.device(device)
    return dict(torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                cudnn_version=torch.backends.cudnn.version(), device_type=device.type,
                device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                capability=list(torch.cuda.get_device_capability(device)) if device.type == "cuda" else None,
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                tf32_cudnn=torch.backends.cudnn.allow_tf32)


class Observer:
    def __init__(self, directory, config, arm, device, resume):
        self.directory = Path(directory).resolve()
        self.output = self.directory / "calibration_drift"
        self.config, self.arm, self.device = dict(config), arm, device
        self.model = self.dataset = None
        self.baseline = None
        if resume:
            path = self.output / "baseline.json"
            if not path.is_file():
                raise ValueError("Resume requires this observer's original baseline; use a new study for older runs")
            self.baseline = read(path)
            if self.baseline.get("schema") != "calibration_drift_observation_v1":
                raise ValueError("Unrecognized drift baseline")

    def observe(self, config, batch_fn, validation=None):
        contract = dict(schema="calibration_drift_contract_v1",
                        recipe={k: v for k, v in config.items() if not k.startswith("_")},
                        data_metadata=self.dataset["metadata"], runtime=runtime_contract(self.device),
                        diagnostic_policy=POLICY,
                        engine_source_hash=self.config.get("_source_hash"),
                        observer_sources={name: hashlib.sha256((BASE / name).read_bytes()).hexdigest()
                                          for name in ("calibration_drift.py", "calibration_drift_metrics.py")})
        fingerprint = canonical_hash(frozen_calibration(self.model.gate))
        contract_hash = canonical_hash(contract)
        if self.baseline is not None:
            if (self.baseline["comparison_contract_sha256"] != contract_hash or
                    self.baseline["calibration_fingerprint"] != fingerprint or
                    self.baseline["arm"] != self.arm or self.baseline["seed"] != config["seed"]):
                raise ValueError("Drift baseline no longer matches this run/calibration/runtime")
        measured = measure_panel(self.model, self.dataset, config, self.device, batch_fn,
                                 baseline=self.baseline["metrics"] if self.baseline is not None else None)
        if self.baseline is not None and measured["panel_sha256"] != self.baseline["panel_sha256"]:
            raise ValueError("Fixed training images or transformations changed")
        row = dict(schema="calibration_drift_observation_v1", seed=config["seed"], arm=self.arm,
                   step=validation["step"] if validation else 0,
                   epoch=validation["epoch"] if validation else 0,
                   validation_session_id=validation["session_id"] if validation else None,
                   comparison_contract=contract, comparison_contract_sha256=contract_hash,
                   calibration_fingerprint=fingerprint, **measured)
        if validation is None:
            if self.baseline is not None or (self.output / "baseline.json").exists():
                raise FileExistsError("Never replace an initial drift baseline")
            atomic_json(self.output / "baseline.json", row)
            self.baseline = row
        else:
            if self.baseline is None:
                raise RuntimeError("Initial calibration observation was not recorded")
            row["baseline_sha256"] = canonical_hash(self.baseline)
            append(self.output / "observations.jsonl", row)
        return row


@contextmanager
def install():
    """Attach only to real training; evaluation and architecture benchmarks skip it."""
    from . import runner, models, data
    original_train = runner.train

    def training(directory, data_root, config, arm, device="cuda", resume=None, stop_after=None):
        if arm not in ARMS:
            return original_train(directory, data_root, config, arm, device, resume, stop_after)
        observer = Observer(directory, config, arm, device, resume)
        original_build, original_load = models.build, data.load
        original_calibrate, original_append = models.calibrate, runner._append
        actual_config = dict(config)

        def build(recipe, selected_arm):
            nonlocal actual_config
            actual_config = dict(recipe)
            observer.model = original_build(recipe, selected_arm)
            return observer.model

        def load(*args, **kwargs):
            observer.dataset = original_load(*args, **kwargs)
            return observer.dataset

        def calibrate(model, dataset, recipe, target):
            result = original_calibrate(model, dataset, recipe, target)
            observer.observe(recipe, data.batch_for_step)
            return result

        def append_event(path, row):
            if Path(path).resolve() == observer.directory / "validation.jsonl":
                steps_per_epoch = len(observer.dataset["train"][1]) // actual_config["batch_size"]
                if row["step"] > 0 and row["step"] % steps_per_epoch == 0:
                    # Write the diagnostic first. A crash before validation is
                    # committed leaves an orphan which the report excludes.
                    observer.observe(actual_config, data.batch_for_step, validation=row)
            return original_append(path, row)

        with patch.object(models, "build", build), patch.object(data, "load", load), \
                patch.object(models, "calibrate", calibrate), patch.object(runner, "_append", append_event):
            return original_train(directory, data_root, config, arm, device, resume, stop_after)

    with patch.object(runner, "train", training):
        yield
