"""Observe retained computation without changing the frozen numerical engine.

Training records live in the engine's active trajectory, so native checkpoint
rewind removes discarded work from publication totals automatically. No Torch
import occurs during package planning or aggregation.
"""
from contextlib import contextmanager, ExitStack
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

POLICY = {
    "schema": "clean_training_v1",
    "training": "Retained forward/loss/backward, optimizer and structural updates plus initial model calibration.",
    "excluded": "Input loading before an update, diagnostic norms/panels, checkpoints, logs, pauses, discarded/replayed tails.",
    "evaluation": "Validation and official-test batched passes separately; includes input preparation/transfer and output collection, excludes checkpoint loading and result serialization.",
    "clock": "perf_counter with CUDA synchronization at measured block boundaries; synchronization may increase end-to-end run overhead.",
    "interpretation": "Retained-trajectory computation, not total paid wall time and not warmed architecture-only latency.",
}


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Timer:
    def __init__(self, torch, device):
        self.torch, self.device = torch, torch.device(device)
        self.armed = False
        self.started = None
        self.parts = {}
        self.validation = None
        self.calibration_seconds = None

    def sync(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def call(self, key, function, *args, **kwargs):
        self.sync()
        tick = time.perf_counter()
        result = function(*args, **kwargs)
        self.sync()
        self.parts[key] = self.parts.get(key, 0.) + time.perf_counter() - tick
        return result

    def begin(self):
        self.sync()
        self.parts = {}
        self.started = time.perf_counter()
        self.armed = False

    def end_backward(self):
        if self.started is not None:
            self.sync()
            self.parts["forward_backward_seconds"] = time.perf_counter() - self.started
            self.started = None

    def step_record(self):
        if self.started is not None or not {"forward_backward_seconds", "optimizer_seconds"} <= self.parts.keys():
            raise RuntimeError("A committed update has incomplete clean timing")
        parts = dict(self.parts)
        parts.setdefault("rewiring_seconds", 0.)
        result = dict(schema="clean_training_v1", compute_seconds=sum(parts.values()), components=parts)
        if self.device.type == "cuda":
            result.update(cuda_peak_allocated_bytes=self.torch.cuda.max_memory_allocated(self.device),
                          cuda_peak_reserved_bytes=self.torch.cuda.max_memory_reserved(self.device))
        self.parts = {}
        return result


@contextmanager
def _evaluation_context(original, timer, result):
    timer.sync()
    tick = time.perf_counter()
    with original:
        yield
    timer.sync()
    result(dict(schema="evaluation_pass_v1", inference_pass_seconds=time.perf_counter() - tick))


@contextmanager
def observe_run(directory, device, runner, models, data):
    """Installed before the drift observer so its diagnostic passes stay outside."""
    import torch
    directory = Path(directory).resolve()
    timer = Timer(torch, device)
    old_batch, old_optimizer, old_scheduler = data.batch_for_step, models.optimizer, models.scheduler
    old_backward, old_calibrate = torch.autograd.backward, models.calibrate
    old_append, old_write, old_inference = runner._append, runner._write_json, torch.inference_mode

    def batch(*args, **kwargs):
        result = old_batch(*args, **kwargs)
        # Calibration and drift use the same loader. Only the runner's ordinary
        # update loop arms a timer; checkpoint zero_grad cannot start a step.
        caller = sys._getframe(1)
        if caller.f_code is runner._run.__code__:
            timer.armed = True
        return result

    def optimizer(*args, **kwargs):
        opt = old_optimizer(*args, **kwargs)
        zero, update = opt.zero_grad, opt.step

        def zero_grad(*a, **k):
            if timer.armed:
                timer.begin()
            return zero(*a, **k)

        def step(*a, **k):
            return timer.call("optimizer_seconds", update, *a, **k)

        opt.zero_grad, opt.step = zero_grad, step
        return opt

    def scheduler(*args, **kwargs):
        topology = old_scheduler(*args, **kwargs)
        if topology is not None:
            after = topology.after_step
            topology.after_step = lambda *a, **k: timer.call("rewiring_seconds", after, *a, **k)
        return topology

    def backward(*args, **kwargs):
        result = old_backward(*args, **kwargs)
        timer.end_backward()
        return result

    def calibrate(*args, **kwargs):
        timer.sync()
        tick = time.perf_counter()
        result = old_calibrate(*args, **kwargs)
        timer.sync()
        timer.calibration_seconds = time.perf_counter() - tick
        return result

    def inference(*args, **kwargs):
        original = old_inference(*args, **kwargs)
        caller = sys._getframe(1)
        if caller.f_code.co_name == "validate" and caller.f_globals.get("__name__") == runner.__name__:
            return _evaluation_context(original, timer, lambda row: setattr(timer, "validation", row))
        return original

    def append(path, value):
        path = Path(path).resolve()
        if path == directory / "steps.jsonl":
            value = {**value, "clean_training": timer.step_record()}
        elif path == directory / "validation.jsonl":
            if timer.validation is None:
                raise RuntimeError("Validation result has no measured evaluation pass")
            value = {**value, "evaluation_timing": timer.validation}
            timer.validation = None
        return old_append(path, value)

    def write(path, value):
        result = old_write(path, value)
        if Path(path).resolve() == directory / "calibration.json":
            if timer.calibration_seconds is None:
                raise RuntimeError("Calibration result has no measured computation")
            destination = directory / "training_timing/calibration.json"
            destination.parent.mkdir(exist_ok=True)
            old_write(destination, dict(schema="clean_training_v1", compute_seconds=timer.calibration_seconds,
                                        calibration_sha256=_sha(path)))
        return result

    with ExitStack() as stack:
        for owner, name, replacement in ((data, "batch_for_step", batch), (models, "optimizer", optimizer),
                (models, "scheduler", scheduler), (models, "calibrate", calibrate),
                (torch.autograd, "backward", backward), (torch, "inference_mode", inference),
                (runner, "_append", append), (runner, "_write_json", write)):
            stack.enter_context(patch.object(owner, name, replacement))
        yield timer


@contextmanager
def install():
    from . import runner, models, data
    original = runner.train

    def train(directory, data_root, config, arm, device="cuda", resume=None, stop_after=None):
        with observe_run(directory, device, runner, models, data):
            return original(directory, data_root, config, arm, device, resume, stop_after)

    with patch.object(runner, "train", train):
        yield


@contextmanager
def observe_test(evaluation):
    """Add inference-pass timing to each official best/last evaluation artifact."""
    import torch
    timer = Timer(torch, "cuda")
    original_inference, original_write = torch.inference_mode, evaluation.write_json
    pending = [None]

    def inference(*args, **kwargs):
        original = original_inference(*args, **kwargs)
        caller = sys._getframe(1)
        if caller.f_code is evaluation.worker.__code__:
            return _evaluation_context(original, timer, lambda row: pending.__setitem__(0, row))
        return original

    def write(path, row):
        if Path(path).name in ("best.json", "last.json") and Path(path).parent.name == "evaluation":
            if pending[0] is None:
                raise RuntimeError("Official-test evaluation has no inference-pass timer")
            row = {**row, "evaluation_timing": pending[0]}
            pending[0] = None
        return original_write(path, row)

    with patch.object(torch, "inference_mode", inference), patch.object(evaluation, "write_json", write):
        yield
