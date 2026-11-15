"""Strict standard-library-only configuration for the six publication models.

JSON files are validated and the complete recipe is hashed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from pathlib import Path

ARMS = ("static", "compartment", "cooperation", "random_tree", "full", "srigl")
DEFAULTS = {
    "widths": [64, 128, 256, 512],
    "blocks_per_stage": [2, 2, 2, 2],
    "density": "0.1",
    "epochs": 20,
    "batch_size": 128,
    "validation_batch_size": 128,
    "validation_size": 5000,
    "split_seed": 1729,
    "seed": 1,
    "lr": 0.001,
    "betas": [0.9, 0.999],
    "eps": 1e-8,
    "weight_decay": 0.0,
    "checkpoint_interval": 100,
    "diagnostics_interval": 50,
    "threads": 2,
    "deterministic": True,
    "gpu_limit_gib": 2.0,
    "memory_limit_gib": 6.0,
    "reserve_gib": 2.0,
    "free_ram_gib": 4.0,
    "lr_min_ratio": 0.1,
    "calibration_batches": 8,
    "srigl_delta": 100,
    "srigl_alpha": 0.3,
    "srigl_gamma_sal": 0.3,
    "srigl_end_fraction": 0.75,
}


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate configuration key: {key}")
        result[key] = value
    return result


def _nonfinite(value):
    raise ValueError(f"Nonfinite JSON value: {value}")


def _merge(config, supplied):
    if not isinstance(supplied, Mapping):
        raise ValueError("Configuration and overrides must be objects")
    unknown = set(supplied) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown configuration fields: {sorted(map(str, unknown))}")
    config.update(copy.deepcopy(dict(supplied)))


def _positive_integer(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _number(value, name, *, zero=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < 0 or (not zero and value == 0):
        raise ValueError(f"{name} must be {'nonnegative' if zero else 'positive'}")
    return float(value)


def _validate(config):
    widths, blocks = config["widths"], config["blocks_per_stage"]
    if (not isinstance(widths, (list, tuple)) or not isinstance(blocks, (list, tuple))
            or not widths or len(widths) != len(blocks) or len(widths) > 6):
        raise ValueError("Require equally sized nonempty widths/blocks_per_stage (at most 6)")
    for value in (*widths, *blocks):
        _positive_integer(value, "width/block count")
    if (widths[0] < 4 or any(w & (w - 1) for w in widths)
            or any(b != 2 * a for a, b in zip(widths, widths[1:]))):
        raise ValueError("Widths must be powers of two, start at >=4, and double per stage")
    if len(widths) != 4 or list(blocks) != [2,2,2,2]:
        raise ValueError("Restored ResNet18 requires four stages with two blocks each")
    if config['weight_decay'] != 0 or any(b <= 0 for b in config['betas']):
        raise ValueError("Historical Adam requires weight_decay=0 and positive betas")
    config["widths"], config["blocks_per_stage"] = list(widths), list(blocks)
    density = config["density"]
    if type(density) not in (str, int, float):
        raise ValueError("density must be a decimal string or number")
    try:
        density = Decimal(str(density))
    except InvalidOperation as error:
        raise ValueError("Invalid density") from error
    if not density.is_finite() or not 0 < density <= 1:
        raise ValueError("density must lie in (0, 1]")
    config["density"] = format(density.normalize(), "f")
    for key in ("epochs", "batch_size", "validation_batch_size", "validation_size",
                "checkpoint_interval", "diagnostics_interval", "threads"):
        _positive_integer(config[key], key)
    if config["validation_size"] >= 50000 or config["validation_size"] % 10:
        raise ValueError("validation_size must be a multiple of 10 below 50000")
    if config["batch_size"] > 50000 - config["validation_size"]:
        raise ValueError("drop_last would leave no training batches")
    for key in ("seed", "split_seed"):
        if type(config[key]) is not int or not 0 <= config[key] < 2**63:
            raise ValueError(f"{key} must be an integer in [0, 2**63)")
    if type(config["deterministic"]) is not bool:
        raise ValueError("deterministic must be a bool")
    betas = config["betas"]
    if not isinstance(betas, (list, tuple)) or len(betas) != 2:
        raise ValueError("betas must contain two numbers")
    betas = [_number(b, "Adam beta", zero=True) for b in betas]
    if any(b >= 1 for b in betas):
        raise ValueError("Adam betas must lie in [0, 1)")
    config["betas"] = betas
    for key in ("lr", "eps", "gpu_limit_gib", "memory_limit_gib", "reserve_gib", "free_ram_gib"):
        config[key] = _number(config[key], key)
    config["weight_decay"] = _number(config["weight_decay"], "weight_decay", zero=True)
    for key in ('calibration_batches','srigl_delta'):
        _positive_integer(config[key],key)
    for key in ('lr_min_ratio','srigl_alpha','srigl_end_fraction'):
        config[key]=_number(config[key],key)
        if config[key]>1:raise ValueError(key+' must be at most one')
    config['srigl_gamma_sal']=_number(config['srigl_gamma_sal'],'srigl_gamma_sal',zero=True)
    return config


def load_config(path=None, overrides=None):
    """Merge defaults, an optional JSON file, then explicit overrides; validate."""
    config = copy.deepcopy(DEFAULTS)
    if path is not None:
        supplied = json.loads(Path(path).read_text(encoding="utf-8-sig"),
                              object_pairs_hook=_object, parse_constant=_nonfinite)
        _merge(config, supplied)
    if overrides is not None:
        _merge(config, overrides)
    return _validate(config)


def config_hash(config):
    """SHA256 of the validated complete recipe; equivalent decimal densities agree."""
    canonical = load_config(overrides=config)
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True, allow_nan=False).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


__all__ = ["ARMS", "DEFAULTS", "load_config", "config_hash"]
