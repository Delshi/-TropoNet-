"""Read-only paired-seed aggregation; no Torch, plots, or manuscript generation.

Only active, completed trajectories enter summaries. Checkpoints are hashed,
never deserialized. NumPy is imported only to verify saved test predictions.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics

from .config import ARMS, config_hash, load_config


def _reject_constant(value):
    raise ValueError("Nonfinite JSON number: " + value)


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key: " + key)
        result[key] = value
    return result


def _decode(text):
    return json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_object)


def _read(path):
    return _decode(Path(path).read_text(encoding="utf-8-sig"))


def _rows(path):
    if not Path(path).exists():
        return
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield _decode(line)


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _hash(value):
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise ValueError("Invalid SHA-256 identity")
    return value


def _number(value, label, *, minimum=None, maximum=None):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Invalid finite metric: " + label)
    if minimum is not None and value < minimum or maximum is not None and value > maximum:
        raise ValueError("Metric outside its range: " + label)
    return value


def descriptive(values):
    values = list(values)
    return dict(n_seeds=len(values), mean=statistics.fmean(values) if values else None,
                std_sample=statistics.stdev(values) if len(values) > 1 else None,
                min=min(values) if values else None, max=max(values) if values else None)


def _score(row, examples):
    if row["examples"] != examples or type(row["step"]) is not int:
        raise ValueError("Invalid evaluation coverage or step")
    _number(row["accuracy"], "accuracy", minimum=0, maximum=1)
    _number(row["loss"], "cross-entropy", minimum=0)


def _test_predictions(path, record):
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        z, y = data["logits"], data["labels"]
        if z.shape != (10000, 10) or y.shape != (10000,) or y.dtype != np.dtype("int64"):
            raise ValueError("Unexpected official-test shapes or label dtype")
        if not np.isfinite(z).all() or y.min() < 0 or y.max() > 9:
            raise ValueError("Invalid official-test predictions")
        shift = z.astype(np.float64)
        shift -= shift.max(axis=1, keepdims=True)
        loss = np.log(np.exp(shift).sum(axis=1)) - shift[np.arange(len(y)), y]
        accuracy = float(np.mean(z.argmax(axis=1) == y))
        if data["loss"].shape != (10000,) or not np.allclose(loss, data["loss"], rtol=0, atol=2e-12):
            raise ValueError("Saved per-image CE differs from logits")
        if (hashlib.sha256(y.tobytes()).hexdigest() != record["labels_sha256"]
                or abs(float(loss.mean()) - record["loss"]) > 2e-12
                or abs(accuracy - record["accuracy"]) > 1e-12):
            raise ValueError("Test metrics or label hash differ from predictions")
        if "confusion" in data:
            confusion = np.zeros((10, 10), dtype=np.int64)
            np.add.at(confusion, (y, z.argmax(axis=1)), 1)
            if not np.array_equal(confusion, data["confusion"]):
                raise ValueError("Saved confusion matrix differs from predictions")


def _evaluation_seconds(rows, missing, label):
    values = []
    for row in rows:
        timing = row.get("evaluation_timing")
        if timing is None:
            missing.append(dict(**label, step=row["step"], reason="inference_timing_missing"))
        else:
            if timing.get("schema") != "evaluation_pass_v1":
                raise ValueError("Unknown evaluation timing schema")
            values.append(_number(timing["inference_pass_seconds"], "inference seconds", minimum=0))
    return sum(values) if len(values) == len(rows) else None


def _branch(directory, manifest, seed, arm, missing):
    config = load_config(directory / "config.json")
    identity, done = _read(directory / "identity.json"), _read(directory / "completion.json")
    provenance = _read(directory / "data_provenance.json")
    steps_per_epoch = (50000 - config["validation_size"]) // config["batch_size"]
    total = steps_per_epoch * config["epochs"]
    source = manifest["source"]
    if (config != manifest["config"] or config["seed"] != seed
            or manifest["config_hash"] != config_hash(config)
            or identity["config_sha256"] != config_hash(config)):
        raise ValueError("Configuration differs from its pinned recipe or seed")
    if (identity["arm"] != arm or identity.get("testing") is not False
            or identity.get("device_type") != "cuda" or manifest.get("technical") is not False
            or manifest.get("device") != "cuda"):
        raise ValueError("Not a production CUDA branch with the declared arm")
    expected_parent = hashlib.sha256(json.dumps(source["files_sha256"], sort_keys=True).encode()).hexdigest()
    if (source["source_sha256"] != expected_parent
            or identity["parent_source_sha256"] != expected_parent
            or identity["source_sha256"] != canonical_hash(source["files_sha256"])
            or identity["data_sha256"] != canonical_hash(provenance)):
        raise ValueError("Source or data provenance mismatch")
    if (provenance.get("test_used") is not False or identity["total_steps"] != total
            or identity["steps_per_epoch"] != steps_per_epoch
            or identity["train_count"] != 50000 - config["validation_size"]
            or identity["validation_count"] != config["validation_size"]):
        raise ValueError("Training horizon or dataset usage mismatch")
    sequence = hashlib.sha256()
    count, timed = 0, 0
    compute, components, peaks, mechanisms = 0., {}, {}, {}
    for row in _rows(directory / "steps.jsonl"):
        count += 1
        if type(row["step"]) is not int or row["step"] != count:
            raise ValueError("Ordinary step stream is duplicated or not contiguous")
        sequence.update(_hash(row["batch_indices_sha256"]).encode("ascii"))
        _number(row["accuracy"], "train accuracy", minimum=0, maximum=1)
        _number(row["loss"], "train CE", minimum=0)
        for metric, value in row.get("mechanisms", {}).items():
            if value is None:
                continue
            value = _number(value, metric)
            epoch = (count - 1) // steps_per_epoch + 1
            point = mechanisms.setdefault((epoch, metric), dict(total=0., observations=0,
                first_observed_step=count, last_observed_step=count, final=None))
            point["total"] += value
            point["observations"] += 1
            point["last_observed_step"] = count
            point["final"] = value
        timing = row.get("clean_training")
        if timing is not None:
            if timing.get("schema") != "clean_training_v1":
                raise ValueError("Unknown clean training timing schema")
            value = _number(timing["compute_seconds"], "compute seconds", minimum=0)
            parts = timing["components"]
            if not {"forward_backward_seconds", "optimizer_seconds"} <= parts.keys():
                raise ValueError("Incomplete computation timing components")
            for key, part in parts.items():
                components[key] = components.get(key, 0.) + _number(part, key, minimum=0)
            if not math.isclose(sum(parts.values()), value, rel_tol=1e-10, abs_tol=1e-9):
                raise ValueError("Computation timing components do not sum to recorded total")
            compute += value
            timed += 1
            for key in ("cuda_peak_allocated_bytes", "cuda_peak_reserved_bytes"):
                if key in timing:
                    peaks[key] = max(peaks.get(key, 0), _number(timing[key], key, minimum=0))
    validation = list(_rows(directory / "validation.jsonl"))
    for row in validation:
        _score(row, config["validation_size"])
        if row["epoch"] != row["step"] / steps_per_epoch:
            raise ValueError("Validation epoch disagrees with step")
    if [r["step"] for r in validation] != list(range(steps_per_epoch, total + 1, steps_per_epoch)):
        raise ValueError("Completed validation trajectory is not one record per epoch")
    if (done.get("completed") is not True or done["identity"] != identity or done["arm"] != arm
            or done["step"] != total or done["total_steps"] != total or count != total):
        raise ValueError("Completion disagrees with trajectory, horizon, or identity")
    best = max(validation, key=lambda r: (r["accuracy"], -r["loss"]))
    last = validation[-1]
    for key in ("step", "accuracy", "loss"):
        if done["best"][key] != best[key] or done["last_validation"][key] != last[key]:
            raise ValueError("Completion and validation best/last disagree")
    label = dict(seed=seed, arm=arm)
    timing = dict(**label, clean_update_seconds=compute if timed == count else None,
                  update_components_seconds=components if timed == count else None,
                  validation_inference_seconds=_evaluation_seconds(validation, missing, dict(**label, split="validation")),
                  calibration_seconds=None, clean_training_seconds=None,
                  test_last_inference_seconds=None, test_best_inference_seconds=None, **peaks)
    if timed != count:
        missing.append(dict(**label, reason="clean_update_timing_missing", timed_steps=timed, steps=count))
    calibration = directory / "training_timing/calibration.json"
    if calibration.exists():
        row = _read(calibration)
        if row.get("schema") != "clean_training_v1" or row["calibration_sha256"] != _digest(directory / "calibration.json"):
            raise ValueError("Calibration timing is detached from the calibration artifact")
        timing["calibration_seconds"] = _number(row["compute_seconds"], "calibration seconds", minimum=0)
        if timing["clean_update_seconds"] is not None:
            timing["clean_training_seconds"] = compute + timing["calibration_seconds"]
    elif arm in ("static", "compartment", "srigl"):
        # These architectures have no cooperation calibration by definition.
        timing["calibration_seconds"] = 0.
        timing["clean_training_seconds"] = timing["clean_update_seconds"]
    else:
        missing.append(dict(**label, reason="calibration_timing_missing"))
    records, labels = {}, set()
    for name, score in (("last", last), ("best", best)):
        records["validation_" + name] = dict(**label, step=score["step"], epoch=score["epoch"],
            examples=score["examples"], accuracy_percent=100 * score["accuracy"], ce=score["loss"])
        checksum = _hash(done["checkpoint_" + name + "_sha256"])
        checkpoint = directory / "checkpoints" / (name + ".pt")
        if checkpoint.exists():
            if _digest(checkpoint) != checksum:
                raise ValueError("Completed checkpoint checksum mismatch: " + name)
        else:
            missing.append(dict(**label, checkpoint=name, reason="checkpoint_file_unavailable_for_hash_verification"))
        path = directory / "evaluation" / (name + ".json")
        if not path.exists():
            missing.append(dict(**label, checkpoint=name, reason="official_test_not_evaluated"))
            continue
        test = _read(path)
        _score(test, 10000)
        if (test.get("test_used_for_selection") is not False or test["source_sha256"] != expected_parent
                or test["checkpoint"] != name or test["checkpoint_sha256"] != checksum or test["step"] != score["step"]):
            raise ValueError("Test checkpoint, source, or selection policy mismatch")
        labels.add(_hash(test["labels_sha256"]))
        if path.with_suffix(".npz").exists():
            _test_predictions(path.with_suffix(".npz"), test)
        else:
            missing.append(dict(**label, checkpoint=name, reason="test_predictions_unavailable_for_recomputation"))
        timing["test_" + name + "_inference_seconds"] = _evaluation_seconds([test], missing, dict(**label, split="test", checkpoint=name))
        records["test_" + name] = dict(**label, step=test["step"], epoch=test["step"] / steps_per_epoch,
            examples=10000, accuracy_percent=100 * test["accuracy"], ce=test["loss"])
    mechanism_records = [dict(**label, epoch=epoch, metric=metric,
        mean=point["total"] / point["observations"], final=point["final"],
        observations=point["observations"], first_observed_step=point["first_observed_step"],
        last_observed_step=point["last_observed_step"])
        for (epoch, metric), point in sorted(mechanisms.items())]
    inventories = []
    for view, filename in (("initial", "inventory.json"), ("final", "inventory_final.json")):
        path = directory / filename
        if not path.exists():
            missing.append(dict(**label, inventory=view, reason="inventory_missing"))
            continue
        inventory = _read(path)
        if inventory.get("testing"):
            raise ValueError("Technical inventory cannot describe a production result")
        inventories.append(dict(**label, view=view, metrics=_inventory_fields(inventory),
                                backend=inventory.get("backend")))
    return dict(directory=directory, seed=seed, arm=arm, config=config, identity=identity, completion=done,
                sequence_sha256=sequence.hexdigest(), validation=validation, records=records, timing=timing, labels=labels,
                mechanisms=mechanism_records, inventories=inventories)


def _inventory_fields(inventory):
    fields = {}
    for name in ("active_weight_slots", "ambient_weight_slots", "trainable_parameters", "parameter_bytes", "buffer_bytes"):
        if name in inventory:
            value = inventory[name]
            if type(value) is not int or value < 0:
                raise ValueError("Invalid inventory count: " + name)
            fields[name] = value
    for layer, data in inventory.get("layers", {}).items():
        for name in ("active", "ambient"):
            value = data[name]
            if type(value) is not int or value < 0:
                raise ValueError("Invalid inventory layer count")
            fields[f"layers/{layer}/{name}"] = value
        if data["active"] > data["ambient"]:
            raise ValueError("Active inventory slots exceed ambient slots")
    if inventory.get("layers"):
        for count, key in (("active_weight_slots", "active"), ("ambient_weight_slots", "ambient")):
            if count in inventory and inventory[count] != sum(r[key] for r in inventory["layers"].values()):
                raise ValueError("Inventory total does not equal per-layer slots")
    return fields


def _operator_summaries(branches):
    per_epoch = [row for branch in branches for row in branch["mechanisms"]]
    groups = {}
    for row in per_epoch:
        groups.setdefault((row["arm"], row["epoch"], row["metric"]), []).append(row)
    summaries = []
    for (arm, epoch, metric), rows in sorted(groups.items()):
        for statistic in ("mean", "final"):
            summaries.append(dict(arm=arm, epoch=epoch, metric=metric, statistic=statistic,
                seeds=[r["seed"] for r in rows], **descriptive(r[statistic] for r in rows)))
    inventories = [row for branch in branches for row in branch["inventories"]]
    groups = {}
    for row in inventories:
        for metric, value in row["metrics"].items():
            groups.setdefault((row["arm"], row["view"], metric), []).append((row["seed"], value))
    inventory_summaries = [dict(arm=arm, view=view, metric=metric, seeds=[s for s, _ in values],
                               **descriptive(v for _, v in values))
                           for (arm, view, metric), values in sorted(groups.items())]
    return dict(per_seed_epoch=per_epoch, summaries=summaries, inventory_per_seed=inventories,
                inventory_summaries=inventory_summaries,
                scope="Per-epoch means and final observed values use only recorded, non-null mechanism observations. Final is the last observation in the epoch, not necessarily its final training step; observation counts and step bounds are retained. Across-run means and sample SD treat seeds equally. Initial/final inventories are separate.")


def _paired_metrics(full, cooperation):
    """Compensation summaries use only directions identified in BOTH arms."""
    a, b = dict(full["summary"]), dict(cooperation["summary"])
    edges = full["directed_edges"]
    if edges != cooperation["directed_edges"]:
        raise ValueError("Paired directed edge order differs")
    counts = {}
    for key in ("compensation_residual", "temporal_compensation_shift"):
        left, right = full[key], cooperation[key]
        if len(left) != len(edges) or len(right) != len(edges):
            raise ValueError("Paired compensation array lengths differ")
        common = [(x, y) for x, y in zip(left, right) if x is not None and y is not None]
        for metric in (key + "_mae", key + "_max_abs"):
            counts[metric] = len(common)
        for index, result in ((0, a), (1, b)):
            values = [abs(_number(pair[index], key)) for pair in common]
            result[key + "_mae"] = statistics.fmean(values) if values else None
            result[key + "_max_abs"] = max(values) if values else None
    return a, b, counts


def _drift(branches):
    result = dict(per_epoch=[], paired=[], paired_summary=[], missing=[], ignored_orphans=[])
    points = {}
    for branch in branches:
        seed, arm, directory = branch["seed"], branch["arm"], branch["directory"]
        if arm not in ("cooperation", "random_tree", "full"):
            continue
        path = directory / "calibration_drift/baseline.json"
        if not path.exists():
            result["missing"].append(dict(seed=seed, arm=arm, reason="baseline_missing"))
            continue
        baseline = _read(path)
        active = {(v["step"], v["session_id"]): v for v in branch["validation"]}
        seen = set()
        for row in itertools.chain([baseline], _rows(directory / "calibration_drift/observations.jsonl")):
            contract = row["comparison_contract"]
            if (row.get("schema") != "calibration_drift_observation_v1" or row["seed"] != seed or row["arm"] != arm
                    or contract["recipe"] != branch["config"] or canonical_hash(contract) != row["comparison_contract_sha256"]
                    or contract["engine_source_hash"] != branch["identity"]["parent_source_sha256"]
                    or canonical_hash(contract["data_metadata"]) != branch["identity"]["data_sha256"]):
                raise ValueError("Drift provenance mismatch")
            for key in ("panel_sha256", "comparison_contract_sha256", "calibration_fingerprint"):
                if _hash(row[key]) != baseline[key]:
                    raise ValueError("Drift identity changed: " + key)
            if row is baseline:
                if row["step"] != 0 or row["epoch"] != 0 or row.get("validation_session_id") is not None:
                    raise ValueError("Drift baseline is not the initial observation")
            else:
                if row.get("baseline_sha256") != canonical_hash(baseline):
                    raise ValueError("Drift baseline checksum mismatch")
                key = (row["step"], row.get("validation_session_id"))
                if key not in active:
                    result["ignored_orphans"].append(dict(seed=seed, arm=arm, step=row["step"], session=key[1]))
                    continue
                if key in seen or row["epoch"] != active[key]["epoch"]:
                    raise ValueError("Duplicate or inconsistent active drift observation")
                seen.add(key)
            if row["metrics"].get("schema") != "fixed_panel_gate_drift_v1":
                raise ValueError("Unknown drift metrics schema")
            for name, value in row["metrics"]["summary"].items():
                if value is not None:
                    _number(value, name)
            points[(seed, arm, row["step"])] = row
            result["per_epoch"].append(dict(seed=seed, arm=arm, step=row["step"], epoch=row["epoch"], **row["metrics"]["summary"]))
        for step, session in active.keys() - seen:
            result["missing"].append(dict(seed=seed, arm=arm, step=step, reason="active_validation_without_drift"))
    groups = {}
    for seed, step in sorted({(seed, step) for seed, arm, step in points if arm in ("full", "cooperation")}):
        full, coop = points.get((seed, "full", step)), points.get((seed, "cooperation", step))
        if full is None or coop is None:
            result["missing"].append(dict(seed=seed, step=step, reason="paired_observation_missing"))
            continue
        if any(full[k] != coop[k] for k in ("panel_sha256", "comparison_contract_sha256", "calibration_fingerprint", "epoch")):
            raise ValueError("Full/cooperation drift observations are not paired")
        a, b, counts = _paired_metrics(full["metrics"], coop["metrics"])
        contract = copy.deepcopy(full["comparison_contract"])
        contract["recipe"].pop("seed")
        group = canonical_hash(contract)
        for metric in sorted(set(a) | set(b)):
            left, right = a.get(metric), b.get(metric)
            row = dict(seed=seed, step=step, epoch=full["epoch"], metric=metric, group_sha256=group,
                       full=left, cooperation=right, common_directions=counts.get(metric),
                       full_minus_cooperation=left-right if left is not None and right is not None else None)
            result["paired"].append(row)
            groups.setdefault((group, step, full["epoch"], metric), []).append(row)
    for (group, step, epoch, metric), rows in sorted(groups.items()):
        identified = [r for r in rows if r["full_minus_cooperation"] is not None]
        result["paired_summary"].append(dict(group_sha256=group, step=step, epoch=epoch, metric=metric,
            seeds=[r["seed"] for r in identified], n_unidentified_seeds=len(rows)-len(identified),
            **descriptive(r["full_minus_cooperation"] for r in identified)))
    result["sign"] = "full minus cooperation; positive drift is larger mismatch, not a causal estimate of accuracy loss"
    return result


def _benchmarks(branches):
    profiles, groups, inputs = [], {}, {}
    for branch in branches:
        for path in sorted((branch["directory"] / "benchmarks").glob("*/measurements.json")):
            record = _read(path)
            request = record["request"]
            if (request != _read(path.parent / "request.json") or request["config"] != branch["config"]
                    or request["arm"] != branch["arm"] or request["seed"] != branch["seed"]
                    or request["checkpoint_sha256"] != branch["completion"]["checkpoint_last_sha256"]
                    or record["checkpoint_step"] != branch["completion"]["step"] or record.get("checkpoint_unchanged") is not True):
                raise ValueError("Architecture benchmark request/checkpoint mismatch")
            for name in ("batch_size", "warmup", "iterations"):
                if type(request[name]) is not int or request[name] < 1:
                    raise ValueError("Invalid benchmark " + name)
            key = (branch["seed"], request["batch_size"])
            fingerprint = tuple(_hash(record[k]) for k in ("input_sha256", "labels_sha256", "input_indices_sha256"))
            if key in inputs and inputs[key] != fingerprint:
                raise ValueError("Benchmarked image batches differ within a seed")
            inputs[key] = fingerprint
            recipe = {k: v for k, v in branch["config"].items() if k != "seed"}
            group = canonical_hash(dict(recipe=recipe, hardware=record["hardware"],
                batch_size=request["batch_size"], warmup=request["warmup"], iterations=request["iterations"]))
            if set(record["results"]) != set(request["modes"]):
                raise ValueError("Benchmark modes differ from request")
            for mode, metrics in record["results"].items():
                if mode not in ("training", "inference") or metrics.get("final_output_finite") is not True:
                    raise ValueError("Invalid benchmark mode or final output")
                latencies = metrics["latencies_ms"]
                if len(latencies) != request["iterations"] or metrics["batches"] != len(latencies):
                    raise ValueError("Benchmark iteration count mismatch")
                for v in latencies:
                    if _number(v, "latency", minimum=0) == 0:
                        raise ValueError("Zero benchmark latency")
                mean = statistics.fmean(latencies)
                if not math.isclose(mean, metrics["mean_ms"], rel_tol=1e-10, abs_tol=1e-10):
                    raise ValueError("Mean latency differs from raw measurements")
                profile = dict(seed=branch["seed"], arm=branch["arm"], mode=mode,
                               batch_size=request["batch_size"], group_sha256=group,
                               measurements=str(path), metrics={})
                for metric, value in metrics.items():
                    if type(value) not in (int, float):
                        continue
                    profile["metrics"][metric] = _number(value, metric, minimum=0)
                    groups.setdefault((group, branch["arm"], mode, request["batch_size"], metric), {}).setdefault(branch["seed"], []).append(value)
                profiles.append(profile)
    summaries = []
    for (group, arm, mode, batch_size, metric), by_seed in sorted(groups.items()):
        # Repeated profiles are averaged within seed before between-seed SD.
        per_seed = {str(s): statistics.fmean(v) for s, v in sorted(by_seed.items())}
        summaries.append(dict(group_sha256=group, arm=arm, mode=mode, batch_size=batch_size,
                              metric=metric, per_seed=per_seed, **descriptive(per_seed.values())))
    return dict(profiles=profiles, summaries=summaries,
                scope="Warmed ordinary training/inference execution; separate from retained training time. Never infer exclusive GPU use from throughput alone.")


def aggregate(runs):
    """Return JSON-ready validated metrics; reject inconsistent completed runs."""
    root = Path(runs).resolve()
    seed_dirs = sorted((p for p in root.glob("seed_*") if p.is_dir()), key=lambda p: int(p.name[5:]))
    if not seed_dirs:
        raise ValueError("No seed_N directories under " + str(root))
    seeds = [int(p.name[5:]) for p in seed_dirs]
    if len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds):
        raise ValueError("Repeated or negative seed directory identifiers")
    result = dict(schema="troponet_metrics_v1", runs=str(root), seeds=seeds, arms=list(ARMS), incomplete=[], missing=[],
                  metric_rows={name: [] for name in ("validation_last", "validation_best", "test_last", "test_best")})
    branches, configs, sources, datasets, environments, label_hashes = [], set(), set(), set(), set(), set()
    for seed_dir in seed_dirs:
        seed = int(seed_dir.name[5:])
        manifest = _read(seed_dir / "run_manifest.json")
        for arm in ARMS:
            directory = seed_dir / arm
            if not (directory / "completion.json").exists():
                result["incomplete"].append(dict(seed=seed, arm=arm, reason="not_completed"))
                continue
            try:
                branch = _branch(directory, manifest, seed, arm, result["missing"])
            except (OSError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"seed {seed}/{arm}: {exc}") from exc
            branches.append(branch)
            configs.add(canonical_hash({k: v for k, v in branch["config"].items() if k != "seed"}))
            identity = branch["identity"]
            sources.add((identity["source_sha256"], identity["parent_source_sha256"]))
            datasets.add(identity["data_sha256"])
            environments.add(canonical_hash({k: identity.get(k) for k in (
                "torch_version", "numpy_version", "cudnn_version", "cuda_version", "native_sparse")}))
            label_hashes.update(branch["labels"])
            for view, row in branch["records"].items():
                result["metric_rows"][view].append(row)
    if not branches:
        raise ValueError("No completed branches to aggregate")
    for name, values in (("recipes beyond seed", configs), ("source", sources), ("data", datasets),
                         ("runtime environments", environments), ("test label order", label_hashes)):
        if len(values) > 1:
            raise ValueError("Cannot pool differing " + name)
    for seed in {b["seed"] for b in branches}:
        if len({b["sequence_sha256"] for b in branches if b["seed"] == seed}) > 1:
            raise ValueError(f"seed {seed}: unpaired training batch sequences")
    summaries, paired, deltas = [], [], []
    for view, rows in result["metric_rows"].items():
        indexed = {(r["seed"], r["arm"]): r for r in rows}
        for arm in ARMS:
            seeds = sorted(s for s, a in indexed if a == arm)
            for metric in ("accuracy_percent", "ce"):
                summaries.append(dict(view=view, arm=arm, metric=metric, seeds=seeds,
                                      **descriptive(indexed[(s, arm)][metric] for s in seeds)))
        for left, right in itertools.combinations(ARMS, 2):
            common = sorted({s for s, a in indexed if a == left} & {s for s, a in indexed if a == right})
            for metric in ("accuracy_percent", "ce"):
                values = [indexed[(s, left)][metric] - indexed[(s, right)][metric] for s in common]
                deltas.extend(dict(view=view, left=left, right=right, seed=s, metric=metric, left_minus_right=v) for s, v in zip(common, values))
                paired.append(dict(view=view, left=left, right=right, metric=metric, paired_seeds=common,
                    unit="percentage points" if metric == "accuracy_percent" else "cross-entropy",
                    sign="left minus right; higher accuracy / lower CE is better", **descriptive(values)))
    timings = [b["timing"] for b in branches]
    timing_summaries = []
    for arm in ARMS:
        rows = [r for r in timings if r["arm"] == arm]
        for metric in sorted({k for r in rows for k, v in r.items() if k not in ("seed", "arm", "update_components_seconds")}):
            available = [r for r in rows if r.get(metric) is not None]
            timing_summaries.append(dict(arm=arm, metric=metric, seeds=[r["seed"] for r in available],
                                        **descriptive(r[metric] for r in available)))
    result.update(summaries=summaries, paired_contrasts=paired, paired_per_seed=deltas,
                  timing_per_seed=timings, timing_summaries=timing_summaries,
                  provenance=dict(source_sha256=sorted(sources)[0][0], parent_source_sha256=sorted(sources)[0][1],
                                  data_sha256=next(iter(datasets)), recipe_without_seed_sha256=next(iter(configs)),
                                  runtime_sha256=next(iter(environments))),
                  calibration_drift=_drift(branches), architecture_benchmarks=_benchmarks(branches),
                  operator_metrics=_operator_summaries(branches),
                  statistical_scope="Seeds are replicates; sample SD uses n-1 and is null for fewer than two seeds. Best/last and validation/test are separate estimands; missing data are never zero-filled.",
                  timing_scope="Clean training = retained forward/backward + optimizer + rewiring + initial calibration (also shown separately). Validation/test inference are separate. Attempt wall times, interrupted/replayed work, checkpoints, logging, diagnostic panels, and warm-up benchmarks are excluded.")
    return result
