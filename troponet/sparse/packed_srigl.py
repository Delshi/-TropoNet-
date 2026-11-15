"""Matched-start SRigL policy on packed parameters and packed Adam state.

Ordinary execution uses the supplied packed backend. On scheduled topology
steps only, output hooks compute the full hypothetical dW with blocked products.
The frozen v027 decision function consumes transient magnitude/selection arrays,
preserving its global ranking, ties, neuron ablation and corrected survivor cap.
Those event-only arrays are released after the event; no dense weight or mask is
retained by this adapter. This is a matched-initialization variant, not the
author's random initialization or SGD recipe. It follows the pinned v027 policy,
including that version's documented correction to the author survivor cap.

Call before_step before forward/backward, then optimizer.step, then after_step.
Checkpoint model, optimizer and adapter between completed steps. Reconstruct a
resumed adapter with initialize=False after restoring the model and optimizer.
"""
from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .packed_layers import PackedConv2d, PackedLinear, _core, replace_support
from .packed_optimizer import PackedModelAdam
from .packed_state import PackedCoordinateMetadata


STRUCTURAL_DEFAULTS = {"delta": 100, "alpha": .3, "gamma_sal": .3, "end_fraction": .75}
_VENDOR_PATH = Path(__file__).resolve().parents[1] / "reference/srigl.py"
_PACKED = (PackedConv2d, PackedLinear)


def _vendor():
    from ..reference import srigl
    return srigl


def _layers(model):
    return {name: layer for name, layer in model.named_modules()
            if isinstance(layer, (*_PACKED, nn.Conv2d, nn.Linear))}


def _shape(layer):
    return layer.weight_shape if isinstance(layer, _PACKED) else tuple(layer.weight.shape)


@torch.no_grad()
def rewire_support(layer, dense_gradient, sparsity, drop_fraction, gamma_sal=.3, ablate=True):
    """Exact frozen decision using explicitly transient ambient score scratch.

    Returns CSR support, vendor event fields, and accounted explicit input
    scratch. Internal torch.sort/topk/vendor temporaries are additionally present;
    actual event peak must be measured by the surrounding guarded run.
    """
    if not isinstance(layer, _PACKED):
        raise TypeError("rewire_support requires a packed layer")
    if (dense_gradient.shape != layer.weight_shape or dense_gradient.device != layer.values.device
            or dense_gradient.dtype != layer.values.dtype):
        raise ValueError("Candidate gradient must match the full layer geometry/dtype/device")
    layout = layer._get_layout()
    magnitude = layer.values.new_zeros(layer.weight_shape)
    magnitude.flatten().index_copy_(0, layout.flat_indices, layer.values.detach().abs())
    membership = torch.zeros(layer.weight_shape, dtype=torch.bool, device=layer.values.device)
    membership.flatten()[layout.flat_indices] = True
    selected, event = _vendor().rewire_masks(magnitude, dense_gradient, membership,
                                            sparsity, drop_fraction, gamma_sal, ablate)
    coordinates = selected.reshape(layout.rows, layout.columns).nonzero(as_tuple=False)
    row, col = coordinates[:, 0], coordinates[:, 1].contiguous()
    crow = torch.cat((col.new_zeros(1), torch.bincount(row, minlength=layout.rows).cumsum(0)))
    cost = dict(ambient_coordinates=magnitude.numel(),
                explicit_score_bytes=magnitude.numel() * magnitude.element_size(),
                explicit_membership_bytes=membership.numel() * membership.element_size(),
                internal_vendor_sort_topk_scratch_measured=False)
    return crow, col, event, cost


@torch.no_grad()
def _raw_candidate(layer, x, upstream):
    """Same blocked hypothetical-gradient products as frozen sparse_ops.py."""
    layout = layer._get_layout()
    capacity = _core._tile_capacity(x, layout, layer.workspace_bytes)
    candidate = layer.values.new_zeros(layer.weight_shape)
    products = flops = 0
    if isinstance(layer, PackedLinear):
        inputs = x.reshape(-1, layout.columns)
        deltas = upstream.reshape(-1, layout.rows)
        for start in range(0, inputs.shape[0], capacity):
            stop = min(start + capacity, inputs.shape[0])
            delta = deltas[start:stop].T.contiguous()
            patches = inputs[start:stop].T.contiguous()
            candidate.addmm_(delta, patches.T)
            products += 1
            flops += 2 * layout.rows * layout.columns * (stop - start)
    else:
        kernel = layer.weight_shape[-2:]
        for tile in _core._tiles(x.shape[0], upstream.shape[-2], upstream.shape[-1], capacity):
            b0, b1, y0, y1, x0, x1 = tile
            cropped, _, _ = _core._crop(x, tile, kernel, layer.stride, layer.padding, layer.dilation)
            delta = _core._columns(upstream[b0:b1, :, y0:y1, x0:x1].reshape(b1-b0, layout.rows, -1))
            patches = _core._columns(F.unfold(cropped, kernel, dilation=layer.dilation, stride=layer.stride))
            candidate.reshape(layout.rows, layout.columns).addmm_(delta, patches.T)
            products += 1
            flops += 2 * layout.rows * layout.columns * patches.shape[1]
    return candidate, products, flops


def _replace_child(model, name, replacement):
    parent, _, child = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, child, replacement)


@torch.no_grad()
def _replacement(layer, crow, col):
    replacement, mapping = replace_support(layer, crow, col)
    for attribute in ("source_editable", "exception_reason"):
        if hasattr(layer, attribute):
            setattr(replacement, attribute, getattr(layer, attribute))
    existing = mapping >= 0
    if layer.values.grad is not None:
        replacement.values.grad = torch.zeros_like(replacement.values)
        replacement.values.grad[existing] = layer.values.grad[mapping[existing]]
    if layer.bias is not None and layer.bias.grad is not None:
        replacement.bias.grad = layer.bias.grad.detach().clone()
    if hasattr(layer, "coordinate_metadata"):
        old = layer.coordinate_metadata
        count = int((~existing).sum())
        start = int(old.next_generation)
        if start > torch.iinfo(torch.long).max - count:
            raise OverflowError("SRigL coordinate generation allocator exhausted")
        generation = col.new_zeros(col.shape)
        protection = col.new_zeros(col.shape)
        generation[existing] = old.generation[mapping[existing]]
        protection[existing] = old.protected_until[mapping[existing]]
        generation[~existing] = torch.arange(count, device=col.device) + start
        metadata = PackedCoordinateMetadata.from_layer(
            replacement, output_ids=old.output_ids, input_ids=old.input_ids,
            generation=generation, protected_until=protection, next_generation=start + count)
        replacement.add_module("coordinate_metadata", metadata)
    return replacement, mapping


class PackedSRigLAdapter:
    """Fixed SRigL schedule for an already paired PackedModel and PackedModelAdam."""

    FORMAT_VERSION = 1

    def __init__(self, model, optimizer, total_steps, seed=0, density=.1, *, initialize=True,
                 candidate_budget_bytes=256 << 20, no_ablation_module_names=("linear",)):
        if not isinstance(optimizer, PackedModelAdam) or optimizer._model is not model:
            raise TypeError("Packed SRigL requires this model's PackedModelAdam")
        if isinstance(total_steps, bool) or not isinstance(total_steps, int) or total_steps < 1:
            raise ValueError("total_steps must be positive")
        if isinstance(candidate_budget_bytes, bool) or not isinstance(candidate_budget_bytes, int) or candidate_budget_bytes < 1:
            raise ValueError("candidate_budget_bytes must be positive")
        self.model, self.optimizer = model, optimizer
        self.total_steps, self.seed, self.density = total_steps, int(seed), float(density)
        self.delta, self.alpha, self.gamma_sal = 100, .3, .3
        self.T_end = int(total_steps * .75)
        self.candidate_budget_bytes = candidate_budget_bytes
        self.no_ablation_module_names = tuple(no_ablation_module_names)
        self.layers = _layers(model)
        if not self.layers or "" in self.layers:
            raise ValueError("Use a containing model with named Conv/Linear layers")
        self.shapes = {name: _shape(layer) for name, layer in self.layers.items()}
        self.sparsities = dict(zip(self.layers, _vendor().erk_sparsities(list(self.shapes.values()), density)))
        for name, layer in self.layers.items():
            sparse = self.sparsities[name] > 0
            if sparse != isinstance(layer, _PACKED):
                raise ValueError("Paired model disagrees with SRigL ERK dense/sparse allocation: " + name)
            if hasattr(layer, "mask"):
                raise ValueError("Packed SRigL does not accept persistent ambient masks")
            if sparse:
                fan = layer.crow_indices.diff()
                active = fan[fan > 0]
                budget = int(math.prod(layer.weight_shape) * (1 - self.sparsities[name]))
                expected = budget // (len(fan) if initialize else active.numel()) if active.numel() else 0
                if (not active.numel() or not bool((active == expected).all())
                        or initialize and active.numel() != fan.numel()):
                    raise ValueError("Paired support violates SRigL constant fan-in allocation: " + name)
                if not layer.values.requires_grad:
                    raise ValueError("SRigL candidate capture requires trainable packed values")
        optimizer._check_support()
        if initialize and any(bool((fields["age"] != 0).any()) for fields in optimizer.state.values()):
            raise ValueError("Matched SRigL initialization requires fresh Adam state")
        optimizer.chi_enabled = False
        self.step = self.rigl_steps = 0
        self._pending_step = self._closed = False
        self._handles, self._records = [], []
        self._candidate_grads, self._backwards = {}, {}
        self._cost, self._last_event = {}, None
        self.policy_sha256 = hashlib.sha256(_VENDOR_PATH.read_bytes()).hexdigest()

    @property
    def next_step_rewires(self):
        return (self.step + 1) % self.delta == 0 and self.step + 1 < self.T_end

    def _release_event(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for record in self._records:
            record.clear()
        self._records.clear()
        self._candidate_grads.clear()
        self._backwards.clear()

    def transient_report(self):
        candidates = sum(t.numel() * t.element_size() for t in self._candidate_grads.values())
        inputs = {}
        for record in self._records:
            if "input" in record:
                tensor = record["input"]
                storage = tensor.untyped_storage()
                inputs[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
        return dict(candidate_gradient_bytes=candidates, retained_input_storage_bytes=sum(inputs.values()),
                    hook_count=len(self._handles), persistent_ambient_weight_or_mask_bytes=0)

    def _weight_hook(self, name):
        def hook(gradient):
            self._backwards[name] = self._backwards.get(name, 0) + 1
            if self._backwards[name] != 1:
                raise RuntimeError("Multiple backwards in one SRigL step are unsupported")
            return gradient
        return hook

    def _forward_hook(self, name):
        def hook(layer, inputs, output):
            if len(inputs) != 1 or not isinstance(output, torch.Tensor) or not output.requires_grad:
                raise RuntimeError("SRigL candidate capture needs a differentiable tensor output")
            record = {"input": inputs[0].detach(), "used": False}
            self._records.append(record)
            self._cost["retained_input_peak_storage_bytes"] = max(
                self._cost["retained_input_peak_storage_bytes"],
                self.transient_report()["retained_input_storage_bytes"])
            def capture(gradient):
                if record.get("used", True):
                    raise RuntimeError("Multiple backwards in one SRigL step are unsupported")
                record["used"] = True
                x = record.pop("input")
                size = math.prod(layer.weight_shape) * layer.values.element_size()
                current = self.transient_report()["candidate_gradient_bytes"]
                if current + size > self.candidate_budget_bytes:
                    raise MemoryError("SRigL transient candidate buffers exceed their explicit budget")
                candidate, products, flops = _raw_candidate(layer, x, gradient.detach())
                self._cost["candidate_allocated_bytes"] += size
                self._cost["candidate_peak_buffer_bytes"] = max(self._cost["candidate_peak_buffer_bytes"], current + size)
                self._cost["candidate_gradient_products"] += products
                self._cost["candidate_multiply_add_flops"] += flops
                if name in self._candidate_grads:
                    self._candidate_grads[name].add_(candidate)
                else:
                    self._candidate_grads[name] = candidate
                return gradient
            self._handles.append(output.register_hook(capture))
        return hook

    def before_step(self):
        if self._closed or self._pending_step:
            raise RuntimeError("SRigL adapter is closed or its previous step is incomplete")
        self.optimizer._check_support()
        current = _layers(self.model)
        if set(current) != set(self.layers) or any(current[name] is not layer for name, layer in self.layers.items()):
            raise ValueError("SRigL model changed outside the adapter")
        self.optimizer.chi_enabled = False
        self._cost = dict(candidate_allocated_bytes=0, candidate_peak_buffer_bytes=0,
                          candidate_gradient_products=0, candidate_multiply_add_flops=0,
                          retained_input_peak_storage_bytes=0)
        if self.next_step_rewires:
            total = sum(math.prod(layer.weight_shape) * layer.values.element_size()
                        for layer in self.layers.values() if isinstance(layer, _PACKED))
            if total > self.candidate_budget_bytes:
                raise MemoryError("SRigL event candidates exceed candidate_budget_bytes")
            for name, layer in self.layers.items():
                if isinstance(layer, _PACKED):
                    self._handles.append(layer.register_forward_hook(self._forward_hook(name)))
                    self._handles.append(layer.values.register_hook(self._weight_hook(name)))
        self._pending_step = True

    @torch.no_grad()
    def after_step(self):
        if not self._pending_step:
            raise RuntimeError("Call before_step before the ordinary forward/backward")
        if not self.next_step_rewires:
            self.step += 1
            self._pending_step, self._last_event = False, None
            return None
        scheduled = self.step + 1
        drop = self.alpha / 2 * (1 + math.cos(scheduled * math.pi / self.T_end))
        proposals, maps, events, costs = {}, {}, [], {}
        try:
            for name, layer in self.layers.items():
                if not isinstance(layer, _PACKED):
                    continue
                if name not in self._candidate_grads or self._backwards.get(name) != 1:
                    raise RuntimeError("Missing complete candidate gradient for topology update: " + name)
                crow, col, event, cost = rewire_support(layer, self._candidate_grads.pop(name),
                    self.sparsities[name], drop, self.gamma_sal, name not in self.no_ablation_module_names)
                events.append(dict(layer=name, **event))
                costs[name] = cost
                if torch.equal(crow, layer.crow_indices) and torch.equal(col, layer.col_indices):
                    continue
                replacement, mapping = _replacement(layer, crow, col)
                proposals[name] = replacement
                maps[name + ".values"] = mapping
                if layer.bias is not None:
                    maps[name + ".bias"] = torch.arange(layer.bias.numel(), device=layer.bias.device)
            originals = {name: self.layers[name] for name in proposals}
            try:
                for name, replacement in proposals.items():
                    _replace_child(self.model, name, replacement)
                if proposals:
                    self.optimizer.rebind(self.model, maps)
            except BaseException:
                for name, original in originals.items():
                    _replace_child(self.model, name, original)
                raise
            self.layers.update(proposals)
            self.step, self.rigl_steps = scheduled, self.rigl_steps + 1
            event = dict(step=self.step, event="srigl_rewire", drop_fraction=drop, layers=events,
                         **{key: sum(row[key] for row in events)
                            for key in ("added", "removed", "neurons_removed", "neurons_reactivated")},
                         work=dict(self._cost, selection_inputs=costs,
                                   scope="event-only all-coordinate candidates and selection scratch; no sampled policy",
                                   vendor_internal_scratch_and_allocator_peak_not_in_byte_counts=True))
            self._pending_step = False
            self._last_event = copy.deepcopy(event)
            return event
        finally:
            self._release_event()

    def _settings(self):
        return dict(total_steps=self.total_steps, delta=self.delta, T_end=self.T_end,
                    density=self.density, alpha=self.alpha, gamma_sal=self.gamma_sal,
                    sparsities=self.sparsities, shapes=self.shapes,
                    no_ablation_module_names=self.no_ablation_module_names,
                    initialization="supplied paired packed support; no author random initialization")

    def state_dict(self):
        if self._pending_step:
            raise RuntimeError("Checkpoint SRigL only between complete ordinary steps")
        self.optimizer._check_support()
        return dict(format_version=self.FORMAT_VERSION, settings=self._settings(),
                    policy_sha256=self.policy_sha256, step=self.step, rigl_steps=self.rigl_steps,
                    supports={name: dict(crow_indices=layer.crow_indices.detach().clone(),
                                         col_indices=layer.col_indices.detach().clone())
                              for name, layer in self.layers.items() if isinstance(layer, _PACKED)},
                    last_event=copy.deepcopy(self._last_event))

    def load_state_dict(self, state):
        if self._pending_step:
            raise RuntimeError("Cannot restore SRigL during an incomplete step")
        if (state.get("format_version") != self.FORMAT_VERSION or state.get("settings") != self._settings()
                or state.get("policy_sha256") != self.policy_sha256):
            raise ValueError("Packed SRigL checkpoint schedule/allocation/policy mismatch")
        expected = {name for name, layer in self.layers.items() if isinstance(layer, _PACKED)}
        if set(state["supports"]) != expected:
            raise ValueError("Packed SRigL checkpoint layers differ")
        for name, support in state["supports"].items():
            for key in ("crow_indices", "col_indices"):
                current = getattr(self.layers[name], key)
                if support[key].dtype != current.dtype or not torch.equal(support[key].to(current.device), current):
                    raise ValueError("Packed SRigL checkpoint support differs: " + name)
        step, rigl_steps = int(state["step"]), int(state["rigl_steps"])
        expected_events = max(0, min(step, self.T_end - 1) // self.delta)
        if step < 0 or rigl_steps != expected_events:
            raise ValueError("Packed SRigL checkpoint counters are inconsistent")
        self.optimizer._check_support()
        self._release_event()
        self.step, self.rigl_steps = step, rigl_steps
        self.optimizer.chi_enabled = False
        self._last_event = copy.deepcopy(state.get("last_event"))

    @torch.no_grad()
    def structure(self):
        rows = []
        weights = set()
        for name, layer in self.layers.items():
            shape = _shape(layer)
            parameter = layer.values if isinstance(layer, _PACKED) else layer.weight
            weights.add(id(parameter))
            fan = (layer.crow_indices.diff() if isinstance(layer, _PACKED)
                   else torch.full((shape[0],), math.prod(shape[1:]), device=parameter.device, dtype=torch.long))
            active = fan[fan > 0]
            rows.append(dict(layer=name, shape=list(shape), parameters=math.prod(shape),
                             connections=int(fan.sum()), nonzero_weights=int(torch.count_nonzero(parameter)),
                             neurons=shape[0], active_neurons=active.numel(), ablated_neurons=shape[0]-active.numel(),
                             fan_in_min=int(active.min()) if active.numel() else 0,
                             fan_in_max=int(active.max()) if active.numel() else 0,
                             target_sparsity=self.sparsities[name]))
        other = sum(p.numel() for p in self.model.parameters() if id(p) not in weights)
        return dict(representation="packed_values_csr_with_explicit_dense_exceptions", step=self.step,
                    rigl_steps=self.rigl_steps, mask_bytes=0, layers=rows,
                    parameters=other + sum(row["parameters"] for row in rows),
                    active_parameters=other + sum(row["connections"] for row in rows),
                    stored_parameter_elements=sum(p.numel() for p in self.model.parameters()),
                    **{key: sum(row[key] for row in rows) for key in
                       ("connections", "nonzero_weights", "neurons", "active_neurons", "ablated_neurons")},
                    transient=self.transient_report())

    def close(self):
        self._release_event()
        self._pending_step, self._closed = False, True
