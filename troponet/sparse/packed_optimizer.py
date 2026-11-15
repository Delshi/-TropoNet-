"""Packed-model Adam adapter with v027 equations and channel diagnostics.

This is part of the in-progress whole-pipeline packed backend. Every trainable
edge is a values[E] parameter; the inherited optimizer allocates E-sized state.
No dense ambient weight/gradient is reconstructed. Channel diagnostics retain
their historical names, which are labels and not hidden parameter aliases.
"""
from __future__ import annotations

import math

import torch

from .packed_layers import PackedConv2d, PackedLinear


def _reference():
    from ..reference import optimizer
    return optimizer


StructuralAdam = _reference().StructuralAdam
IDENTITY_FIELDS = ("output_ids", "input_ids", "generation")


def _parameter_name(module_name, suffix):
    return module_name + "." + suffix if module_name else suffix


def _parameter_signature(parameter):
    # Parameter value versions change on every legitimate optimizer update.
    return (id(parameter), tuple(parameter.shape), parameter.device, parameter.dtype)


def _identity_layers(model):
    return {name: layer for name, layer in model.named_modules()
            if isinstance(layer, (PackedConv2d, PackedLinear, torch.nn.Conv2d, torch.nn.Linear))
            and isinstance(getattr(layer, "coordinate_metadata", None), torch.nn.Module)}


def _identity_signature(layer):
    metadata = layer.coordinate_metadata
    weight = layer.values if isinstance(layer, (PackedConv2d, PackedLinear)) else layer.weight
    shape = layer.weight_shape if isinstance(layer, (PackedConv2d, PackedLinear)) else tuple(weight.shape)
    sizes = (shape[0], shape[1], weight.numel())
    fields = []
    for key, size in zip(IDENTITY_FIELDS, sizes):
        tensor = getattr(metadata, key, None)
        if (not isinstance(tensor, torch.Tensor) or tensor.shape != (size,)
                or tensor.dtype != torch.long or tensor.device != weight.device):
            raise ValueError("Invalid optimizer coordinate identity field: " + key)
        fields.append((id(tensor), tensor._version, tuple(tensor.shape), tensor.device, tensor.dtype))
    # Protection clocks and the generation allocator are mutable lifecycle state,
    # not changes to the identities of the currently owned coordinates.
    return id(metadata), tuple(fields)


def _layers(model):
    return {(name + ".values" if name else "values"): layer
            for name, layer in model.named_modules()
            if isinstance(layer, (PackedConv2d, PackedLinear))}


def _signature(layer):
    tensors = (layer.values, layer.crow_indices, layer.col_indices)
    # Weight value versions change on every Adam step; support versions must not.
    return (tuple(layer.weight_shape), id(tensors[0]), tensors[0].device, tensors[0].dtype,
            tuple((id(t), t._version, tuple(t.shape), t.device, t.dtype)
                  for t in tensors[1:]))


def _channel_squares(values, order, lengths):
    """O(E+channels) reduction with deterministic segment sums.

    A cached ordering groups coordinates without a dense ambient tensor.
    segment_reduce, unlike scatter_add on CUDA, has no cross-row atomic adds.
    Empty channel segments return zero. The result is diagnostic only.
    """
    ordered = values if order is None else values.index_select(0, order)
    return torch.segment_reduce(ordered.square(),
                                "sum", lengths=lengths).sqrt()


class PackedModelAdam(StructuralAdam):
    """Unchanged Adam equations, explicit packed topology/state correspondence."""

    def __init__(self, model, **kwargs):
        super().__init__(model, **kwargs)
        self._model = model
        self._parameter_signatures = {name: _parameter_signature(parameter)
                                      for name, parameter in self.parameters.items()}
        self._packed = _layers(model)
        self._signatures = {name: _signature(layer) for name, layer in self._packed.items()}
        self._identity_layers = _identity_layers(model)
        self._identity_signatures = {name: _identity_signature(layer)
                                     for name, layer in self._identity_layers.items()}
        self._collect_channels = False
        self._seen = set()
        self._candidate_channel_updates = {}
        self._channel_specs = {}

    def _check_support(self):
        current_parameters = dict(self._model.named_parameters())
        if set(current_parameters) != set(self.parameters):
            raise ValueError("Model parameter names changed without optimizer.rebind")
        for name, parameter in current_parameters.items():
            if (parameter is not self.parameters[name]
                    or self._parameter_signatures[name] != _parameter_signature(parameter)):
                raise ValueError("Model parameter changed without optimizer.rebind: " + name)
        current_layers = _layers(self._model)
        if set(current_layers) != set(self._packed):
            raise ValueError("Packed layer set changed without optimizer.rebind")
        for name, layer in self._packed.items():
            if (current_layers[name] is not layer or self._signatures[name] != _signature(layer)
                    or self.parameters[name] is not layer.values):
                raise ValueError("Packed support changed without optimizer.rebind: " + name)
        current_identities = _identity_layers(self._model)
        if set(current_identities) != set(self._identity_layers):
            raise ValueError("Coordinate metadata layers changed without optimizer.rebind")
        for name, layer in current_identities.items():
            if self._identity_signatures[name] != _identity_signature(layer):
                raise ValueError("Coordinate identity changed without optimizer.rebind: " + name)

    def _proposal(self, name):
        proposal = super()._proposal(name)
        if (proposal is None or not self._collect_channels or name in self._seen
                or name not in self._packed):
            return proposal
        self._seen.add(name)
        layer = self._packed[name]
        module_name = name[:-7] if name.endswith(".values") else ""
        role = module_name.rsplit(".", 1)[-1]
        if not isinstance(layer, PackedConv2d) or role not in ("conv1", "conv2"):
            return proposal
        layout = layer._get_layout()
        if role == "conv1":
            if name not in self._channel_specs:
                self._channel_specs[name] = (None, layout.crow.diff())
        else:
            if name not in self._channel_specs:
                coordinates = layout.col // math.prod(layer.weight_shape[2:])
                self._channel_specs[name] = (
                    torch.argsort(coordinates, stable=True),
                    torch.bincount(coordinates, minlength=layer.weight_shape[1]))
        order, lengths = self._channel_specs[name]
        actual_change = proposal[0] - layer.values.detach()
        self._candidate_channel_updates[module_name + ".weight"] = {
            "update_l2": _channel_squares(actual_change, order, lengths),
            "before_l2": _channel_squares(layer.values.detach(), order, lengths),
            "gradient_l2": _channel_squares(layer.values.grad.detach(), order, lengths),
        }
        return proposal

    @torch.no_grad()
    def step(self):
        self._check_support()
        self._collect_channels = self.track_channel_updates
        self._seen = set()
        self._candidate_channel_updates = {}
        # Empty support has no coordinates to update, including if an external
        # caller supplied an empty grad rather than the layer's usual None.
        empty_gradients = [(p, p.grad) for p in self.parameters.values()
                           if p.numel() == 0 and p.grad is not None]
        for parameter, _ in empty_gradients:
            parameter.grad = None
        try:
            result = super().step()
            self.last_channel_updates.update(self._candidate_channel_updates)
            for name, layer in self._packed.items():
                if name in self.last_updates:
                    self.last_updates[name]["stored_numel"] = layer.values.numel()
                    self.last_updates[name]["numel"] = math.prod(layer.weight_shape)
            return result
        finally:
            self._collect_channels = False
            self._seen.clear()
            self._candidate_channel_updates = {}
            for parameter, gradient in empty_gradients:
                parameter.grad = gradient

    @torch.no_grad()
    def rebind(self, model, mappings=None, reset_masks=None, *, source_names=None):
        """Migrate active state, including explicit dense/packed name changes.

        source_names maps a new parameter name to its old name. It is also
        accepted as mappings.source_names from a structural builder. A format
        transition always requires the new-slot -> old-flat-slot map; no state
        is inferred from a coincidentally equal number of values.
        """
        inherited_sources = getattr(mappings, "source_names", {})
        if source_names is not None and inherited_sources and dict(source_names) != dict(inherited_sources):
            raise ValueError("Conflicting optimizer source-name mappings")
        source_names = dict(inherited_sources if source_names is None else source_names)
        mappings = mappings or {}
        parameters = dict(model.named_parameters())
        for target, source in source_names.items():
            if target not in parameters or source not in self.parameters or target not in mappings:
                raise ValueError("Source-name migration requires existing names and an explicit slot map")
            if target != source and (source in parameters or target in self.parameters):
                raise ValueError("Source-name migration must replace, not duplicate, an old parameter")
        if len(set(source_names.values())) != len(source_names):
            raise ValueError("Optimizer migration cannot duplicate a source parameter")
        # A common layer can cross the all-active exception boundary. Such a
        # name change is never a fresh layer with silently reset Adam memory.
        for name in parameters.keys() - self.parameters.keys():
            for suffix, old_suffix in ((".values", ".weight"), (".weight", ".values")):
                if name.endswith(suffix):
                    old_name = name[:-len(suffix)] + old_suffix
                    if old_name in self.parameters and source_names.get(name) != old_name:
                        raise ValueError("Explicit source-name map required for storage format transition: " + name)
            if name in ("values", "weight"):
                old_name = "weight" if name == "values" else "values"
                if old_name in self.parameters and source_names.get(name) != old_name:
                    raise ValueError("Explicit source-name map required for storage format transition: " + name)
        parameter_signatures = {name: _parameter_signature(parameter) for name, parameter in parameters.items()}
        packed = _layers(model)
        for name, signature in parameter_signatures.items():
            if (name in self._parameter_signatures and signature != self._parameter_signatures[name]
                    and name not in mappings):
                kind = "packed" if name in packed else "parameter"
                raise ValueError(f"Explicit {kind} migration map required: " + name)
        for name, layer in packed.items():
            previous = self._packed.get(name)
            if (previous is not None and _signature(layer) != self._signatures[name]
                    and name not in mappings):
                raise ValueError("Explicit packed migration map required: " + name)
        identities = _identity_layers(model)
        identity_signatures = {name: _identity_signature(layer) for name, layer in identities.items()}
        for name, signature in identity_signatures.items():
            previous = self._identity_signatures.get(name)
            if signature != previous:
                layer = identities[name]
                suffix = "values" if isinstance(layer, (PackedConv2d, PackedLinear)) else "weight"
                weight_name = _parameter_name(name, suffix)
                if weight_name in self.parameters and weight_name not in mappings:
                    raise ValueError("Explicit coordinate identity migration map required: " + weight_name)
                # A changed output-ID vector also changes the identity of bias
                # coordinates; generations of individual edges do not.
                bias_name = _parameter_name(name, "bias")
                output_changed = previous is None or signature[1][0] != previous[1][0]
                if output_changed and bias_name in parameters and bias_name in self.parameters and bias_name not in mappings:
                    raise ValueError("Explicit coordinate identity migration map required: " + bias_name)
        # Rename references only, never copy old tensors into an ambient array.
        # The base implementation builds all new states before committing.
        previous_state = self.state
        if source_names:
            self.state = dict(previous_state)
            for target, source in source_names.items():
                self.state[target] = previous_state[source]
        try:
            super().rebind(model, mappings, reset_masks)
        except BaseException:
            self.state = previous_state
            raise
        self._model = model
        self._parameter_signatures = parameter_signatures
        self._packed = packed
        self._signatures = {name: _signature(layer) for name, layer in packed.items()}
        self._identity_layers = identities
        self._identity_signatures = identity_signatures
        self._channel_specs = {}

    def state_dict(self):
        self._check_support()
        return dict(super().state_dict(), packed_optimizer_version=1,
                    packed_support={name: {"weight_shape": layer.weight_shape,
                                           "crow_indices": layer.crow_indices,
                                           "col_indices": layer.col_indices}
                                    for name, layer in self._packed.items()},
                    coordinate_identity={name: {key: getattr(layer.coordinate_metadata, key)
                                                 for key in IDENTITY_FIELDS}
                                         for name, layer in self._identity_layers.items()})

    @torch.no_grad()
    def load_state_dict(self, payload):
        self._check_support()
        if payload.get("packed_optimizer_version") != 1:
            raise ValueError("Expected packed-model optimizer checkpoint")
        supports = payload.get("packed_support", {})
        if set(supports) != set(self._packed):
            raise ValueError("Checkpoint packed layer names differ")
        for name, layer in self._packed.items():
            saved = supports[name]
            if tuple(saved["weight_shape"]) != layer.weight_shape:
                raise ValueError("Optimizer support geometry differs: " + name)
            for key in ("crow_indices", "col_indices"):
                current = getattr(layer, key)
                if saved[key].dtype != current.dtype or not torch.equal(saved[key].to(current.device), current):
                    raise ValueError("Optimizer support coordinates differ: " + name)
        identities = payload.get("coordinate_identity", {})
        if set(identities) != set(self._identity_layers):
            raise ValueError("Checkpoint coordinate metadata layers differ")
        for name, layer in self._identity_layers.items():
            saved = identities[name]
            if set(saved) != set(IDENTITY_FIELDS):
                raise ValueError("Checkpoint coordinate identity fields differ: " + name)
            for key in IDENTITY_FIELDS:
                current = getattr(layer.coordinate_metadata, key)
                candidate = saved[key]
                if (not isinstance(candidate, torch.Tensor) or candidate.dtype != current.dtype
                        or not torch.equal(candidate.to(current.device), current)):
                    raise ValueError("Optimizer coordinate identity differs: " + name + "/" + key)
        super().load_state_dict(payload)
        self._signatures = {name: _signature(layer) for name, layer in self._packed.items()}
        self._channel_specs = {}

    def storage_report(self):
        """Unique persistent state and diagnostic indices; model is excluded."""
        seen = set()
        totals = {}
        tensors = [tensor for fields in self.state.values() for tensor in fields.values()]
        tensors += [tensor for pair in self._channel_specs.values() for tensor in pair if tensor is not None]
        tensors += [tensor for fields in self.last_channel_updates.values() for tensor in fields.values()]
        for tensor in tensors:
            storage = tensor.untyped_storage()
            identity = (str(tensor.device), storage.data_ptr(), storage.nbytes())
            if identity not in seen:
                seen.add(identity)
                device = str(tensor.device)
                totals[device] = totals.get(device, 0) + storage.nbytes()
        return {"total_bytes": sum(totals.values()), "by_device": totals,
                "scope": "unique persistent optimizer state and diagnostic indices/results; model and temporaries excluded"}
