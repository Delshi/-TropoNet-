"""Persistent identities and generations of live sparse coordinates."""
from __future__ import annotations

import math
import torch
from torch import Tensor


def edge_values(layer):
    """Owned E-vector, or a view of an explicitly all-active dense exception."""
    return layer.values if hasattr(layer, "values") else layer.weight.reshape(-1)


def edge_gradient(layer):
    parameter = layer.values if hasattr(layer, "values") else layer.weight
    return None if parameter.grad is None else parameter.grad.reshape(-1)


def weight_shape(layer):
    return tuple(layer.weight_shape) if hasattr(layer, "weight_shape") else tuple(layer.weight.shape)


def _flat_indices(layer):
    if hasattr(layer, "_get_layout"):
        return layer._get_layout().flat_indices
    values = edge_values(layer)
    return torch.arange(values.numel(), device=values.device)


def _slots(indices, target):
    result = torch.as_tensor(indices, device=target.device)
    if result.dtype == torch.bool:
        if result.shape != target.shape:
            raise ValueError("Packed selection shape differs from live slots")
        result = result.nonzero(as_tuple=True)[0]
    elif result.dtype not in (torch.int32, torch.int64):
        if result.numel():
            raise ValueError("Packed slots must be integer indices")
    result = result.to(torch.long).flatten()
    if bool(((result < 0) | (result >= target.numel())).any()):
        raise IndexError("Packed slot outside live support")
    return result


def _vector(value, *, size, device, dtype, name, default=0):
    if value is None:
        return torch.full((size,), default, device=device, dtype=dtype)
    if value.shape != (size,) or value.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} must be an integer vector of length {size}")
    return value.detach().to(device=device, dtype=dtype).clone()


class PackedCoordinateMetadata(torch.nn.Module):
    """O(E + input/output channels) live IDs, generations and protection clocks."""

    VERSION = 1

    def __init__(self):
        super().__init__()

    @classmethod
    def from_layer(cls, layer, *, output_ids=None, input_ids=None, generation=None,
                   protected_until=None, next_generation=None):
        result = cls()
        result.weight_shape = weight_shape(layer)
        if len(result.weight_shape) not in (2, 4):
            raise ValueError("Coordinate metadata requires Conv2d or Linear geometry")
        if not hasattr(layer, "values") and hasattr(layer, "mask") and not bool(layer.mask.all()):
            raise ValueError("Dense history exception must be all-active")
        values = edge_values(layer)
        result.register_buffer("flat_indices", _flat_indices(layer).detach().clone())
        for name, size, explicit in (("output_ids", result.weight_shape[0], output_ids),
                                     ("input_ids", result.weight_shape[1], input_ids)):
            source = explicit if explicit is not None else getattr(layer, name, None)
            if source is None:
                source = torch.arange(size, device=values.device)
            vector = _vector(source, size=size, device=values.device, dtype=torch.long, name=name)
            if vector.unique().numel() != vector.numel():
                raise ValueError("Endpoint IDs must be unique within a layer dimension")
            result.register_buffer(name, vector)
        for name, explicit in (("generation", generation), ("protected_until", protected_until)):
            source = explicit if explicit is not None else getattr(layer, name, None)
            vector = _vector(source, size=values.numel(), device=values.device, dtype=torch.long, name=name)
            if bool((vector < 0).any()):
                raise ValueError(f"{name} cannot be negative")
            result.register_buffer(name, vector)
        source = next_generation if next_generation is not None else getattr(layer, "next_generation", None)
        if source is not None and (isinstance(source, bool) or
                not isinstance(source, (int, Tensor)) or
                isinstance(source, Tensor) and source.dtype not in (torch.int32, torch.int64)):
            raise ValueError("next_generation must be an integer scalar")
        minimum = (result.generation.max() + 1 if result.generation.numel()
                   else torch.ones((), device=values.device, dtype=torch.long))
        if bool((minimum < 1).any()):
            raise OverflowError("Generation allocator exhausted")
        result.register_buffer("next_generation", minimum.clone() if source is None else
                               torch.as_tensor(source, device=values.device, dtype=torch.long).clone())
        if result.next_generation.shape != () or bool(result.next_generation < minimum):
            raise ValueError("next_generation must exceed all live generations")
        return result

    def validate_layer(self, layer):
        if self.weight_shape != weight_shape(layer):
            raise ValueError("Coordinate metadata geometry differs from packed layer")
        if self.flat_indices.device != edge_values(layer).device or not torch.equal(
                self.flat_indices, _flat_indices(layer)):
            raise ValueError("Coordinate metadata support differs from packed layer")

    @property
    def coordinate_output_ids(self):
        fan = math.prod(self.weight_shape[1:])
        return self.output_ids[self.flat_indices // fan]

    @property
    def coordinate_input_ids(self):
        kernel = math.prod(self.weight_shape[2:])
        return self.input_ids[(self.flat_indices // kernel) % self.weight_shape[1]]

    def key_tensor(self, indices=None):
        """Return selected (output ID, input ID, kernel offset, generation) rows."""
        selected = (torch.arange(self.generation.numel(), device=self.generation.device)
                    if indices is None else _slots(indices, self.generation))
        flat = self.flat_indices[selected]
        kernel = math.prod(self.weight_shape[2:])
        fan = self.weight_shape[1] * kernel
        return torch.stack((self.output_ids[flat // fan],
                            self.input_ids[(flat % fan) // kernel], flat % kernel,
                            self.generation[selected]), dim=1)

    def coordinate_keys(self, name, indices=None):
        """Explicit archive boundary: one selected bulk device-to-CPU transfer."""
        return [(name, *row) for row in self.key_tensor(indices).cpu().tolist()]

    @torch.no_grad()
    def allocate_generations(self, count):
        """Reserve fresh tokens; caller sets slots and invalidates old archive rows."""
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("Generation allocation count must be nonnegative")
        if bool(self.next_generation > torch.iinfo(torch.long).max - count):
            raise OverflowError("Generation allocator exhausted")
        result = torch.arange(count, device=self.generation.device) + self.next_generation
        self.next_generation.add_(count)
        return result

    def get_extra_state(self):
        return dict(version=self.VERSION, weight_shape=self.weight_shape)

    def set_extra_state(self, state):
        if state.get("version") != self.VERSION or tuple(state.get("weight_shape", ())) != self.weight_shape:
            raise ValueError("Packed identity checkpoint geometry differs")

    @classmethod
    def from_state_dict(cls, layer, payload):
        state = payload.get("_extra_state", {})
        if state.get("version") != cls.VERSION or tuple(state.get("weight_shape", ())) != weight_shape(layer):
            raise ValueError("Packed identity checkpoint geometry differs")
        result = cls.from_layer(layer, **{key: payload[key] for key in (
            "output_ids", "input_ids", "generation", "protected_until", "next_generation")})
        if not torch.equal(result.flat_indices, payload["flat_indices"].to(result.flat_indices)):
            raise ValueError("Packed identity checkpoint support differs")
        return result
