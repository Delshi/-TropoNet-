"""Isolated packed-weight Conv2d/Linear prototype with explicit sparse backends.

Persistent trainable weights are values[E]; CSR indices and geometry are buffers/
metadata. Ordinary forward/backward never materialize a dense weight, mask or
weight derivative. Activations, convolution patches and input gradients are dense.
Only from_dense/to_dense explicitly cross the dense-weight boundary.

StructuralAdam can optimize the one-dimensional values parameter directly. An
empty support returns grad=None for values (there are no owned coordinates), so
the frozen optimizer skips its otherwise undefined empty chi.min() diagnostic.
This module does not implement controller integration, candidate scores, grouped
convolution, autocast, higher derivatives, or channel-history migration.
The existing controller expects dense .weight/.mask and four-dimensional history;
this is not a drop-in training-pipeline replacement. Cached int64 flat, transpose
and optional COO indices also consume memory, so E-valued weights do not imply a
particular total-memory reduction.

``backend='torch_sparse'`` retains the frozen v027 sparse arithmetic. The optional
``'cusparse_alg3'`` selects the ctypes CSR_ALG3 primitive on CUDA and the same
PyTorch sparse reference path on CPU. Backend selection is checkpointed. Native
CUDA errors propagate without falling back, and the native DLL is loaded only
when a nonempty CUDA multiplication is executed. SDDMM remains unchanged.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.autograd.function import once_differentiable


def _load_reference():
    from ..reference import sparse_ops
    return sparse_ops


_core = _load_reference()
DEFAULT_WORKSPACE_BYTES = _core.DEFAULT_WORKSPACE_BYTES
BACKENDS = ("torch_sparse", "cusparse_alg3")


def _backend_name(value):
    if not isinstance(value, str) or value not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {value!r}")
    return value


def _native_spmm(matrix, dense):
    # Lazy import keeps CPU reference execution independent of the DLL/ABI.
    from .cusparse_spmm import spmm
    return spmm(matrix, dense.contiguous())


def _spmm_matrix(layout, values, backend, *, transpose=False):
    if backend == "cusparse_alg3" and values.is_cuda:
        return layout.matrix(values, transpose=transpose)
    return layout.spmm_matrix(values, transpose=transpose)


def _spmm(matrix, dense, telemetry, backend):
    if backend == "cusparse_alg3" and matrix.is_cuda:
        result = _native_spmm(matrix, dense)
        telemetry.stats["native_csr_alg3_calls"] = telemetry.stats.get("native_csr_alg3_calls", 0) + 1
        return result
    return _core._spmm(matrix, dense, telemetry)


def storage_report(module: nn.Module, *, include_gradients=True):
    """Account for resident tensor storage without creating layouts or CUDA work.

    Accepts a packed layer or a containing model. All parameters/buffers and
    existing packed layout tensors are included. Shared/view storage is counted
    once across the entire module tree, using the backing storage byte size,
    rather than the view's logical size. Categories are additive: a storage is
    assigned to the first category encountered, with aliases listed separately.

    Excludes optimizer state, activations, temporaries, library workspaces and
    handles, CUDA context/allocator reserve, and Python object overhead. The
    report is a resident-storage inventory, not a peak-memory measurement.
    """
    if not isinstance(module, nn.Module):
        raise TypeError("storage_report requires an nn.Module")
    entries = {}
    reference_count = empty_reference_count = 0
    layouts = {}

    def add(tensor, name, category):
        nonlocal reference_count, empty_reference_count
        if tensor.layout != torch.strided:
            raise ValueError("storage_report supports strided parameters/buffers and packed CSR vectors")
        reference_count += 1
        storage = tensor.untyped_storage()
        size = storage.nbytes()
        if size == 0:
            empty_reference_count += 1
            return
        device = str(tensor.device)
        key = (device, storage.data_ptr(), size)
        if key not in entries:
            entries[key] = dict(device=device, bytes=size, category=category, references=[])
        entries[key]["references"].append(dict(name=name, category=category,
                                               logical_bytes=tensor.numel() * tensor.element_size()))

    modules = list(module.named_modules())
    # Persistent state is visited before any layout aliases, so a layout's
    # crow/col references do not get reported as additional cached storage.
    for prefix, child in modules:
        name = lambda suffix: f"{prefix}.{suffix}" if prefix else suffix
        packed = isinstance(child, _PackedBase)
        for key, parameter in child.named_parameters(recurse=False):
            add(parameter, name(key), "packed_values" if packed and key == "values" else "other_parameters")
            if include_gradients and parameter.grad is not None:
                add(parameter.grad, name(key) + ".grad", "parameter_gradients")
        for key, buffer in child.named_buffers(recurse=False):
            category = "csr_indices" if packed and key in ("crow_indices", "col_indices") else "other_buffers"
            add(buffer, name(key), category)
    for prefix, child in modules:
        if isinstance(child, _PackedBase):
            layouts[prefix or "<root>"] = child._layout is not None
            if child._layout is not None:
                for key, tensor in vars(child._layout).items():
                    if isinstance(tensor, Tensor):
                        name = f"{prefix}._layout.{key}" if prefix else f"_layout.{key}"
                        add(tensor, name, "derived_layout")
    by_device, by_category = {}, {}
    for entry in entries.values():
        by_device[entry["device"]] = by_device.get(entry["device"], 0) + entry["bytes"]
        by_category[entry["category"]] = by_category.get(entry["category"], 0) + entry["bytes"]
    return dict(total_unique_storage_bytes=sum(entry["bytes"] for entry in entries.values()),
                bytes_by_device=by_device, bytes_by_category=by_category,
                unique_storage_count=len(entries), tensor_reference_count=reference_count,
                empty_tensor_reference_count=empty_reference_count, include_gradients=bool(include_gradients),
                materialized_layouts=layouts, storages=list(entries.values()),
                excludes="optimizer state, activations, temporaries, workspaces/handles, CUDA context/reserve, Python objects")


def _shape(shape, dimensions):
    shape = tuple(shape)
    if len(shape) != dimensions or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in shape):
        raise ValueError("Invalid packed weight shape")
    return shape


def _validate_csr(crow, col, values, rows, columns):
    if crow.layout != torch.strided or col.layout != torch.strided or values.layout != torch.strided:
        raise ValueError("Packed storage fields must be strided vectors")
    if crow.dtype != torch.long or col.dtype != torch.long:
        raise ValueError("CSR indices must be int64")
    if values.dtype not in (torch.float32, torch.float64):
        raise ValueError("Packed values require float32/float64")
    if values.device.type not in ("cpu", "cuda") or crow.device != values.device or col.device != values.device:
        raise ValueError("CSR fields must share a CPU/CUDA device")
    if crow.shape != (rows + 1,) or values.ndim != 1 or col.shape != values.shape:
        raise ValueError("Invalid CSR vector shapes")
    if int(crow[0]) != 0 or int(crow[-1]) != values.numel() or bool((crow[1:] < crow[:-1]).any()):
        raise ValueError("Invalid CSR row pointers")
    if bool(((col < 0) | (col >= columns)).any()):
        raise ValueError("CSR column index outside the weight geometry")
    row = torch.repeat_interleave(torch.arange(rows, device=values.device), crow[1:] - crow[:-1])
    if col.numel() > 1 and bool(((row[1:] == row[:-1]) & (col[1:] <= col[:-1])).any()):
        raise ValueError("CSR columns must be sorted and unique within each row")
    return row


def _layout(crow, col, values, rows, columns):
    row = _validate_csr(crow, col, values, rows, columns)
    order = torch.argsort(col * rows + row, stable=True)
    transposed_row = col.index_select(0, order)
    transposed_col = row.index_select(0, order)
    transposed_crow = torch.cat((crow.new_zeros(1), torch.bincount(transposed_row, minlength=columns).cumsum(0)))
    return _core._Layout(rows, columns, row * columns + col, crow, col, order,
                         transposed_crow, transposed_col)


class _PackedBase(nn.Module):
    KIND = "abstract"
    DIMENSIONS = 0

    def __init__(self, weight_shape, crow_indices, col_indices, values, bias=None, *,
                 workspace_bytes=DEFAULT_WORKSPACE_BYTES, backend="torch_sparse"):
        super().__init__()
        self.backend = backend
        self.weight_shape = _shape(weight_shape, self.DIMENSIONS)
        if isinstance(workspace_bytes, bool) or not isinstance(workspace_bytes, int) or workspace_bytes <= 0:
            raise ValueError("workspace_bytes must be a positive integer")
        self.workspace_bytes = workspace_bytes
        self.values = nn.Parameter(values.detach().clone().contiguous())
        self.register_buffer("crow_indices", crow_indices.detach().clone().contiguous())
        self.register_buffer("col_indices", col_indices.detach().clone().contiguous())
        if bias is not None and (bias.shape != (self.weight_shape[0],) or bias.dtype != values.dtype or bias.device != values.device):
            raise ValueError("Bias must match the output dimension, value dtype and device")
        self.register_parameter("bias", None if bias is None else nn.Parameter(bias.detach().clone()))
        self._layout = None
        self._layout_stamp = None
        self._layout_builds = 0
        self._telemetry = _core.SparseLayoutCache(max_entries=1)
        self._get_layout()

    @property
    def backend(self):
        return self._backend

    @backend.setter
    def backend(self, value):
        value = _backend_name(value)
        changed = value != getattr(self, "_backend", None)
        self._backend = value
        if changed and hasattr(self, "_layout"):
            self._invalidate()

    def _invalidate(self):
        self._layout = self._layout_stamp = None

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        self._invalidate()
        return result

    def _get_layout(self):
        stamp = (id(self.crow_indices), self.crow_indices._version,
                 id(self.col_indices), self.col_indices._version,
                 self.values.device, self.values.dtype, self.values.numel(), self.weight_shape)
        if stamp != self._layout_stamp:
            self._layout = _layout(self.crow_indices, self.col_indices, self.values,
                                   self.weight_shape[0], math.prod(self.weight_shape[1:]))
            self._layout_stamp = stamp
            self._layout_builds += 1
        return self._layout

    def _validate_input(self, x):
        if x.layout != torch.strided or x.dtype != self.values.dtype or x.device != self.values.device:
            raise ValueError("Input must be strided and share packed value dtype/device")
        if x.dtype not in (torch.float32, torch.float64):
            raise ValueError("Packed execution requires float32/float64")
        if torch.is_autocast_enabled(x.device.type):
            raise ValueError("Packed execution does not support autocast")

    def sparse_statistics(self, *, reset=False):
        result = dict(self._telemetry.stats, layout_builds=self._layout_builds)
        result.setdefault("native_csr_alg3_calls", 0)
        if reset:
            self._telemetry.reset_stats()
            self._layout_builds = 0
        return result

    def storage_report(self, *, include_gradients=True):
        return storage_report(self, include_gradients=include_gradients)

    def get_extra_state(self):
        return {"format_version": 1, "kind": self.KIND, "weight_shape": self.weight_shape,
                "workspace_bytes": self.workspace_bytes, "backend": self.backend}

    def set_extra_state(self, state):
        if not isinstance(state, Mapping) or state.get("format_version") != 1 or state.get("kind") != self.KIND:
            raise ValueError("Unsupported packed-layer checkpoint geometry")
        if tuple(state.get("weight_shape", ())) != self.weight_shape:
            raise ValueError("Geometry changed; reconstruct with from_state_dict")
        workspace = state.get("workspace_bytes")
        if isinstance(workspace, bool) or not isinstance(workspace, int) or workspace <= 0:
            raise ValueError("Invalid checkpoint workspace limit")
        backend = _backend_name(state.get("backend", "torch_sparse"))
        self.workspace_bytes = workspace
        self.backend = backend
        self._invalidate()

    def load_state_dict(self, state_dict, strict=True, assign=False):
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self._invalidate()
        self._get_layout()
        return result

    @classmethod
    def from_state_dict(cls, state_dict, *, device=None):
        """Reconstruct parameters, support and geometry from this layer's state_dict."""
        state = state_dict.get("_extra_state", {})
        if state.get("format_version") != 1 or state.get("kind") != cls.KIND:
            raise ValueError("Checkpoint is not a compatible packed layer")
        values = state_dict["values"]
        target = values.device if device is None else torch.device(device)
        arguments = {key: state[key] for key in ("stride", "padding", "dilation") if key in state}
        result = cls(state["weight_shape"], state_dict["crow_indices"].to(target),
                     state_dict["col_indices"].to(target), values.to(target),
                     None if "bias" not in state_dict else state_dict["bias"].to(target),
                     workspace_bytes=state["workspace_bytes"],
                     backend=state.get("backend", "torch_sparse"), **arguments)
        result.load_state_dict(state_dict)
        return result

    @classmethod
    def from_dense(cls, weight, mask, bias=None, **kwargs):
        """Explicit conversion; mask membership, including active zeros, owns slots.

        Parameter inputs retain their individual requires_grad flags. Plain tensor
        inputs keep the usual layer-factory default of trainable parameters.
        """
        shape = _shape(weight.shape, cls.DIMENSIONS)
        if mask.dtype != torch.bool or mask.shape != weight.shape or mask.device != weight.device:
            raise ValueError("Conversion mask must match dense weight shape/device")
        rows, columns = shape[0], math.prod(shape[1:])
        coordinates = mask.reshape(rows, columns).nonzero(as_tuple=False)
        row, col = coordinates[:, 0], coordinates[:, 1]
        crow = torch.cat((row.new_zeros(1), torch.bincount(row, minlength=rows).cumsum(0)))
        values = weight.detach().reshape(-1).index_select(0, row * columns + col)
        result = cls(shape, crow, col, values, bias, **kwargs)
        if isinstance(weight, nn.Parameter):
            result.values.requires_grad_(weight.requires_grad)
        if isinstance(bias, nn.Parameter):
            result.bias.requires_grad_(bias.requires_grad)
        return result

    def to_dense(self):
        """Explicit diagnostic reconstruction of the masked weight only."""
        layout = self._get_layout()
        result = self.values.new_zeros(self.weight_shape)
        result.reshape(-1).index_copy_(0, layout.flat_indices, self.values)
        return result


class _PackedLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, values, bias, layout, workspace, telemetry, backend):
        flat = x.reshape(-1, layout.columns)
        capacity = _core._tile_capacity(x, layout, workspace)
        matrix = _spmm_matrix(layout, values, backend)
        output = x.new_zeros((flat.shape[0], layout.rows))
        if values.numel():
            for start in range(0, flat.shape[0], capacity):
                stop = min(flat.shape[0], start + capacity)
                telemetry.record_tile(stop-start, layout, x.element_size())
                output[start:stop] = _spmm(matrix, flat[start:stop].T.contiguous(), telemetry, backend).T
                telemetry.stats["forward_sparse_mm_calls"] += 1
        if bias is not None:
            output.add_(bias)
        ctx.save_for_backward(x, values, layout.crow, layout.col)
        ctx.options = layout, capacity, telemetry, backend
        return output.reshape(*x.shape[:-1], layout.rows)

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        x, values, _, _ = ctx.saved_tensors
        layout, capacity, telemetry, backend = ctx.options
        need_x, need_v, need_b = ctx.needs_input_grad[:3]
        flat = x.reshape(-1, layout.columns)
        upstream = upstream.reshape(-1, layout.rows)
        grad_x = x.new_zeros(flat.shape) if need_x else None
        grad_v = torch.zeros_like(values) if need_v and values.numel() else None
        grad_b = upstream.sum(0) if need_b else None
        transposed = _spmm_matrix(layout, values, backend, transpose=True) if need_x and values.numel() else None
        pattern = layout.matrix(torch.ones_like(values)) if grad_v is not None else None
        for start in range(0, flat.shape[0], capacity):
            stop = min(flat.shape[0], start + capacity)
            delta = upstream[start:stop].T.contiguous()
            telemetry.record_tile(stop-start, layout, x.element_size())
            if pattern is not None:
                patches = flat[start:stop].T.contiguous()
                grad_v.add_(_core._sampled_gradient(pattern, delta, patches))
                telemetry.stats["sampled_addmm_calls"] += 1
                telemetry.stats["active_weight_gradient_entries"] += values.numel()
                del patches
            if transposed is not None:
                grad_x[start:stop] = _spmm(transposed, delta, telemetry, backend).T
                telemetry.stats["backward_sparse_mm_calls"] += 1
            del delta
        return grad_x.reshape_as(x) if need_x else None, grad_v, grad_b, None, None, None, None


class _PackedConvFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, values, bias, layout, kernel, stride, padding, dilation, workspace, telemetry, backend):
        hout = (x.shape[-2] + 2*padding[0] - dilation[0]*(kernel[0]-1) - 1) // stride[0] + 1
        wout = (x.shape[-1] + 2*padding[1] - dilation[1]*(kernel[1]-1) - 1) // stride[1] + 1
        if min(hout, wout) < 1:
            raise ValueError("Kernel is larger than padded input")
        capacity = _core._tile_capacity(x, layout, workspace)
        matrix = _spmm_matrix(layout, values, backend)
        output = x.new_zeros((x.shape[0], layout.rows, hout, wout))
        if values.numel():
            for tile in _core._tiles(x.shape[0], hout, wout, capacity):
                b0, b1, y0, y1, x0, x1 = tile
                cropped, _, _ = _core._crop(x, tile, kernel, stride, padding, dilation)
                patches = _core._columns(F.unfold(cropped, kernel, dilation=dilation, stride=stride))
                telemetry.record_tile(patches.shape[1], layout, x.element_size())
                product = _spmm(matrix, patches, telemetry, backend)
                output[b0:b1, :, y0:y1, x0:x1] = product.reshape(
                    layout.rows, b1-b0, y1-y0, x1-x0).permute(1, 0, 2, 3)
                telemetry.stats["forward_sparse_mm_calls"] += 1
                del cropped, patches, product
        if bias is not None:
            output.add_(bias[None, :, None, None])
        ctx.save_for_backward(x, values, layout.crow, layout.col)
        ctx.options = layout, kernel, stride, padding, dilation, capacity, telemetry, backend
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        x, values, _, _ = ctx.saved_tensors
        layout, kernel, stride, padding, dilation, capacity, telemetry, backend = ctx.options
        need_x, need_v, need_b = ctx.needs_input_grad[:3]
        grad_x = torch.zeros_like(x) if need_x else None
        grad_v = torch.zeros_like(values) if need_v and values.numel() else None
        grad_b = upstream.sum((0, 2, 3)) if need_b else None
        transposed = _spmm_matrix(layout, values, backend, transpose=True) if need_x and values.numel() else None
        pattern = layout.matrix(torch.ones_like(values)) if grad_v is not None else None
        for tile in _core._tiles(x.shape[0], upstream.shape[-2], upstream.shape[-1], capacity):
            b0, b1, y0, y1, x0, x1 = tile
            cropped, bounds, requested = _core._crop(x, tile, kernel, stride, padding, dilation)
            delta = _core._columns(upstream[b0:b1, :, y0:y1, x0:x1].reshape(b1-b0, layout.rows, -1))
            telemetry.record_tile(delta.shape[1], layout, x.element_size())
            if pattern is not None:
                patches = _core._columns(F.unfold(cropped, kernel, dilation=dilation, stride=stride))
                grad_v.add_(_core._sampled_gradient(pattern, delta, patches))
                telemetry.stats["sampled_addmm_calls"] += 1
                telemetry.stats["active_weight_gradient_entries"] += values.numel()
                del patches
            if transposed is not None:
                product = _spmm(transposed, delta, telemetry, backend)
                patch_gradient = product.reshape(layout.columns, b1-b0, -1).permute(1, 0, 2).contiguous()
                local = F.fold(patch_gradient, requested, kernel, dilation=dilation, stride=stride)
                sy0, sy1, sx0, sx1, oy, ox = bounds
                if sy1 > sy0 and sx1 > sx0:
                    grad_x[b0:b1, :, sy0:sy1, sx0:sx1].add_(local[:, :, oy:oy+sy1-sy0, ox:ox+sx1-sx0])
                telemetry.stats["backward_sparse_mm_calls"] += 1
                del product, patch_gradient, local
            del cropped, delta
        return grad_x, grad_v, grad_b, None, None, None, None, None, None, None, None


class PackedLinear(_PackedBase):
    KIND = "linear"
    DIMENSIONS = 2

    @property
    def in_features(self):
        return self.weight_shape[1]

    @property
    def out_features(self):
        return self.weight_shape[0]

    def forward(self, x):
        self._validate_input(x)
        if x.ndim < 1 or x.shape[-1] != self.weight_shape[1]:
            raise ValueError("Input last dimension differs from packed Linear geometry")
        return _PackedLinearFunction.apply(x, self.values, self.bias, self._get_layout(),
                                            self.workspace_bytes, self._telemetry, self.backend)


class PackedConv2d(_PackedBase):
    KIND = "conv2d"
    DIMENSIONS = 4

    @property
    def in_channels(self):
        return self.weight_shape[1]

    @property
    def out_channels(self):
        return self.weight_shape[0]

    @property
    def kernel_size(self):
        return self.weight_shape[2:]

    @property
    def groups(self):
        return 1

    @property
    def padding_mode(self):
        return "zeros"

    def __init__(self, weight_shape, crow_indices, col_indices, values, bias=None, *,
                 stride=1, padding=0, dilation=1, workspace_bytes=DEFAULT_WORKSPACE_BYTES,
                 backend="torch_sparse"):
        self.stride = _core._pair(stride, "stride", 1)
        self.padding = _core._pair(padding, "padding", 0)
        self.dilation = _core._pair(dilation, "dilation", 1)
        super().__init__(weight_shape, crow_indices, col_indices, values, bias,
                         workspace_bytes=workspace_bytes, backend=backend)

    def get_extra_state(self):
        return dict(super().get_extra_state(), stride=self.stride, padding=self.padding, dilation=self.dilation)

    def set_extra_state(self, state):
        super().set_extra_state(state)
        self.stride = _core._pair(state["stride"], "stride", 1)
        self.padding = _core._pair(state["padding"], "padding", 0)
        self.dilation = _core._pair(state["dilation"], "dilation", 1)

    def forward(self, x):
        self._validate_input(x)
        if x.ndim != 4 or x.shape[1] != self.weight_shape[1]:
            raise ValueError("Input must be NCHW with packed Conv2d input channels")
        return _PackedConvFunction.apply(x, self.values, self.bias, self._get_layout(),
                                         self.weight_shape[-2:], self.stride, self.padding,
                                         self.dilation, self.workspace_bytes, self._telemetry, self.backend)


@torch.no_grad()
def replace_support(module: _PackedBase, crow_indices: Tensor, col_indices: Tensor, *,
                    new_values: Tensor | None = None):
    """Return (new module, new packed slot -> old packed slot) for fixed geometry.

    Existing coordinates retain exact values. New coordinates use new_values at
    their new slots, or zero. -1 map entries reset optimizer state. Call e.g.
    optimizer.rebind(replacement, {'values': mapping}); nested models must prefix
    the parameter name. No dense-coordinate mapping or full mask is constructed.
    Geometry changes and channel ID migration are outside this isolated adapter.
    """
    if not isinstance(module, _PackedBase):
        raise TypeError("replace_support requires a packed layer")
    old = module._get_layout()
    fresh = (module.values.new_zeros(col_indices.numel()) if new_values is None
             else new_values.detach().clone())
    if fresh.device != module.values.device or fresh.dtype != module.values.dtype:
        raise ValueError("New values must preserve the module device/dtype")
    proposed = _layout(crow_indices, col_indices, fresh, old.rows, old.columns)
    mapping = torch.full((fresh.numel(),), -1, dtype=torch.long, device=fresh.device)
    if old.flat_indices.numel():
        locations = torch.searchsorted(old.flat_indices, proposed.flat_indices)
        safe = locations.clamp_max(old.flat_indices.numel()-1)
        found = (locations < old.flat_indices.numel()) & (old.flat_indices[safe] == proposed.flat_indices)
        mapping[found] = locations[found]
        fresh[found] = module.values[locations[found]]
    geometry = module.get_extra_state()
    options = {key: geometry[key] for key in ("stride", "padding", "dilation") if key in geometry}
    replacement = type(module)(module.weight_shape, crow_indices, col_indices, fresh, module.bias,
                                workspace_bytes=module.workspace_bytes, backend=module.backend, **options)
    replacement.train(module.training)
    replacement.values.requires_grad_(module.values.requires_grad)
    if module.bias is not None:
        replacement.bias.requires_grad_(module.bias.requires_grad)
    return replacement, mapping
